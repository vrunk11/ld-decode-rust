//! Pass 0 straight from the RF: the lines of an input are
//! located without demodulating it.
//!
//! The carrier sits at its lowest frequency during a sync pulse (-40 IRE,
//! ~7.6 MHz on NTSC, against ~8.1 MHz at blanking), so a coarse frequency
//! estimate is enough to find every pulse: a short complex band-pass FIR
//! evaluated only every `COARSE_STEP` samples at 75 MHz (two neighbouring outputs give
//! the phase step). Pulse lengths tell hsyncs from the equalizing and broad
//! pulses of the vertical interval, and where that interval starts against
//! the line grid gives the field parity.
//!
//! Each hsync is then refined as the decoder refines it, on the instantaneous
//! frequency of a longer band-pass FIR computed only around the pulse: the
//! 50% crossing between the sync tip and the back porch, then the colour
//! burst's phase (least squares at fsc), which fixes the line to a fraction of
//! a sample. The burst's half-cycle ambiguity is resolved by the edge, which
//! is far closer than a quarter cycle; the edge's own noise cancels out.
//! Philips codes are read from the few lines after each vertical interval.
//!
//! Every input, the primary included, goes through the same rules, so a given
//! line of the disc gets the same index and the same convention in each.
//!
//! PAL: the lines are locked onto the 3.75 MHz pilot carried on the sync tip
//! instead of the burst (as ld-decode does); the pilot is strong enough to
//! fragment the sync pulses, so every frequency estimate used for the pulses
//! averages over a whole number of pilot periods.

use std::f64::consts::PI;
use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::stack::{bessel_i0, frame_code, FieldRec, Live, StackInput};

/// What differs between the systems.
pub struct System {
    pal: bool,
    /// Frequency the lines are locked onto: NTSC fsc (the burst), PAL pilot.
    lock_hz: f64,
    /// Where it is measured, in us after the sync edge.
    lock_us: (f64, f64),
    /// Carrier frequency step per IRE, blanking and sync tip (Hz).
    hz_ire: f64,
    blank_hz: f64,
    sync_hz: f64,
    line_us: f64,
    /// Coarse and fine pass bands (Hz).
    coarse_band: (f64, f64),
    fine_band: (f64, f64),
    /// Back porch window for the blanking level, us after the sync start.
    porch_us: (f64, f64),
    /// VBI candidates: lines after the last broad pulse; and the lines after
    /// a field's first whose codes it takes.
    vbi_after_v: (f64, f64),
    vbi_lines: (usize, usize),
    /// Lines from a first field's start to the next field's, and from a
    /// second field's.
    field_lines: (usize, usize),
}

impl System {
    pub fn ntsc() -> Self {
        let fsc = 315.0e6 / 88.0;
        let hz_ire = 1.7e6 / 140.0;
        Self {
            pal: false,
            lock_hz: fsc,
            // Burst cycles 21..28 after the edge.
            lock_us: (21.0e6 / fsc, 28.0e6 / fsc),
            hz_ire,
            blank_hz: 8.1e6,
            sync_hz: 8.1e6 - 40.0 * hz_ire,
            line_us: 227.5e6 / fsc,
            coarse_band: (4.5e6, 12.5e6),
            // Keeps the burst sidebands around the blanking carrier, 4.5 to
            // 11.7 MHz, and rejects the 2.8 MHz audio carrier.
            fine_band: (3.8e6, 13.0e6),
            porch_us: (8.0, 9.0),
            vbi_after_v: (6.0, 14.0),
            vbi_lines: (12, 20),
            field_lines: (263, 262),
        }
    }

    pub fn pal() -> Self {
        let hz_ire = 8000.0;
        Self {
            pal: true,
            lock_hz: 3.75e6,
            // The pilot on the sync tip.
            lock_us: (0.6, 3.4),
            hz_ire,
            blank_hz: 7.1e6,
            sync_hz: 7.1e6 - 0.3 * (100.0 / 0.7) * hz_ire,
            line_us: 64.0,
            coarse_band: (2.6e6, 11.5e6),
            // The pilot's lower sideband sits at 6.76 - 3.75 = 3.0 MHz; the
            // audio carriers (0.68 / 1.07 MHz) and EFM (< 1.75 MHz) stay out.
            fine_band: (2.4e6, 12.0e6),
            porch_us: (8.3, 9.5),
            vbi_after_v: (8.0, 24.0),
            vbi_lines: (10, 30),
            field_lines: (312, 313),
        }
    }
}

/// The rate the sample counts below are given at; at another rate each
/// scales to the same duration (`at_rate`), so pass 0 measures the same thing
/// whatever the capture's rate.
const REF_FS: f64 = 75.0e6;
/// Coarse detector: taps and decimation (NTSC; PAL steps by three pilot
/// periods).
const COARSE_TAPS: f64 = 48.0;
const COARSE_STEP: f64 = 32.0;
/// Fine stage taps.
const FINE_TAPS: f64 = 191.0;
/// Boxcar on the fine frequency for the edge and the levels (NTSC).
const SMOOTH: f64 = 9.0;
/// A line off the straight path of its measured neighbours by more than this
/// is a damaged one.
const MAX_LINE_DEV: f64 = 3.0;

/// `n` samples at `REF_FS`, as samples at `fs` (exact at `REF_FS`).
fn at_rate(n: f64, fs: f64) -> f64 {
    n * fs / REF_FS
}

/// The same, as a count of at least 1; `odd` keeps a filter symmetric.
fn count_at_rate(n: f64, fs: f64, odd: bool) -> usize {
    let c = (at_rate(n, fs).round() as usize).max(1);
    if odd && c % 2 == 0 { c + 1 } else { c }
}
/// Samples processed per step, and the context read on each side of them.
const CHUNK: usize = 1 << 22;
const MARGIN: usize = 1 << 17;
/// Lines each field record carries past the next field's first line, as the
/// decoder's do.
const OVERLAP_LINES: usize = 10;
/// A vertical interval found within this many lines of where the field
/// structure puts the next field's start is taken as that start.
const FIELD_SLACK: usize = 3;
/// Fields the structure fills in where their vertical intervals were not
/// found (a dropout across them), at most.
const FIELD_FILL: usize = 4;

/// A complex band-pass FIR (Kaiser-windowed), as separate re/im taps.
struct Fir {
    /// Taps, zero-padded to a multiple of 8 (the dot product's lanes).
    re: Vec<f32>,
    im: Vec<f32>,
    half: usize,
}

impl Fir {
    fn new(taps: usize, (lo, hi): (f64, f64), beta: f64, fs: f64) -> Self {
        let half = (taps - 1) as f64 / 2.0;
        let (bw, f0) = ((hi - lo) / fs, (hi + lo) / 2.0 / fs);
        let i0b = bessel_i0(beta);
        let (mut re, mut im) = (Vec::with_capacity(taps), Vec::with_capacity(taps));
        for k in 0..taps {
            let m = k as f64 - half;
            let x = PI * bw * m;
            let sinc = if m == 0.0 { 1.0 } else { x.sin() / x };
            let r = m / half;
            let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
            let a = bw * sinc * w;
            // Reversed, so the output is a plain dot product with the input.
            let ph = -2.0 * PI * f0 * m;
            re.push((a * ph.cos()) as f32);
            im.push((a * ph.sin()) as f32);
        }
        let padded = taps.next_multiple_of(8);
        re.resize(padded, 0.0);
        im.resize(padded, 0.0);
        Self { re, im, half: (taps - 1) / 2 }
    }

    fn half(&self) -> usize {
        self.half
    }

    /// Output centred on `x[c]` (`c >= half`, `c + half + 8 < x.len()`).
    #[inline]
    fn at(&self, x: &[f32], c: usize) -> (f32, f32) {
        let w = &x[c - self.half..c - self.half + self.re.len()];
        // Eight independent lanes, so the sums vectorize.
        let (mut a, mut b) = ([0.0f32; 8], [0.0f32; 8]);
        for ((v, r), i) in w.chunks_exact(8).zip(self.re.chunks_exact(8)).zip(self.im.chunks_exact(8)) {
            for l in 0..8 {
                a[l] += v[l] * r[l];
                b[l] += v[l] * i[l];
            }
        }
        (a.iter().sum(), b.iter().sum())
    }

    /// Instantaneous frequency (Hz) at `c0..c1` (from the phase step between
    /// neighbouring outputs).
    fn freq(&self, x: &[f32], c0: usize, c1: usize, fs: f64) -> Vec<f32> {
        let k = (fs / (2.0 * PI)) as f32;
        let mut prev = self.at(x, c0 - 1);
        (c0..c1)
            .map(|c| {
                let z = self.at(x, c);
                let (re, im) = (z.0 * prev.0 + z.1 * prev.1, z.1 * prev.0 - z.0 * prev.1);
                prev = z;
                im.atan2(re) * k
            })
            .collect()
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Horizontal sync (~4.7 us).
    H,
    /// Equalizing pulse (~2.3 us).
    E,
    /// Broad pulse of the vertical sync (~27 us).
    V,
}

/// A sync pulse: absolute start (coarse, samples) and kind.
#[derive(Clone, Copy, Debug)]
struct Pulse {
    start: f64,
    kind: Kind,
}

/// The fine measurement of one hsync.
#[derive(Clone, Copy, Debug, Default)]
struct Fine {
    /// 50% crossing of the sync's leading edge (absolute samples).
    edge: Option<f64>,
    /// Burst phase relative to the edge (radians at fsc).
    psi: Option<f64>,
    /// Philips code read on this line, if it is one of the VBI lines looked at.
    code: Option<i64>,
}

/// The tracking state: the line grid so far and the fields found on it.
struct Tracker {
    fs: f64,
    /// PAL: the half-line start of the vertical interval marks the first
    /// field (NTSC: the full-line one).
    pal: bool,
    lock_hz: f64,
    vbi_lines: (usize, usize),
    hlen: f64,
    /// Absolute index of `lines[0]`.
    base: usize,
    /// The grid's lines; a line with no hsync (vertical interval, dropout)
    /// has no edge and is interpolated.
    lines: Vec<Fine>,
    /// Absolute index and coarse position of the last line with an hsync.
    last_h: Option<(usize, f64)>,
    rejects: usize,
    in_vsync: bool,
    /// A field start seen on its first equalizing pulse, kept once a broad
    /// pulse confirms the vertical interval (a lone short pulse, such as an
    /// hsync broken up by a dropout or by the PAL pilot, is not one).
    pending: Option<(usize, bool)>,
    /// Fields found (absolute first-line index, first field) and not yet sent.
    fields: Vec<(usize, bool)>,
    /// Frame code of the last first field sent (a second field inherits it).
    last_code: Option<(bool, Option<Vec<i64>>)>,
    field_lines: (usize, usize),
    /// The last field found (absolute first line, first field), and how many
    /// fields in a row have followed the field structure up to it.
    last_field: Option<(usize, bool)>,
    lock: usize,
    /// Pulses off the line grid since the last one on it.
    rejected: Vec<f64>,
    /// The last two first fields' frame codes that identified a frame.
    recent_codes: Vec<Vec<i64>>,
}

impl Tracker {
    fn new(fs: f64, sys: &System) -> Self {
        Self {
            fs,
            pal: sys.pal,
            lock_hz: sys.lock_hz,
            vbi_lines: sys.vbi_lines,
            hlen: fs * sys.line_us / 1e6,
            base: 0,
            lines: Vec::new(),
            last_h: None,
            rejects: 0,
            in_vsync: false,
            pending: None,
            fields: Vec::new(),
            last_code: None,
            field_lines: sys.field_lines,
            last_field: None,
            lock: 0,
            rejected: Vec::new(),
            recent_codes: Vec::new(),
        }
    }

    fn end(&self) -> usize {
        self.base + self.lines.len()
    }

    /// Drop the grid (a jump in the capture): fields found so far that can no
    /// longer be completed are lost.
    fn reset(&mut self) {
        self.base = self.end();
        self.lines.clear();
        self.last_h = None;
        self.fields.clear();
        self.in_vsync = false;
        self.last_field = None;
        self.lock = 0;
        self.rejected.clear();
    }

    /// A first field's frame code, with what a dropout over a VBI line took
    /// out of it put back: the words the last two codes share (a CLV disc's
    /// constant word next to its time code) are added where missing. A code
    /// left with only such words identifies no frame (every field has them)
    /// and is dropped: the field stays unpaired rather than paired with a
    /// wrong one.
    fn repair_code(&mut self, code: Option<Vec<i64>>) -> Option<Vec<i64>> {
        let shared: Vec<i64> = match self.recent_codes.as_slice() {
            [a, b] => a.iter().copied().filter(|w| b.contains(w)).collect(),
            _ => Vec::new(),
        };
        let mut c = code?;
        for &w in &shared {
            if !c.contains(&w) {
                c.push(w);
            }
        }
        c.sort_unstable();
        if !shared.is_empty() && c.iter().all(|w| shared.contains(w)) {
            return None;
        }
        self.recent_codes.push(c.clone());
        if self.recent_codes.len() > 2 {
            self.recent_codes.remove(0);
        }
        Some(c)
    }

    /// Lines from the start of a field of parity `first` to the next one.
    fn field_len(&self, first: bool) -> usize {
        if first { self.field_lines.0 } else { self.field_lines.1 }
    }

    /// A vertical interval found at line `li`. Once two fields in a row have
    /// followed the field structure (alternating parities, fixed lengths),
    /// a start within FIELD_SLACK lines of the next predicted one is taken as
    /// that one, with its parity: a dropout over an hsync or an equalizing
    /// pulse moves the detection by a line or flips its parity. Missed
    /// intervals (up to FIELD_FILL fields) are filled in, and one found well
    /// before the prediction is a false one and dropped. Anything else is a
    /// jump in the capture: the structure starts over from it.
    fn field_found(&mut self, li: usize, first: bool) {
        if let (Some((last, lf)), true) = (self.last_field, self.lock >= 2) {
            let (mut e, mut ef) = (last + self.field_len(lf), !lf);
            let mut fill = Vec::new();
            while e + FIELD_SLACK < li && fill.len() < FIELD_FILL {
                fill.push((e, ef));
                e += self.field_len(ef);
                ef = !ef;
            }
            if li + FIELD_SLACK >= e && li <= e + FIELD_SLACK {
                self.fields.extend(fill);
                self.fields.push((e, ef));
                self.last_field = Some((e, ef));
                self.lock += 1;
                return;
            }
            if li + FIELD_SLACK < last + self.field_len(lf) {
                return;
            }
        }
        let follows = self.last_field.is_some_and(|(last, lf)| last + self.field_len(lf) == li && lf != first);
        self.lock = if follows { self.lock + 1 } else { 1 };
        self.fields.push((li, first));
        self.last_field = Some((li, first));
    }

    /// Whether the rejected pulses lie on a line grid of their own: a jump
    /// in the capture, rather than a dropout's noise.
    fn rejected_on_grid(&self) -> bool {
        self.rejected.windows(2).all(|w| {
            let kr = ((w[1] - w[0]) / self.hlen).round();
            (1.0..=40.0).contains(&kr) && (w[1] - w[0] - kr * self.hlen).abs() <= (0.4 + 0.15 * (kr - 1.0)) * self.fs / 1e6
        })
    }

    fn pulse(&mut self, p: Pulse, fine: Fine) {
        match p.kind {
            Kind::H => {
                if let Some((_, ls)) = self.last_h {
                    let kr = ((p.start - ls) / self.hlen).round();
                    // Off the line grid by more than 0.4 us (plus slack for
                    // the line length's drift across a gap, ~0.1 us per line
                    // seen): a false pulse (dropout).
                    let off = (p.start - ls - kr * self.hlen).abs();
                    if kr < 1.0 || off > (0.4 + 0.15 * (kr - 1.0)) * self.fs / 1e6 {
                        // Four pulses off the grid in a row start a new one
                        // only if they agree among themselves: in a dropout
                        // the false pulses do not, and the grid holds.
                        self.rejects += 1;
                        self.rejected.push(p.start);
                        if self.rejects >= 4 && self.rejected_on_grid() {
                            self.reset();
                        } else {
                            if self.rejected.len() >= 4 {
                                self.rejected.remove(0);
                            }
                            return;
                        }
                    } else if kr > 40.0 {
                        self.reset();
                    } else {
                        let kr = kr as usize;
                        if kr == 1 {
                            // Follow the line length (spindle speed).
                            self.hlen += (p.start - ls - self.hlen) / 8.0;
                        }
                        for _ in 1..kr {
                            self.lines.push(Fine::default());
                        }
                    }
                }
                self.rejects = 0;
                self.rejected.clear();
                self.lines.push(fine);
                self.last_h = Some((self.end() - 1, p.start));
                self.in_vsync = false;
                self.pending = None;
            }
            Kind::E | Kind::V => {
                let Some((li, ls)) = self.last_h else { return };
                if self.in_vsync {
                    if p.kind == Kind::V {
                        if let Some((li, first)) = self.pending.take() {
                            self.field_found(li, first);
                        }
                    }
                    return;
                }
                self.in_vsync = true;
                if p.kind != Kind::E {
                    return;
                }
                // The interval opens a full line after the last hsync on one
                // field, half a line after it on the other.
                let frac = (p.start - ls) / self.hlen;
                let full = if (0.85..1.15).contains(&frac) {
                    true
                } else if (0.35..0.65).contains(&frac) {
                    false
                } else {
                    return;
                };
                let first = full != self.pal;
                self.pending = Some((li + 1, first));
            }
        }
    }

    /// Positions of the lines `a..b` (absolute indices, within the grid):
    /// fine where measured, interpolated elsewhere. `None` when a line at
    /// either end cannot be interpolated.
    fn positions(&self, a: usize, b: usize, psi0: Option<f64>) -> Option<Vec<f64>> {
        let w = 2.0 * PI * self.lock_hz / self.fs;
        let mut pos: Vec<f64> = self
            .lines
            .iter()
            .map(|l| match (l.edge, l.psi, psi0) {
                (Some(e), Some(p), Some(p0)) => {
                    // The burst's phase, with its half-cycle ambiguity
                    // resolved next to the edge. The correction is the edge's
                    // own error, a fraction of a sample: a large one is a
                    // damaged burst, and the edge is kept instead.
                    let mut d = p - p0;
                    d -= PI * (d / PI).round();
                    if (d / w).abs() < 2.5 { e - d / w } else { e }
                }
                (Some(e), _, _) => e,
                _ => f64::NAN,
            })
            .collect();
        // A line off the straight path of its measured neighbours (the
        // nearest on each side, across unmeasured lines) by more than
        // MAX_LINE_DEV samples is a damaged one (the time base moves far less than that
        // from one line to the next): interpolated instead. Of two adjacent
        // suspects, the worse goes.
        let neighbours = |i: usize| -> Option<(usize, usize)> {
            let j = (0..i).rev().find(|&j| pos[j].is_finite())?;
            let k = (i + 1..pos.len()).find(|&k| pos[k].is_finite())?;
            Some((j, k))
        };
        let dev = |i: usize| -> f64 {
            match (pos[i].is_finite(), neighbours(i)) {
                (true, Some((j, k))) => {
                    (pos[i] - (pos[j] + (pos[k] - pos[j]) * (i - j) as f64 / (k - j) as f64)).abs()
                }
                _ => 0.0,
            }
        };
        let max_dev = at_rate(MAX_LINE_DEV, self.fs);
        let bad: Vec<usize> = (0..pos.len())
            .filter(|&i| {
                let d = dev(i);
                d > max_dev && neighbours(i).is_some_and(|(j, k)| dev(j) <= d && dev(k) <= d)
            })
            .collect();
        for i in bad {
            pos[i] = f64::NAN;
        }
        let (a, b) = (a - self.base, b - self.base);
        let mut out = Vec::with_capacity(b - a);
        for i in a..b {
            if pos[i].is_finite() {
                out.push(pos[i]);
                continue;
            }
            let lo = (0..i).rev().find(|&j| pos[j].is_finite())?;
            let hi = (i + 1..pos.len()).find(|&j| pos[j].is_finite())?;
            let t = (i - lo) as f64 / (hi - lo) as f64;
            out.push(pos[lo] + t * (pos[hi] - pos[lo]));
        }
        Some(out)
    }

    /// Send every field whose lines are all placed.
    fn flush(&mut self, emit: &mut dyn FnMut(FieldRec)) {
        while self.fields.len() >= 2 {
            let (a, first) = self.fields[0];
            let next = self.fields[1].0;
            let b = next + OVERLAP_LINES;
            // A measured line past the end is needed to interpolate up to it.
            let placed = self.lines[b.saturating_sub(self.base).min(self.lines.len())..]
                .iter()
                .any(|l| l.edge.is_some());
            if a < self.base || !placed {
                if a < self.base {
                    self.fields.remove(0);
                    continue;
                }
                return;
            }
            // The field's burst phase reference: circular mean over its lines,
            // modulo half a cycle (consecutive lines alternate by pi).
            let (mut c, mut s) = (0.0f64, 0.0f64);
            for l in &self.lines[a - self.base..next - self.base] {
                if let Some(p) = l.psi {
                    c += (2.0 * p).cos();
                    s += (2.0 * p).sin();
                }
            }
            let psi0 = (c != 0.0 || s != 0.0).then(|| s.atan2(c) / 2.0);
            if let Some(lines) = self.positions(a, b, psi0) {
                let code = if first {
                    let words: Vec<i64> = self.lines[a - self.base + self.vbi_lines.0..a - self.base + self.vbi_lines.1]
                        .iter()
                        .filter_map(|l| l.code)
                        .collect();
                    self.repair_code(Some(frame_code(&words)).filter(|c| !c.is_empty()))
                } else {
                    self.last_code.as_ref().filter(|p| p.0).and_then(|p| p.1.clone())
                };
                self.last_code = Some((first, code.clone()));
                emit(FieldRec { first, code, lines });
            }
            self.fields.remove(0);
            // Keep a few lines before the next field for interpolation.
            let keep_from = next.saturating_sub(64).max(self.base);
            self.lines.drain(..keep_from - self.base);
            self.base = keep_from;
        }
    }
}

/// Pulses in `freq` (the coarse frequency at `t0 + i * COARSE_STEP`): runs
/// below `thr`, timed by linear interpolation of the crossings.
fn find_pulses(freq: &[f32], t0: f64, step: usize, thr: f32, fs: f64) -> Vec<Pulse> {
    let step = step as f64;
    let us = fs / 1e6;
    let mut out = Vec::new();
    let mut start: Option<f64> = None;
    for i in 1..freq.len() {
        let (a, b) = (freq[i - 1], freq[i]);
        let t = t0 + (i - 1) as f64 * step + step * f64::from((a - thr) / (a - b));
        if a >= thr && b < thr {
            start = Some(t);
        } else if a < thr && b >= thr {
            if let Some(s) = start.take() {
                let d = (t - s) / us;
                let kind = if (3.6..6.2).contains(&d) {
                    Kind::H
                } else if (1.6..3.2).contains(&d) {
                    Kind::E
                } else if d >= 15.0 && d < 40.0 {
                    Kind::V
                } else {
                    continue;
                };
                out.push(Pulse { start: s, kind });
            }
        }
    }
    out
}

/// Median of a small slice (sorted in place).
fn median(v: &mut [f32]) -> f32 {
    v.sort_unstable_by(f32::total_cmp);
    v[v.len() / 2]
}

/// Refine one hsync whose coarse start is `s` (index into `x`).
fn refine(x: &[f32], s: f64, fir: &Fir, fs: f64, vbi: bool, sys: &System) -> Fine {
    let us = fs / 1e6;
    let half = fir.half();
    let c0 = (s - 1.2 * us) as isize;
    // Up to the end of the porch window as seen from an edge up to 1.5 us
    // late (the tip search), plus the average's reach: every sample read
    // below, and no more (this is the bulk of pass 0's work).
    let span = if vbi { 64.0 } else { sys.porch_us.1 + 1.6 };
    let c1 = (s + span * us) as isize;
    if c0 < half as isize + 1 || c1 as usize + half + 8 >= x.len() {
        return Fine::default();
    }
    let (c0, c1) = (c0 as usize, c1 as usize);
    let f = fir.freq(x, c0, c1, fs);
    // Centred boxcar for the edge and the levels: SMOOTH samples, or three pilot
    // periods on PAL (a whole number at 40 MHz, so it nulls the pilot; one
    // rounded period leaves a ripple that crosses the threshold at the start
    // of the sync tip). The edge, blurred symmetrically, keeps its 50% point.
    let len = if sys.pal { (3.0 * fs / sys.lock_hz).round() as usize } else { count_at_rate(SMOOTH, fs, false) };
    let sm: Vec<f32> = (0..f.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(len / 2), (i + len - len / 2).min(f.len()));
            f[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect();
    let at = |t: f64| (t - c0 as f64) as usize;
    let hz_ire = sys.hz_ire;
    let sync = median(&mut sm[at(s + 1.0 * us)..at(s + 2.5 * us)].to_vec());
    let porch = median(&mut sm[at(s + sys.porch_us.0 * us)..at(s + sys.porch_us.1 * us)].to_vec());
    let depth = f64::from(porch - sync) / hz_ire;
    if !(25.0..55.0).contains(&depth) {
        return Fine::default();
    }
    let mid = (porch + sync) / 2.0;
    // The leading edge: the crossing closest to the sync tip, walking back
    // from inside it. A dark-going transition just before the front porch
    // undershoots through the threshold on the still pre-emphasized RF (PAL
    // especially); a forward search would stop there.
    let (from, tip) = (at(s - 1.0 * us).max(1), at(s + 1.5 * us));
    if sm[tip] >= mid {
        return Fine::default();
    }
    let Some(i) = (from..=tip).rev().find(|&i| sm[i - 1] >= mid && sm[i] < mid) else {
        return Fine::default();
    };
    let edge = c0 as f64 + (i - 1) as f64 + f64::from((sm[i - 1] - mid) / (sm[i - 1] - sm[i]));
    // Dropout check: the pulse and the porch stay within -90..50 IRE. Wider
    // than the decoder's -55..30, since on the RF the video is still
    // pre-emphasized (the edges overshoot); a dropout sends the carrier much
    // further off. The burst is left out (pre-emphasized as well).
    let (lo, hi) = (porch - 90.0 * hz_ire as f32, porch + 50.0 * hz_ire as f32);
    let ok = |a: f64, b: f64| sm[at(a).min(sm.len())..at(b).min(sm.len())].iter().all(|&v| v >= lo && v <= hi);
    if !ok(edge - 0.75 * us, edge + 4.0 * us)
        || !ok(edge + sys.porch_us.0 * us, edge + sys.porch_us.1 * us)
    {
        return Fine::default();
    }
    // Burst (NTSC) or pilot (PAL): least-squares phase over its window.
    let w = 2.0 * PI * sys.lock_hz / fs;
    let (b0, b1) = (edge + sys.lock_us.0 * us, edge + sys.lock_us.1 * us);
    let (i0, i1) = (at(b0).max(0), at(b1).min(f.len()));
    let mean = f[i0..i1].iter().map(|&v| f64::from(v)).sum::<f64>() / (i1 - i0) as f64;
    let (mut pr, mut pi) = (0.0f64, 0.0f64);
    for (k, &v) in f[i0..i1].iter().enumerate() {
        let ph = w * ((c0 + i0 + k) as f64 - edge);
        let v = f64::from(v) - mean;
        pr += v * ph.cos();
        pi -= v * ph.sin();
    }
    let amp = 2.0 * (pr * pr + pi * pi).sqrt() / (i1 - i0) as f64 / hz_ire;
    let psi = (amp > 5.0).then(|| pi.atan2(pr));
    // PAL: the code is read on the de-emphasized frequency (100 / 400 ns,
    // bilinear), lightly averaged: on the pre-emphasized RF its transitions
    // overshoot, and the sync tip's three-period average blurs its 1 us
    // half-cells.
    let code = if !vbi {
        None
    } else if !sys.pal {
        philips(&sm, c0, edge, porch, fs, hz_ire)
    } else {
        let (t1, t2, k) = (100e-9, 400e-9, 2.0 * fs);
        let (b0, b1, a1) = ((1.0 + k * t1) / (1.0 + k * t2), (1.0 - k * t1) / (1.0 + k * t2), (1.0 - k * t2) / (1.0 + k * t2));
        let mut de = Vec::with_capacity(f.len());
        let (mut x1, mut y1) = (f64::from(porch), f64::from(porch));
        for &v in &f {
            let y = b0 * f64::from(v) + b1 * x1 - a1 * y1;
            de.push(y as f32);
            (x1, y1) = (f64::from(v), y);
        }
        let light: Vec<f32> = (0..de.len())
            .map(|i| {
                let (a, b) = (i.saturating_sub(4), (i + 5).min(de.len()));
                de[a..b].iter().sum::<f32>() / (b - a) as f32
            })
            .collect();
        philips(&light, c0, edge, porch, fs, hz_ire)
    };
    Fine { edge: Some(edge), psi, code }
}

/// A Philips code (24 bits, biphase, 2 us per bit) on the line starting at
/// `edge`, read as the decoder reads it: transitions through 50 IRE.
fn philips(sm: &[f32], c0: usize, edge: f64, porch: f32, fs: f64, hz_ire: f64) -> Option<i64> {
    let us = fs / 1e6;
    let thr = porch + (50.0 * hz_ire) as f32;
    let at = |t: f64| (t - c0 as f64) as usize;
    let cross = |from: f64, len: f64| -> Option<f64> {
        let (a, b) = (at(from).max(1), at(from + len).min(sm.len()));
        (a..b)
            .find(|&i| (sm[i - 1] < thr) != (sm[i] < thr))
            .map(|i| c0 as f64 + (i - 1) as f64 + f64::from((sm[i - 1] - thr) / (sm[i - 1] - sm[i])))
    };
    let mut zc = Vec::with_capacity(24);
    let mut cur = cross(edge + 2.0 * us, 12.0 * us);
    while let Some(c) = cur {
        let i = at(c - 0.5 * us);
        zc.push((c, i < sm.len() && sm[i] < thr));
        if zc.len() > 24 {
            return None;
        }
        // Next mid-bit transition 2 us on (boundary ones are 1 us away). The
        // window is wider than the decoder's 1.9..2.1: on the RF the rising
        // and falling edges sit ~0.1 us apart.
        cur = cross(c + 1.75 * us, 0.5 * us);
    }
    if zc.len() != 24 || zc.windows(2).any(|w| !(1.75..2.25).contains(&((w[1].0 - w[0].0) / us))) {
        return None;
    }
    Some(zc.iter().fold(0i64, |v, b| v << 1 | i64::from(b.1)))
}

/// Locate every line of `input` from its RF and feed the fields to `live`.
pub fn locate(src: &StackInput, fs: f64, sys: &System, live: &Live, input: usize, start: u64) -> Result<()> {
    locate_range(
        &|at, out| src.read_at(at, out),
        src.len(),
        start,
        fs,
        sys,
        &|| live.stopped(),
        &mut |f| live.push(input, f),
    )
}

/// Locate the lines of a capture of `len` samples read through `read`
/// (`read(at, out)` fills `out` with the samples from `at`, zero outside the
/// capture), from `start` rounded down to its chunk: a scan from there finds
/// the fields a scan from the start finds, the first one aside (it lacks what
/// came before it). `emit` takes each field as its lines are placed;
/// `stopped` ends the scan early.
pub fn locate_range(
    read: &(dyn Fn(i64, &mut [f32]) -> Result<()> + Sync),
    len: u64,
    start: u64,
    fs: f64,
    sys: &System,
    stopped: &dyn Fn() -> bool,
    emit: &mut dyn FnMut(FieldRec),
) -> Result<()> {
    let coarse = Fir::new(count_at_rate(COARSE_TAPS, fs, false), sys.coarse_band, 6.0, fs);
    let fine = Fir::new(count_at_rate(FINE_TAPS, fs, true), sys.fine_band, 7.0, fs);
    let thr = ((sys.sync_hz + sys.blank_hz) / 2.0) as f32;
    let hlen = fs * sys.line_us / 1e6;
    // PAL: a step of three pilot periods, the phase steps summed at eight
    // points spread over it, so the pilot averages out.
    let (step, points): (usize, Vec<usize>) = if sys.pal {
        let step = (3.0 * fs / sys.lock_hz).round() as usize;
        (step, (0..8).map(|k| k * step / 8).collect())
    } else {
        (count_at_rate(COARSE_STEP, fs, false), vec![0])
    };
    let reach = points.last().copied().unwrap_or(0);
    let mut tr = Tracker::new(fs, sys);
    let mut buf = vec![0.0f32; CHUNK + 2 * MARGIN];
    let mut own0 = start - start % CHUNK as u64;
    while own0 < len {
        if stopped() {
            bail!("stack: pass 0 no longer needed");
        }
        let b0 = own0 as i64 - MARGIN as i64;
        read(b0, &mut buf)?;
        // Coarse frequency on a grid aligned to absolute multiples of the
        // step, so chunk boundaries do not move it.
        let h = coarse.half();
        let g0 = ((b0 + h as i64 + 1).max(0) as u64).div_ceil(step as u64) * step as u64;
        let n = ((b0 + buf.len() as i64 - h as i64 - 10 - reach as i64) as u64).saturating_sub(g0) as usize / step;
        let k = (fs / (2.0 * PI)) as f32;
        let prods: Vec<(f32, f32)> = (0..n)
            .into_par_iter()
            .map(|j| {
                let c = (g0 as i64 + (j * step) as i64 - b0) as usize;
                points.iter().fold((0.0, 0.0), |acc, &o| {
                    let (a, b) = (coarse.at(&buf, c + o), coarse.at(&buf, c + o + 1));
                    (acc.0 + b.0 * a.0 + b.1 * a.1, acc.1 + b.1 * a.0 - b.0 * a.1)
                })
            })
            .collect();
        let freq: Vec<f32> = (0..prods.len().saturating_sub(1))
            .map(|j| {
                let (re, im) = (prods[j].0 + prods[j + 1].0, prods[j].1 + prods[j + 1].1);
                im.atan2(re) * k
            })
            .collect();
        let t0 = g0 as f64 + step as f64 / 2.0;
        let pulses = find_pulses(&freq, t0, step, thr, fs);
        let own1 = (own0 + CHUNK as u64).min(len);
        // VBI candidates: hsyncs 6.5 to 13.5 lines after a broad pulse.
        let mut last_v = f64::NEG_INFINITY;
        let jobs: Vec<(Pulse, bool)> = pulses
            .iter()
            .filter_map(|p| {
                if p.kind == Kind::V {
                    last_v = p.start;
                }
                let owned = p.start >= own0 as f64 && p.start < own1 as f64;
                let vbi = p.kind == Kind::H && (sys.vbi_after_v.0..sys.vbi_after_v.1).contains(&((p.start - last_v) / hlen));
                owned.then_some((*p, vbi))
            })
            .collect();
        let fines: Vec<Fine> = jobs
            .par_iter()
            .map(|&(p, vbi)| {
                if p.kind != Kind::H {
                    return Fine::default();
                }
                let mut f = refine(&buf, p.start - b0 as f64, &fine, fs, vbi, sys);
                f.edge = f.edge.map(|e| e + b0 as f64);
                f
            })
            .collect();
        for (&(p, _), &f) in jobs.iter().zip(&fines) {
            tr.pulse(p, f);
        }
        tr.flush(emit);
        own0 = own1;
    }
    Ok(())
}

/// `--seek` and `-s` on a stack (`find_frame`): the frames a probe scans, the
/// probes before the search gives up, and how many frames before the target
/// pass 0 starts (its first fields are found once it has locked).
const SEEK_PROBE_FRAMES: f64 = 6.0;
const SEEK_TRIES: usize = 8;
pub const SEEK_LEAD_FRAMES: f64 = 4.0;

/// A BCD number; None on a digit above 9 (the decoder's `decodeFrameNumber`).
fn bcd(mut value: i64) -> Option<i64> {
    let (mut out, mut scale) = (0, 1);
    while value != 0 {
        let digit = value & 0xF;
        if digit > 9 {
            return None;
        }
        out += digit * scale;
        scale *= 10;
        value >>= 4;
    }
    Some(out)
}

/// The frame number a field's frame code words give, as the decoder reads it
/// for `--seek`: the CAV picture number, or a CLV time code's minutes, seconds
/// and frame counted in frames (30 a second on NTSC, 25 on PAL). None for no
/// number (a CLV code without its seconds, lead-in, lead-out, no code).
pub fn frame_number(code: &[i64], pal: bool) -> Option<i64> {
    let fps = if pal { 25 } else { 30 };
    let (mut minutes, mut seconds, mut frame) = (None, None, 0);
    for &word in code {
        if (word & 0xF0DD00) == 0xF0DD00 {
            if let (Some(a), Some(b)) = (bcd(word & 0xFF), bcd((word >> 16) & 0xF)) {
                minutes = Some(a + b * 60);
            }
        } else if (word & 0xF00000) == 0xF00000 {
            if let Some(v) = bcd(word & 0x7FFFF) {
                return Some(v);
            }
        } else if (word & 0x80F000) == 0x80E000 {
            let tens = ((word >> 16) & 0xF) - 0xA;
            if tens < 0 {
                continue;
            }
            if let (Some(a), Some(f)) = (bcd((word >> 8) & 0xF), bcd(word & 0xFF)) {
                seconds = Some(a + 10 * tens);
                frame = f;
            }
        }
    }
    Some((minutes? * 60 + seconds?) * fps + frame)
}

/// A frame's length at the capture's rate (samples).
fn frame_len(fs: f64, pal: bool) -> f64 {
    fs / if pal { 25.0 } else { 30000.0 / 1001.0 }
}

type Reader<'a> = &'a (dyn Fn(i64, &mut [f32]) -> Result<()> + Sync);

/// The frames a short scan from `at` finds: the number and the position of the
/// frame's first line, per field that carries a number.
fn probe(read: Reader, fs: f64, pal: bool, length: u64, at: f64) -> Result<Vec<(i64, f64)>> {
    let flen = frame_len(fs, pal);
    let end = length.min((at + SEEK_PROBE_FRAMES * flen) as u64);
    let sys = if pal { System::pal() } else { System::ntsc() };
    let mut found = Vec::new();
    locate_range(read, end, at as u64, fs, &sys, &|| false, &mut |rec| {
        let Some(number) = rec.code.as_deref().and_then(|c| frame_number(c, pal)) else { return };
        let Some(&first_line) = rec.lines.first() else { return };
        // A second field starts half a frame into its frame.
        found.push((number, first_line - if rec.first { 0.0 } else { flen / 2.0 }));
    })?;
    Ok(found)
}

/// The number of the first numbered frame a short scan from `at` finds.
pub fn frame_at(read: Reader, fs: f64, pal: bool, length: u64, at: f64) -> Result<Option<i64>> {
    Ok(probe(read, fs, pal, length, at.max(0.0))?.first().map(|f| f.0))
}

/// Where frame `target` starts in a capture (the position of its first field's
/// first line), found as the decoder's `--seek` finds it: a short scan at a
/// guess reads the frame numbers there, and the guess moves by the frames
/// still to go, until a scan finds the frame. None when `SEEK_TRIES` scans do
/// not (no frame numbers, or not on this capture).
pub fn find_frame(read: Reader, fs: f64, pal: bool, length: u64, target: i64) -> Result<Option<f64>> {
    let flen = frame_len(fs, pal);
    let span = SEEK_PROBE_FRAMES * flen;
    let mut guess = target as f64 * flen;
    for _ in 0..SEEK_TRIES {
        guess = guess.clamp(0.0, (length as f64 - span).max(0.0));
        let found = probe(read, fs, pal, length, guess)?;
        if found.is_empty() {
            return Ok(None);
        }
        if let Some(&(_, pos)) = found.iter().find(|f| f.0 == target) {
            return Ok(Some(pos));
        }
        // Aim a frame early, so the next scan has the target in its span.
        let mut estimates: Vec<f64> = found.iter().map(|&(n, pos)| pos + (target - n) as f64 * flen).collect();
        estimates.sort_by(f64::total_cmp);
        let mid = estimates.len() / 2;
        let median = if estimates.len() % 2 == 1 { estimates[mid] } else { 0.5 * (estimates[mid - 1] + estimates[mid]) };
        guess = median - flen;
    }
    Ok(None)
}

#[cfg(test)]
mod seek_tests {
    use super::*;

    #[test]
    fn a_cav_picture_number_is_read_in_bcd() {
        assert_eq!(frame_number(&[0xF00123], false), Some(123));
        assert_eq!(frame_number(&[0xF0012A], true), None);
    }

    #[test]
    fn a_clv_time_code_counts_frames() {
        // 13 minutes (0xF0DD13), 8 seconds and frame 28 (0x8AE828).
        let code = [0x8AE828, 0xF0DD13];
        assert_eq!(frame_number(&code, false), Some((13 * 60 + 8) * 30 + 28));
        assert_eq!(frame_number(&code, true), Some((13 * 60 + 8) * 25 + 28));
        // Without its minutes there is no number.
        assert_eq!(frame_number(&[0x8AE828], false), None);
    }
}
