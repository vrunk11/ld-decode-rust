# ld-decode-rust

A from-scratch Rust port of the NTSC LaserDisc RF decoder from
[ld-decode](https://github.com/happycube/ld-decode) 7.4.0, byte-identical to the
Python original on `.tbc`, `.pcm` and `.efm`.

The goal is not "a decoder that produces similar pictures" but one that produces
**byte-identical output files**: the same `.tbc` luma, the same `.pcm` audio, the
same `.efm` digital-audio bits, the same `.tbc.json` metadata. Every change is
measured against that bar, and a change that moves a single byte is a bug, not a
rounding detail. Speed is the reason the port exists; parity is the constraint it
is built under.

## What it does today

- **NTSC and PAL are both byte-parity targets.** PAL (`--PAL`/`-p`) is ld-decode
  7.4's `FieldPAL`: pilot-based lineloc refinement, 312/313-line fields,
  burst-phase field numbering, PAL dropout thresholds, the PAL filter bank and
  audio carriers, and PAL VITS metrics. Its full-disc byte parity is part of the
  verified list below; the one PAL option not ported is
  `--V4300D_notch_filter`.
- **Byte-parity verified end-to-end** on six full-disc paths:
  - `s16` capture (168,800 fields) — 4/4 outputs identical.
  - `.ddd.flac` from frame 300 (168,566 fields) — 4/4 outputs identical.
  - Pioneer GGV1069 `.ldf` (50,722 fields) — 4/4 outputs identical.
  - Diamond Time CLV `.ldf` (71,710 fields) — 4/4 outputs identical.
  - GGV1016 CAV `.ldf` (108,576 fields) — 4/4 outputs identical.
  - GGV1011 CAV **PAL** side 1 `.ldf` (48,260 fields) — 4/4 outputs identical,
    `.tbc.db` content-identical in every table.
- **Roughly 9–20x faster than the Python reference.** About 46 FPS for raw `s16`
  (`-t 8`) and ~45 FPS for `.ldf` (`-t 10`/`11`) on a Ryzen 7 5800X3D over a
  10,000-field window, against ~2–5 FPS for Python 3.12 + numpy + scipy on the
  same box. The full GGV1069 `.ldf` takes 575 s (44.1 FPS). **PAL is a little
  slower:** the full GGV1011 PAL side 1 takes 753 s (32.0 FPS at the default
  thread count), because a PAL field carries ~20% more pixels and its
  pilot-based lineloc refinement and burst-phase field numbering add transforms
  per field. With `--device opencl` the whole demodulator runs on an OpenCL device
  instead: ~62 FPS on a 400-frame window that does 46 on the CPU, and ~48 FPS
  single-threaded against 10 — see [GPU speeds](#gpu-speeds). FPS is only
  meaningful with the machine otherwise idle and the output disk not full.
- Produces `.tbc`, `.tbc.json`, `.pcm`, `.efm` and `.tbc.db`, plus a `.log` that
  mirrors the console output.

## Quick start

Supported on **Windows x86-64 and Linux x86-64** (see
[Platform support](#platform-support)). One binary per platform; the only
runtime dependency is `ffmpeg` for the FLAC-family inputs.

Prerequisites:

- Rust **nightly** (`rustup toolchain install nightly-2026-10-29`, the
  toolchain CI and the release artifacts are built with).
- A C++17 compiler for the vendored ducc0 FFT (`build.rs`):
  - **Windows**: the MSVC toolchain plus LLVM's `clang-cl` on `PATH`.
  - **Linux**: `clang++` (preferred) or `g++`, and the C++ standard library
    headers — `sudo apt install build-essential clang`. Override with `CXX=...`.
- `ffmpeg` on `PATH` for `.flac` / `.ddd.flac` and Ogg `.ldf` inputs; the `.ldf`
  path falls back to the in-process claxon decoder with `LD_NO_FFMPEG=1`. Raw
  `.s16`/`.r16`/`.u16`/`.r8`/`.u8`/`.s8`/`.rf`/`.r30`/`.lds` decoding needs
  nothing else.

```bash
cargo build --release    # target/release/ld-decode.exe on Windows, ld-decode elsewhere

# whole file
target/release/ld-decode -t 10 "capture.ddd.flac" out

# start at frame 1000, decode 1000 frames (frames, not samples; 2 fields each)
target/release/ld-decode -t 10 -s 1000 -l 1000 "capture.s16" out
```

`-t` matters because the demodulation pool is throughput-bound: raising it past
the physical core count loses, and the optimum moves with the input. On an
8-core/16-thread machine, `s16` peaks around `-t 8` (~46 FPS) and `.ldf` at
`-t 10`/`11` (~45 FPS). The default is `logical * 5 / 8` (minimum 2).

## Command line

```
ld-decode [OPTIONS] <INFILE> <OUTFILE>
ld-decode [OPTIONS] -i <INFILE> [-i <INFILE>...] -o <OUTFILE>
```

Running with no arguments prints the same usage text as `--help`. Repeating
`-i` stacks several captures of the same disc (see
[Read-time TBC and stacking](#read-time-tbc-and-stacking)); the first is the
primary.

`INFILE` is a file, or `-` for stdin (stdin needs `--format`; `-s`/`-S` can only
move forward there). `OUTFILE` is the base name for the outputs (`out` produces
`out.tbc`, `out.tbc.json`, `out.pcm`, `out.efm`, `out.tbc.db` and `out.log`).

`OUTFILE` may also be `-`, which streams the `.tbc` picture to stdout as raw
little-endian `uint16` and disables every sidecar output (the console log moves
to stderr). The bytes are identical to a normal run's; if the reader at the
other end closes the pipe early, the decode stops immediately with an error.

| Option | Default | Meaning |
| --- | --- | --- |
| `-s`, `--start <n>` | `0` | Rough jump to **frame** `n` of the capture (2 fields per frame). |
| `-l`, `--length <n>` | until EOF | Decode at most `n` **frames**. |
| `-S`, `--seek <n>` | off | Seek to a specific VBI frame number; needs readable CAV/CLV frame codes and fails gracefully without them. Scans from `-s` when it is non-zero, otherwise straight from the target frame (like the reference). |
| `-j`, `--NTSCJ` | off | Source is NTSC-J (0 IRE black): `black16bIre` stays at the 0 IRE level instead of NTSC's 7.5 IRE setup. Also spelled `--ntscj` / `--ntsc-j`. |
| `-t`, `--threads <n>` | `logical * 5 / 8`, min 2 | Demodulation worker threads; the serial tail's parallel sections get a quarter of this (the reference defaults to `4`). |
| `--format <fmt>` | from the extension | Input sample format (required for stdin): `s16`, `r16`/`u16`, `r8`/`u8`, `s8`, `rf`, `lds`, `r30`, `ldf`, `flac`. |
| `--inputfreq <MHz>` | from FLAC metadata, else `40` | Input sample rate; a capture's declared kHz rate is its RF rate in MHz. |
| `--mtf <x>` | `1.0` | MTF compensation multiplier. |
| `--mtf-offset <x>` | `0.0` | MTF compensation offset. |
| `--deemp-str <x>` | `1.0` | De-emphasis strength multiplier. |
| `--deemp <high,low>` | reference constants | De-emphasis time constants in microseconds. |
| `--no-agc` | off | Disable automatic gain control. |
| `--no-dod` | off | Disable dropout detection. |
| `--ntsc-color-notch` | off | Notch filter on the decoded video, reduces colour wobble. With `--tbc read` the chroma leak behind it is already cancelled (see `--keep-chroma-leak`). |
| `--lowband` | off | Lower-bandwidth (lowband) decode settings. |
| `-i`, `--input <file>` / `-o`, `--output <base>` | — | The sources and the output base name, instead of the positional form; repeat `-i` to stack captures. |
| `--tbc <read\|resample>` | `read` | Time-base correction. `read` reads the RF at the corrected positions before demodulation; `resample` resamples the demodulated video, the reference decoder's way. Both cancel the audio crosstalk, the clock lines and the chroma leak on the RF first (see the `--keep-*` options); with the three kept, `resample` is the reference decoder's bytes. `read` reads a `.flac`/`.ldf` by sample index (the frames are indexed once); a FLAC the index cannot read (variable block size, stereo) is decoded in chunks of about a second into a buffer instead, which is slower but never refused (`LD_FLAC_WINDOW=1` forces it). There is no fallback between the two: a source that cannot be read at positions is buffered instead (stdin to a temporary file, removed at the end; `.lds`/`.r30` in chunks like the FLAC), so `read` and `resample` always do what they say. Several sources always use `read`. |
| `--keep-audio-crosstalk` | off | Leave the analog audio carriers' crosstalk in the video (cancelled by default, with `read` and with `resample`). |
| `--keep-crystal-lines` | off | Leave the clock lines in the RF (subtracted by default, with `read` and with `resample`): the player's EFM decoder crystal, its 4fsc video clock, the capture board's clocks. Every line found is checked before it is subtracted: narrow over stretches of at least 8 frames (what the disc itself carries is spread by the spindle's speed), outside the EFM's and the analog audio carriers' bands, and not cut by the sync (its amplitude folded on the position in the line). The LD-V4300D's satellites go with its master line. The crystal's multiples, at frequencies known once it is found, are judged over up to 32 stretches of the capture (a line is kept from 14 times its floor over one stretch down to 1.9 times over thirty-two, and not where a still picture's comb could put it), and each line's amplitude is averaged over neighbouring blocks and scaled by how sure it is (a Wiener gain), so a weak line takes out little noise. |
| `--keep-chroma-leak` | off | Leave the chroma that leaks into the RF (NTSC; cancelled by default, with `read` and with `resample`). |
| *(the RF corrections)* | — | Each capture is centred first: its DC offset (its mean over 2 Mi samples a quarter into it) is taken out of the samples the corrections read, since they read zero past the chunk and the capture and an offset left in makes a step there that moves their fits. A `.r30` or unsigned `.r16` (values on 512 or 32768) is cleaned to the same bytes as the same samples in a `.s16`. `--rf-out` puts the primary's offset back. |
| *(stacking)* | — | The weights between captures come from each one's noise in the video band, measured on the flat carrier windows of the stream's first 2 Mi samples (the primary keeps the scale of its floor out of band); `--stack-weight fixed` weighs each capture by that weight times its carrier amplitude against the primary's, and the log gives each capture's share of the stack. A stack warns that every capture must be a read of the same glass master. With `--seek` or `-s` on a stack, each capture's pass 0 starts four frames before the frame sought (found by short scans of the frame numbers; a capture without it is scanned from its start, with a warning) instead of scanning everything before it. |
| `--recompute-tbc` | off | Locate the lines of every `.rfx` track from its RF, even where the archive keeps what pass 0 found. By default the kept fields are used (saving the minutes pass 0 takes on a large capture) when they were made for the same system (NTSC/PAL) and sample rate (the lines are kept so that they read back the same to the bit, as pass 0 found them). |
| `--stack-weight <w>` | `adaptive` | How a stack weighs its inputs: `adaptive` (per sample, by carrier amplitude, with an alignment guard) or `fixed` (one weight per input, the earlier stack). |
| `--rf-out <file>` | off | Also write the RF the decoder reads (the stacked or time-base corrected stream, s16 at the input rate). |
| `--device <cpu\|opencl>` | `cpu` | Where the FM demodulator and the read-time TBC / stack run. `opencl` runs them on a GPU through the driver's OpenCL runtime. See [GPU demodulation](#gpu-demodulation). |
| `--preset <slow\|fast>` | `slow` | `slow` trades nothing for speed: the GPU demodulator uses the reference's arithmetic and the stack runs in double precision in one fixed order, so the GPU gives the CPU's bytes. `fast`: the Stockham GPU demodulator (not byte-exact) and the stack's filters in single precision. |
| `--gpu-precision <p>` | `double` | `single` runs the `--preset fast` GPU demodulator in f32: faster on consumer cards with little f64 throughput, further from the reference. `--preset slow` is always double. |
| `--no-efm` | off | Skip the EFM (digital audio) output. |
| `--disable-analog-audio` | off | Skip analog audio decoding. |
| `--ldx` | off (on for an `OUTFILE` ending in `.ldx`) | Write one [LDX container](#ldx-output) instead of the separate files; with `-`, an LDX stream on stdout. |
| `--ldx-codec <c>` | `raw` | Codec of the LDX video (`tbc`) track: `raw`, `flac`, or `auto` (= `flac`); the analog audio follows it. `ffv1` is for 10-bit CVBS and is refused for a `tbc` track. |

Short flags are the reference's exactly: `-t` is threads and `-j` is NTSC-J
(`-j` was `--threads` in this port before 2026-10-17, so older command lines
need `-t`).

### GPU demodulation

`--device opencl` runs the whole FM demodulator on an OpenCL device (the driver's OpenCL
runtime, loaded at start-up; nothing to install or link), with the reference's
arithmetic: every transform runs ducc's own 1-D plan (`decode/ducc_plan.rs`,
encoded as OpenCL), and the discriminator runs a device port of the UCRT `atan2`.
The output is therefore byte-identical to the CPU kernel and to Python 7.4.0 —
verified on the full 168,566-field sideA disc, all three bit-compared outputs. A
block whose `atan2` operand falls outside the port's covered class is recomputed
by the CPU kernel, so a declined operand cannot change a byte.
`LD_GPU_CHECK=1` runs the CPU kernel alongside and logs only the blocks that are
not bit-identical, as `n/ulp` per channel. A device failure falls back to the CPU
for that batch.

`--device opencl --preset fast` is the quicker, differently-rounded path: a radix-8 Stockham FFT
instead of ducc's pass tree, and the device's `atan2` instead of the UCRT port,
so the f64 values differ in their last bits. On a 50,722-field NTSC disc
(24.3 GB `.tbc`) that comes to **1 byte** — one pixel, 1 LSB, at field 4326 —
with `.pcm`, `.efm`, `.tbc.json` and every `.tbc.db` table identical. The two
kernels disagree on ~1 sample per 10⁸–10⁹ by exactly 1 ulp of f32 (20 `demod`,
31 `demod_raw`, 19 `demod_05`, 680 `demod_burst` in 13,000 fields), and the
16-tap downscale absorbs all but ~1 in 80 of those.

### GPU speeds

Measured upstream with its `--gpu` / `--gpu-fast` flags, which this branch
spells `--device opencl` / `--device opencl --preset fast`, and with the
reference's time-base correction (`--tbc resample`).

Measured on a Ryzen 7 5800X3D with an AMD Radeon RX 9070 XT, 400-frame
NTSC `.ldf` window (`-s 1000 -l 400`, 800 fields), two interleaved runs each:

| mode | FPS | against CPU |
| --- | --- | --- |
| CPU, default threads (10 demod) | 46.2 | — |
| `--gpu` (bit-exact) | 61.7 | +33% |
| `--gpu-fast` | 63.4 | +37% |
| CPU, `-t 1` | 10.1 | — |
| `--gpu -t 1` | 48.0 | +4.8x |

The full 168,566-field sideA `.ddd.flac` disc reads the same way: 1,816 s on the
CPU (46.4 FPS), 1,390 s with `--gpu` (60.6) and 1,320 s with `--gpu-fast`
(63.9). The gain grows as the CPU is thread-starved, because the whole
demodulator leaves the pool — a single-threaded decode is nearly five times
quicker on the device, and `--gpu -t 1` still beats a ten-thread CPU run.
`--gpu-fast` is only ~3–5% above the bit-exact mode. Both GPU modes need an
OpenCL device with `fp64`; `--gpu-precision single` applies to `--gpu-fast`
only and helps consumer cards with little f64 throughput.

### Read-time TBC and stacking

The default `--tbc read` locates every line of a capture straight from its RF
(pass 0, running alongside the decode) and reads the RF at the corrected
positions before demodulating, instead of resampling the demodulated video.
On the way it takes the analog audio carriers' crosstalk out of the video:
the part of the demodulated video that follows them is fitted on every chunk
and turned back in the RF's video band; the audio carriers and the EFM are
left as they are. Measured on NTSC 75 MHz captures (60 frames, wSNR / bPSNR
from the VITS): one capture +0.48 to +0.83 dB / +0.57 to +0.68 dB over
`--tbc resample`. On PAL `ld-1100` captures at 40 MHz it is neutral (within
±0.03 dB): the PAL audio carriers sit far below the video.

Before anything else the clocks' lines are subtracted from each capture's
samples: narrow lines that stand at one frequency all through it, found on
four stretches spread over the capture. The player's EFM decoder crystal
(16.9344 MHz) leaves the multiples of its 192nd, 88.2 kHz, with its drift
followed as it goes; its 4fsc video clock, the capture board's clocks and,
at a low sample rate, whatever of them folds into the video band leave
others. Each line's amplitude and phase is measured on every 2^16 samples.
Left out: the bands where the disc's own signal makes steady lines (the
audio carriers, the chroma leak's band, the video carrier's swing) and any
comb spaced by the line frequency (a still picture's). Measured (wSNR):
+0.09 dB on one NTSC capture at 75 MHz, +0.14 dB at 40 MHz where more
lines fold into the band, neutral in a stack (the inputs' lines, at
unrelated phases, already average down) and on PAL.

On NTSC the composite chroma leaks into the RF baseband around 3.58 MHz and
beats with the video carrier into fine wavering vertical stripes in
saturated areas ("colour wobble"; the player's own CVBS output shows them,
so it is in the disc's or the player's signal). On every chunk the decoded
chroma (the video band's instantaneous frequency through 3.0-4.2 MHz) is
fitted to the RF's same band with a 13-tap filter and the predicted leak
subtracted before demodulation, where the chroma explains at least 5% of
that band (a disc without the leak is left byte for byte as it was). The
stripes' 4.73-4.95 MHz bump over its neighbours goes from +5.8 dB to -0.2
on one capture, +7.1 to -0.2 on three copies; the VITS measures do not
move.

Per 2^21-sample chunk (28 ms of signal at 75 MHz, 3 inputs) the two
cancellations take about 10.5 ms (audio crosstalk) and 8.5 ms (chroma
leak) on the CPU pool.

Repeating `-i` stacks captures of the same disc (several passes, or several
copies): the fields are paired by their VBI frame codes, every input is read
at its own positions, phase-locked onto the primary's carrier and weighed per
sample by its carrier amplitude, so a pass in a dropout gives way to the
others. The inputs may be at any sample rate, but all at the same one (a
Domesday Duplicator `.yaml` that says otherwise is refused). Measured on
three copies of one disc, one capture each: 39.56 dB wSNR against 38.86 for
three passes of one copy, 40.32 with the crosstalk cancellation. With
`--device opencl --preset slow` the stack gives the CPU's bytes.

## Input formats

The format is inferred from the file extension; `--format` overrides it and is
required for stdin (`INFILE` = `-`).

| Extension | Content |
| --- | --- |
| `.s16` | Raw signed 16-bit little-endian samples. |
| `.r16`, `.u16` | Raw unsigned 16-bit samples. |
| `.r8`, `.u8` | Raw unsigned 8-bit samples, kept raw (0..255 — the reference's `uint8` view). |
| `.s8` | Signed 8-bit, scaled by 256 (`int8 * 256`). |
| `.rf` | Raw 32-bit float samples. |
| `.lds` | Packed 10-bit DdD format (4 samples in 5 bytes). |
| `.r30` | Packed 10-bit legacy format (3 samples in 4 bytes). |
| `.ldf` | FLAC capture. The container is sniffed like PyAV does: Ogg-wrapped FLAC is decoded by the same `ffmpeg` s16le subprocess as `.flac` (~2.7x claxon's throughput); `LD_NO_FFMPEG=1` falls back to in-process claxon. Seeks restart the child and discard the exact sample count (never `ffmpeg -ss`, matching Python's seek semantics). Bare FLAC is handled like `.flac`; trailing tags or a stray header before the magic are tolerated. |
| `.flac`, `.ddd.flac` | Raw (non-Ogg) FLAC capture, decoded by an `ffmpeg` subprocess; `LD_NO_FFMPEG=1` falls back to the in-process decoder. |

## Output files

| File | Contents |
| --- | --- |
| `<out>.tbc` | Decoded luma field data (`uint16`, TBC'ed). |
| `<out>.tbc.json` | Field metadata: VITS, dropout lists, `fileLoc`s, audio/EFM parameters. Written with CRLF and the reference's exact key order. |
| `<out>.pcm` | Analog audio, 4 channels of signed 16-bit. |
| `<out>.efm` | EFM (digital audio) samples; `efmTValues` land in the JSON. |
| `<out>.tbc.db` | SQLite copy of the field metadata. Row-identical to Python's, **not** byte-identical: WAL mode and a different SQLite build change the page layout on purpose. |
| `<out>.log` | Everything the run printed, including per-field timings when asked. |

### LDX output

With `--ldx`, or an `OUTFILE` ending in `.ldx`, the decode is written as one
[LDX](https://github.com/vrunk11/ld-decode-tools/blob/feature/container-format/docs/Specifications/container-format.md)
file (`<out>.ldx`, plus `<out>.log`) for ld-decode-tools, in place of the
separate files. It is a Matroska file (profile 1) with these tracks:

| Track | Kind | Content |
| --- | --- | --- |
| 1 | `tbc` | One field per block: the bytes of the `.tbc`. |
| 2 | `metadata` | ld-decode JSON: the parameters first, each field's entry just before its video, and at the end the whole set, identical to the `.tbc.json`. |
| 3 | `pcm` | The analog audio (44.1 kHz stereo), unless `--disable-analog-audio`. |
| 3 or 4 | `efm` | The EFM t-values in 64 KiB chunks, unless `--no-efm`. |

With `OUTFILE` `-` the same tracks go to stdout as an LDX stream (no size, no
cues), so the whole decode, audio and EFM included, can feed the next tool:
`ld-decode capture.flac - --ldx | ld-analyse -`. The `.tbc.db` is not written in
LDX mode.

The `tbc` and `pcm` tracks are raw by default. A raw `tbc` track is declared as
real video, `V_UNCOMPRESSED`, 16-bit grey (`ColourSpace` = the FourCC
`Y1\0\x10`, 910x263 per field, `DefaultDuration` of a field), so ffmpeg-based
players (ffplay, mpv) open and show it; the blocks are the same bytes as the
`.tbc`, so a reader treats it like raw audio. VLC does not know that grey-16
FourCC. `--ldx-codec flac` (or `auto`)
writes them as FLAC the way the specification describes (section 6.1): frames of
32,767 samples (the encoder's cap; the specification says 32,768 and a decoder reads any size), EBML-laced, at most 8 to a unit (a 910x263 field is 7 frames and
a short one), each unit coded by an encoder of its own so a block decodes alone,
the top bit of the unsigned TBC samples flipped before coding, and the stand-in
48 kHz rate. The metadata and EFM tracks are always raw. FFV1 is only for the
10-bit frames of a `cvbs` track, which this decoder does not produce.

**From an `.rfx` archive.** When the input is an `.rfx` archive (`-i x.rfx#N`, or
the archive alone for a stack), what the archive says is copied into the LDX
file as the specifications of both formats spell it, with no renaming. From the
primary capture: the source (`medium`), `face`, `reference`, `copy` and `capture`
become parameters of the `tbc` track; the cover of the disc is the attachment
`cover.png` or `cover.jpg`, its address `cover.url` (a relative path is made
relative to the folder of the LDX file) and its link `link.url` (web addresses
are never fetched); and a `metadata` track `ldx.rfsource` holds the entry of the
capture in the archive without its predictor members and without what the `tbc` track already says (`face`, `reference`, `copy`, `capture`, `standard`), with `archive` and `track`.
The history of the archive (every archive of the inputs, each entry once) comes
first in `LDX_HISTORY`, then the entry of this decode. The newer copy of the
metadata an archive may carry (timestamp 2) is the one read.
The `standard` an archive says of its primary capture (`pal`, `secam`, `ntsc`, `pal-m`, `ntsc-vhd`) is not given to the decoder: its lines choose the decoder (625 lines, `pal` and `secam`, decode as PAL; 525 lines, `ntsc`, `pal-m` and `ntsc-vhd`, as NTSC), over `--PAL`, with a warning when they differ. An LDX file then says the standard itself as `system` (in the `tbc` track and in `videoParameters`); the other outputs keep the PAL or NTSC of the decoder.

## Verifying parity

**Run the comparison with `--tbc resample` and the three `--keep-*` options** (`--keep-audio-crosstalk --keep-crystal-lines --keep-chroma-leak`). The default `--tbc read` (and the
cancellations it carries) is a better decode than the
reference's and therefore not its bytes; `--tbc resample` with those options is the reference's
time-base correction, byte-identical as below.

The end-to-end gate is a **full-disc** decode: a hash comparison of all four
decodable artifacts (`.tbc`/`.pcm`/`.efm`/`.tbc.json`) against the Python
reference outputs for the same input. Only a full run crosses the long-run state
(AGC/MTF calibration, whiteloc/redo decisions, EFM PLL locking, reader seeking) —
a window cannot prove those. Everything else is proven with a windowed A/B —
1,000 frames, or a targeted window at the affected fields — run **interleaved**
(old and new binaries alternately) and compared pair by pair. `.tbc.db` is
compared row-by-row, never hashed.

- A from-0 `-l` run is a byte-exact prefix of the Python full-run artifacts; a
  `-s` (windowed) run is not. Compare windowed against windowed only — AGC
  calibration state carries differently into a window, in both implementations.
- `.ddd.flac` comparisons always start at `-s 300`: the capture's lead-in has no
  signal, and that is the established A/B start.
- Deep `-s` seeks into `.ddd.flac`/`.ldf` are slow by design: no seektable, so
  the reader decodes from the start and discards, exactly like Python.

## Environment variables

All `LD_*` switches are diagnostic hooks; with the environment clean, the decoder
is in its reference configuration.

| Variable | Effect |
| --- | --- |
| `LD_FFT_ENGINE=sse2\|avx2fma\|avx2` | Pick one of the three ducc0 builds linked into the binary. **`sse2` is the default and the only parity-safe choice**: the AVX2 engines evaluate a different, differently-rounded sequence and are not bit-exact, so they are for experiments only. The engine in use is logged at startup. |
| `LD_NO_FFMPEG=1` | Decode `.flac` and Ogg `.ldf` with claxon instead of `ffmpeg`. Bit-identical but slower (the demod pool starves on claxon's throughput), so `ffmpeg` stays the default. |
| `LD_PF_POOL=n`, `LD_SIDE_POOL=n`, `LD_TAIL_THREADS=n` | Override the three pool sizes: prefetch demod, side work (dropout/audio), and the global pool that runs the serial tail. All three optima are measured and closed — `LD_TAIL_THREADS` exists as the instrument for re-sweeping the split (e.g. after a change like `--device opencl` that moves work off the pool), not as a tuning knob: the tail floors at ~7.7 ms with 8 threads while the default 2 already yields the best FPS. |
| `LD_START_SAMPLE=n` | Start at an absolute sample instead of a frame. |
| `LD_NO_ASYNC_PREFETCH=1`, `LD_NO_DOD_PRE=1` | Disable the async demod prefetch and the dropout pre-pass. |
| `LD_PLLSPEC=1` | Print the EFM-PLL speculation commit/fallback counters. |
| `LD_TIMING=1` | Per-field phase timings plus the prefetch-health fields `pfspan`/`pfwork`/`mtfpow`/`mtfmiss`. |
| `LD_PROCTIME=1`, `LD_DEMODTIME=1`, `LD_SUBTIME=1` | Coarser stage and sub-stage timings. |
| `LD_TRACE_MTF=1`, `LD_TRACE_AGC=1`, `LD_TRACE_KEEP=1`, `LD_TRACE_SEEK=1` | Text traces of the calibration and reader decisions. |
| `LD_DUMP_*` | Binary dumps of intermediate stages (mostly with a `_RL` readloc filter). Targeted debugging only — they make runs crawl and fill disks. |

Anything reading an environment variable inside a per-line or per-sample loop
must go through `envflag::CachedVar`/`CachedFlag`: uncached lookups take a
process-global lock and cost 1.15 ms of wall time per field before caching.

## Tests and CI

```bash
cargo test -p ld-decode --release
```

The suite is mostly hermetic fidelity tests: the vendored FFT against stored
scipy 1.18.0 spectra (1024 and 32768, the size the pipeline transforms), numpy's
pairwise summation and `std`, the `butter`/`firwin`/`filtfft`/emphasis filters,
the sinc LUT, the batched inverse FFT against the scalar form it replaced, and
the EFM PLL against the reference's own T-value stream. The goldens are **one
committed set for both platforms** (the Windows scipy values are the target), so
the suite needs no Python and runs unchanged on Windows and Linux. Expect
**64 passed, 6 ignored, 0 failures**:

- `pll_matches_stock_field_stream` replays the reference PLL's input from a
  committed synthetic fixture (`tests/data/pll_seg*`, generated by
  `scripts/gen_pll_goldens.py`), so it needs no capture, no Python and no
  `LD_PLL_DIR`. Set `LD_PLL_DIR` to an `LD_DUMP_PLL` dump directory to replay a
  real capture instead.
- The three `#[ignore]`d probes (`probe_block`, `kernel_shape_speed_census`,
  `construction_fingerprint_probe`) read dumps that are not in the repo or take
  minutes; run them with `cargo test -- --ignored` where their inputs exist.

CI (`.github/workflows/ci.yml`) runs the same job on Windows and Linux: release
build, tests in both profiles, and the shared `smoke.sh` — a zero-signal decode
that must exit cleanly and write `.tbc`/`.pcm`/`.efm`/`.tbc.db`/`.log` (and **no**
`.tbc.json`), plus the `.ldf` sniffing, pipe-to-stdout and argument-parsing
paths. `release.yml` is the only artifact recipe: `build-decode` runs on every
dispatch (versioned Windows `.zip`, Linux `.tar.gz`), and publishing is gated on
a `v*` tag. Linux artifacts build on `ubuntu-22.04` for a glibc 2.35 floor.

## Platform support

Windows x86-64 and Linux x86-64 are both supported and both parity-locked to the
same hashes. The parity-critical pieces are platform-independent or bit-exact
ports of the reference's math library:

- **The FFT is the vendored ducc0 at a fixed SIMD width** (128-bit SSE2,
  single-threaded — the configuration scipy 1.18.0's wheel uses). `build.rs`
  compiles it with clang-cl on Windows and clang++/g++ on Linux; ducc0 selects
  its width from compiler macros, not the OS, so the same kernels and rounding
  come out. The `engine_simd_widths` test asserts the compiled lane widths.
- **AVX2 builds are linked in but never used.** They are runtime-selectable via
  `LD_FFT_ENGINE`, but their 4-lane kernels evaluate a differently-rounded
  sequence — not bit-exact — so `sse2` stays the default for parity, despite the
  AVX2 engines measuring somewhat faster. (An earlier "all engines are
  identical" reading was an artifact of shared linker symbols; each engine has
  had its own entry symbols since 2026-09-22.)
- **The reference's libm calls are the parity target, and every one on the
  decode path is a bit-exact UCRT port** (`optimized/ucrt_math.rs`,
  `ucrt_atan2.rs`, `ucrt_exp_log.rs`, `ucrt_pow.rs`): `sin`/`cos`, `atan2`,
  `exp`/`log`/`log1p`, `cpow` and real-base `pow`. UCRT and glibc disagree by
  1-2 ulp (and `cpow`'s algorithm is genuinely different), and those values are
  baked into every FFT twiddle and filter, so Linux must not call glibc there.
  The ports are validated against the real UCRT over millions of arguments with
  0 mismatches, and they are authoritative on **both** platforms (not just
  Linux) so a Windows build does not depend on the host's `ucrtbase.dll`
  revision. A few construction-path sites (`tan`, `powf`/`log10`/`atan` in
  `buttord`, `hypot`) are still platform calls; they are measured identical and
  pinned by `construction_is_platform_independent`, which hashes the whole
  constructed filter bank on both platforms.
- **The Rust code is `target-cpu=x86-64-v3` on x86-64 only** (scoped in
  `.cargo/config.toml`). A `x86-64-v2` build is slower, so v3 stays.

One field is expected to differ between platforms: the `osInfo` string in
`.tbc.json`, which mirrors Python's `platform.system():release():version()`.
Everything else is common, and has therefore been verified at length: windowed
runs on all four input paths are byte-identical across platforms, and the
complete 168,800-field Linux/WSL2 s16 decode reproduces the Python reference
byte-for-byte on `.tbc`/`.pcm`/`.efm`.

Building on other architectures (aarch64, macOS) is untested: it compiles
best-effort, but the parity claim does not extend there — the reference wheels
use NEON/AVX2 kernels, a different rounding.

## Why the code looks strange

Every numeric path replicates what a specific bundled library version computes —
not what is mathematically equivalent. Do not "clean these up" without
measuring; each one is there because the alternative changed output bytes.

- FFTs go through the vendored ducc0, never `rustfft`.
- Complex multiply uses numpy's FMA kernel and Smith's division-by-reciprocal;
  complex `pow` goes through the UCRT port.
- The Hilbert-unwrap path uses numba's plain four-product multiply, not numpy's
  FMA version — both are correct and they round differently.
- `bw_ratios` summation is numpy's pairwise summation bit-for-bit.
- Sync thresholds and zero-crossings are `f32` where NEP 50 dtype promotion makes
  the Python side `float32`.
- The sinc scaler uses `f32` per-tap products with an `f64` accumulator.
- `uint16` wrap-around in IRE conversion is load-bearing; it rejects a field a
  straight `f64` implementation would accept.
- The state machine follows Python's, including the one-field MTF lag, the
  prefetch/window bookkeeping, unconditional reuse of demodulated blocks, and
  Python-truthy-tested redo targets.
- The EFM PLL's T-values are computed speculatively on a helper thread; a
  per-spawn token and a PLL-generation counter make a stale result unusable, so
  long-run output cannot differ.
- The MTF power spectrum is computed with a `par_iter` even though the memo
  lookup is serial: a miss costs ~3 ms of `cpow` on the prefetch batch's
  critical path with the demod pool idle.

## Things that look like bugs but are not

- Windowed (`-s`) and from-0 decodes of the same field differ; Python does the
  same.
- `.flac` JSON `fileLoc`s are internally inconsistent with the delivered content
  because PyAV seek under-delivers; the port replicates the content positions.
- `scripts/gen_test_signal.py` generates a synthetic signal that does not
  decode; Python fails on it identically. Dev tool, not a parity bug.
- On one disc band the reference's own `uint16` arithmetic rejects a field the
  maths says should pass, and the port reproduces that.
- A decode that handles no fields writes no `.tbc.json` at all (Python 7.4.0's
  dumper drops its `None` snapshot; 7.3.0 left a truncated temp file).

## Repository layout

```
crates/ld-decode/       decoder library
  spec.rs               decode spec and every FFT filter
  ffi_ducc.rs           FFI to the vendored ducc0 (three engine builds)
  envflag.rs            cached env lookups for hot paths
  optimized/            sinc scaler, sosfiltfilt, fitpack deBoor, UCRT math ports
  decode/               demod block, field pipeline, VITS, dropouts, EFM PLL, audio
crates/ld-decode-cli/   the `ld-decode` binary
  main.rs               argument parsing and the window/refill loop
  reader.rs             all input formats and seek behaviour
  writer.rs, db.rs      .tbc/.tbc.json and .tbc.db writers
  async_writer.rs       background writer thread
  async_db.rs           background `.tbc.db` thread
  prefetch.rs           window/refill loop
vendor/ducc0/           vendored FFT library, built by build.rs
vendor/ducc_ffi.cc      the C shim (compiled once per engine)
scripts/                Python reference generators and dev tools
```

`build.rs` compiles ducc0 three times (128-bit baseline, AVX2, AVX2 with FP
contraction off). Only the baseline is used by default — see
[Platform support](#platform-support). `LD_SKIP_VENDOR_FFT=1` skips that build
for a `cargo check` on a host without a C++ toolchain (check-only: no link).

## Performance work

Speed is the point of the port, so the measurement discipline is part of the
design. The pipeline is **CPU-saturated, not latency-bound**: ~97% of the
physical cores are busy, ~84% of that CPU is the demodulation kernel (mostly
ducc FFT). Two rules follow: deleting CPU anywhere pays (it frees cores for the
demod pool), and moving work between pools does not — a driver-side saving just
becomes pool wait. The reader can also starve the pool on compressed inputs
without showing up in decode CPU, which is why `.ldf` now uses the ffmpeg
subprocess.

Before proposing an optimization, check whether it is already recorded as a dead
end: finer demod task granularity (neutral, then 1.7% slower), cross-block
batching of the real transforms (1.9–2.0x isolated, 37.6 to 26.9 FPS in situ),
`/O3` on the ducc shim (neutral), a wider tail pool (flat), and the AVX2 engines
(faster isolated, not parity-safe). The common failure mode is an **isolated**
microbenchmark that reverses in situ, so a gain is only real once it is measured
interleaved on the real pipeline. Details in `AGENTS.md` and `work/bench_log.md`.

## License

GPL-3.0-or-later, matching the ld-decode original it is ported from. The license
is declared in `Cargo.toml`; a `LICENSE` file still has to be added.
