//! ld-decode command line interface: decode raw RF Laserdisc captures (NTSC)
//! to a `.tbc` picture plus `.tbc.json` sidecar.

mod async_db;
mod async_writer;
mod db;
mod flacindex;
mod ldx;
mod prefetch;
mod reader;
mod rfsync;
mod opencl;
mod stack;
mod writer;

use std::fs::File;
use std::sync::Arc;

// The decode pipeline churns through hundreds of MB of transient FFT/scatter
// buffers per field; the Windows heap serializes large alloc/free bursts from
// the rayon workers. mimalloc handles that pattern much better. Pure allocator
// swap - arithmetic is untouched.
#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context as _, Result};
use clap::Parser;
use ld_decode::{ColorSystem, DecodeRequest, Decoder, DecoderSpec, ScannedField, BLOCKSIZE};
use reader::DecodeReader;
use writer::DecodeWriter;

#[derive(Parser)]
#[command(
    name = "ld-decode",
    about = "Decode raw RF Laserdisc captures (NTSC) into a TBC picture and JSON metadata"
)]
struct Args {
    /// Source file (.lds, .s16, .r16, .rf, .r30, .ldf, .flac); "-" reads
    /// stdin (needs --format; --start/--seek can only skip forward there).
    /// Alternatively give the sources with -i and the output with -o.
    infile: Option<String>,
    /// Base name for the output .tbc and .tbc.json files; "-" streams the
    /// .tbc picture to stdout (sidecar outputs are then disabled). A name
    /// ending in .ldx (or --ldx) writes one LDX file instead
    outfile: Option<String>,
    /// Source file; repeat to stack several captures of the same disc (the
    /// first one is the primary). Needs -o; not combined with the positional
    /// form.
    #[arg(short = 'i', long = "input")]
    inputs: Vec<String>,
    /// Output base name, with -i
    #[arg(short = 'o', long = "output")]
    output: Option<String>,
    /// Time-base correction: `read` reads the RF at the corrected positions
    /// before demodulation, `resample` resamples the demodulated video (the
    /// reference decoder's way). Both clean the RF first (audio crosstalk,
    /// clock lines, chroma leak; see the `--keep-*` options), so the
    /// reference's bytes need all three kept. Default: read (measured +0.5 to
    /// +0.8 dB on one capture). There is no fallback between the two: what
    /// cannot be read at positions is buffered (stdin to a temporary file, a
    /// packed or FLAC capture in chunks). Several sources always use read.
    #[arg(long, value_enum)]
    tbc: Option<TbcMode>,
    /// Also write the RF the decoder reads to this file (s16 at the input
    /// rate): the stacked captures with `-i` repeated, the time-base
    /// corrected capture with one. Needs `--tbc read` (the default with it).
    #[arg(long, value_name = "FILE")]
    rf_out: Option<String>,
    /// How the stack weighs its inputs. `adaptive` (default): each input at
    /// each sample by its carrier amplitude, so an input in a dropout gives
    /// way to the others, with a guard against a misaligned input. `fixed`:
    /// one weight per input for the whole run, from its noise floor measured
    /// once at the start; captures from one player measure within a few
    /// percent, so this is close to a plain average (the earlier stack).
    #[arg(long, value_enum, default_value = "adaptive")]
    stack_weight: StackWeight,
    /// Leave the analog audio carriers' crosstalk in the video. By default
    /// `--tbc read` takes it out: the part of the demodulated video that
    /// follows them, measured on every chunk and turned back in the RF's
    /// video band (+0.5 to +0.9 dB measured). It is the same on every copy of
    /// a disc, so stacking alone does not remove it. The audio and EFM are
    /// left as they are.
    #[arg(long)]
    keep_audio_crosstalk: bool,
    /// Leave the clock lines in the RF. By default `--tbc read` finds the
    /// narrow lines the player's and the capture's clocks leave in each
    /// capture (the EFM decoder crystal's multiples of 88.2 kHz, the 4fsc
    /// video clock, the capture board's clocks, what of them folds down at a
    /// low sample rate) and subtracts them from its samples as they are read.
    #[arg(long)]
    keep_crystal_lines: bool,
    /// Leave the chroma that leaks into the RF (NTSC). By default `--tbc
    /// read` takes it out: the composite chroma leaks into the RF baseband
    /// around 3.58 MHz and beats with the video carrier into fine wavering
    /// stripes in saturated areas ("colour wobble"); it is fitted on the
    /// decoded chroma on every chunk and subtracted before demodulation.
    #[arg(long)]
    keep_chroma_leak: bool,
    /// Locate the lines of every `.rfx` track from its RF, even where the
    /// archive keeps what pass 0 found (it is used by default, and saves the
    /// minutes pass 0 takes on a large capture).
    #[arg(long)]
    recompute_tbc: bool,
    /// Where the FM demodulation and the read-time TBC / stack run: `cpu`
    /// (bit-exact to the reference), or `opencl` (a GPU through its driver's
    /// OpenCL runtime; see --gpu-precision).
    #[arg(long, value_enum, default_value = "cpu")]
    device: Device,
    /// Speed/exactness preset. `slow`: nothing traded for speed (the GPU
    /// demodulator runs the reference's FFT plan and `atan2`, the stack's FIRs
    /// and phase lock run in double precision in one fixed order, so the GPU
    /// gives the CPU's output). `fast`: the GPU demodulator takes a Stockham
    /// FFT (not byte-identical) and the stack's FIRs run in single precision
    /// (measured without visible loss).
    #[arg(long, value_enum, default_value = "slow")]
    preset: Preset,
    /// Precision of the GPU demodulation with `--preset fast`; default double.
    /// `--preset slow` is always double.
    #[arg(long, value_enum)]
    gpu_precision: Option<GpuPrecision>,
    /// Write an LDX container (ld-decode-tools): <outfile>.ldx holding the
    /// TBC, its metadata, the analog audio and the EFM as tracks; with "-",
    /// an LDX stream on stdout that carries all of them
    #[arg(long)]
    ldx: bool,
    /// Codec of the LDX video (tbc) track, as its format allows: raw, flac,
    /// or auto (= flac); ffv1 is for 10-bit cvbs and is refused for tbc. The
    /// analog audio track follows it (raw or flac)
    #[arg(long, value_enum, default_value_t = ldx::CodecChoice::Raw)]
    ldx_codec: ldx::CodecChoice,
    /// Input sample format; default: inferred from the file extension
    #[arg(long, value_enum)]
    format: Option<reader::SampleFormat>,
    /// Input sample rate in MHz (default: the rate in the .flac/.ldf
    /// metadata, read as kHz = MHz, else 40)
    #[arg(long)]
    inputfreq: Option<f64>,
    /// MTF compensation multiplier
    #[arg(long, default_value_t = 1.0)]
    mtf: f64,
    /// MTF compensation offset
    #[arg(long, default_value_t = 0.0)]
    mtf_offset: f64,
    /// Disable automatic gain control
    #[arg(long)]
    no_agc: bool,
    /// Disable dropout detection
    #[arg(long)]
    no_dod: bool,
    /// Notch filter on decoded video to reduce colour 'wobble'
    #[arg(long)]
    ntsc_color_notch: bool,
    /// Use lower-bandwidth (lowband) decode settings
    #[arg(long)]
    lowband: bool,
    /// Source is in NTSC-J format (IRE 0 black): `black16bIre` stays at the
    /// 0 IRE level instead of NTSC's 7.5 IRE setup.
    #[arg(long = "NTSCJ", short = 'j', visible_aliases = ["ntscj", "ntsc-j"])]
    ntscj: bool,
    /// Source is PAL (625/25): pilot-based lineloc refinement, 312/313-line
    /// fields, burst-phase field numbering and the PAL filter bank, byte-exact
    /// against the Python reference.
    #[arg(long = "PAL", short = 'p', visible_aliases = ["pal"])]
    pal: bool,
    /// De-emphasis strength multiplier
    #[arg(long, default_value_t = 1.0)]
    deemp_str: f64,
    /// De-emphasis time constants in usec: high,low (defaults kept when omitted)
    #[arg(long, value_delimiter = ',', num_args = 1..=2)]
    deemp: Vec<f64>,
    /// Rough jump to frame n of the capture (each frame is 2 fields; 0 = start)
    #[arg(long, short = 's', default_value_t = 0)]
    start: u64,
    /// Limit the decode to this many frames (each frame is 2 fields)
    #[arg(long, short = 'l')]
    length: Option<u64>,
    /// Seek to a specific frame number (needs VBI frame codes on the disc)
    #[arg(long, short = 'S')]
    seek: Option<i64>,
    /// Disable EFM (digital audio) output
    #[arg(long)]
    no_efm: bool,
    /// Disable analog audio decoding
    #[arg(long, alias = "disable-analogue-audio")]
    disable_analog_audio: bool,
    /// Number of demodulation worker threads (default: 1.25x the physical
    /// cores = 5/8 of the logical count). The serial tail's parallel sections
    /// get a quarter of this; `LD_PF_POOL` overrides the split.
    #[arg(long, short = 't', default_value_t = default_threads())]
    threads: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum TbcMode {
    Read,
    Resample,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum StackWeight {
    Adaptive,
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum Preset {
    Slow,
    Fast,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum GpuPrecision {
    Single,
    Double,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum Device {
    Cpu,
    Opencl,
}

/// Default demod thread count: half the logical cores (8 on a 16-thread box,
/// i.e. one per physical core). The demod pool and the serial tail's
/// data-parallel sections overlap, so the split between them matters more than
/// the total — and the ideal split moves with how much work the tail has. It
/// was three quarters of the cores when the tail still carried the EFM PLL
/// inline; after that was offloaded, `half plus one` won: measured `-l 5000` on
/// a 16-thread box, 2 rounds each — `-t 9` 38.29/38.20, `-t 10` 37.87/37.65,
/// `-t 8` 37.18/36.95, `-t 12` 36.19/35.40 (the old default).
///
/// Re-swept after the 4-lane `atan2` cut took most of the pool's non-FFT work
/// out: with the pool no longer the binding side, the ninth thread is pure SMT
/// contention. `-l 2000`, 3 rounds — `-t 8` 46.81/46.95, `-t 9` 46.48/46.87,
/// `-t 10` 45.67/45.29; then `-l 5000`, 2 rounds — `-t 8` 47.10/47.15,
/// `-t 9` 46.81/47.07; and 4 further `-l 2000` rounds — `-t 8`
/// 46.77/46.79/47.04/46.83 against `-t 9` 46.93/46.64/46.54/46.67. Small but
/// consistent, and `-t 8` has the tighter spread. Output is byte-identical
/// across the two (`-l 5000`, both rounds, .tbc/.pcm/.efm).
///
/// Re-swept once more (2026-09-23) after the in-place batched inverse FFTs and
/// the engine-independence fix cut the pool's per-worker memory traffic, which
/// is what had made a second thread per core lose before. Two env-only sweeps
/// (each config's own round evidence, `-l 1000`): a first screen gave base
/// `-t 8` 45.67/46.20 against `-t 10` 47.67/47.77 and `-t 6` 41.30/41.39; the
/// upward screen gave 49.93/47.58, 48.61/47.66, 47.68/47.06, 45.74/44.67 and
/// 42.45/42.15 for `-t` 10/11/12/13/14 against a per-round base of 49.24/45.57.
/// So the optimum moved to **1.25x the physical cores** (`-t 10` here = 8
/// physical + 2 SMT siblings), and beyond it the trend is monotonically worse,
/// as the SMT contention model predicts. Re-sweep after any change that moves
/// the pool's balance or its memory traffic.
fn default_threads() -> usize {
    // `available_parallelism` is the LOGICAL count, so the physical-core
    // estimate is its half; the measured optimum fills a quarter of the SMT
    // siblings on top, i.e. logical * 5 / 8 (10 on a 16-thread box, 5 on 8).
    std::thread::available_parallelism()
        .map(|n| ((n.get() * 5) / 8).max(2))
        .unwrap_or(4)
}

/// tracing writer that appends every line to the installed `.log` file (see
/// `ld_decode::logging`), while the layer itself keeps writing to stdout.
struct LogFileWriter;

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogFileWriter {
    type Writer = LogFileSink;
    fn make_writer(&'a self) -> Self::Writer {
        LogFileSink
    }
}

struct LogFileSink;

impl std::io::Write for LogFileSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        Ok(ld_decode::logging::file_write(buf))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        ld_decode::logging::file_flush();
        Ok(())
    }
}

fn main() -> Result<()> {
    // With no positional arguments, show the same usage text as `--help`
    // instead of reporting missing required arguments.
    let args = if std::env::args_os().nth(1).is_none() {
        let mut help_args: Vec<_> = std::env::args_os().take(1).collect();
        help_args.push("--help".into());
        Args::parse_from(help_args)
    } else {
        Args::parse()
    };

    let (inputs, out_arg) = resolve_io(&args)?;
    let inputs = reader::expand_rfx(&inputs)?;
    // The video standard an `.rfx` archive says of its primary capture is not given
    // to the decoder: its lines choose between the PAL and the NTSC decoder (625 or
    // 525), and the LDX file says the standard itself (`system`).
    let rfx_standard = ldx::standard_of(&inputs);
    let mut args = args;
    if let Some((lines625, name)) = rfx_standard {
        if lines625 != args.pal {
            tracing::warn!("the archive says {name} ({} lines): decoding as {}, not as {}", if lines625 { 625 } else { 525 }, if lines625 { "PAL" } else { "NTSC" }, if args.pal { "PAL" } else { "NTSC" });
        }
        args.pal = lines625;
    }
    let tbc = match (args.tbc, inputs.len()) {
        (Some(TbcMode::Resample), n) if n > 1 => {
            anyhow::bail!("several inputs are stacked with read-time TBC; --tbc resample takes a single input")
        }
        (Some(TbcMode::Resample), _) if args.rf_out.is_some() => {
            anyhow::bail!("--rf-out writes the read-time corrected RF; it needs --tbc read")
        }
        (Some(m), _) => m,
        (None, _) => TbcMode::Read,
    };

    // Mirror the terminal output into `<outfile>.log` (like the reference
    // ld-decode). Opened before the tracing subscriber so every line of the
    // run lands in the file; a failure only disables file logging.
    // `-` means the picture goes to stdout: no `<outfile>.*` sidecars exist
    // then, and the console log has to go to stderr so it cannot interleave
    // with the binary picture bytes on stdout.
    let to_stdout = out_arg == "-";
    // LDX output: everything in one container (a `.ldx` file, or an LDX
    // stream on stdout) instead of the separate files.
    let ldx_mode = args.ldx || out_arg.to_ascii_lowercase().ends_with(".ldx");
    // Base name of the outputs: `<outfile>` without its `.ldx`.
    let outfile = if ldx_mode && !to_stdout && out_arg.to_ascii_lowercase().ends_with(".ldx") {
        out_arg[..out_arg.len() - 4].to_string()
    } else {
        out_arg
    };
    if !to_stdout {
        if let Err(e) = ld_decode::logging::install(std::path::Path::new(&format!("{outfile}.log"))) {
            eprintln!("WARN: cannot create log file {outfile}.log: {e:#}");
        }
    }

    let fmt = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false);
    if to_stdout {
        fmt.with_writer(std::io::stderr).init();
        if ldx_mode {
            ld_decode::teeprintln!(
                "NOTE: outfile is \"-\": streaming an LDX stream (tbc, metadata, pcm, efm) to stdout; .tbc.db and .log are disabled"
            );
        } else {
            ld_decode::teeprintln!(
                "NOTE: outfile is \"-\": streaming the .tbc picture to stdout; .tbc.json/.pcm/.efm/.tbc.db and .log are disabled"
            );
        }
    } else {
        fmt.with_writer(tracing_subscriber::fmt::writer::Tee::new(
            std::io::stdout,
            LogFileWriter,
        ))
        .init();
    }

    let mut spool: Option<Spool> = None;
    // Opened before the decoder spec is built: a .flac/.ldf header supplies
    // the input sample rate.
    let format = match args.format {
        Some(f) => f,
        None => reader::infer_format(&inputs[0])?,
    };
    let (inputs, format, spooled_rate) = if inputs.len() == 1 && inputs[0] == "-" && !(tbc == TbcMode::Resample && args.keep_audio_crosstalk && args.keep_crystal_lines && args.keep_chroma_leak) {
        // stdin cannot be read at positions: it is buffered to a file first (the
        // decoder reads it from there, and the file goes when the run ends).
        let (s, fmt, rate) = spool_stdin(format)?;
        let path = s.0.to_string_lossy().into_owned();
        spool = Some(s);
        (vec![path], fmt, rate)
    } else {
        (inputs, format, None)
    };
    let input = reader::open_input(&inputs[0], format)?;
    let input = reader::Input { container_rate_hz: input.container_rate_hz.or(spooled_rate), ..input };
    let inputfreq = match (args.inputfreq, input.container_rate_hz) {
        (Some(f), _) => f,
        (None, Some(hz)) => {
            // The container rate is the RF rate in kHz (`-ar 40k` = 40 MHz).
            let f = f64::from(hz) / 1000.0;
            tracing::info!("Input sample rate {f} MHz (from the input file's metadata, {hz} Hz)");
            f
        }
        (None, None) => 40.0,
    };

    let mut request = DecodeRequest::default();
    request.inputfreq = inputfreq;
    request.system = if args.pal { ColorSystem::Pal } else { ColorSystem::Ntsc };
    request.mtf_level = args.mtf;
    request.mtf_offset = args.mtf_offset;
    request.use_agc = !args.no_agc;
    request.do_dod = !args.no_dod;
    request.ntsc_color_notch = args.ntsc_color_notch;
    request.lowband = args.lowband;
    request.deemp_str = args.deemp_str;
    if args.deemp.len() >= 1 {
        request.deemp_coeff.0 = args.deemp[0];
    }
    if args.deemp.len() >= 2 {
        request.deemp_coeff.1 = args.deemp[1];
    }

    ld_decode::set_worker_threads(args.threads);
    tracing::info!(
        "Worker threads: {} demod budget, {} tail pool (sinc gather / assembly)",
        args.threads,
        ld_decode::tail_pool_threads()
    );

    // Resolve the FFT engine before any transform runs. Default (no
    // LD_FFT_ENGINE) is the scipy-bit-exact sse2 build; the experimental
    // engines are opt-in and logged so no run is ever ambiguous.
    let engine = ld_decode::ffi_ducc::init_engine()
        .map_err(|e| anyhow::anyhow!(e))?;
    tracing::info!(
        "FFT engine: {}{}",
        engine.name(),
        if matches!(engine, ld_decode::ffi_ducc::FftEngine::Sse2) {
            " (scipy bit-exact default)"
        } else {
            " (EXPERIMENTAL — output will differ from the reference unless the engine is verified bit-exact)"
        }
    );

    let spec = Arc::new(DecoderSpec::new(&request)?);
    tracing::info!(
        "System {}, {} MHz input, {} samples/line, {} lines/field",
        request.system.as_str(),
        request.inputfreq,
        spec.linelen(),
        spec.output_lines()
    );

    // The format of the inputs the stack reads: the buffered stdin has its own.
    let source_format = if spool.is_some() { Some(format) } else { args.format };
    let source: Box<dyn reader::SampleSource> = match tbc {
        // The decoder resamples, but the RF is still cleaned first (audio
        // crosstalk, clock lines, chroma leak) unless all three are kept.
        TbcMode::Resample if args.keep_audio_crosstalk && args.keep_crystal_lines && args.keep_chroma_leak => input.source,
        TbcMode::Resample => match clean_source(&inputs[0], source_format, request.inputfreq, args.pal, args.device, args.preset, args.stack_weight, !args.keep_audio_crosstalk, !args.keep_crystal_lines, !args.keep_chroma_leak) {
            Ok(v) => Box::new(v),
            Err(e) => return Err(e.context("--tbc resample cannot clean the RF (--keep-audio-crosstalk --keep-crystal-lines --keep-chroma-leak decode it as it is)")),
        },
        TbcMode::Read => match read_tbc_source(&inputs, source_format, request.inputfreq, args.pal, args.device, args.preset, args.stack_weight, !args.keep_audio_crosstalk, !args.keep_crystal_lines, !args.keep_chroma_leak, args.recompute_tbc, args.rf_out.as_deref(), stack_seek(&args, request.inputfreq * 1e6)) {
            Ok(v) => Box::new(v),
            Err(e) => return Err(e),
        },
    };
    let mut reader = DecodeReader::new(source);

    // In LDX mode the container replaces every sidecar file.
    let separate = !ldx_mode;
    let ldx_output = if ldx_mode {
        let writer = if to_stdout {
            ldx::LdxWriter::stream(Box::new(std::io::BufWriter::with_capacity(8 << 20, std::io::stdout())))
        } else {
            ldx::LdxWriter::create(std::path::Path::new(&format!("{outfile}.ldx")))?
        };
        let name = if inputs[0] == "-" {
            "stdin".to_string()
        } else {
            std::path::Path::new(&inputs[0])
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| inputs[0].clone())
        };
        // What an `.rfx` archive says of its captures (the source, the cover and its link,
        // where the capture comes from, the history) goes into the file as it is spelt there.
        let ldx_dir = if to_stdout { std::path::PathBuf::from(".") } else { std::path::Path::new(&format!("{outfile}.ldx")).parent().map(|p| p.to_path_buf()).unwrap_or_default() };
        let from = ldx::from_rfx(&inputs, &ldx_dir);
        let mut history = from.history;
        if let Some(mine) = ldx::history(&format!("decoded {} at {} MHz", inputs.join(" + "), inputfreq)).as_array() {
            history.extend(mine.iter().cloned());
        }
        let mut config = ldx::LdxOutputConfig::new(name, !args.disable_analog_audio, !args.no_efm, args.ldx_codec.for_tbc()?, serde_json::Value::Array(history));
        config.tbc_extra = from.tbc_extra;
        config.attachments = from.attachments;
        config.rfsource = from.rfsource;
        config.system = rfx_standard.map(|(_, name)| name.to_string());
        Some(ldx::LdxOutput::new(writer, config))
    } else {
        None
    };
    let luma: Option<Box<dyn std::io::Write + Send>> = if !separate {
        None
    } else if to_stdout {
        Some(Box::new(std::io::stdout()))
    } else {
        Some(Box::new(
            File::create(format!("{outfile}.tbc"))
                .with_context(|| format!("creating {outfile}.tbc"))?,
        ))
    };
    // Opened read+write: `File::create` alone is write-only on Windows, and
    // the writer re-reads the fields array at close time to prepend the JSON
    // header (os error 5 otherwise).
    let json = if to_stdout || !separate {
        None
    } else {
        Some(
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(format!("{outfile}.tbc.json"))
                .with_context(|| format!("creating {outfile}.tbc.json"))?,
        )
    };
    let audio = if args.disable_analog_audio || to_stdout || !separate {
        None
    } else {
        Some(
            File::create(format!("{outfile}.pcm"))
                .with_context(|| format!("creating {outfile}.pcm"))?,
        )
    };
    let efm = if args.no_efm || to_stdout || !separate {
        None
    } else {
        Some(
            File::create(format!("{outfile}.efm"))
                .with_context(|| format!("creating {outfile}.efm"))?,
        )
    };
    let pre_efm = std::env::var_os("LD_DUMP_PREFM").map(|p| {
        File::create(&p).unwrap_or_else(|e| panic!("creating prefm dump {}: {e}", p.to_string_lossy()))
    });
    // SQLite metadata sidecar, created fresh every run (like the reference,
    // which unlinks any pre-existing `<out>.tbc.db`).
    let db = if to_stdout || !separate {
        None
    } else {
        Some(async_db::AsyncDbWriter::create(std::path::Path::new(
            &format!("{outfile}.tbc.db"),
        ))?)
    };
    // The writer's per-field file writes run on a dedicated thread (FIFO, so
    // the byte stream is identical to the inline loop) and overlap the decode
    // serial tail instead of extending it.
    let mut writer = async_writer::AsyncDecodeWriter::new(DecodeWriter::new(
        luma,
        audio,
        efm,
        pre_efm,
        json,
        db,
        ldx_output,
    )?);

    let mut decoder = Decoder::new(Arc::clone(&spec), 0);
    if args.device == Device::Opencl {
        // `slow` trades nothing: the reference's FFT plan and atan2 on the
        // device, byte-identical to the CPU. `fast` takes the Stockham FFT.
        let exact = args.preset == Preset::Slow;
        if exact && args.gpu_precision == Some(GpuPrecision::Single) {
            anyhow::bail!("--gpu-precision single needs --preset fast (--preset slow is always double)");
        }
        match decoder.enable_gpu(exact, args.gpu_precision != Some(GpuPrecision::Single)) {
            Ok(what) => tracing::info!("GPU demodulator: {what}"),
            Err(e) => anyhow::bail!("--device opencl: {e}"),
        }
    }
    // Reference `main.py`: `ldd.blackIRE = 7.5` for NTSC unless `--NTSCJ`; the
    // decoder itself starts at 0, exactly like `LDdecode.__init__`.
    // PAL has no setup: black is blanking.
    decoder.set_black_ire(if args.ntscj || args.pal { 0.0 } else { 7.5 });
    if args.disable_analog_audio {
        decoder.set_analog_audio(0.0);
    }
    decoder.set_digital_audio(!args.no_efm);

    // Reference `main.py`: `roughseek(firstframe * 2)` always runs, and
    // `seek()` scans from frame `args.start` when one was given, else from the
    // target frame itself (on CAV a frame's code sits at field = 2 * frame, so
    // that first guess is already the answer).
    let mut start_base = 0u64;
    if let Some(target) = args.seek {
        let seek_start = if args.start > 0 { args.start as i64 } else { target };
        decoder.rough_seek(seek_start * 2);
        match run_seek(&mut reader, &spec, &mut decoder, target)? {
            true => tracing::info!("Finished seek, starting decode at frame {}", target),
            false => {
                ld_decode::teeprintln!("ERROR: Seeking to frame {} failed (no readable frame code on the disc?)", target);
                // The reference exits here before reading a field, so it never
                // creates a `.tbc.json` and finishes its `.tbc.db` cleanly.
                // Close the sidecars and drop the eagerly-created json (the
                // same rule the zero-field decode follows).
                if let Err(e) = writer.close(None) {
                    tracing::warn!("closing the writer after a failed seek: {e:#}");
                }
                if !to_stdout {
                    let _ = std::fs::remove_file(format!("{outfile}.tbc.json"));
                }
                std::process::exit(1);
            }
        }
        // The decoder now sits at the target field; put the reader just before
        // its read begin so `decode_all` builds the same window a `--start` run
        // would (and labels it with the matching absolute base).
        start_base = read_start_for(&spec, decoder.position());
        reader.seek_samples(start_base)?;
    } else if args.start > 0 {
        // Reference: `--start n` is a rough jump to frame n (`roughseek(n*2)`),
        // so position the reader just before the decoder's read begin (the
        // decoder skips straight to that field once decoding starts).
        if let Some(s) = std::env::var_os("LD_START_SAMPLE") {
            let target = s.to_string_lossy().parse::<u64>()?;
            // Treat `target` as the *read* position (like setup_start's
            // read_start) and place the decoder a margin ahead of it, so
            // the decode behaves exactly like a normal --start run.
            let blocksize = spec.blocksize() as u64;
            let margin = spec.blockcut() as u64 + 2 * blocksize;
            tracing::info!("LD_START_SAMPLE: reading from absolute sample {target}");
            reader.seek_samples(target)?;
            decoder.set_position_samples(target + margin);
            start_base = target;
        } else {
            let s = setup_start(&mut reader, &spec, &mut decoder, args.start)?;
            tracing::info!("read start at sample {s}");
            start_base = s;
        }
    }

    let max_frames = args.length;
    let seekable = reader.is_seekable();
    let wrote_fields = decode_all(&mut reader, &mut writer, spec, decoder, max_frames, start_base, seekable)?;
    if !to_stdout && !ldx_mode && !wrote_fields {
        // Python 7.4.0 leaves no `.tbc.json` at all on a decode that handles
        // no frames -- its JSONDumper never receives a snapshot and `_enqueue`
        // drops the `None` -- while this writer creates the placeholder
        // eagerly. Remove it: `decode_all` joined the writer thread, so the
        // file handle is closed and the unlink is clean on Windows too.
        if let Err(e) = std::fs::remove_file(format!("{outfile}.tbc.json")) {
            tracing::warn!("removing zero-field .tbc.json: {e}");
        }
    }
    Ok(())
}

/// The sources and output base name, from either `infile outfile` or
/// `-i ... -o ...` (never both).
fn resolve_io(args: &Args) -> Result<(Vec<String>, String)> {
    if !args.inputs.is_empty() {
        if args.infile.is_some() || args.outfile.is_some() {
            anyhow::bail!("give the sources either positionally (infile outfile) or with -i/-o, not both");
        }
        let Some(o) = &args.output else {
            anyhow::bail!("-i needs -o <output base name>");
        };
        return Ok((args.inputs.clone(), o.clone()));
    }
    if args.output.is_some() {
        anyhow::bail!("-o goes with -i; the positional form is `ld-decode infile outfile`");
    }
    match (&args.infile, &args.outfile) {
        (Some(i), Some(o)) => Ok((vec![i.clone()], o.clone())),
        _ => anyhow::bail!("missing output: `ld-decode infile outfile`, or `-i infile -o outfile`"),
    }
}

/// A temporary file that goes with the run.
struct Spool(std::path::PathBuf);

impl Drop for Spool {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Buffer what stdin carries to a temporary file (16-bit samples: unsigned
/// ones stay unsigned), for a decode that reads the RF at positions. Returns the
/// file, its format, and the container's sample rate when the stream said one.
fn spool_stdin(format: reader::SampleFormat) -> Result<(Spool, reader::SampleFormat, Option<u32>)> {
    use std::io::Write;
    let input = reader::open_input("-", format)?;
    let mut src = input.source;
    let unsigned = format == reader::SampleFormat::U16Le;
    let path = std::env::temp_dir().join(format!("ld-decode-stdin-{}.{}", std::process::id(), if unsigned { "u16" } else { "s16" }));
    let mut out = std::io::BufWriter::with_capacity(8 << 20, File::create(&path).with_context(|| format!("creating {}", path.display()))?);
    let spool = Spool(path.clone());
    tracing::info!("stdin is buffered to {} (the decode reads the RF at positions)", path.display());
    let mut buf = vec![0f32; 1 << 20];
    let mut bytes = Vec::with_capacity(2 << 20);
    loop {
        let n = src.read(&mut buf)?;
        bytes.clear();
        for &v in &buf[..n] {
            let w = if unsigned { v as u16 } else { v.clamp(-32768.0, 32767.0) as i16 as u16 };
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        out.write_all(&bytes)?;
        if n < buf.len() {
            break;
        }
    }
    out.flush()?;
    Ok((spool, if unsigned { reader::SampleFormat::U16Le } else { reader::SampleFormat::S16Le }, input.container_rate_hz))
}

/// `--tbc read`: locate every input's lines (pass 0, straight from the RF,
/// running alongside) and serve the read-time corrected, combined RF stream.
fn read_tbc_source(
    inputs: &[String],
    format: Option<reader::SampleFormat>,
    inputfreq: f64,
    pal: bool,
    device: Device,
    preset: Preset,
    stack_weight: StackWeight,
    xtalk: bool,
    xtal: bool,
    leak: bool,
    recompute_tbc: bool,
    rf_out: Option<&str>,
    seek: Option<stack::StackSeek>,
) -> Result<stack::VirtualSource> {
    let fmts = inputs
        .iter()
        .map(|p| format.map_or_else(|| reader::infer_format(p), Ok))
        .collect::<Result<Vec<_>>>()?;
    let stacked = inputs.iter().zip(&fmts).map(|(p, &f)| stack::StackInput::new(p, f)).collect::<Result<Vec<_>>>()?;
    let fs = inputfreq * 1e6;
    // Any sample rate works, but one for every input: the stack reads them
    // all on one time base.
    if inputs.len() > 1 {
        for p in inputs {
            if let Some(hz) = capture_rate_hz(p) {
                if hz != fs {
                    anyhow::bail!(
                        "{p} was captured at {} MHz (its .yaml) but the stack decodes at {inputfreq} MHz; stacked captures must share one sample rate",
                        hz / 1e6
                    );
                }
            }
        }
    }
    // Line: NTSC 286 lines per 4.5 MHz, PAL 64 us.
    let linelen = if pal { fs * 64e-6 } else { fs * 286.0 / 4.5e6 };
    let live = stack::Live::new(inputs.to_vec(), stacked[0].len(), linelen);
    // Where each input's pass 0 starts: the capture's start, or a few frames
    // before where the decode seeks to.
    let starts = stack::pass0_starts(&stacked, fs, pal, seek)?;
    // Pass 0, one per input running alongside the stacked decode: it locates
    // the lines and reads the VBI codes from the RF, and the timeline is laid
    // down as it goes, so it stops where the stacked decode stops.
    // An `.rfx` track whose archive keeps what pass 0 found (specification
    // 3.1) is not located again, unless `--recompute-tbc`: the kept fields
    // are used when they were made for this system and this sample rate.
    let mut kept: std::collections::HashMap<String, Vec<Option<rfx::archive::SavedPass0>>> = Default::default();
    for (i, (path, &fmt)) in inputs.iter().zip(&fmts).enumerate() {
        let (live, path) = (Arc::clone(&live), path.clone());
        let start = starts[i];
        let src = stack::StackInput::new(&path, fmt)?;
        let saved = match reader::rfx_split(&path) {
            (file, Some(track)) if !recompute_tbc => {
                if !kept.contains_key(file) {
                    let list = rfx::archive::saved_pass0(std::path::Path::new(file)).unwrap_or_else(|e| {
                        tracing::warn!("{file}: the pass 0 it keeps cannot be read ({e:#}): locating the lines instead");
                        Vec::new()
                    });
                    kept.insert(file.to_string(), list);
                }
                match kept[file].get(track).cloned().flatten() {
                    Some(s) if s.pal == pal && (s.rate_hz - fs).abs() < 0.5 => Some(s),
                    Some(s) => {
                        tracing::info!(
                            "{path}: the pass 0 it keeps is for {} at {} MHz, not {} at {} MHz: locating the lines instead",
                            if s.pal { "PAL" } else { "NTSC" },
                            s.rate_hz / 1e6,
                            if pal { "PAL" } else { "NTSC" },
                            fs / 1e6
                        );
                        None
                    }
                    None => None,
                }
            }
            _ => None,
        };
        if let Some(s) = saved {
            tracing::info!("read-time TBC pass 0: using the {} fields kept in the archive for {path} (--recompute-tbc to locate them again)", s.fields.len());
            std::thread::Builder::new().name(format!("pass0-{i}")).spawn(move || {
                for f in s.fields {
                    live.push(i, stack::FieldRec { first: f.first, code: f.code, lines: f.lines });
                }
                live.finish(i, Ok(()));
            })?;
            continue;
        }
        std::thread::Builder::new().name(format!("pass0-{i}")).spawn(move || {
            tracing::info!("read-time TBC pass 0: locating the lines of {path}");
            // A panic would leave the stacked decode waiting on this input.
            let sys = if pal { rfsync::System::pal() } else { rfsync::System::ntsc() };
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rfsync::locate(&src, fs, &sys, &live, i, start)));
            live.finish(i, run.unwrap_or_else(|_| Err(anyhow::anyhow!("panicked"))));
        })?;
    }
    // `LD_PASS0_ONLY`: locate the lines of every input (see `LD_DUMP_PASS0`)
    // and stop, for tools that need the alignment between captures.
    if std::env::var_os("LD_PASS0_ONLY").is_some() {
        live.wait_done()?;
        std::process::exit(0);
    }
    let rf_out = rf_out.map(|p| stack::RfOut::create(p, fmts[0])).transpose()?;
    stack::VirtualSource::new(stacked, live, fs, pal, device == Device::Opencl, preset == Preset::Slow, stack_weight == StackWeight::Adaptive, xtalk, xtal, leak, rf_out)
}

/// `--tbc resample`: the one input's RF with the cancellations of `--tbc read`
/// (audio crosstalk, clock lines, chroma leak) but no time-base correction: the
/// stacking pipeline on a timeline that maps each sample to itself.
fn clean_source(
    input: &str,
    format: Option<reader::SampleFormat>,
    inputfreq: f64,
    pal: bool,
    device: Device,
    preset: Preset,
    stack_weight: StackWeight,
    xtalk: bool,
    xtal: bool,
    leak: bool,
) -> Result<stack::VirtualSource> {
    let fmt = format.map_or_else(|| reader::infer_format(input), Ok)?;
    let src = stack::StackInput::new(input, fmt)?;
    let len = src.len();
    // Measured a quarter in, where there is picture (read mode measures at the first line).
    let probe = (len / 4).min(len.saturating_sub(1 << 22)) as f64;
    let live = stack::Live::identity(input.to_string(), len, probe);
    tracing::info!("--tbc resample: cleaning the RF of {input} before the decoder resamples it");
    stack::VirtualSource::new(vec![src], live, inputfreq * 1e6, pal, device == Device::Opencl, preset == Preset::Slow, stack_weight == StackWeight::Adaptive, xtalk, xtal, leak, None)
}

/// The sample rate a Domesday Duplicator capture records in the `.yaml`
/// beside it (`x.ddd.s16` -> `x.ddd.yaml`), if there is one.
fn capture_rate_hz(path: &str) -> Option<f64> {
    let text = std::fs::read_to_string(std::path::Path::new(path).with_extension("yaml")).ok()?;
    text.lines().find_map(|l| l.trim().strip_prefix("\"sample_rate_hz\":")?.trim().parse().ok())
}

/// Samples of rewind retained below the decoder's earliest need. MTF
/// calibration rewinds `fdoffset` by up to ~1 field before re-decoding, and
/// the demod cache can miss blocks there, so the window must still hold that
/// data. For raw files a backward re-seek is free, but for `.flac`/`.ldf`
/// (streaming decoders) every backward seek restarts the decoder and discards
/// from byte 0, costing seconds each. Keeping this band in the window turns
/// redo windows into in-memory hits.
fn decode_rewind(spec: &DecoderSpec) -> u64 {
    // MTF/AGC redos rewind to the current field's start, which can sit far
    // back in the lead-in junk (skip chains of tens of fields). Python serves
    // these from its raw-block cache (~126M samples); we keep a generous
    // sample band below the decoder's floor so junk-era redos hit the window
    // instead of forcing a reader re-seek. Anything beyond the band still
    // falls back to a backward re-seek in `decode_all`.
    24 * spec.bytes_per_field() as u64 + 4 * spec.blocksize() as u64
}

/// Sliding-window helper shared by `decode_all` and `run_seek`: read the next
/// chunk from `reader` into `window` (advancing `base`/`read_pos`/`final_chunk`).
/// Consume one prefetched read and append its samples to the window.
fn refill_take(
    pf: &mut prefetch::PrefetchReader,
    window: &mut Vec<f32>,
    chunk: usize,
    read_pos: &mut u64,
    final_chunk: &mut bool,
    initial_base: u64,
) -> Result<()> {
    if *final_chunk {
        return Ok(());
    }
    let (buf, read) = pf.take()?;
    window.extend_from_slice(&buf[..read]);
    *read_pos += read as u64;
    if read < chunk {
        *final_chunk = true;
    }
    let _ = initial_base;
    Ok(())
}

/// Drop the head of the window so it starts at `keep`, re-seeking the reader if
/// the window was fully drained. The drop is logical: the head is recorded as
/// a skip offset and the buffer is only compacted (memmoved) when the dead
/// prefix has grown at least as large as the live tail, so a steady-state
/// field loop moves a small fraction of the ~8M-sample window per field
/// instead of the whole thing.
fn keep_window(
    reader: &mut prefetch::PrefetchReader,
    window: &mut Vec<f32>,
    keep: u64,
    base: &mut u64,
    read_pos: &mut u64,
    skip: &mut usize,
) -> Result<()> {
    if std::env::var_os("LD_TRACE_KEEP").is_some() {
        ld_decode::teeprintln!("KEEP keep={keep} base={} read_pos={} wlen={}", *base, *read_pos, window.len());
    }
    if keep > *read_pos {
        ld_decode::teeprintln!("KEEP RESEEK-FWD keep={keep} read_pos={}", *read_pos);
        reader.seek_samples(keep)?;
        *read_pos = keep;
        window.clear();
        *skip = 0;
    } else if keep > *base {
        *skip += (keep - *base) as usize;
    } else {
        // `keep <= base`: the decoder has not consumed anything below `base`
        // (the head is `consumed - margin - rewind_band`, and the rewind band
        // already covers any MTF-redo backward step), so everything it could
        // still need is already in the window at or above `base`. Do NOT
        // re-seek the reader backward here: for streamed `.flac`/`.ldf` input
        // a backward seek restarts the decoder and discards from byte 0
        // (seconds each), and it is never necessary because the rewind band
        // keeps the needed data in the window.
    }
    *base = keep.max(*base);
    // Amortized compaction: only memmove when the dead prefix has grown at
    // least as large as the live tail. Nothing above `base` is ever read
    // again, so whenever to compact is free to choose.
    //
    // The memmove volume per field is `A / f` where `A` is the per-field
    // advance (~666k samples) and `f` the fraction of the window the dead
    // prefix must reach before a drain: each drain moves the whole live tail,
    // and drains happen every `f * live / A` fields. The old `f = 0.2`
    // therefore memmoved ~3.3M samples (13 MB) per field, which is real wall
    // time (`refill_take` + this are the ~1 ms/field the loop spends outside
    // `Decoder::decode`). `f = 0.5` cuts that to ~1.3M samples (5 MB) at the
    // cost of holding the dead prefix up to one extra window length (~34 MB
    // of f32 here) — memory we have, unlike samples/s.
    if *skip > 0 && *skip >= window.len() - *skip {
        window.drain(..*skip);
        *skip = 0;
    }
    Ok(())
}

/// Decode the whole input serially over a sliding window of f32 samples.
/// Apply `--start n` (frames): set the decoder to roughseek frame n and move
/// the reader just before its read begin so `decode_all` samples forward from
/// there. Returns the block-aligned sample position the reader now sits at.
fn setup_start(
    reader: &mut DecodeReader,
    spec: &DecoderSpec,
    decoder: &mut Decoder,
    start_frame: u64,
) -> Result<u64> {
    // Reference: `ldd.roughseek(firstframe * 2)` -> fdoffset = frame*2 fields.
    decoder.rough_seek((start_frame as i64) * 2);
    let read_start = read_start_for(spec, decoder.position());
    reader.seek_samples(read_start)?;
    Ok(read_start)
}

fn decode_all(
    reader: &mut DecodeReader,
    writer: &mut async_writer::AsyncDecodeWriter,
    spec: Arc<DecoderSpec>,
    mut decoder: Decoder,
    max_frames: Option<u64>,
    initial_base: u64,
    seekable: bool,
) -> Result<bool> {
    // Overlap the blocking sample reads with the decode: wrap the reader in
    // the prefetch worker. All reads are served FIFO by one thread, so the
    // sample stream the decoder sees is identical to the synchronous path.
    let prefetch_reader = prefetch::spawn_prefetch(DecodeReader::new(std::mem::replace(
        &mut reader.source,
        Box::new(reader::NullSource),
    )))?;
    let mut pf = prefetch_reader;

    let chunk = spec.readlen() + 4 * spec.blocksize();
    let mut window: Vec<f32> = Vec::new();
    let mut read_buffer = vec![0.0f32; chunk];
    let mut base: u64 = initial_base;
    let mut read_pos: u64 = initial_base;
    let mut final_chunk = false;
    let blocksize = spec.blocksize() as u64;

    // Maximum number of fields to write (each frame is 2 fields).
    let max_fields = max_frames.map(|f| (f * 2) as usize);

    // Bound the retained window. `keep_window` trims to the decoder's
    // earliest need minus the rewind band, so the window must hold the band
    // PLUS the decoder's look-ahead (`readlen` + prefetch, ~119 demod blocks
    // ≈ 3.8M samples); otherwise the band alone exceeds the cap, refills
    // stop, the window end never advances, and the decode stalls on
    // NeedData forever (the read position must keep up with `consumed`).
    // For seekable raw input the band only needs to cover MTF/AGC redo
    // (~1-2 fields): a larger rewind falls back to the cheap in-file
    // RESEEK-BACK path. A smaller band shrinks the sliding window, which
    // keeps trim/refill memcpy traffic off the wall clock. Streamed FLAC/ldf
    // keeps the full 24-field band (a backward seek restarts the decoder).
    let rewind_band = if seekable {
        2 * spec.bytes_per_field() as u64 + 4 * spec.blocksize() as u64
    } else {
        decode_rewind(&spec)
    };
    let max_keep = rewind_band + spec.readlen() as u64 + 130 * spec.blocksize() as u64;

    let mut fields_written = 0usize;
    let mut last_consumed = 0u64;
    let mut stalled = false;
    // Logical head of the window: `window[skip..]` is the live data starting
    // at sample `base`. Trims only advance `skip`; the buffer is compacted
    // lazily in `keep_window` (amortized O(1) memmove per field).
    let mut skip: usize = 0;
    let t_start = std::time::Instant::now();
    loop {
        // Refill while the window is below the target so the read-ahead cannot
        // outrun the decoder's need by more than `max_keep` (previously the
        // head was drained past the decoder floor to bound the window, but
        // that forced a reader re-seek whenever MTF redo rewound slightly --
        // catastrophic for streamed `.flac` input). When the decoder stalled
        // (no fields, consumed frozen) it needs data beyond the cap -- a
        // NeedData the cap-sized window cannot serve -- so refill past the
        // cap until it makes progress.
        // Refill to the cap (the trim eats one chunk per iteration, so a
        // single refill per loop can never grow the window past the band;
        // loop until the cap is reached or input ends).
        // Live window length (excluding the compacted-away prefix).
        let live_len = window.len() - skip;
        while !final_chunk && (stalled || ((window.len() - skip) as u64) < (max_keep as u64)) {
            // Queue the read, then block on its data. The queue is two deep:
            // the reads issued here overlap with the decode+write below, so
            // the main thread's take() rarely waits on disk (the refills are
            // pure I/O and FIFO-ordered, so the sample stream is identical to
            // the synchronous path).
            while pf.outstanding_reads() < 2 {
                pf.prefetch(chunk);
            }
            refill_take(&mut pf, &mut window, chunk, &mut read_pos, &mut final_chunk, initial_base)?;
            // A stall is served one chunk past the cap, then the decoder runs
            // again (and the stall re-arms if that was not enough). Left set,
            // it kept this loop reading to the end of the input.
            stalled = false;
        }

        let t_d0 = std::time::Instant::now();
        let (consumed, fields) = decoder.decode(&window[skip..], base, final_chunk)?;
        if std::env::var_os("LD_TIMING").is_some() {
            ld_decode::teeprintln!("DEC us={} fields={} consumed={} wlen={}", t_d0.elapsed().as_micros(), fields.len(), consumed, live_len);
        }
        if std::env::var_os("LD_TRACE_KEEP").is_some() {
            ld_decode::teeprintln!("DEC consumed={consumed} fields={} base={} wlen={}", fields.len(), base, live_len);
        }
        // A NeedData below the retained window (MTF/AGC redo rewound further
        // back than the rewind band; python's 40M-sample reader always serves
        // these from memory) can never be satisfied by refilling, which only
        // appends. Re-seek the reader backward to just before the needed
        // block: a plain file seek for raw captures, a decoder restart for
        // streamed input (rare, and correct).
        if !final_chunk && fields.is_empty() && consumed < base {
            let new_base = consumed
                .saturating_sub(2 * blocksize)
                .div_euclid(blocksize)
                * blocksize;
            if std::env::var_os("LD_TRACE_KEEP").is_some() {
                ld_decode::teeprintln!("KEEP RESEEK-BACK need={consumed} base={base} -> {new_base}");
            }
            pf.seek_samples(new_base)?;
            window.clear();
            skip = 0;
            base = new_base;
            read_pos = new_base;
            stalled = false;
            last_consumed = consumed;
            continue;
        }
        let metadata = decoder.metadata();
        let t_w0 = std::time::Instant::now();
        for field in &fields {
            writer.write_writeable(field.clone(), metadata.as_ref())?;
        }
        if std::env::var_os("LD_TIMING").is_some() {
            ld_decode::teeprintln!("WRITE fields={} us={}", fields.len(), t_w0.elapsed().as_micros());
        }
        fields_written += fields.len();
        if decoder.lead_out() {
            // Python's main.py stops right after the lead-out frame's second
            // field is written (`ldd.leadOut`), decoding nothing further.
            tracing::info!("Stopping at the lead-out: two lead-out codes in the frame just written (field {fields_written}, sample {consumed}); the capture goes on from there but Python stops here too.");
            break;
        }
        if std::env::var_os("LD_PROG").is_some() && fields_written % 100 == 0 {
            ld_decode::teeprintln!("PROG fields={} wall={:.1}s u64={} wlen={}", fields_written, t_start.elapsed().as_secs_f64(), consumed, live_len);
        }
        if max_fields.is_some_and(|m| fields_written >= m) {
            break;
        }

        if final_chunk {
            // Drain the rest of the window: each decode() call produces at
            // most one field, so keep calling it until it reports EOF (no
            // fields produced and the read position stops advancing).
            loop {
                let (consumed, fields) = decoder.decode(&window[skip..], base, true)?;
                let metadata = decoder.metadata();
                for field in &fields {
                    writer.write_writeable(field.clone(), metadata.as_ref())?;
                }
                fields_written += fields.len();
                if decoder.lead_out() {
                    break;
                }
                if max_fields.is_some_and(|m| fields_written >= m) {
                    break;
                }
                if fields.is_empty() && consumed == last_consumed {
                    break;
                }
                last_consumed = consumed;
                if consumed >= read_pos {
                    break;
                }
            }
            break;
        }
        // The decoder reads whole demod blocks starting at a block-aligned
        // position just before `consumed - blockcut` (its read begin is
        // aligned to `blocklen` and then floored to the demod `blocksize`), so
        // keep an extra `blocklen` of margin below that in the window so the
        // next decode call sees every block it needs. Retain a rewind band
        // below the floor too (see `decode_rewind`) so MTF redo never forces
        // a backward reader re-seek.
        let keep_from = consumed
            .saturating_sub(spec.blockcut() as u64 + BLOCKSIZE as u64)
            .div_euclid(blocksize)
            * blocksize;
        let head = keep_from
            .saturating_sub(rewind_band)
            .div_euclid(blocksize)
            * blocksize;
        keep_window(&mut pf, &mut window, head, &mut base, &mut read_pos, &mut skip)?;
        stalled = fields.is_empty() && consumed == last_consumed;
        last_consumed = consumed;
    }

    if fields_written != 0 {
        tracing::info!("Completed: saving JSON and exiting.");
    } else {
        tracing::info!("Completed without handling any fields.");
    }

    let metadata = decoder.metadata();
    let wrote_fields = metadata.is_some();
    writer.close(metadata)?;
    Ok(wrote_fields)
}

/// One `seek_getframenr` scan result.
struct SeekHit {
    /// VBI frame number read at the scan position.
    frame: i64,
    /// `readloc` of the field that completed the frame code (the reference's
    /// `f.readloc`).
    readloc: u64,
    /// Start field the scan really began at: the requested one, or 0 if a
    /// dead location made it fall back to the start of the file.
    startfield: i64,
}

/// Sample position the reader must start at to feed a decoder sitting at
/// `position`: behind its read begin by the block cut plus two demod blocks,
/// floored onto the demod (`blocksize`) grid. Shared by `--start` and the
/// post-seek setup so both build the same sliding window.
fn read_start_for(spec: &DecoderSpec, position: u64) -> u64 {
    let blocksize = spec.blocksize() as u64;
    let start = (position as i64 - (spec.blockcut() as i64 + 2 * blocksize as i64)).max(0) as u64;
    start.div_euclid(blocksize) * blocksize
}

/// Port of `seek_getframenr`: from `startfield`, decode up to ten fields over a
/// sliding read window and return the first VBI frame number seen. A `None`
/// scan means no readable frame code there; like the reference, a non-zero
/// start location falls back to the start of the file once before giving up.
fn seek_getframenr(
    reader: &mut DecodeReader,
    spec: &DecoderSpec,
    decoder: &mut Decoder,
    startfield: i64,
) -> Result<Option<SeekHit>> {
    let mut startfield = startfield;
    let chunk = spec.readlen() + 4 * spec.blocksize();
    // The window must cover the decoder's whole look-ahead: its read length,
    // the DemodCache prefetch range (~88 blocks: four fields), and a rewind
    // band. A smaller window makes every call return NeedData without decoding
    // anything, which is what used to make `--seek` fail on every input.
    let max_keep = decode_rewind(spec) + spec.readlen() as u64 + 130 * spec.blocksize() as u64;

    let mut window: Vec<f32> = Vec::new();
    let mut read_buffer = vec![0.0f32; chunk];

    decoder.rough_seek(startfield);
    let mut base = read_start_for(spec, decoder.position());
    reader.seek_samples(base)?;
    let mut read_pos = base;
    let mut need_end = base + max_keep;
    let mut final_chunk = false;
    let mut fields_seen = 0usize;

    loop {
        while !final_chunk && read_pos < need_end {
            let read = reader.read(&mut read_buffer)?;
            window.extend_from_slice(&read_buffer[..read]);
            read_pos += read as u64;
            if read < chunk {
                final_chunk = true;
            }
        }

        let scanned = decoder.scan_field(&window, base, final_chunk)?;
        if std::env::var_os("LD_TRACE_SEEK").is_some() {
            let what = match &scanned {
                ScannedField::NeedData(n) => format!("need={n}"),
                ScannedField::Eof => "eof".to_string(),
                ScannedField::Field { valid, readloc, frame_number } => format!(
                    "valid={valid} readloc={readloc} fnr={frame_number:?}"
                ),
            };
            ld_decode::teeprintln!(
                "SEEK {what} pos={} base={base} read_pos={read_pos} final={final_chunk} seen={fields_seen}",
                decoder.position()
            );
        }

        match scanned {
            ScannedField::Field { frame_number: Some(frame), readloc, .. } => {
                return Ok(Some(SeekHit { frame, readloc, startfield }));
            }
            ScannedField::Field { .. } => {
                // The reference scans ten fields per attempt and no more.
                fields_seen += 1;
                if fields_seen >= 10 {
                    return Ok(None);
                }
                need_end = decoder.position().saturating_add(max_keep);
            }
            ScannedField::NeedData(needed) => {
                if needed < base {
                    // A position behind the window: only reachable if a scan
                    // ever stepped backwards, but keep it correct and cheap.
                    base = read_start_for(spec, needed);
                    reader.seek_samples(base)?;
                    window.clear();
                    read_pos = base;
                    need_end = base + max_keep;
                    final_chunk = false;
                } else if final_chunk {
                    // Nothing more to read: `decodefield` would return None.
                    if startfield != 0 {
                        startfield = 0;
                        decoder.rough_seek(0);
                        base = read_start_for(spec, 0);
                        reader.seek_samples(base)?;
                        window.clear();
                        read_pos = base;
                        need_end = base + max_keep;
                        final_chunk = false;
                        continue;
                    }
                    return Ok(None);
                } else {
                    need_end = needed.saturating_add(max_keep).max(read_pos);
                }
            }
            ScannedField::Eof => {
                if startfield != 0 {
                    // `seek_getframenr` retries a dead location at the start of
                    // the file once, continuing the same ten-field budget.
                    startfield = 0;
                    decoder.rough_seek(0);
                    base = read_start_for(spec, 0);
                    reader.seek_samples(base)?;
                    window.clear();
                    read_pos = base;
                    need_end = base + max_keep;
                    final_chunk = false;
                    continue;
                }
                return Ok(None);
            }
        }
    }
}

/// Locate the disc frame `target` using VBI frame codes, mirroring ld-decode's
/// `seek` / `seek_getframenr`. On success the decoder is left positioned at the
/// start of the target frame (and true is returned); a false return means the
/// frame could not be found (e.g. the disc has no frame codes).
///
/// The scan starts at the decoder's current position, which the caller sets to
/// `roughseek(startframe * 2)` as the reference's `main.py` does.
fn run_seek(
    reader: &mut DecodeReader,
    spec: &DecoderSpec,
    decoder: &mut Decoder,
    target: i64,
) -> Result<bool> {
    let mut startfield = decoder.field_index();

    for _retry in 0..3 {
        let Some(hit) = seek_getframenr(reader, spec, decoder, startfield)? else {
            // The reference's `seek` returns as soon as a scan finds no frame
            // code (it does not retry a dead location).
            return Ok(false);
        };

        if hit.frame == target {
            // Reference: `cur = int(readloc / bytes_per_field)` then
            // `roughseek(cur)`, i.e. the found field's own location, not the
            // decoder's position after it.
            let cur = (hit.readloc / spec.bytes_per_field() as u64) as i64;
            decoder.rough_seek(cur);
            tracing::info!("Finished seeking, starting at frame {}", hit.frame);
            return Ok(true);
        }

        // Home in: two fields per frame. The reference advances from the start
        // field the scan was given (not the matched field): `curfield +=
        // ((target - fnr) * 2) - 1`.
        startfield = (hit.startfield + (target - hit.frame) * 2 - 1).max(0);
    }

    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Short flags follow the reference exactly: `-j` is `--NTSCJ` (a plain
    /// flag, no value) and `-t` is `--threads`. `-j 4` must therefore fail the
    /// way the reference's argparse fails it, instead of silently taking 4 as a
    /// thread count.
    #[test]
    fn ntscj_and_threads_short_flags_match_the_reference() {
        for flag in ["--NTSCJ", "--ntscj", "--ntsc-j"] {
            let args = Args::parse_from(["ld-decode", "in.s16", "out", flag]);
            assert!(args.ntscj, "{flag} should set ntscj");
        }
        assert!(Args::parse_from(["ld-decode", "in.s16", "out", "-j"]).ntscj);
        assert!(!Args::parse_from(["ld-decode", "in.s16", "out"]).ntscj);

        let short = Args::parse_from(["ld-decode", "in.s16", "out", "-t", "4"]);
        assert_eq!(short.threads, 4);
        assert!(!short.ntscj);
        assert!(Args::try_parse_from(["ld-decode", "in.s16", "out", "-j", "4"]).is_err());
    }
}

/// Where a stacked decode starts reading (`stack::pass0_starts`): the frame
/// `--seek` asks for, or the primary's sample where `-s` puts the decoder
/// (`-s` counts frames, as the decoder's rough seek does). Nothing for a
/// decode from the start.
fn stack_seek(args: &Args, fs: f64) -> Option<stack::StackSeek> {
    if let Some(frame) = args.seek {
        return Some(stack::StackSeek::Frame(frame));
    }
    if args.start > 0 {
        let fps = if args.pal { 25.0 } else { 30000.0 / 1001.0 };
        let per_field = (fs / (fps * 2.0)) as u64 + 1;
        return Some(stack::StackSeek::Sample(args.start * 2 * per_field));
    }
    None
}
