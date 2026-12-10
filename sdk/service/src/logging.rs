//! The one logging convention of every `hlse` process: process-wide tracing configuration and
//! compact terminal log formatting.
//!
//! Every command calls [`init`] once with its process label and its [`Levels`], before it starts
//! threads or a Tokio runtime (a deployment's server after it detached). Each event is written as
//! one line of the form `(<process> pid=<pid>) <LEVEL> <MM-DD HH:MM:SS> [<file>:<line>]
//! <fields>`, where the process is the label (`Daemon` for `hlse serve`, `Engine` for an
//! engine process, `StorageServer` and the Storage Server's helpers for a
//! deployment's servers), with the active spans, if any, written as `outer{..}:inner{..}: ` before the fields.
//!
//! The levels are tracing's (`off`, `error`, `warn`, `info`, `debug`, `trace`) and come from the
//! command line alone: `--log-level` for every target, and the level a module states for the
//! targets it owns (the daemon's connection layer takes `--log-level-connections`). The
//! environment states none. A child process of the same deployment is given its parent's level
//! on its own command line ([`arguments`]).
//!
//! The daemon and the engine log to stdout. A deployment's server, whose standard error is the
//! log beside its socket, logs to stderr ([`Output`]). A line is written by a thread of its own
//! (`NonBlocking`): the output may be a file of a network file system, which several processes
//! append to and whose write can stall for seconds, and the threads that log include the ones a
//! step waits for (a scheduler's, the engine's control thread), which therefore never wait for
//! the output. ANSI colors follow the `fmt` layer's default: they are on unless
//! `NO_COLOR` is set to a non-empty value, with no terminal detection, so redirected output also
//! carries escape sequences.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};
use std::{fmt, io, process};

use time::UtcOffset;
use time::macros::format_description;
use tracing::level_filters::LevelFilter;
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::Layer as _;
use tracing_subscriber::filter::Targets;
use tracing_subscriber::fmt::format::{FormatEvent, FormatFields, Writer};
use tracing_subscriber::fmt::time::FormatTime;
use tracing_subscriber::fmt::writer::BoxMakeWriter;
use tracing_subscriber::fmt::{FmtContext, FormattedFields};
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::util::SubscriberInitExt as _;

const CYAN: &str = "\x1b[0;36m";
const GREY: &str = "\x1b[90m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const WHITE: &str = "\x1b[37m";
const RESET: &str = "\x1b[0m";
const LOCAL_TIME_FORMAT: &[time::format_description::FormatItem<'static>] =
    format_description!("[month]-[day] [hour]:[minute]:[second]");

/// The level of every target when a process's command line states none.
pub const DEFAULT_LEVEL: LevelFilter = LevelFilter::INFO;

/// Where a process's log lines are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// Standard output: the log every process of a deployment shares.
    Stdout,
    /// Standard error, for a command whose standard output is its result.
    Stderr,
}

/// A process's log levels: one for every target, and one for each set of targets a module owns
/// and the command line names (the daemon's connection layer, `--log-level-connections`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Levels {
    /// The level of every target that no entry of `targets` names.
    pub default: LevelFilter,
    /// Target prefixes and their levels, as tracing matches a target (`hyper` covers
    /// `hyper::proto::h1`), overriding `default`.
    pub targets: Vec<(&'static str, LevelFilter)>,
}

impl Levels {
    /// Every target at `default`, or at [`DEFAULT_LEVEL`] when the command line states none.
    pub fn new(default: Option<LevelFilter>) -> Self {
        Self {
            default: default.unwrap_or(DEFAULT_LEVEL),
            targets: Vec::new(),
        }
    }

    /// These levels with every target of `targets` at `level`; unchanged when no level is
    /// stated for them.
    pub fn with(mut self, targets: &[&'static str], level: Option<LevelFilter>) -> Self {
        if let Some(level) = level {
            self.targets
                .extend(targets.iter().map(|target| (*target, level)));
        }
        self
    }

    /// The command-line arguments that give a child process the level of every target
    /// (`--log-level`, in tracing's lowercase name). Target levels stay with the process whose
    /// module owns the targets.
    pub fn arguments(&self) -> Vec<String> {
        vec![
            "--log-level".to_owned(),
            self.default.to_string().to_ascii_lowercase(),
        ]
    }

    /// The tracing filter these levels select.
    fn filter(&self) -> Targets {
        Targets::new()
            .with_default(self.default)
            .with_targets(self.targets.iter().copied())
    }
}

/// The levels [`init`] installed: this process's one log configuration.
static INSTALLED: OnceLock<Levels> = OnceLock::new();

/// Installs the process-wide tracing subscriber with `levels`, writing to `output`, keeps
/// `levels` as the process's configuration ([`arguments`]), and reports every later panic of the
/// process as an error event of that log (`report_panics`).
///
/// Installation failure, for example because a global subscriber is already set, is reported on
/// stderr and is not fatal; panics then keep the default report on stderr.
pub fn init(process: &str, levels: &Levels, output: Output) {
    let formatter = HlseEventFormatter::new(process);
    let writer = match NonBlocking::start(output) {
        Some(lines) => BoxMakeWriter::new(move || Line::of(lines)),
        // A process that cannot start the writer's thread writes each line itself.
        None => match output {
            Output::Stdout => BoxMakeWriter::new(std::io::stdout),
            Output::Stderr => BoxMakeWriter::new(std::io::stderr),
        },
    };

    if let Err(err) = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .event_format(formatter)
                .with_writer(writer)
                .with_filter(levels.filter()),
        )
        .try_init()
    {
        // The tracing subscriber itself failed to install, so we cannot log
        // through `tracing`. Surface the failure directly on stderr rather than
        // swallowing it, since it means subsequent log output may be missing.
        eprintln!("failed to install tracing subscriber: {err}");
        return;
    }
    let _ = INSTALLED.set(levels.clone());
    report_panics();
}

/// Replaces the default panic report with an error event of the process's log, which carries
/// the panic's message and location, the thread and, when `RUST_BACKTRACE` asks for one, the
/// backtrace.
///
/// The log is where a process's output goes whichever process holds its standard error: a
/// supervised process's standard error may be the pipe of a supervisor that is gone (a hot
/// restart's successor adopts its processes without that pipe), so the default report on
/// standard error alone could be lost.
fn report_panics() {
    std::panic::set_hook(Box::new(|panic| {
        let thread = std::thread::current();
        let backtrace = std::backtrace::Backtrace::capture();
        let backtrace = match backtrace.status() {
            std::backtrace::BacktraceStatus::Captured => format!("\n{backtrace}"),
            _ => String::new(),
        };
        tracing::error!(
            thread = thread.name().unwrap_or("<unnamed>"),
            "the process {panic}{backtrace}"
        );
        // The report is written before the process aborts or unwinds out of its thread.
        flush();
    }));
}

/// The lines a process's log holds at most before they are written: a burst of this many lines
/// waits for the output, a longer one loses its latest lines, which the log states.
const LINES: usize = 1 << 16;

/// How long [`flush`] waits for the lines before them to be written.
const FLUSH: Duration = Duration::from_secs(2);

/// The process's log writer: the lines its threads logged, written in order by a thread of its
/// own (the non-blocking writer of `tracing-appender`'s design), so a thread that logs never
/// waits for the output. A line that finds the writer [`LINES`] lines behind is dropped and
/// counted, and the count is written once the writer catches up.
struct NonBlocking {
    lines: SyncSender<Vec<u8>>,
    /// Lines sent and not yet written, guarded so [`flush`] blocks on [`Self::flushed`] instead
    /// of polling with sleeps.
    pending: Mutex<u64>,
    /// Notified whenever [`Self::pending`] drops to zero.
    flushed: Condvar,
    /// Lines dropped since the last count was written.
    dropped: AtomicU64,
}

/// The process's writer, once [`init`] started it.
static WRITER: OnceLock<NonBlocking> = OnceLock::new();

impl NonBlocking {
    /// Starts the process's writer to `output`; `None` when its thread does not start.
    fn start(output: Output) -> Option<&'static Self> {
        let (writer, received) = Self::new(LINES);
        let writer = WRITER.get_or_init(|| writer);
        std::thread::Builder::new()
            .name("log-writer".to_owned())
            .spawn(move || match output {
                Output::Stdout => writer.write(&received, io::stdout()),
                Output::Stderr => writer.write(&received, io::stderr()),
            })
            .ok()?;
        // SAFETY: `atexit` registers a function of no arguments that the C library calls once as
        // the process exits; `flush_at_exit` only waits for the writer's thread, which keeps
        // running until the process ends.
        unsafe {
            libc::atexit(flush_at_exit);
        }
        Some(writer)
    }

    /// A writer that holds `capacity` lines before it drops them, and what it reads them from.
    fn new(capacity: usize) -> (Self, Receiver<Vec<u8>>) {
        let (lines, received) = std::sync::mpsc::sync_channel(capacity);
        let writer = Self {
            lines,
            pending: Mutex::new(0),
            flushed: Condvar::new(),
            dropped: AtomicU64::new(0),
        };
        (writer, received)
    }

    fn decrement_pending(&self) {
        let mut guard = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = guard.saturating_sub(1);
        if *guard == 0 {
            self.flushed.notify_all();
        }
    }

    /// Writes every line `received` carries to `out`, each whole, until no sender is left.
    fn write(&self, received: &Receiver<Vec<u8>>, mut out: impl io::Write) {
        for line in received {
            // A line the output refuses is lost with the output; nothing else can carry it.
            let _ = out.write_all(&line);
            let dropped = self.dropped.swap(0, Ordering::Relaxed);
            if dropped > 0 {
                let _ = writeln!(
                    out,
                    "(log pid={}) {dropped} lines were dropped while the log's output stalled",
                    process::id()
                );
            }
            self.decrement_pending();
        }
    }

    /// Hands `line` to the writer, or drops and counts it when the writer is [`LINES`] behind.
    fn send(&self, line: Vec<u8>) {
        {
            let mut guard = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = guard.saturating_add(1);
        }
        match self.lines.try_send(line) {
            Ok(()) => {}
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                self.decrement_pending();
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// One line of the log as `tracing` formats it, handed to the writer when it ends
/// ([`NonBlocking::send`]).
struct Line {
    writer: &'static NonBlocking,
    bytes: Vec<u8>,
}

impl Line {
    fn of(writer: &'static NonBlocking) -> Self {
        Self {
            writer,
            bytes: Vec::with_capacity(256),
        }
    }
}

impl io::Write for Line {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        if !self.bytes.is_empty() {
            self.writer.send(std::mem::take(&mut self.bytes));
        }
    }
}

/// [`flush`], as the C library calls it when the process exits (`exit`, `std::process::exit`).
extern "C" fn flush_at_exit() {
    flush();
}

/// Waits, at most `FLUSH`, until every line logged before is written: what a process that is
/// about to end calls, so its last lines (a panic's report, why it exits) reach the output.
pub fn flush() {
    let Some(writer) = WRITER.get() else {
        return;
    };
    let deadline = Instant::now() + FLUSH;
    let mut guard = writer
        .pending
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    while *guard > 0 {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let (next, timed_out) = writer
            .flushed
            .wait_timeout(guard, remaining)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard = next;
        if timed_out.timed_out() {
            break;
        }
    }
}

/// The command-line arguments that give a child process of this one, such as an engine process
/// its daemon starts, this process's level of every target (`--log-level`); none before
/// [`init`]. Target levels stay with the process whose module owns the targets.
pub fn arguments() -> Vec<String> {
    INSTALLED.get().map(Levels::arguments).unwrap_or_default()
}

/// Logs that the phase `phase` of an update, begun at `began`, ended now: its wall time in
/// milliseconds (`ms`) and its end on the host's `CLOCK_REALTIME` in milliseconds since the Unix
/// epoch (`ended_ms`), so the phases the daemon and every engine of a node log line up on one
/// clock beside the clients' token arrivals. The event observes the work; nothing reads it back.
pub fn phase(phase: &str, began: std::time::Instant) {
    let ms = began.elapsed().as_secs_f64() * 1e3;
    let ended_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |since| since.as_secs_f64() * 1e3);
    tracing::info!(phase, ms, ended_ms, "an update's phase ended");
}

/// Runs `work` and logs its wall time as the update phase `phase` ([`phase`]).
pub fn timed<T>(name: &str, work: impl FnOnce() -> T) -> T {
    let began = std::time::Instant::now();
    let done = work();
    phase(name, began);
    done
}

#[derive(Debug, Clone, Copy)]
struct HlseLocalTimer {
    local_offset: UtcOffset,
}

impl Default for HlseLocalTimer {
    /// Captures the local UTC offset once, falling back to UTC when it cannot
    /// be determined. The timer keeps this offset, so a later offset change
    /// such as a DST transition is not reflected in timestamps.
    fn default() -> Self {
        let local_offset = UtcOffset::current_local_offset().unwrap_or(UtcOffset::UTC);
        Self { local_offset }
    }
}

impl FormatTime for HlseLocalTimer {
    /// Writes the current time in the captured local offset as
    /// `MM-DD HH:MM:SS`.
    fn format_time(&self, w: &mut Writer<'_>) -> fmt::Result {
        let now = time::OffsetDateTime::now_utc().to_offset(self.local_offset);
        let formatted = now.format(LOCAL_TIME_FORMAT).map_err(|_| fmt::Error)?;
        w.write_str(&formatted)
    }
}

#[derive(Debug, Clone)]
struct HlseEventFormatter {
    prefix: String,
    timer: HlseLocalTimer,
}

impl HlseEventFormatter {
    /// Creates the formatter of `label`'s process, fixing the process prefix
    /// and the timer's local offset at construction.
    fn new(label: &str) -> Self {
        Self {
            prefix: format!("({label} pid={})", process::id()),
            timer: HlseLocalTimer::default(),
        }
    }

    /// Writes the process prefix.
    fn write_process_prefix(&self, writer: &mut Writer<'_>, ansi: bool) -> fmt::Result {
        write_colored(writer, ansi, Some(CYAN), &self.prefix)?;
        writer.write_char(' ')
    }

    /// Writes tracing's name of the level, colored when `ansi` is set.
    fn write_level(&self, writer: &mut Writer<'_>, level: &Level, ansi: bool) -> fmt::Result {
        let (text, color) = match *level {
            Level::TRACE => ("TRACE", WHITE),
            Level::DEBUG => ("DEBUG", WHITE),
            Level::INFO => ("INFO", GREEN),
            Level::WARN => ("WARN", YELLOW),
            Level::ERROR => ("ERROR", RED),
        };
        write_colored(writer, ansi, Some(color), text)
    }

    /// Writes the event timestamp, or `<unknown time>` when it cannot be
    /// formatted.
    fn write_timestamp(&self, writer: &mut Writer<'_>, ansi: bool) -> fmt::Result {
        if ansi {
            writer.write_str(GREY)?;
        }
        if self.timer.format_time(writer).is_err() {
            writer.write_str("<unknown time>")?;
        }
        if ansi {
            writer.write_str(RESET)?;
        }
        Ok(())
    }

    /// Writes the source location when event metadata provides one: the path
    /// shortened by `shorten_file_path` unless `full_path` is set.
    fn write_location(
        &self,
        writer: &mut Writer<'_>,
        file: Option<&str>,
        line: Option<u32>,
        full_path: bool,
        ansi: bool,
    ) -> fmt::Result {
        let Some(file) = file else {
            return Ok(());
        };
        let file = if full_path {
            file
        } else {
            shorten_file_path(file)
        };
        if ansi {
            writer.write_str(GREY)?;
        }
        match line {
            Some(line) => write!(writer, "[{file}:{line}]")?,
            None => write!(writer, "[{file}]")?,
        }
        if ansi {
            writer.write_str(RESET)?;
        }
        Ok(())
    }

    /// Writes the active span hierarchy, root first, as
    /// `outer{fields}:inner{fields}: `, writing a span without formatted
    /// fields by name alone; writes nothing outside any span.
    fn write_scope<S, N>(&self, ctx: &FmtContext<'_, S, N>, writer: &mut Writer<'_>) -> fmt::Result
    where
        S: Subscriber + for<'lookup> LookupSpan<'lookup>,
        N: for<'writer> FormatFields<'writer> + 'static,
    {
        let Some(scope) = ctx.event_scope() else {
            return Ok(());
        };

        let mut seen = false;
        for span in scope.from_root() {
            if seen {
                writer.write_str(":")?;
            }
            seen = true;
            writer.write_str(span.metadata().name())?;

            let ext = span.extensions();
            if let Some(fields) = ext.get::<FormattedFields<N>>()
                && !fields.is_empty()
            {
                write!(writer, "{{{fields}}}")?;
            }
        }

        if seen {
            writer.write_str(": ")?;
        }

        Ok(())
    }
}

impl<S, N> FormatEvent<S, N> for HlseEventFormatter
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
    N: for<'writer> FormatFields<'writer> + 'static,
{
    /// Formats one tracing event with process, level, time, scope, and source context.
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let meta = event.metadata();
        let ansi = writer.has_ansi_escapes();

        self.write_process_prefix(&mut writer, ansi)?;
        self.write_level(&mut writer, meta.level(), ansi)?;
        writer.write_char(' ')?;
        self.write_timestamp(&mut writer, ansi)?;
        writer.write_char(' ')?;

        // Use the full file path only when DEBUG (or more verbose) is enabled
        // for any target, independent of this event's level. Filenames alone
        // are often ambiguous, but full paths are too noisy for INFO-level
        // output.
        let full_path = LevelFilter::current() >= LevelFilter::DEBUG;
        self.write_location(&mut writer, meta.file(), meta.line(), full_path, ansi)?;
        writer.write_char(' ')?;
        self.write_scope(ctx, &mut writer)?;
        ctx.format_fields(writer.by_ref(), event)?;
        writer.write_char('\n')
    }
}

/// Shortens a source file path for log output while preserving enough context
/// for common Rust entrypoint and module filenames.
///
/// - For `mod.rs`, keep the parent directory as `parent/mod.rs`.
/// - For `src/lib.rs` and `src/main.rs`, keep one additional directory as `crate/src/lib.rs` or
///   `crate/src/main.rs` when available.
/// - Other files are displayed as just the basename.
fn shorten_file_path(file: &str) -> &str {
    let mut parts = file.rsplit('/');
    let name = parts.next().unwrap_or(file);
    let parent = parts.next();
    let grandparent = parts.next();

    let Some(parent) = parent else {
        return file;
    };

    if name == "mod.rs" {
        return &file[file.len() - parent.len() - 1 - name.len()..];
    }

    if !matches!(name, "lib.rs" | "main.rs") || parent != "src" {
        return name;
    }
    let Some(grandparent) = grandparent else {
        return file;
    };

    &file[file.len() - grandparent.len() - 1 - parent.len() - 1 - name.len()..]
}

/// Writes text with the requested ANSI style when color is enabled.
fn write_colored(
    writer: &mut Writer<'_>,
    ansi: bool,
    color: Option<&str>,
    text: &str,
) -> fmt::Result {
    if ansi {
        if let Some(color) = color {
            writer.write_str(color)?;
        }
        writer.write_str(text)?;
        if color.is_some() {
            writer.write_str(RESET)?;
        }
        return Ok(());
    }

    writer.write_str(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A level stated for a module's targets holds for those targets and their submodules, and
    /// every other target keeps the default; an unstated one changes nothing.
    #[test]
    fn target_levels_override_the_default_for_their_targets_alone() {
        let filter = Levels::new(Some(LevelFilter::ERROR))
            .with(&["hyper", "axum"], Some(LevelFilter::DEBUG))
            .with(&["reqwest"], None)
            .filter();

        assert!(filter.would_enable("hyper::proto::h1", &Level::DEBUG));
        assert!(filter.would_enable("axum", &Level::DEBUG));
        assert!(!filter.would_enable("reqwest", &Level::WARN));
        assert!(filter.would_enable("daemon::leader", &Level::ERROR));
        assert!(!filter.would_enable("daemon::leader", &Level::WARN));
    }

    /// A process whose command line states no level logs at INFO.
    #[test]
    fn an_unstated_level_is_info() {
        let filter = Levels::new(None).filter();

        assert!(filter.would_enable("engine", &Level::INFO));
        assert!(!filter.would_enable("engine", &Level::DEBUG));
    }

    #[test]
    fn location_path_uses_filename_for_non_ambiguous_files() {
        assert_eq!(shorten_file_path("src/cmd/src/logging.rs"), "logging.rs");
        assert_eq!(shorten_file_path("src/chat/lib.rs"), "lib.rs");
        assert_eq!(shorten_file_path("src/chat/main.rs"), "main.rs");
        assert_eq!(shorten_file_path("src/chat/src/xmod.rs"), "xmod.rs");
    }

    #[test]
    fn location_path_keeps_more_context_for_common_entrypoint_filenames() {
        assert_eq!(shorten_file_path("src/lib.rs"), "src/lib.rs");
        assert_eq!(shorten_file_path("src/chat/src/lib.rs"), "chat/src/lib.rs");
        assert_eq!(shorten_file_path("src/cmd/src/main.rs"), "cmd/src/main.rs");
        assert_eq!(shorten_file_path("mod.rs"), "mod.rs");
        assert_eq!(shorten_file_path("src/chat/src/tool/mod.rs"), "tool/mod.rs");
    }
}

#[cfg(test)]
mod writer_tests {
    use super::*;

    /// The writer writes the lines its threads hand it in order, each whole; a line that finds
    /// it full is dropped rather than waited for, and the log states how many were.
    #[test]
    fn lines_are_written_in_order_and_a_full_writer_drops_and_counts() {
        let (writer, received) = NonBlocking::new(2);
        for text in ["one\n", "two\n", "three\n"] {
            writer.send(text.as_bytes().to_vec());
        }
        // The writer reads until no sender is left: the queued lines, then the end.
        let NonBlocking {
            lines,
            pending,
            flushed,
            dropped,
        } = writer;
        drop(lines);
        let writer = NonBlocking {
            lines: std::sync::mpsc::sync_channel(0).0,
            pending,
            flushed,
            dropped,
        };
        let mut written = Vec::new();
        writer.write(&received, &mut written);
        let text = String::from_utf8(written).unwrap();
        let (one, two) = (text.find("one\n").unwrap(), text.find("two\n").unwrap());
        assert!(one < two, "{text}");
        assert!(text.contains("1 lines were dropped"), "{text}");
        assert!(!text.contains("three"), "{text}");
        assert_eq!(*crate::lock(&writer.pending), 0);
    }
}
