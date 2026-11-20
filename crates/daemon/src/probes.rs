//! The daemon's probes (`specs/design.md` §9): the probes of the functions the state-holding
//! process calls, which run in the daemon.
//!
//! The daemon holds one probe runtime ([`registry::Runtime`]) on a thread of its own: the
//! built-in request probes (`request-probes`) and the probes of the deployment's module, attached
//! to the functions of the interfaces the daemon calls (`Handler::*`, `Processor::*`,
//! `Controller::*`). The request path records each call of an attached function as a [`Closed`]
//! where it returns and hands it to that thread ([`Probes::close`]), so no response waits for a
//! probe; the metrics the probes write become the deployment's time series in the observation
//! store, under the revision that serves ([`Recorder::samples`]).
//!
//! `Handler::respond` is the base's write of a request's output: one span for every update of
//! tokens, which holds them (`span.tokens()`), and one when the request ends, with nothing
//! pending. Its request's record states what the daemon holds of it: its arrival, its admission,
//! its last write before this one, its prompt's and its generated tokens.
//!
//! A change of the deployment's module loads the runtime again from the converged package
//! ([`Probes::load`]): a probe attached by the command is attached while it serves.

use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwap;
use registry::{Budget, Closed, Runtime};
use tracing::{info, warn};
use uniserve::probe::Function;

use crate::observation::record::Recorder;
use crate::observation::{Instrument, Labels, Stats, Window};

/// The built-in packages of the daemon's probe runtime.
const BUILTINS: &[registry::Builtin] = &[request_probes::register];

/// The most spans waiting for the probe thread: a probe slower than the requests it observes
/// drops the spans beyond, which the log counts, and never slows a response.
const QUEUE: usize = 1 << 16;

/// The function of the base's write of a request's output.
pub(crate) const RESPOND: &str = "Handler::respond";

enum Message {
    /// The deployment's package: the runtime is loaded again from it.
    Load(Option<proto::config::Package>),
    Close(Box<Closed>),
}

/// The daemon's probe runtime: its thread's queue and what its probes attached to.
pub(crate) struct Probes {
    sender: Mutex<SyncSender<Message>>,
    attached: Arc<ArcSwap<registry::Probes>>,
}

impl Probes {
    /// Starts the probe thread, the built-in probes attached, writing what they measure through
    /// `recorder` and reading the series of `stats`.
    pub(crate) fn start(recorder: Recorder, stats: Stats) -> Self {
        let (sender, receiver) = std::sync::mpsc::sync_channel(QUEUE);
        let attached = Arc::new(ArcSwap::from_pointee(
            loaded(None, &stats)
                .map(|runtime| runtime.probes().clone())
                .unwrap_or_default(),
        ));
        let shared = Arc::clone(&attached);
        let started = std::thread::Builder::new()
            .name("probes".to_owned())
            .spawn(move || run(&receiver, &recorder, &stats, &shared));
        if let Err(error) = started {
            warn!("the daemon's probes do not run: {error}");
        }

        Self {
            sender: Mutex::new(sender),
            attached,
        }
    }

    /// Loads the runtime again from `package`, the deployment's package that serves from now on.
    pub(crate) fn load(&self, package: Option<&proto::config::Package>) {
        let _ = service::lock(&self.sender).try_send(Message::Load(package.cloned()));
    }

    /// Whether a probe attached to `function`: a caller records a span only then.
    pub(crate) fn attached(&self, function: &str) -> bool {
        self.attached.load().attached(function)
    }

    /// Hands `closed` to the probe thread, or drops it when the thread is behind by [`QUEUE`]
    /// spans.
    pub(crate) fn close(&self, closed: Closed) {
        if service::lock(&self.sender)
            .try_send(Message::Close(Box::new(closed)))
            .is_err()
        {
            tracing::debug!("the daemon's probe thread is behind: a span is dropped");
        }
    }
}

/// The probe thread: closes spans, loads the runtime again when the package changes, and writes
/// what the probes wrote as time series.
fn run(
    receiver: &Receiver<Message>,
    recorder: &Recorder,
    stats: &Stats,
    attached: &ArcSwap<registry::Probes>,
) {
    let mut runtime = loaded(None, stats);

    while let Ok(message) = receiver.recv() {
        match message {
            Message::Load(package) => {
                if let Some(loaded) = loaded(package.as_ref(), stats) {
                    attached.store(Arc::new(loaded.probes().clone()));
                    info!(
                        probes = ?loaded.probes().probes(),
                        functions = ?loaded.probes().functions().collect::<Vec<_>>(),
                        "the daemon's probes are attached"
                    );
                    runtime = Some(loaded);
                }
            }
            Message::Close(closed) => {
                if let Some(runtime) = runtime.as_mut()
                    && let Err(error) = runtime.close(*closed)
                {
                    warn!("a probe failed on a span: {error}");
                }
            }
        }
        if let Some(runtime) = runtime.as_mut() {
            let samples: Vec<proto::report::Sample> = runtime
                .take()
                .into_iter()
                .map(|sample| proto::report::Sample {
                    kind: sample.kind as u32,
                    name: sample.name,
                    labels: sample.labels.into_iter().collect(),
                    value: sample.value,
                })
                .collect();
            if !samples.is_empty() {
                recorder.samples(&Labels::new(), recorder.revision(), &samples);
            }
        }
    }
}

/// The runtime of the built-in probes and of `package`'s module, which the base builds, reading
/// the series of `stats`; `None`, logged, when the module does not build or a probe does not
/// attach.
fn loaded(package: Option<&proto::config::Package>, stats: &Stats) -> Option<Runtime> {
    let module = match package {
        None => None,
        Some(package) => {
            let built = crate::package::copy::module(package)
                .inspect_err(|error| warn!("the deployment's probes do not load: {error}"))
                .ok()?;
            Some(built)
        }
    };
    let functions = functions();
    let series = || Box::new(StoreSeries(stats.clone())) as Box<dyn registry::Series>;

    Runtime::new(
        BUILTINS,
        module.as_ref(),
        &functions,
        series,
        Budget::DAEMON,
    )
    .inspect_err(|error| warn!("the daemon's probes do not attach: {error}"))
    .ok()
}

/// Every function the daemon knows: the functions of the interfaces it calls.
fn functions() -> Vec<Function> {
    use uniserve::controller::Controller;
    use uniserve::handler::{Handler, Processor};

    registry::interface_functions::<dyn Handler>()
        .chain(registry::interface_functions::<dyn Processor>())
        .chain(registry::interface_functions::<dyn Controller>())
        .collect()
}

/// The observation store's time series, as a probe reads them.
struct StoreSeries(Stats);

impl registry::Series for StoreSeries {
    fn quantile(&self, name: &str, window: std::time::Duration, quantile: f64) -> f64 {
        self.0
            .series(name)
            .window(window)
            .quantile(quantile)
            .unwrap_or(f64::NAN)
    }

    fn rate(&self, name: &str, window: std::time::Duration) -> f64 {
        self.0
            .series(name)
            .window(window)
            .rate()
            .unwrap_or(f64::NAN)
    }
}

/// How one window of a probe's metric reads in a line: a histogram's median, 99th percentile
/// and count, a counter's increase, a gauge's reading; `None` for a window of no value.
fn reading(window: &Window) -> Option<String> {
    let short = |value: f64| match value.abs() {
        value if value != 0.0 && value < 1e-3 => format!("{:.1}us", value * 1e6),
        value if value != 0.0 && value < 1.0 => format!("{:.2}ms", value * 1e3),
        _ => format!("{value:.3}"),
    };
    match window.instrument()? {
        Instrument::Histogram => Some(format!(
            "p50 {} p99 {} n {}",
            short(window.p50()?),
            short(window.p99()?),
            window.count()?
        )),
        Instrument::Counter => Some(format!("+{}", window.sum()?)),
        Instrument::Gauge => Some(format!("{}", window.last()?)),
    }
}

/// The command's line of the probes' metrics `names` over the last `span`: each metric that
/// holds a value in it, `name reading`, joined by ` | `; `None` when none does.
pub(crate) fn line(stats: &Stats, names: &[String], span: std::time::Duration) -> Option<String> {
    let readings: Vec<String> = names
        .iter()
        .filter_map(|name| {
            let window = stats.series(name).window(span);
            Some(format!("{name} {}", reading(&window)?))
        })
        .collect();
    (!readings.is_empty()).then(|| readings.join(" | "))
}

/// An update's comparison of the probes' metrics `names` on either side of its switch at
/// `switched` (nanoseconds since the UNIX epoch), over the `span` before now: one line per
/// metric, its reading before and after side by side.
pub(crate) fn comparison(
    stats: &Stats,
    names: &[String],
    switched: i64,
    span: std::time::Duration,
) -> Vec<String> {
    names
        .iter()
        .filter_map(|name| {
            let (before, after) = stats.series(name).window(span).split(switched);
            let (before, after) = (reading(&before), reading(&after));
            if before.is_none() && after.is_none() {
                return None;
            }
            let none = || "-".to_owned();
            Some(format!(
                "{name}: before {} | after {}",
                before.unwrap_or_else(none),
                after.unwrap_or_else(none)
            ))
        })
        .collect()
}

/// The time series of the metrics `names` over the last `last`, as `uniserve stats` prints
/// them: for each metric and each of its label sets that holds a value in that span, a heading
/// line, `name{labels}: reading` over the whole span, and one line per interval of `every`
/// (aligned to the UNIX epoch, oldest first), `  HH:MM:SS reading`, the interval's start in UTC
/// and `-` for an interval of no value. A metric the store holds no value of in the span gives
/// one line, `name: -`.
pub(crate) fn series(
    stats: &Stats,
    names: &[String],
    last: std::time::Duration,
    every: std::time::Duration,
) -> Vec<String> {
    let mut lines = Vec::new();
    for name in names {
        let windows = stats.series(name).each(last);
        let mut any = false;
        for (labels, window) in &windows {
            let Some(whole) = reading(window) else {
                continue;
            };
            any = true;
            lines.push(format!("{name}{labels}: {whole}"));
            for (start, interval) in window.intervals(every) {
                let at = start.div_euclid(1_000_000_000).rem_euclid(86_400);
                let reading = reading(&interval).unwrap_or_else(|| "-".to_owned());
                lines.push(format!(
                    "  {:02}:{:02}:{:02} {reading}",
                    at / 3_600,
                    at % 3_600 / 60,
                    at % 60
                ));
            }
        }
        if !any {
            lines.push(format!("{name}: -"));
        }
    }
    lines
}
