//! The always-on counters CUPTI gives a serving process: the watch of the driver calls that make
//! its threads wait for the device and the record of its streams' device time, reported as
//! `ForwardStats::blocking_calls` and `ForwardStats::stream_us` ([`super::forward_stats`]).
//!
//! The process subscribes to CUPTI as it starts ([`subscribe`]), before it loads a module or
//! captures a graph, so that the counters observe their CUDA resources' lifetimes. The counters
//! start once the process's ranks serve ([`Counters::start`]) and stay on. Their record of each graph launch as a whole is
//! held from before the warm-up's captures ([`record_whole_graphs`]), so that the executables are
//! instantiated in the mode they serve in. A profiler that holds CUPTI's one subscription
//! (Nsight Systems) leaves the process without them, and a deployment that switches them off
//! (`profiling_config.counters`) keeps CUPTI unloaded ([`disable`]).

use std::collections::BTreeMap;
use std::sync::Mutex;

use platform::Stream;
use platform::cupti::activity::StreamActivity;
use platform::cupti::blocking::BlockingWatch;

use proto::report::BlockingCall;
use service::lock;

/// Subscribe the process to CUPTI; a failure (another CUPTI client holds the subscription, or the
/// process found no CUPTI, or one older than the release it requires) is logged, and the process
/// serves without CUPTI.
pub(crate) fn subscribe() {
    match platform::cupti::subscriber::subscribe() {
        Ok(()) => tracing::info!("CUPTI is subscribed ({})", platform::cupti::library()),
        Err(error) => {
            tracing::warn!("CUPTI is not subscribed, and no CUPTI counter is available: {error}")
        }
    }
}

/// Keeps the process from loading CUPTI, for its counters and for NVTX's injection alike, as
/// `profiling_config.counters = false` states: the process serves without the counters and
/// records no kernel. Called as the process starts, before anything could load CUPTI; a CUPTI
/// already loaded cannot be unloaded, which is logged.
pub(crate) fn disable() {
    if platform::cupti::disable() {
        tracing::info!("CUPTI is not loaded: the counters are switched off");
    } else {
        tracing::warn!("the counters are switched off, but CUPTI was loaded before the start");
    }
}

/// Has CUPTI record each graph launch as one record from here on, as the counters do for as long
/// as the process serves ([`Counters::start`]), before the process
/// instantiates its first graph executable.
///
/// An executable replays in the tracing mode it was instantiated in, and a change of the mode
/// declares every executable stale ([`super::graph_renewals`]): each is instantiated again before
/// its next replay. Changed only once the warm-up captured every bucket, the mode would have each
/// bucket's first replay instantiate it again. So the rank start calls this before the warm-up
/// captures, whose executables are current at the renewal count of their instantiation.
///
/// Does nothing in a process CUPTI did not subscribe. A refusal of the record is logged; the
/// counters' start then asks for it again, and a mode it changes renews the executables.
pub(crate) fn record_whole_graphs() {
    if !platform::cupti::subscriber::subscribed() {
        return;
    }

    match platform::cupti::activity::hold_graph_trace(true) {
        Ok(()) => super::trace_whole_graphs(),
        Err(error) => {
            tracing::warn!("graph launches are not recorded whole from the start: {error}");
        }
    }
}

/// The process's counters. The activity record drops before the watch.
pub(crate) struct Counters {
    /// `None` when CUPTI refused the activity records.
    _activity: Option<StreamActivity>,
    _watch: BlockingWatch,
}

impl Counters {
    /// Start the counters, recording the device time of `streams` by name (`device`, `copy`), a
    /// graph's launch as one record; `None` when the process is not subscribed. When
    /// [`record_whole_graphs`] held that record already, no executable's tracing mode changes
    /// here.
    pub(crate) fn start(streams: &[(&'static str, Stream)]) -> Option<Self> {
        if !platform::cupti::subscriber::subscribed() {
            return None;
        }
        let watch = BlockingWatch::start()
            .inspect_err(|error| {
                tracing::warn!("the blocking driver calls are not counted: {error}");
            })
            .ok()?;
        let activity =
            StreamActivity::start(streams.iter().map(|(name, stream)| (*name, stream)), true)
                .inspect_err(|error| {
                    tracing::warn!(
                        "the device time of the process's streams is not recorded: {error}"
                    );
                })
                .ok();
        if activity.is_some() {
            super::trace_whole_graphs();
        }
        Some(Self {
            _activity: activity,
            _watch: watch,
        })
    }
}

/// The driver calls that made the process's serving threads wait for the device,
/// by thread and call, since the last take. They travel with the next batch result.
static BLOCKING: Mutex<BTreeMap<BlockingCall, u64>> = Mutex::new(BTreeMap::new());

/// Counts `calls` (by call name) that `thread` made.
pub(crate) fn add_blocking(thread: &str, calls: &[(&'static str, u64)]) {
    if calls.is_empty() {
        return;
    }
    let mut counts = lock(&BLOCKING);
    for &(call, count) in calls {
        let key = BlockingCall {
            thread: thread.to_owned(),
            call: call.to_owned(),
        };
        *counts.entry(key).or_default() += count;
    }
}

/// The counts since the last take.
pub(crate) fn take_blocking() -> BTreeMap<BlockingCall, u64> {
    std::mem::take(&mut *lock(&BLOCKING))
}
