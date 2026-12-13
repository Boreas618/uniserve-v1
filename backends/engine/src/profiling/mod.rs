//! Observability of an engine's devices: NVTX ranges, CUPTI's always-on counters, and the probe
//! points on the device.
//!
//! - [`ranges`]: the `hlse.worker` NVTX ranges of the worker's host phases, switched at run
//!   time.
//! - [`counters`]: the process's CUPTI subscription, and the watch of its threads' waits for the
//!   device and the record of its streams' device time.
//! - [`kernel_records`]: CUPTI's record of every kernel, written to a file while the step values
//!   name a directory.
//! - [`markers`]: the stamps of the device's timer a capture places at either side of the kernels
//!   and functions the deployment's probes attached to, the process's `ops::Profiler`, whose
//!   device code the built-in package's kernel sources hold (`sequence/range_marker`); their
//!   spans go to the engine's probes (`crate::probes`).
//!
//! ## What a worker and its runners call
//!
//! Nothing here knows the worker: each call takes the plain values it needs.
//!
//! - A runner that captures a graph gives its context the process's profiler:
//!   `context.set_profiler(markers::profiler(&stream, &replay, generation))`.
//! - It runs a step's launches between the step's begin and end markers
//!   ([`markers::Markers::bracket`]).
//! - With each batch result it sends what [`forward_stats`] returns
//!   (`BatchOutput::forward_stats`), which reads the device's stamps.
//! - A graph compares [`graph_renewals`] with the number its executable was instantiated at, and
//!   the owner of the storage graphs address calls [`storage_remapped`] after it unmaps or maps
//!   that storage again.

pub(crate) mod copies;
pub(crate) mod counters;
pub(crate) mod kernel_records;
pub(crate) mod markers;
pub(crate) mod probes;
pub(crate) mod ranges;
pub(crate) mod stats;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use platform::DeviceId;
use platform::cupti::blocking::Calls;

/// Whether CUPTI records whole graphs now, which the executables replayed must be instantiated
/// for.
static WHOLE_GRAPHS: AtomicBool = AtomicBool::new(false);

/// How many times every graph executable of the process was declared stale.
static GRAPH_RENEWALS: AtomicU64 = AtomicU64::new(0);

/// How CUPTI records a graph's launch changed: an executable is instantiated in its tracing
/// mode, and running a whole-graph executable in node mode leaks CUPTI's timestamp slots, so
/// every graph replaces its executable before its next replay.
pub(crate) fn set_graph_trace(whole: bool) {
    if WHOLE_GRAPHS.swap(whole, Ordering::AcqRel) != whole {
        GRAPH_RENEWALS.fetch_add(1, Ordering::AcqRel);
    }
}

/// The counters record a graph's launch whole for as long as the process serves.
fn trace_whole_graphs() {
    set_graph_trace(true);
}

/// Storage graphs address was unmapped or mapped again.
///
/// CUPTI's per-node instrumentation of an executable does not survive a VMM remapping: the
/// executable's next launch faults inside CUPTI in `cuGraphLaunch`, while one instantiated after
/// the remapping replays correctly. So a process whose CUPTI records graphs node by node replaces
/// each executable before its next replay. An executable instantiated while CUPTI records each
/// launch whole, the counters' mode for as long as the process serves, replays correctly after a
/// remapping (platform test `a_graph_traced_whole_replays_after_its_storage_is_remapped`) and is
/// kept: its renewal would instantiate every replayed graph again on the serving thread after each
/// segment round while the round's unmaps hold the driver's resource lock.
pub(crate) fn storage_remapped() {
    if platform::cupti::subscriber::subscribed() && !WHOLE_GRAPHS.load(Ordering::Acquire) {
        GRAPH_RENEWALS.fetch_add(1, Ordering::AcqRel);
    }
}

/// The number a graph compares with the one its executable was instantiated at to know the
/// executable is current: it grows whenever every executable of the process became stale.
pub(crate) fn graph_renewals() -> u64 {
    GRAPH_RENEWALS.load(Ordering::Acquire)
}

/// The runtime mode of a forward that replayed a captured graph, as the forward counts name it
/// (`ForwardStats::mode_counts`, `cuda_graph_runtime_mode_counts`).
const GRAPH_REPLAY: &str = "graph_replay";

/// The runtime mode of a forward run eagerly, with no graph.
const EAGER: &str = "eager";

/// What the rank of `device` observed since its last batch result, for the result that leaves
/// now, or `None` when it observed nothing:
///
/// - the forwards of the batch, `forwards` being the graphs it replayed and the forwards it ran
///   eagerly: each counted under its runtime mode (`mode_counts`), a replay also as a graph
///   dispatch (`cuda_graph_runtime_mode_counts`, `cuda_graph_replays`), and the step's time,
///   `step_us`, under the batch's mode (`mode_us`): a replay's when it replayed a graph, the
///   eager mode's when it ran its forwards eagerly only;
/// - the driver calls that made this worker thread wait for the device (`blocking_calls`): the
///   calling worker's own counts since `blocking`, which is advanced to now (attributed strictly
///   to the calling worker with no process-global accumulation);
/// - the device time of the process's observed streams (`stream_us`);
/// - the crossings of the module boundary the worker's forwards made (`module_crossings`);
///
/// It also reads the device's stamps, whose spans go to the engine's probes.
///
/// Called by the rank's worker, on its own thread, once per batch result. It never waits for
/// the device.
pub(crate) fn forward_stats(
    device: DeviceId,
    blocking: &mut Calls,
    forwards: (u64, u64),
    step_us: u64,
    markers: Option<&markers::Markers>,
    copies: Option<&copies::CopyTiming>,
) -> Option<proto::report::ForwardStats> {
    let mut stats = proto::report::ForwardStats::default();

    let (replays, eager) = forwards;
    for (mode, count) in [(GRAPH_REPLAY, replays), (EAGER, eager)] {
        if count > 0 {
            stats.mode_counts.insert(mode.to_owned(), count);
        }
    }
    if replays > 0 {
        stats
            .cuda_graph_runtime_mode_counts
            .insert(GRAPH_REPLAY.to_owned(), replays);
        stats.cuda_graph_replays = replays;
    }
    if replays > 0 || eager > 0 {
        let mode = if replays > 0 { GRAPH_REPLAY } else { EAGER };
        stats.mode_us.insert(mode.to_owned(), step_us);
    }

    // The forwards ran on this thread, so its crossings since the last result are theirs.
    stats.module_crossings = registry::take_crossings();

    // Attribute blocking driver calls strictly to the calling worker thread instead of funneling
    // through a process-global map where concurrent workers could steal each other's counts.
    let current = Calls::current();
    for &(call, count) in &current.since(blocking) {
        if count > 0 {
            let key = proto::report::BlockingCall {
                thread: "device".to_owned(),
                call: call.to_owned(),
            };
            *stats.blocking_calls.entry(key).or_default() += count;
        }
    }
    *blocking = current;

    let activity = platform::cupti::activity::take();
    if activity.dropped_records > 0 {
        tracing::warn!(
            "CUPTI dropped {} activity records; the streams' device time misses their operations",
            activity.dropped_records
        );
    }
    for stream in &activity.streams {
        for (state, us) in [
            ("busy", stream.busy_us),
            ("gap", stream.gap_us),
            ("late", stream.late_us),
        ] {
            if us > 0 {
                let time = proto::report::StreamTime {
                    stream: stream.name.clone(),
                    state: state.to_owned(),
                };
                *stats.stream_us.entry(time).or_default() += us;
            }
        }
    }

    // The rank's copy streams' busy time, timed by events around each issue of host copies.
    let copied_us = copies.map_or(0, copies::CopyTiming::take_us);
    if copied_us > 0 {
        let time = proto::report::StreamTime {
            stream: "copy".to_owned(),
            state: "busy".to_owned(),
        };
        *stats.stream_us.entry(time).or_default() += copied_us;
    }

    if let Some(markers) = markers {
        markers.read_device(device);
    }

    let observed = !stats.mode_counts.is_empty()
        || !stats.blocking_calls.is_empty()
        || !stats.stream_us.is_empty()
        || stats.module_crossings > 0;
    observed.then_some(stats)
}

#[cfg(test)]
mod tests {
    use platform::DeviceId;
    use platform::cupti::blocking::Calls;

    use super::{copies::CopyTiming, forward_stats};

    /// The modes and time of a batch's forwards as one result reports them.
    fn modes(forwards: (u64, u64), step_us: u64) -> Option<proto::report::ForwardStats> {
        forward_stats(
            DeviceId(0),
            &mut Calls::default(),
            forwards,
            step_us,
            None,
            None,
        )
    }

    #[test]
    fn forward_stats_drains_rank_copy_timing_once() {
        let copies = CopyTiming::new();
        copies.add_ms(1.500);
        let stats = forward_stats(
            DeviceId(0),
            &mut Calls::default(),
            (0, 0),
            0,
            None,
            Some(&copies),
        )
        .expect("completed host copies must emit ForwardStats");
        assert_eq!(
            stats.stream_us.get(&proto::report::StreamTime {
                stream: "copy".to_owned(),
                state: "busy".to_owned(),
            }),
            Some(&1_500)
        );
        assert!(
            forward_stats(
                DeviceId(0),
                &mut Calls::default(),
                (0, 0),
                0,
                None,
                Some(&copies),
            )
            .is_none()
        );
    }

    #[test]
    fn a_batch_s_forwards_are_counted_by_how_they_ran() {
        // Three graphs replayed and one forward run eagerly: the step is a replayed one.
        let stats = modes((3, 1), 500).unwrap();
        let counts: Vec<(&str, u64)> = stats
            .mode_counts
            .iter()
            .map(|(mode, count)| (mode.as_str(), *count))
            .collect();
        assert_eq!(counts, [("eager", 1), ("graph_replay", 3)]);
        assert_eq!(
            stats.cuda_graph_runtime_mode_counts.get("graph_replay"),
            Some(&3)
        );
        assert_eq!(stats.cuda_graph_replays, 3);
        assert_eq!(stats.mode_us.get("graph_replay"), Some(&500));
        assert_eq!(stats.mode_us.get("eager"), None);

        // Forwards run eagerly only: no graph dispatch, and the step's time is the eager mode's.
        let stats = modes((0, 2), 70).unwrap();
        assert_eq!(stats.mode_counts.get("eager"), Some(&2));
        assert!(stats.cuda_graph_runtime_mode_counts.is_empty());
        assert_eq!(stats.cuda_graph_replays, 0);
        assert_eq!(stats.mode_us.get("eager"), Some(&70));
    }
}
