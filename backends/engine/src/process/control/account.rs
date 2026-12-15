//! The control thread's account of its own time.
//!
//! Every token a stream receives, every `HandleBytes` and `FormatEvents` call of the daemon, every
//! job completion and every scheduler report passes through one control thread per epoch
//! ([`super::EpochLoop::serve`]). When that thread has no slack, each stream's next token waits
//! behind whatever the thread does instead, so its time is an observable of the online path in
//! its own right, as the schedulers' and the workers' loops are.
//!
//! The account classes each turn of the control loop by the message it applied and keeps, per
//! class and kind, the turns and the wall time since the last report; the time the thread waits in
//! its `Select` is kept as the class `wait`, so the busy fraction of the thread is one minus the
//! share of `wait`. A report leaves with the next scheduler report the control thread forwards
//! (`EpochLoop::stats`), as counter samples the daemon keeps as the deployment's time series:
//!
//! - `hlse_control_turns_total{class, kind}`;
//! - `hlse_control_seconds_total{class, kind}`.
//!
//! A turn that lasts longer than the loop stall threshold (`service::loop_stall_threshold_us`) is
//! also stated at once as a `slow loop iteration` of component `control`, with the thread's CPU
//! time of the turn, so a turn that blocks is told from one that computes.
//!
//! The account only observes: nothing on the serving path reads it back. A turn costs two reads
//! of the monotonic clock and one of the thread's CPU clock, as a scheduler's message does
//! (`Scheduler::run`); the wait of the `Select` costs the two monotonic reads only.

use std::collections::BTreeMap;
use std::time::Instant;

use proto::report::Sample;
use proto::request::wire::{self, engine_command};

use super::Input;
use crate::scheduler::Output;

/// What one turn of the control loop did: a class and, within it, the kind of message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::process) struct Work {
    /// `input` (a frame of a daemon front, a command of the process interface or a reader's
    /// notice), `completion` (a job's outcome applied on the control thread), `output` (a
    /// scheduler's output), `watch` (the watchdog, the metrics second and the start progress) or
    /// `wait` (blocked in the `Select`).
    pub(in crate::process) class: &'static str,
    /// The message's kind within its class; for a completion, the job's type, which names the
    /// function that dispatched it.
    pub(in crate::process) kind: &'static str,
}

impl Work {
    /// The wait of the control loop in its `Select`.
    pub(in crate::process) const WAIT: Self = Self {
        class: "wait",
        kind: "select",
    };

    /// The watchdog, metrics and start-progress pass that ends every turn.
    pub(in crate::process) const WATCH: Self = Self {
        class: "watch",
        kind: "watch",
    };

    /// The kind of an input of the control thread's inbox.
    pub(in crate::process) fn input(input: &Input) -> Self {
        let kind = match input {
            Input::Frame(_, frame, _) => match &frame.kind {
                Some(wire::to_engine::Kind::Submit(_)) => "submit",
                Some(wire::to_engine::Kind::Command(_)) => "request_command",
                Some(wire::to_engine::Kind::Engine(command)) => command
                    .kind
                    .as_ref()
                    .map_or("engine_command", engine_command_kind),
                Some(wire::to_engine::Kind::Follow(_)) => "follow",
                Some(wire::to_engine::Kind::CancelFollow(_)) => "cancel_follow",
                Some(wire::to_engine::Kind::CacheSync(_)) => "cache_sync",
                Some(wire::to_engine::Kind::ConditionPart(_)) => "condition_part",
                None => "empty_frame",
            },
            Input::FrontClosed(_) => "front_closed",
            Input::Command(..) => "process_command",
            Input::LinkClosed(_) => "link_closed",
            Input::Faulted(_) => "faulted",
            Input::StartProgress(_) => "start_progress",
            Input::Terminate => "terminate",
        };
        Self {
            class: "input",
            kind,
        }
    }

    /// A message of `class` whose channel closed before it was read.
    pub(in crate::process) fn closed(class: &'static str) -> Self {
        Self {
            class,
            kind: "closed",
        }
    }

    /// The completion of a job whose type is `kind` (`std::any::type_name` of the job).
    pub(in crate::process) fn completion(kind: &'static str) -> Self {
        Self {
            class: "completion",
            kind,
        }
    }

    /// The kind of a scheduler's output.
    pub(in crate::process) fn output(output: &Output) -> Self {
        let kind = match output {
            Output::Events(_) => "events",
            Output::FollowReady { .. } => "follow_ready",
            Output::LendEnded(_) => "lend_ended",
            Output::Stats(_) => "stats",
            Output::ScheduleRolledBack(_) => "schedule_rolled_back",
            Output::NumericalFault(..) => "numerical_fault",
            Output::Shrunk(..) => "shrunk",
            Output::ExpandArena { .. } => "expand_arena",
            Output::Demand { .. } => "demand",
            Output::VacantStepChunks { .. } => "vacant_step_chunks",
            Output::MapStepChunks { .. } => "map_step_chunks",
            Output::CacheDelta(_) => "cache_delta",
            Output::Idle(_) => "idle",
            Output::DrainFailed(_) => "drain_failed",
            Output::Failed(_) => "failed",
        };
        Self {
            class: "output",
            kind,
        }
    }
}

/// The name of a command of the request interface for the whole engine.
fn engine_command_kind(kind: &engine_command::Kind) -> &'static str {
    use engine_command::Kind;

    match kind {
        Kind::Shutdown(_) => "shutdown",
        Kind::FlushCache(_) => "flush_cache",
        Kind::Attach(_) => "attach",
        Kind::ResizeCache(_) => "resize_cache",
        Kind::CommitExperts(_) => "commit_experts",
        Kind::PrepareExperts(_) => "prepare_experts",
        Kind::StartExperts(_) => "start_experts",
        Kind::AbortExperts(_) => "abort_experts",
        Kind::LoadAdapter(_) => "load_adapter",
        Kind::UnloadAdapter(_) => "unload_adapter",
        Kind::Tune(_) => "tune",
        Kind::ReadSpans(_) => "read_spans",
        Kind::HandleBytes(_) => "handle_bytes",
        Kind::FormatEvents(_) => "format_events",
        Kind::ApplyProgram(_) => "apply_program",
        Kind::TuneControllers(_) => "tune_controllers",
        Kind::Route(_) => "route",
        Kind::Notify(_) => "notify",
        Kind::FetchResponse(_) => "fetch_response",
        Kind::MediaFetched(_) => "media_fetched",
        Kind::Series(_) => "series",
        Kind::SetTransfer(_) => "set_transfer",
        Kind::RouteBatch(_) => "route_batch",
        Kind::FormatJob(_) => "format_job",
        Kind::HoldSanitizer(_) => "hold_sanitizer",
        Kind::ReadAddedWeights(_) => "read_added_weights",
        Kind::ReadTargetLost(_) => "read_target_lost",
    }
}

/// One turn's start on the monotonic clock.
pub(in crate::process) struct Turn {
    started: Instant,
}

impl Turn {
    pub(in crate::process) fn start() -> Self {
        Self {
            started: Instant::now(),
        }
    }
}

/// The turns and nanoseconds of each work since the last report.
#[derive(Debug, Default)]
pub(in crate::process) struct ControlAccount {
    tallies: BTreeMap<(&'static str, &'static str), (u64, u64)>,
}

impl ControlAccount {
    /// Ends `turn` as `work`: adds it to the account and states it as a slow loop iteration when
    /// it lasted at least the loop stall threshold. `cpu_started` is the thread's CPU clock at the
    /// turn's start when the caller read it (the wait of the `Select` does not).
    pub(in crate::process) fn end(&mut self, turn: Turn, work: Work, cpu_started: Option<u64>) {
        let nanos = u64::try_from(turn.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let tally = self.tallies.entry((work.class, work.kind)).or_default();
        tally.0 = tally.0.saturating_add(1);
        tally.1 = tally.1.saturating_add(nanos);

        let wall_us = nanos / 1_000;
        if let Some(cpu_started) = cpu_started
            && wall_us >= service::loop_stall_threshold_us()
        {
            let cpu_us = service::thread_cpu_us().saturating_sub(cpu_started);
            service::warn_slow_loop(
                "control",
                work.class,
                wall_us,
                cpu_us,
                format_args!("kind={}", work.kind),
            );
        }
    }

    /// The samples of what accumulated since the last report, leaving the account empty.
    pub(in crate::process) fn samples(&mut self) -> Vec<Sample> {
        let mut samples = Vec::with_capacity(self.tallies.len() * 2);
        for ((class, kind), (turns, nanos)) in std::mem::take(&mut self.tallies) {
            let labels: BTreeMap<String, String> = [
                ("class".to_owned(), class.to_owned()),
                ("kind".to_owned(), kind.to_owned()),
            ]
            .into_iter()
            .collect();
            samples.push(Sample {
                kind: 0,
                name: "hlse_control_turns_total".to_owned(),
                labels: labels.clone(),
                value: turns as f64,
            });
            samples.push(Sample {
                kind: 0,
                name: "hlse_control_seconds_total".to_owned(),
                labels,
                value: nanos as f64 * 1e-9,
            });
        }
        samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A report states each work's turns and time since the previous report, and the next report
    /// starts from zero.
    #[test]
    fn a_report_takes_what_accumulated_since_the_last() {
        let mut account = ControlAccount::default();
        account.end(Turn::start(), Work::WATCH, None);
        account.end(Turn::start(), Work::WATCH, None);
        account.end(Turn::start(), Work::WAIT, None);

        let samples = account.samples();
        let value = |name: &str, class: &str| {
            samples
                .iter()
                .find(|sample| sample.name == name && sample.labels["class"] == class)
                .map(|sample| sample.value)
        };
        assert_eq!(value("hlse_control_turns_total", "watch"), Some(2.0));
        assert_eq!(value("hlse_control_turns_total", "wait"), Some(1.0));
        assert!(value("hlse_control_seconds_total", "watch").is_some_and(|s| s >= 0.0));
        assert!(account.samples().is_empty());
    }
}
