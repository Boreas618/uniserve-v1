//! The scheduler's probe points: the functions of the interfaces the loop
//! calls, observed by reading the clock around the call.
//!
//! - `Schedule::pick`: the step's decision of every group's batch ([`Scheduler::schedule`]), its
//!   span holding the queue it decided over;
//! - `Runner::run`: a batch's execution, from its submission to its output, its span holding the
//!   batch's work.
//!
//! A span is recorded only while a probe attached to its function (`crate::probes::attached`),
//! and passed to the probe thread, so the step never waits for a probe. The request records a
//! span names state what the scheduler knows of each request.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use registry::{Closed, Record};
use service::lock;
use uniserve::probe::Function;
use uniserve::request::{Request as View, RequestId as ViewId};
use uniserve::schedule::{Batch as Computed, Group, Queue, Work};
use uniserve::time::Instant as At;

use super::Scheduler;
use super::request::{Request, RequestStatus};
use crate::batch::{Batch, BatchOutput, CallStatus};

/// The function of the step's decision.
const PICK: &str = "Schedule::pick";

/// The function of a batch's execution.
const RUN: &str = "Runner::run";

/// Per-request lifecycle timestamps tracked alongside scheduler observations so probes see actual
/// admission and last-token emission times rather than arrival time.
#[derive(Clone, Copy, Debug, Default)]
struct RequestTimes {
    admitted_at: Option<u64>,
    emitted_at: Option<u64>,
    last_generated: u32,
}

type RequestTimeKey = (u64, Instant);

fn request_times() -> &'static Mutex<HashMap<RequestTimeKey, RequestTimes>> {
    static TIMES: OnceLock<Mutex<HashMap<RequestTimeKey, RequestTimes>>> = OnceLock::new();
    TIMES.get_or_init(Mutex::default)
}

impl Scheduler {
    /// Whether a probe attached to `Schedule::pick`: the step then records its decision's span.
    pub(super) fn picks_observed() -> bool {
        crate::probes::attached(PICK)
    }

    /// Closes the span of the step's decision, which began at `start` (nanoseconds since the
    /// UNIX epoch): the queue it decided over, every running and waiting request with its
    /// record, and the groups.
    pub(super) fn close_pick(&self, start: u64) {
        let end = crate::probes::now();
        prune_completed_requests(self);
        let view = |id: &super::RequestId| {
            let request = self.requests.get(id)?;
            let group = request
                .placement
                .values()
                .next()
                .map(|group| group.0);
            Some((
                View::new(ViewId(id.0), group.map(usize::from)),
                record(request, None),
            ))
        };
        let running: Vec<(View, Record)> = self.running.iter().filter_map(view).collect();
        let waiting: Vec<(View, Record)> = self.waiting.iter().filter_map(view).collect();
        let groups = self
            .groups
            .iter()
            .map(|group| Group::new(usize::from(group.id().0), 0, Vec::new()))
            .collect();

        let mut closed = Closed::new(Function::new(PICK, false), start, end, self.step);
        closed.records = running
            .iter()
            .chain(&waiting)
            .map(|(_, record)| *record)
            .collect();
        closed.queue = Some(Queue::new(
            running.into_iter().map(|(view, _)| view).collect(),
            waiting.into_iter().map(|(view, _)| view).collect(),
            groups,
            At::from_nanos(start),
        ));
        crate::probes::close(closed);
    }

    /// Closes the span of `batch`'s execution, which `output` ended now: from its submission, its
    /// output's roundtrip before now, to now, with the batch's work.
    pub(super) fn close_run(&self, batch: &Batch, output: &BatchOutput) {
        if !crate::probes::attached(RUN) {
            return;
        }
        let timing = output.timing;
        let roundtrip_us = [timing.device_us, timing.copy_us, timing.host_us]
            .into_iter()
            .fold(timing.queued_us, u64::saturating_add);
        let end = crate::probes::now();
        let start = end.saturating_sub(roundtrip_us.saturating_mul(1_000));

        // Each request's tokens are its call's rows of a token batch, one row of a media batch.
        let rows = &batch.columns.rows;
        let offset = |row: u32| rows.query_offsets.get(row as usize).copied().unwrap_or(0);
        let mut prefill = 0;
        let work: Vec<Work> = batch
            .requests
            .iter()
            .enumerate()
            .map(|(index, id)| {
                let tokens = rows.calls.get(index).map_or(1, |call| {
                    u32::try_from(offset(call.rows.end) - offset(call.rows.start)).unwrap_or(0)
                });
                if self
                    .requests
                    .get(id)
                    .is_some_and(|request| request.generated() == 0)
                {
                    prefill += tokens;
                }
                Work {
                    request: ViewId(id.0),
                    tokens,
                }
            })
            .collect();

        let mut closed = Closed::new(Function::new(RUN, false), start, end, batch.id.0);
        closed.records = batch
            .requests
            .iter()
            .enumerate()
            .filter_map(|(index, id)| {
                let request = self.requests.get(id)?;
                // `close_run` executes right before `Scheduler::apply_output` appends the call's
                // accepted tokens to `request`; capture exact token emission timestamps here.
                let emitted = output.calls.get(index).and_then(|call| {
                    (call.status == CallStatus::Ok && !call.tokens.is_empty())
                        .then_some((end, u32::try_from(call.tokens.len()).unwrap_or(u32::MAX)))
                });
                Some(record(request, emitted))
            })
            .collect();
        closed.batch = Some(Computed::computed(
            usize::from(batch.group.0),
            work,
            prefill,
        ));
        crate::probes::close(closed);
    }
}

/// Drops cached timestamps for requests that are no longer tracked by `scheduler`.
fn prune_completed_requests(scheduler: &Scheduler) {
    let mut times = lock(request_times());
    if times.len() > scheduler.requests.len().saturating_add(64) {
        times.retain(|(id, arrival), _| {
            scheduler
                .requests
                .get(&super::RequestId(*id))
                .is_some_and(|request| request.arrival == *arrival)
        });
    }
}

/// What the base records of `request`, as a probe reads it.
///
/// Tracks `admitted_at` when `request` transitions to `Running`/`Finished` (preserving the
/// admission instant across subsequent decode steps) and `emitted_at` whenever new tokens are
/// emitted (`newly_emitted` from `close_run`, or `request.generated()` advancing on later polls).
fn record(request: &Request, newly_emitted: Option<(u64, u32)>) -> Record {
    let arrived = crate::probes::unix(request.arrival);
    let progress = crate::probes::unix(request.last_progress).max(arrived);
    let current_generated = request.generated();
    let (emitted_now, added_tokens) = match newly_emitted {
        Some((ts, count)) => (Some(ts.max(arrived)), count),
        None => (None, 0),
    };

    let (admitted_at, emitted_at) = {
        let mut times = lock(request_times());
        let entry = times.entry((request.id.0, request.arrival)).or_default();

        if matches!(
            request.status,
            RequestStatus::Running | RequestStatus::Finished
        ) && entry.admitted_at.is_none()
        {
            entry.admitted_at = Some(progress);
        }

        let floor = entry.admitted_at.unwrap_or(arrived);
        if let Some(ts) = emitted_now {
            entry.emitted_at = Some(ts.max(floor));
            entry.last_generated = current_generated.saturating_add(added_tokens);
        } else if current_generated > entry.last_generated {
            entry.emitted_at = Some(progress.max(floor));
            entry.last_generated = current_generated;
        }

        (
            entry.admitted_at.unwrap_or(arrived),
            entry.emitted_at.unwrap_or(arrived),
        )
    };

    let priority = request
        .generation()
        .map_or(0, |generation| generation.priority);
    let pending = request
        .num_prompt_tokens
        .saturating_sub(request.num_computed_tokens)
        .max(u32::from(request.terminal.is_none()));

    Record {
        id: request.id.0,
        priority,
        arrived_at: arrived,
        admitted_at,
        emitted_at,
        prompt: request.num_prompt_tokens,
        generated: current_generated.saturating_add(added_tokens),
        pending,
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::time::Duration;

    use proto::request::{
        CachePolicy, GenerationRequest, MultimodalInputs, Request as EngineRequest, RequestId,
        SamplingParams,
    };

    use super::*;

    #[test]
    fn record_tracks_distinct_arrived_admitted_and_emitted_timestamps() {
        let arrival = Instant::now() - Duration::from_millis(200);
        let mut req = Request::new(
            EngineRequest::Generation(Box::new(GenerationRequest {
                request_id: RequestId(9_001),
                trace: 0,
                prompt_token_ids: vec![1, 2, 3, 4],
                multimodal_inputs: MultimodalInputs::default(),
                sampling: SamplingParams::default(),
                max_und_tokens: 16,
                stop_strings: Vec::new(),
                stop_token_ids: Vec::new(),
                priority: 0,
                cache: CachePolicy::default(),
                include_stop_token: false,
                generated_token_ids: Vec::new(),
                adapter: 0,
                transfer: false,
                lend: None,
            })),
            1,
            arrival,
            NonZeroU32::new(64).unwrap(),
            0,
        );
        req.last_progress = arrival;

        // While waiting, admitted_at and emitted_at both default to arrived_at.
        let waiting = record(&req, None);
        assert_eq!(waiting.admitted_at, waiting.arrived_at);
        assert_eq!(waiting.emitted_at, waiting.arrived_at);
        assert_eq!(waiting.generated, 0);

        // Admission transitions status to Running and advances last_progress.
        req.status = RequestStatus::Running;
        req.last_progress = arrival + Duration::from_millis(50);
        let admitted = record(&req, None);
        assert!(
            admitted.admitted_at > admitted.arrived_at,
            "admitted_at ({}) must advance past arrived_at ({})",
            admitted.admitted_at,
            admitted.arrived_at
        );
        assert_eq!(admitted.emitted_at, admitted.arrived_at);

        // First token emission updates emitted_at while keeping admitted_at pinned.
        let emit1_ns = admitted.admitted_at + 30_000_000;
        let after_first = record(&req, Some((emit1_ns, 1)));
        assert_eq!(after_first.admitted_at, admitted.admitted_at);
        assert_eq!(after_first.emitted_at, emit1_ns);
        assert_eq!(after_first.generated, 1);

        // Subsequent token emission advances emitted_at without shifting admitted_at.
        req.token_ids.push(42);
        req.last_progress = arrival + Duration::from_millis(120);
        let emit2_ns = emit1_ns + 25_000_000;
        let after_second = record(&req, Some((emit2_ns, 1)));
        assert_eq!(after_second.admitted_at, admitted.admitted_at);
        assert_eq!(after_second.emitted_at, emit2_ns);
        assert!(after_second.emitted_at > after_first.emitted_at);
        assert_eq!(after_second.generated, 2);

        // Clean up test key.
        lock(request_times()).remove(&(req.id.0, req.arrival));
    }
}
