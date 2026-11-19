//! The scheduler's probe points (`specs/design.md` §9): the functions of the interfaces the loop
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

use registry::{Closed, Record};
use uniserve::probe::Function;
use uniserve::request::{Request as View, RequestId as ViewId};
use uniserve::schedule::{Batch as Computed, Group, Queue, Work};
use uniserve::time::Instant as At;

use super::Scheduler;
use super::request::Request;
use crate::batch::{Batch, BatchOutput};

/// The function of the step's decision.
const PICK: &str = "Schedule::pick";

/// The function of a batch's execution.
const RUN: &str = "Runner::run";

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
        let view = |id: &super::RequestId| {
            let request = self.requests.get(id)?;
            let group = request
                .placement
                .iter()
                .flatten()
                .next()
                .map(|group| group.0);
            Some((
                View::new(ViewId(id.0), group.map(usize::from)),
                record(request),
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
            .filter_map(|id| self.requests.get(id))
            .map(record)
            .collect();
        closed.batch = Some(Computed::computed(
            usize::from(batch.group.0),
            work,
            prefill,
        ));
        crate::probes::close(closed);
    }
}

/// What the base records of `request`, as a probe reads it.
fn record(request: &Request) -> Record {
    let arrived = crate::probes::unix(request.arrival);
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
        admitted_at: arrived,
        emitted_at: arrived,
        prompt: request.num_prompt_tokens,
        generated: request.generated(),
        pending,
    }
}
