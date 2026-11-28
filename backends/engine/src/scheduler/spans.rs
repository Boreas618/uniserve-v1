//! The scheduler's stages of a request's timeline (`service::span`, `docs/profiling.md`): a
//! request's admission and each growth of its pages for a step, each answer to the buffer pool's
//! questions to the allocator, and for each batch the call of the schedule that decided it, its
//! placement, its formation, the application of its outputs, and a membership record of each
//! traced request in it, which joins the request to the batch and so to the batch's worker spans.
//!
//! The driver calls these at the points it performs (`super::serving`); a request nothing traces
//! (trace id 0, such as a warm-up request) records nothing.

use std::collections::HashMap;
use std::ops::Range;

use proto::request::RequestId;
use service::span::{self, Stage};

use super::entry::Entry;
use crate::batch::Batch;

/// The request of `entry` leaves the waiting queue for a group's slot: its admission begins.
pub(super) fn admission_begins(entry: &Entry) {
    if entry.input.trace != 0 {
        span::begin(Stage::Admit, entry.input.trace);
    }
}

/// The serving machine admitted the request of `entry`: its admission ends.
pub(super) fn admission_ends(entry: &Entry) {
    if entry.input.trace != 0 {
        span::end(Stage::Admit, entry.input.trace);
    }
}

/// The batches numbered `batches` were decided by one call of the schedule, which ran from
/// `called` to `answered` (nanoseconds of [`span::now`]).
pub(super) fn scheduled(batches: Range<u64>, called: u64, answered: u64) {
    for batch in batches {
        span::interval(Stage::Schedule, batch, called, answered);
    }
}

/// The answer that launches `batch` was asked of the buffer pool at `asked` and placed whole at
/// `placed` (nanoseconds of [`span::now`]): the batch's placement.
pub(super) fn placed(batch: u64, asked: u64, placed: u64) {
    if asked != 0 && asked <= placed {
        span::interval(Stage::Place, batch, asked, placed);
    }
}

/// The reservation of a request traced as `trace`, asked of the buffer pool at `asked`
/// (nanoseconds of [`span::now`]), was answered now: its growth for the step.
pub(super) fn grown(trace: u64, asked: u64) {
    if trace != 0 {
        span::interval(Stage::Grow, trace, asked, span::now());
    }
}

/// The completion of request `number`, read from `read` until `applied` and applied from then
/// until now (nanoseconds of [`span::now`]); the pool's own completions (number 0) are its
/// questions and moves, which their answers time.
pub(super) fn completion(number: u64, read: u64, applied: u64) {
    if number == 0 {
        return;
    }
    span::interval(Stage::Read, number, read, applied);
    span::interval(Stage::Respond, number, applied, span::now());
}

/// The step whose last batch is `batch` ended: the machine took its end from `taking` until
/// `performing`, and its outputs were performed from then until now (nanoseconds of
/// [`span::now`]).
pub(super) fn finished(batch: u64, taking: u64, performing: u64) {
    span::interval(Stage::Finish, batch, taking, performing);
    span::interval(Stage::Perform, batch, performing, span::now());
}

/// Batch `batch`, formed at `formed` (nanoseconds of [`span::now`]), was submitted to the
/// executor now: its wait in its group's queue.
pub(super) fn submitted(batch: u64, formed: u64) {
    span::interval(Stage::Queued, batch, formed, span::now());
}

/// The outputs of batch `batch`, applied from `started` (nanoseconds of [`span::now`]) until now.
pub(super) fn applied(batch: u64, started: u64) {
    span::interval(Stage::Output, batch, started, span::now());
}

/// The buffer pool's question `question` over `demands`, read at `read` (nanoseconds of
/// [`span::now`]), was answered now, with the bytes of the pages it asks for.
pub(super) fn answered(question: u64, demands: &[storage::runtime::Demand], read: u64) {
    let bytes = demands.iter().map(|demand| demand.bytes).sum();
    span::bytes(Stage::Answer, question, bytes);
    span::interval(Stage::Answer, question, read, span::now());
}

/// `batch` was formed from `began` (nanoseconds of [`span::now`]) until now, of the requests
/// `cache` holds: its formation, and a membership record of each traced request in it, which a
/// reader joins to the formation by the batch's id (`span::spans`).
pub(super) fn formed(batch: &Batch, began: u64, cache: &HashMap<RequestId, Entry>) {
    let id = batch.id.0;
    for request in &batch.requests {
        let trace = cache.get(request).map_or(0, |entry| entry.input.trace);
        if trace != 0 {
            span::member(trace, id);
        }
    }
    span::interval(Stage::Batch, id, began, span::now());
}
