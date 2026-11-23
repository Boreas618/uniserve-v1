//! The records of background requests (video jobs), which the leader daemon holds.
//!
//! A background request is computed apart from the connection that created it: the client
//! reads its record later, by its identifier, on any connection. Its record lives here, beside
//! the leader's other request records, so that it outlives the connection, the engine process
//! that computes the request and the epoch it runs in: an epoch change migrates the request
//! through the leader's `Migrator` like any request, and the job's driver goes on reading its
//! events and updating its record. A record is created `queued`, turns `in_progress` at the
//! request's first event, and ends `completed` with the media it generated or `failed` with
//! why; a finished record and its media are kept for `server_config.video_jobs.retention`,
//! then removed. Cancelling a job removes its record at once and ends its request.
//!
//! The records are bounded by `server_config.video_jobs` (`proto::config::VideoJobs`): at
//! most `max_jobs` records at once, and at most `max_retained_bytes` of media held by
//! completed records together. The bounds are read at each operation, so a step revision of
//! them applies from the next operation on; a record already kept is never removed for a
//! lowered bound before its retention ends.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use proto::config::VideoJobs;
use proto::request::wire::{JobFailure, JobRecord, JobStatus};
use proto::request::{ArtifactMedia, Event, FinishReason, RejectionKind};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use super::migration::RequestEvents;

/// The media a completed job generated, held with its record until the record is removed.
#[derive(Clone, Debug)]
pub(crate) struct Media {
    pub(crate) content_type: String,
    pub(crate) bytes: Arc<dyn ArtifactMedia>,
}

impl Media {
    /// Its length in bytes, which the retained budget counts.
    fn len(&self) -> usize {
        self.bytes.bytes().len()
    }
}

/// One job: its record, the media its request generated, and what ends its request.
struct Entry {
    record: JobRecord,
    /// The media of a completed job; `None` before it completed and for a failed one.
    media: Option<Media>,
    /// Cancelled when the record is removed before the job finished: its driver ends the
    /// request.
    cancel: CancellationToken,
    /// When its request first reported, which its inference time counts from.
    started: Option<Instant>,
}

#[derive(Default)]
struct State {
    /// The records by their order of creation: a listing states them so.
    entries: BTreeMap<u64, Entry>,
    /// The creation order of each record, by its identifier.
    order: BTreeMap<String, u64>,
    /// The next creation's order.
    next: u64,
    /// Bytes of media the completed records hold together.
    retained: usize,
}

impl State {
    fn entry(&mut self, id: &str) -> Option<&mut Entry> {
        let order = *self.order.get(id)?;
        self.entries.get_mut(&order)
    }

    /// Removes the record `id`, releasing its media's bytes.
    fn remove(&mut self, id: &str) -> Option<Entry> {
        let order = self.order.remove(id)?;
        let entry = self.entries.remove(&order)?;
        if let Some(media) = &entry.media {
            self.retained = self.retained.saturating_sub(media.len());
        }
        Some(entry)
    }

    /// Removes every finished record whose retention ended at `now` (Unix seconds).
    fn expire(&mut self, now: u64) {
        let expired: Vec<String> = self
            .entries
            .values()
            .filter(|entry| {
                entry
                    .record
                    .expires_at
                    .is_some_and(|expires| expires <= now)
            })
            .map(|entry| entry.record.id.clone())
            .collect();
        for id in expired {
            self.remove(&id);
        }
    }
}

/// Why an operation on the records was refused, as the handler states it to the client.
fn refusal(status: u32, code: &str, message: impl Into<String>) -> JobFailure {
    JobFailure {
        status,
        code: code.to_owned(),
        message: message.into(),
        param: None,
    }
}

/// The refusal of an operation that names no record the daemon keeps.
fn not_found(id: &str) -> JobFailure {
    refusal(404, "job_not_found", format!("no job `{id}` is kept"))
}

/// The records of the deployment's background requests ([module](self)).
#[derive(Default)]
pub(crate) struct Jobs {
    state: Mutex<State>,
}

impl Jobs {
    /// Records a new job from `record`, the fields its request's lowering states (`model`,
    /// `seconds`, `num_frames`, `fps`, `size`, `total_steps`), created at `now` (Unix seconds):
    /// `queued`, under a new identifier. Returns the record and the token that ends its request
    /// when the record is cancelled.
    ///
    /// # Errors
    ///
    /// 429 `job_capacity_exceeded` when `limits.max_jobs` records are kept once the expired
    /// ones are removed.
    pub(crate) fn create(
        &self,
        mut record: JobRecord,
        limits: &VideoJobs,
        now: u64,
    ) -> Result<(JobRecord, CancellationToken), JobFailure> {
        let mut state = service::lock(&self.state);
        state.expire(now);
        if state.entries.len() >= limits.max_jobs {
            return Err(refusal(
                429,
                "job_capacity_exceeded",
                format!(
                    "{} jobs are kept, as many as `server_config.video_jobs.max_jobs` allows; \
                     retry once one is cancelled or expires",
                    state.entries.len()
                ),
            ));
        }

        record.id = uuid::Uuid::new_v4().simple().to_string();
        record.created_at = now;
        record.completed_at = None;
        record.expires_at = None;
        record.status = JobStatus::Queued as i32;
        record.phase = None;
        record.completed_steps = 0;
        record.inference_time_s = None;
        record.error = None;

        let cancel = CancellationToken::new();
        let order = state.next;
        state.next += 1;
        state.order.insert(record.id.clone(), order);
        state.entries.insert(
            order,
            Entry {
                record: record.clone(),
                media: None,
                cancel: cancel.clone(),
                started: None,
            },
        );
        Ok((record, cancel))
    }

    /// The record `id`, as kept at `now`.
    ///
    /// # Errors
    ///
    /// 404 `job_not_found` when no record `id` is kept.
    pub(crate) fn retrieve(&self, id: &str, now: u64) -> Result<JobRecord, JobFailure> {
        let mut state = service::lock(&self.state);
        state.expire(now);
        state
            .entry(id)
            .map(|entry| entry.record.clone())
            .ok_or_else(|| not_found(id))
    }

    /// Every record kept at `now`, in the order they were created.
    pub(crate) fn list(&self, now: u64) -> Vec<JobRecord> {
        let mut state = service::lock(&self.state);
        state.expire(now);
        state
            .entries
            .values()
            .map(|entry| entry.record.clone())
            .collect()
    }

    /// Removes the record `id` and ends its request when it has not finished; returns the
    /// record as it was.
    ///
    /// # Errors
    ///
    /// 404 `job_not_found` when no record `id` is kept.
    pub(crate) fn cancel(&self, id: &str, now: u64) -> Result<JobRecord, JobFailure> {
        let mut state = service::lock(&self.state);
        state.expire(now);
        let entry = state.remove(id).ok_or_else(|| not_found(id))?;
        entry.cancel.cancel();
        Ok(entry.record)
    }

    /// The media of the completed job `id`, with its record.
    ///
    /// # Errors
    ///
    /// 404 `job_not_found` when no record `id` is kept; 409 `job_not_completed` when the job
    /// has not completed, or failed.
    pub(crate) fn content(&self, id: &str, now: u64) -> Result<(JobRecord, Media), JobFailure> {
        let mut state = service::lock(&self.state);
        state.expire(now);
        let entry = state.entry(id).ok_or_else(|| not_found(id))?;
        match &entry.media {
            Some(media) => Ok((entry.record.clone(), media.clone())),
            None => Err(refusal(
                409,
                "job_not_completed",
                format!(
                    "job `{id}` has no video: it is {}",
                    status_name(&entry.record)
                ),
            )),
        }
    }

    /// The job `id`'s request reported: it is `in_progress` from its first report on, in
    /// `phase` with `completed_steps` of its steps done when the report states its progress.
    fn progress(&self, id: &str, progress: Option<(String, u32)>) {
        let mut state = service::lock(&self.state);
        let Some(entry) = state.entry(id) else {
            return;
        };
        entry.started.get_or_insert_with(Instant::now);
        if entry.record.status == JobStatus::Queued as i32 {
            entry.record.status = JobStatus::InProgress as i32;
        }
        if let Some((phase, completed_steps)) = progress {
            entry.record.phase = Some(phase);
            // Steps only advance: a request that migrated reports its stored steps again.
            entry.record.completed_steps = entry.record.completed_steps.max(completed_steps);
        }
    }

    /// The job `id` completed at `now` with `media`, which its record keeps for
    /// `limits.retention`; when the media does not fit `limits.max_retained_bytes` beside what
    /// the completed records hold, the job fails with 507 `artifact_capacity_exceeded` instead.
    fn complete(&self, id: &str, media: Media, limits: &VideoJobs, now: u64) {
        let mut state = service::lock(&self.state);
        state.expire(now);
        let retained = state.retained;
        let Some(entry) = state.entry(id) else {
            return;
        };
        let length = media.len();
        if retained.saturating_add(length) > limits.max_retained_bytes {
            let failure = refusal(
                507,
                "artifact_capacity_exceeded",
                format!(
                    "the video's {length} bytes do not fit beside the {retained} bytes the \
                     kept jobs hold, within `server_config.video_jobs.max_retained_bytes` ({})",
                    limits.max_retained_bytes
                ),
            );
            finish(entry, Err(failure), limits, now);
            return;
        }
        finish(entry, Ok(media), limits, now);
        state.retained += length;
    }

    /// The job `id` failed at `now` with `failure`; its record is kept for `limits.retention`.
    fn fail(&self, id: &str, failure: JobFailure, limits: &VideoJobs, now: u64) {
        let mut state = service::lock(&self.state);
        if let Some(entry) = state.entry(id) {
            finish(entry, Err(failure), limits, now);
        }
    }
}

/// Ends `entry`'s job at `now`: completed with its media, or failed.
fn finish(entry: &mut Entry, outcome: Result<Media, JobFailure>, limits: &VideoJobs, now: u64) {
    let record = &mut entry.record;
    match outcome {
        Ok(media) => {
            record.status = JobStatus::Completed as i32;
            record.completed_steps = record.total_steps;
            entry.media = Some(media);
        }
        Err(failure) => {
            record.status = JobStatus::Failed as i32;
            record.error = Some(failure);
        }
    }
    record.phase = None;
    record.completed_at = Some(now);
    record.expires_at = Some(now.saturating_add(limits.retention.as_secs()));
    record.inference_time_s = entry.started.map(|started| started.elapsed().as_secs_f64());
}

/// The status a record states, as the job API names it.
fn status_name(record: &JobRecord) -> &'static str {
    match JobStatus::try_from(record.status) {
        Ok(JobStatus::Queued) | Err(_) => "queued",
        Ok(JobStatus::InProgress) => "in_progress",
        Ok(JobStatus::Completed) => "completed",
        Ok(JobStatus::Failed) => "failed",
    }
}

/// The current time in Unix seconds, which records state.
pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// Drives the job `id` over its request's `events` until the request ends or the record is
/// cancelled (`cancel`), and records what the events state: its progress (`MediaProgress`), the
/// media it generated (`Artifact`, the last one of its request), and how it ended. `limits`
/// reads the deployment's bounds as they stand when the job ends.
///
/// A request that finishes without media, ends otherwise than completed, is refused or loses
/// its stream fails its job. A cancelled record ends the request (its stream is cancelled).
pub(crate) async fn drive(
    jobs: Arc<Jobs>,
    id: String,
    mut events: RequestEvents,
    cancel: CancellationToken,
    limits: impl Fn() -> VideoJobs,
) {
    let mut media: Option<Media> = None;
    let outcome = loop {
        let event = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                events.cancel();
                info!(job = %id, "a cancelled job's request ended");
                return;
            }
            event = events.recv() => event,
        };
        let Some(event) = event else {
            break Err(refusal(
                500,
                "server_error",
                "the job's request ended without finishing",
            ));
        };
        match event {
            Event::MediaProgress {
                phase,
                completed_steps,
            } => jobs.progress(&id, Some((phase, completed_steps))),
            Event::Artifact(artifact) => {
                jobs.progress(&id, None);
                media = Some(Media {
                    content_type: artifact.content_type,
                    bytes: artifact.media,
                });
            }
            Event::Finished { reason, .. } => {
                break match (reason, media.take()) {
                    (
                        FinishReason::Completed
                        | FinishReason::Stop
                        | FinishReason::Eos
                        | FinishReason::MaxTokens,
                        Some(media),
                    ) => Ok(media),
                    (
                        FinishReason::Completed
                        | FinishReason::Stop
                        | FinishReason::Eos
                        | FinishReason::MaxTokens,
                        None,
                    ) => Err(refusal(
                        500,
                        "server_error",
                        "the job's request finished without generating media",
                    )),
                    (FinishReason::Cancelled | FinishReason::Aborted, _) => Err(refusal(
                        500,
                        "server_error",
                        "the job's request was aborted",
                    )),
                    (other, _) => Err(refusal(
                        500,
                        "server_error",
                        format!("the job's request ended: {other:?}"),
                    )),
                };
            }
            Event::Rejected { kind, message } => {
                let (status, code) = match kind {
                    RejectionKind::Invalid => (400, "invalid_request_error"),
                    RejectionKind::Overloaded => (503, "server_overloaded"),
                    RejectionKind::Rejected => (503, "request_rejected"),
                };
                break Err(refusal(status, code, message));
            }
            Event::Error { message } => break Err(refusal(500, "server_error", message)),
            // Not terminal: the engine also fails the call whose media it could not read.
            Event::ArtifactUnavailable { message } => {
                warn!(job = %id, %message, "a job's media could not be read");
            }
            // Its first report puts the job in progress.
            _ => jobs.progress(&id, None),
        }
    };

    let now = unix_now();
    match outcome {
        Ok(media) => jobs.complete(&id, media, &limits(), now),
        Err(failure) => {
            warn!(job = %id, code = %failure.code, message = %failure.message, "a job failed");
            jobs.fail(&id, failure, &limits(), now);
        }
    }
}

#[cfg(test)]
mod tests;
