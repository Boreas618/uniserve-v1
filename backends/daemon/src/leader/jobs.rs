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
//! then removed. Cancelling a job removes its record at once and ends its request. A record's
//! durations are the sums of what its request's progress reports state
//! (`JobRecord::progress`): the engine that computes the request measures them, and the leader
//! keeps no clock of a job.
//!
//! The records are bounded by `server_config.video_jobs` (`proto::config::VideoJobs`): at
//! most `max_jobs` records at once, and at most `max_retained_bytes` of media held by
//! completed records together. The bounds are read at each operation, so a step revision of
//! them applies from the next operation on; a record already kept is never removed for a
//! lowered bound before its retention ends.
//!
//! A hot restart of the daemon (its `exec`) hands the records to the next image: each record,
//! the media it holds (by the descriptor of its shared memory, which the exec keeps open), and
//! for a job still running the position its driver stopped its request's event stream at
//! ([`Jobs::save`]). The next image restores them ([`Jobs::restore`]) and takes each running
//! request's stream over where it stopped ([`resume`]), as it takes over a response in flight;
//! an exec that does not happen resumes them in this image the same way.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use proto::config::VideoJobs;
use proto::request::wire::{JobFailure, JobRecord, JobStatus};
use proto::request::{ArtifactMedia, Event, FinishReason, RejectionKind};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use super::Leader;
use super::replica::Replica;
use super::wal::{RequestCheckpoint, RequestEvents};

/// Where a running job's driver stopped its request's event stream for an exec, as a change
/// stream's resume token (MongoDB's `resumeToken`) names where a consumer goes on: the engine
/// request on its replica, the events the driver consumed, and the request's record (the
/// request interface's message), from which the next image takes the stream over.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ResumeToken {
    pub(crate) replica: usize,
    pub(crate) engine_request: u64,
    pub(crate) consumed: u64,
    pub(crate) record: Option<Vec<u8>>,
    /// What the request's events carry across the exec beside its stream and record.
    #[serde(default)]
    pub(crate) continuity: RequestCheckpoint,
}

/// A job as an exec hands it to the next image, as a save hands a suspended domain's state to
/// its restore (Xen's `xl save` and `xl restore`; CRIU's dump and restore) ([`Jobs::save`],
/// [`Jobs::restore`]).
#[derive(Clone, Debug)]
pub(crate) struct SavedJob {
    pub(crate) record: JobRecord,
    /// A completed job's media, or the media a running job's request generated before it
    /// finished.
    pub(crate) media: Option<Media>,
    /// Where a running job's stream stopped; `None` for a finished job.
    pub(crate) stream: Option<ResumeToken>,
}

/// What a driver answers an exec's pause with: where it stopped its stream.
type Pause = oneshot::Sender<oneshot::Sender<ResumeToken>>;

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
    /// The media a running job's request generated, kept until it finishes.
    generated: Option<Media>,
    /// Cancelled when the record is removed before the job finished: its driver ends the
    /// request.
    cancel: CancellationToken,
    /// Stops the job's driver at an event boundary for an exec; `None` when no driver runs.
    pause: Option<Pause>,
}

impl Entry {
    fn new(record: JobRecord) -> Self {
        Self {
            record,
            media: None,
            generated: None,
            cancel: CancellationToken::new(),
            pause: None,
        }
    }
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
    /// The streams of running jobs an exec's pause stopped, which [`resume`] takes over.
    handed: Vec<(String, ResumeToken)>,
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
        record.stage_durations.clear();
        record.error = None;

        let entry = Entry::new(record.clone());
        let cancel = entry.cancel.clone();
        let order = state.next;
        state.next += 1;
        state.order.insert(record.id.clone(), order);
        state.entries.insert(order, entry);
        Ok((record, cancel))
    }

    /// Registers the driver of job `id`: the receiver an exec's pause reaches it on, `None` when
    /// no record `id` is kept.
    fn attach(&self, id: &str) -> Option<oneshot::Receiver<oneshot::Sender<ResumeToken>>> {
        let mut state = service::lock(&self.state);
        let entry = state.entry(id)?;
        let (pause, paused) = oneshot::channel();
        entry.pause = Some(pause);
        Some(paused)
    }

    /// Stops every running job's driver at an event boundary for an exec and returns every
    /// record, in creation order, with its media and, for a running job, where its stream
    /// stopped. The stopped streams are also kept for [`resume`], which an exec that does not
    /// happen runs in this image.
    pub(crate) async fn save(&self) -> Vec<SavedJob> {
        let pauses: Vec<(String, Pause)> = {
            let mut state = service::lock(&self.state);
            state
                .entries
                .values_mut()
                .filter_map(|entry| Some((entry.record.id.clone(), entry.pause.take()?)))
                .collect()
        };
        // A driver waits on nothing but its request's next event, whose wait it leaves for the
        // pause at once ([`drive`]), so each answer comes without a time bound of its own; a
        // driver that ends its job instead drops the reply's sender with its pause.
        let stopped = pauses.into_iter().map(|(id, pause)| async move {
            let (reply, stopped) = oneshot::channel();
            pause.send(reply).ok()?;
            let stream = stopped.await.ok()?;
            Some((id, stream))
        });
        let handed: BTreeMap<String, ResumeToken> = futures::future::join_all(stopped)
            .await
            .into_iter()
            .flatten()
            .collect();

        let mut state = service::lock(&self.state);
        state.handed = handed.clone().into_iter().collect();
        state
            .entries
            .values()
            .map(|entry| SavedJob {
                record: entry.record.clone(),
                media: entry.media.clone().or_else(|| entry.generated.clone()),
                stream: handed.get(&entry.record.id).cloned(),
            })
            .collect()
    }

    /// Replaces the records with `kept`, as an exec handed them over, at `now` (Unix seconds).
    /// A running job comes back with its stream for [`resume`]; one whose driver did not stop
    /// at a boundary has no stream to go on with and fails.
    pub(crate) fn restore(&self, kept: Vec<SavedJob>, limits: &VideoJobs, now: u64) {
        let mut state = State::default();
        for job in kept {
            let finished = matches!(
                JobStatus::try_from(job.record.status),
                Ok(JobStatus::Completed | JobStatus::Failed)
            );
            let id = job.record.id.clone();
            let mut entry = Entry::new(job.record);
            if entry.record.status == JobStatus::Completed as i32 {
                state.retained += job.media.as_ref().map_or(0, Media::len);
                entry.media = job.media;
            } else if !finished {
                entry.generated = job.media;
                match job.stream {
                    Some(stream) => state.handed.push((id.clone(), stream)),
                    None => finish(
                        &mut entry,
                        Err(refusal(
                            500,
                            "server_error",
                            "the job's request was not handed over at the daemon's restart",
                        )),
                        limits,
                        now,
                    ),
                }
            }
            let order = state.next;
            state.next += 1;
            state.order.insert(id, order);
            state.entries.insert(order, entry);
        }
        *service::lock(&self.state) = state;
    }

    /// The streams [`resume`] takes over, with each job's cancellation; the streams of records
    /// cancelled meanwhile are left out.
    fn take_handed(&self) -> Vec<(String, ResumeToken, CancellationToken)> {
        let mut state = service::lock(&self.state);
        let handed = std::mem::take(&mut state.handed);
        handed
            .into_iter()
            .filter_map(|(id, stream)| {
                let cancel = state.entry(&id)?.cancel.clone();
                Some((id, stream, cancel))
            })
            .collect()
    }

    /// Keeps the media job `id`'s request generated until it finishes.
    fn generated(&self, id: &str, media: Media) {
        let mut state = service::lock(&self.state);
        if let Some(entry) = state.entry(id) {
            entry.generated = Some(media);
        }
    }

    /// The media job `id`'s request generated, taken at its finish.
    fn take_generated(&self, id: &str) -> Option<Media> {
        let mut state = service::lock(&self.state);
        state.entry(id)?.generated.take()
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

    /// The job `id`'s request reported: it is `in_progress` from its first report on, and
    /// `update` writes to its record what the report states of its progress.
    fn reported(&self, id: &str, update: impl FnOnce(&mut JobRecord)) {
        let mut state = service::lock(&self.state);
        let Some(entry) = state.entry(id) else {
            return;
        };
        if entry.record.status == JobStatus::Queued as i32 {
            entry.record.status = JobStatus::InProgress as i32;
        }
        update(&mut entry.record);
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
/// cancelled (`cancel`), and records what the events state: its progress and the time its
/// progress reports account for (`MediaProgress`), the media it generated (`Artifact`, the last
/// one of its request), and how it ended. `limits` reads the deployment's bounds as they stand
/// when the job ends.
///
/// A request that finishes without media, ends otherwise than completed, is refused or loses
/// its stream fails its job. A cancelled record ends the request (its stream is cancelled). An
/// exec's save ([`Jobs::save`]) stops the driver at an event boundary, handing its stream over
/// on the replica of `replicas` (the serving replicas, as the exec hands them over) that serves
/// the request at that moment; a request no handed-over replica serves fails its job instead.
pub(crate) async fn drive(
    jobs: Arc<Jobs>,
    id: String,
    mut events: RequestEvents,
    cancel: CancellationToken,
    replicas: impl Fn() -> Vec<Arc<Replica>>,
    limits: impl Fn() -> VideoJobs,
) {
    let mut pause = jobs.attach(&id);
    let outcome = loop {
        let pausable = pause.is_some();
        let paused = async {
            match pause.as_mut() {
                Some(paused) => paused.await.ok(),
                None => None,
            }
        };
        let event = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                events.cancel();
                info!(job = %id, "a cancelled job's request ended");
                return;
            }
            reply = paused, if pausable => {
                let Some(reply) = reply else {
                    // The pause's sender went with a replaced record: nothing pauses this one.
                    pause = None;
                    continue;
                };
                let replica = match events.placement(&replicas()) {
                    Ok(replica) => replica,
                    Err(error) => {
                        events.cancel();
                        break Err(refusal(
                            500,
                            "server_error",
                            format!("the job's request cannot be handed over: {error}"),
                        ));
                    }
                };
                let stream = replica.and_then(|replica| events.checkpoint(replica)).map(|saved| ResumeToken {
                    replica: saved.replica,
                    engine_request: saved.engine_request,
                    consumed: saved.consumed,
                    record: saved.record,
                    continuity: saved.continuity,
                });
                match stream {
                    Some(stream) => {
                        let _ = reply.send(stream);
                        info!(job = %id, "a job's request is handed over at the daemon's restart");
                        return;
                    }
                    // A request that ended has nothing to hand over: its end is the next event.
                    None => {
                        pause = None;
                        continue;
                    }
                }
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
                elapsed,
            } => jobs.reported(&id, |record| {
                record.progress(phase, completed_steps, elapsed);
            }),
            Event::Artifact(artifact) => {
                jobs.reported(&id, |_| ());
                let media = Media {
                    content_type: artifact.content_type,
                    bytes: artifact.media,
                };
                jobs.generated(&id, media);
            }
            Event::Finished { reason, .. } => {
                break match (reason, jobs.take_generated(&id)) {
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
            _ => jobs.reported(&id, |_| ()),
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

/// Takes over the streams of the running jobs an exec's save stopped ([`Jobs::save`],
/// [`Jobs::restore`]) on `leader`'s replicas and drives each again; a stream that cannot be
/// taken over fails its job.
pub(crate) fn resume(leader: &Arc<Leader>) {
    let jobs = Arc::clone(leader.jobs());
    for (id, stream, cancel) in jobs.take_handed() {
        let record = stream.record.as_deref().and_then(|bytes| {
            let wire: proto::request::wire::Request = prost::Message::decode(bytes).ok()?;
            proto::request::Request::from_wire(wire).ok()
        });
        let taken = leader.take_over(
            stream.replica,
            proto::request::RequestId(stream.engine_request),
            stream.consumed,
            record,
            &stream.continuity,
        );
        let limits = leader.server_config().video_jobs;
        match taken {
            Ok(events) => {
                let bounds = Arc::clone(leader);
                let serving = Arc::clone(leader);
                tokio::spawn(drive(
                    Arc::clone(&jobs),
                    id,
                    events,
                    cancel,
                    move || serving.replicas(),
                    move || bounds.server_config().video_jobs,
                ));
            }
            Err(error) => {
                warn!(job = %id, %error, "a job's request could not be taken over");
                let failure = refusal(500, "server_error", error.to_string());
                jobs.fail(&id, failure, &limits, unix_now());
            }
        }
    }
}

#[cfg(test)]
mod tests;
