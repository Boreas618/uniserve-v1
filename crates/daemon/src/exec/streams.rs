//! The responses in flight across an exec of the daemon's process.
//!
//! # Mechanism
//!
//! The image that executes the next pauses every response it is writing: the response stops at
//! an engine event boundary, with every body frame of the events it consumed already produced,
//! and reports its state — the request's engine identity and the position it consumed, the
//! incremental decoder, the output parsers, the assembled blocks, the chunk layer, the image
//! counters and the HTTP framing — with a descriptor of its socket. The next image takes each
//! response over: it takes the request's engine event stream over from the consumed position
//! ([`crate::engine::client::EngineClient::take_over`], `uniserve.request.Command.Takeover`), so
//! the request keeps generating and no token is computed twice, resumes the session from the
//! state, writes the bytes the previous image did not write, and goes on producing frames on the
//! same socket.
//!
//! # Boundary
//!
//! A response stops between two engine events, never inside one: every chunk an event produced
//! is a frame before the boundary, and the buffered chunk of an update whose metadata has not
//! arrived cannot outlive its event. The keep-alive comment of a streamed response is the
//! connection's, not the body's, so a pause never has to break one.
//!
//! # Limits
//!
//! The responses handed over are a chat completion streamed as server-sent events, one written
//! as a single JSON body, and a video artifact's body, whose state names the job and the byte
//! the previous image reached; the next image streams the job's retained media from there. A
//! response whose state cannot be frozen ends at the boundary.

use std::os::fd::OwnedFd;
use std::sync::Arc;

use anyhow::Context as _;
use prost::Message as _;
use proto::handoff;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::api::openai::video_jobs::VideoJobs;
use crate::http::handoff::FrozenStream;
use crate::http::stream::ResponseStream;
use crate::leader::Leader;

/// One response the image froze, as it travels to the next image.
///
/// The state is `uniserve.handoff.Stream`'s own encoding: the handoff's serializer is not a
/// protocol schema, so the state travels as bytes and the next image reads it with the build it
/// serves with.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct StreamHandoff {
    /// The request's identity as the deployment named it, for the record.
    pub(crate) request_id: String,
    /// When the image stopped the response's socket, as `CLOCK_MONOTONIC` nanoseconds; the next
    /// image records its first frame on the same clock, so the pause is one measurement.
    pub(crate) frozen_at_ns: u64,
    /// The response's state (`uniserve.handoff.Stream`).
    pub(crate) state: Vec<u8>,
}

impl StreamHandoff {
    /// The handoff state of one frozen response.
    pub(crate) fn of(frozen: &FrozenStream) -> Self {
        Self {
            request_id: frozen.request_id.clone(),
            frozen_at_ns: frozen.frozen_at_ns,
            state: frozen.state.encode_to_vec(),
        }
    }
}

/// A response the next image took over, which its HTTP server serves.
pub(crate) struct Adopted {
    /// The request's identity, as the deployment named it.
    pub(crate) request_id: String,
    /// When the previous image stopped the socket, as `CLOCK_MONOTONIC` nanoseconds.
    pub(crate) frozen_at_ns: u64,
    /// The response's HTTP framing, with the bytes the previous image did not write.
    pub(crate) http: handoff::Http,
    /// The resumed body.
    pub(crate) body: ResponseStream,
    /// A descriptor of the connection's socket.
    pub(crate) descriptor: OwnedFd,
}

/// Takes the responses `records` describe over, whose sockets follow in `next`.
///
/// Every record's state is read before anything moves. Each response's engine stream is then
/// taken over first, so a response only moves once the engine serves it; a response whose
/// takeover fails (its engine stream or its job's media is not here) ends.
///
/// # Errors
///
/// A record whose state is no `uniserve.handoff.Stream`, or one that states no HTTP framing or
/// no application.
pub(crate) fn adopt(
    leader: &Arc<Leader>,
    records: Vec<StreamHandoff>,
    jobs: &Arc<VideoJobs>,
    keep_alive: std::time::Duration,
    next: &mut impl FnMut() -> anyhow::Result<OwnedFd>,
) -> anyhow::Result<Vec<Adopted>> {
    let states = records
        .iter()
        .map(read)
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut adopted = Vec::new();
    for (record, state) in records.into_iter().zip(states) {
        match take_over(leader, jobs, &record, state, keep_alive, next) {
            Ok(response) => adopted.push(response),
            Err(error) => {
                warn!(
                    request_id = %record.request_id,
                    error = %error,
                    "a response of the handoff cannot be taken over; it ends"
                );
            }
        }
    }
    Ok(adopted)
}

/// One response's state as the handoff states it: the request's identity, its
/// HTTP framing and its application.
struct Read {
    request_id: String,
    http: handoff::Http,
    application: handoff::stream::Application,
}

/// Reads `record`'s state.
///
/// # Errors
///
/// A state that is no `uniserve.handoff.Stream`, or one that states no HTTP
/// framing or no application.
fn read(record: &StreamHandoff) -> anyhow::Result<Read> {
    let state = handoff::Stream::decode(record.state.as_slice()).with_context(|| {
        format!(
            "reading the state of response {} of the handoff",
            record.request_id
        )
    })?;
    Ok(Read {
        http: state.http.with_context(|| {
            format!(
                "response {} of the handoff states no HTTP framing",
                record.request_id
            )
        })?,
        application: state.application.with_context(|| {
            format!(
                "response {} of the handoff states no application",
                record.request_id
            )
        })?,
        request_id: state.request_id,
    })
}

/// Takes one response of the handoff over: its engine stream first, then its body
/// from the state, then its connection.
fn take_over(
    leader: &Arc<Leader>,
    jobs: &Arc<VideoJobs>,
    record: &StreamHandoff,
    state: Read,
    keep_alive: std::time::Duration,
    next: &mut impl FnMut() -> anyhow::Result<OwnedFd>,
) -> anyhow::Result<Adopted> {
    let Read {
        request_id,
        http,
        application,
    } = state;
    let descriptor = next()?;
    let body = match application {
        handoff::stream::Application::ChatStream(chat) => {
            let events = leader.take_over_request(
                chat.engine_replica,
                &chat.engine_request_id,
                chat.consumed_events,
                chat.acknowledgement.as_ref(),
                &chat.request,
            )?;
            let started = crate::api::output::started_instant(
                chat.assembly
                    .as_ref()
                    .map_or(0, |assembly| assembly.started_unix_us),
            );
            let stats = leader.stat_logger(&request_id, chat.engine_replica, started);
            let run = crate::api::openai::run::GenerationRun::resume_stream(
                &chat,
                &leader.processor(),
                Box::new(events),
                Box::new(stats),
            )?;
            // Server-sent events: the body keeps its connection alive while
            // it waits for the engine.
            ResponseStream::start(Box::new(run), Some(keep_alive))
        }
        handoff::stream::Application::ChatResponse(chat) => {
            let events = leader.take_over_request(
                chat.engine_replica,
                &chat.engine_request_id,
                chat.consumed_events,
                chat.acknowledgement.as_ref(),
                &chat.request,
            )?;
            let started = crate::api::output::started_instant(
                chat.assembly
                    .as_ref()
                    .map_or(0, |assembly| assembly.started_unix_us),
            );
            let stats = leader.stat_logger(&request_id, chat.engine_replica, started);
            let run = crate::api::openai::run::GenerationRun::resume_collection(
                &chat,
                &leader.processor(),
                Box::new(events),
                Box::new(stats),
            )?;
            // One JSON body: no server-sent events, so no keep-alive comment.
            ResponseStream::start(Box::new(run), None)
        }
        handoff::stream::Application::VideoContent(content) => {
            // The artifact is this image's own retained media: the job was adopted
            // before its responses are, so a job that is not here is one whose
            // media did not come over.
            let media = jobs.content(&content.job_id).with_context(|| {
                format!(
                    "the retained media of the handoff's job {} is not here",
                    content.job_id
                )
            })?;
            let run = crate::api::openai::run::VideoContentRun::new(
                content.job_id.clone(),
                content.content_type.clone(),
                media,
            )
            .resumed_at(usize::try_from(content.offset).unwrap_or(usize::MAX));
            // Artifact bytes, not events: no server-sent keep-alive.
            ResponseStream::start(Box::new(run), None)
        }
    };
    info!(
        request_id = %record.request_id,
        frozen_at_ns = record.frozen_at_ns,
        "a response of the handoff is taken over"
    );
    Ok(Adopted {
        request_id: record.request_id.clone(),
        frozen_at_ns: record.frozen_at_ns,
        http,
        body,
        descriptor,
    })
}

/// Records that this image is serving one response of the handoff, at the moment it has written
/// the previous image's bytes and is about to write the response's first event of its own.
///
/// The record is one log line whose message is `handoff adopted ` and one JSON object, which the
/// deployment's exec test parses. Exactly one is written per response of the handoff, so `at_ns`
/// is the moment the response goes on and `pause_ms` is the pause its client sees.
pub(crate) fn adopted(request_id: &str, frozen_at_ns: u64) {
    let at_ns = crate::http::handoff::now_ns();
    info!(
        request_id,
        frozen_at_ns, at_ns, "a response of the handoff is served here"
    );
    info!(
        "handoff adopted {}",
        serde_json::json!({
            "request_id": request_id,
            "pid": std::process::id(),
            "at_ns": at_ns,
            "frozen_at_ns": frozen_at_ns,
            "pause_ms": at_ns.saturating_sub(frozen_at_ns) / 1_000_000,
        })
    );
}

/// Records that this image finished writing one adopted response.
///
/// The record is one log line whose message is `handoff finished ` and one JSON object, which
/// the deployment's exec test parses.
pub(crate) fn finished(request_id: &str) {
    info!(
        "handoff finished {}",
        serde_json::json!({
            "request_id": request_id,
            "pid": std::process::id(),
            "at_ns": crate::http::handoff::now_ns(),
        })
    );
}

#[cfg(test)]
mod tests {
    use proto::handoff::stream::Application;
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::config::VideoJobConfig;
    use crate::test_support::{
        configured_tokenizer, fake_client, leader_over, test_model, text_fake,
    };

    /// A handoff holding a response this image cannot read is refused whole: nothing is taken
    /// over and no socket is taken out of the handoff.
    #[tokio::test]
    async fn a_handoff_with_a_response_that_cannot_be_read_is_refused() {
        let client = std::sync::Arc::new(fake_client(
            testkit::args("refused-handoff"),
            testkit::Fixture::new(text_fake),
        ));
        let leader = std::sync::Arc::new(leader_over(
            test_model(crate::test_support::CHAT),
            configured_tokenizer(),
            "refused-handoff".into(),
            vec![client],
        ));
        let jobs = std::sync::Arc::new(VideoJobs::new(
            VideoJobConfig::default(),
            CancellationToken::new(),
        ));

        // Bytes that are not a `uniserve.handoff.Stream`.
        let record = StreamHandoff {
            request_id: "refused-handoff-request".to_owned(),
            frozen_at_ns: 1,
            state: b"not a stream's handoff".to_vec(),
        };
        let mut socket_taken = false;
        let keep_alive = crate::config::ServerConfig::default().stream_keep_alive;
        let adoption = adopt(&leader, vec![record], &jobs, keep_alive, &mut || {
            socket_taken = true;
            anyhow::bail!("a refused response must not take a descriptor")
        });

        let refused = format!("{:#}", adoption.err().expect("the handoff is refused"));
        assert!(refused.contains("refused-handoff-request"), "{refused}");
        assert!(
            !socket_taken,
            "the image takes no socket of a response it did not take over"
        );
    }

    /// The same refusal when the state is readable but names no application:
    /// the record is complete enough to decode and still cannot be resumed.
    #[tokio::test]
    async fn a_handoff_with_a_response_that_names_no_application_is_refused() {
        let client = std::sync::Arc::new(fake_client(
            testkit::args("refused-handoff-2"),
            testkit::Fixture::new(text_fake),
        ));
        let leader = std::sync::Arc::new(leader_over(
            test_model(crate::test_support::CHAT),
            configured_tokenizer(),
            "refused-handoff-2".into(),
            vec![client],
        ));
        let jobs = std::sync::Arc::new(VideoJobs::new(
            VideoJobConfig::default(),
            CancellationToken::new(),
        ));
        let state = StreamHandoff {
            request_id: "nameless-application".to_owned(),
            frozen_at_ns: 1,
            state: Vec::new(),
        };
        // A decoded stream with no application and no framing.
        let mut record = state;
        record.state = handoff::Stream {
            request_id: "nameless-application".to_owned(),
            http: None,
            application: None::<Application>,
        }
        .encode_to_vec();

        let mut socket_taken = false;
        let keep_alive = crate::config::ServerConfig::default().stream_keep_alive;
        let adoption = adopt(&leader, vec![record], &jobs, keep_alive, &mut || {
            socket_taken = true;
            anyhow::bail!("a refused response must not take a descriptor")
        });

        assert!(adoption.is_err(), "the handoff is refused");
        assert!(!socket_taken, "a response without framing does not move");
    }
}
