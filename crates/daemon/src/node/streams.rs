//! The responses in flight across an exec of the daemon's process.

use std::os::fd::OwnedFd;
use std::sync::Arc;

use anyhow::Context as _;
use prost::Message as _;
use proto::handoff;
use tracing::{info, warn};

use crate::http::handlers::Handled;
use crate::http::handlers::run::VideoContentRun;
use crate::http::handlers::video_jobs::VideoJobs;
use crate::http::stream::ResponseStream;
use crate::leader::Leader;

/// One response the next image took over, which its HTTP server serves.
pub(crate) struct Takeover {
    pub(crate) request_id: String,
    pub(crate) stopped_ns: u64,
    pub(crate) http: handoff::Http,
    pub(crate) body: ResponseStream,
    pub(crate) descriptor: OwnedFd,
}

/// Takes the responses of `states` over, whose sockets follow in `next`.
pub(crate) fn adopt(
    leader: &Arc<Leader>,
    states: &[Vec<u8>],
    jobs: &Arc<VideoJobs>,
    keep_alive: std::time::Duration,
    next: &mut impl FnMut() -> anyhow::Result<OwnedFd>,
) -> anyhow::Result<Vec<Takeover>> {
    let states = states
        .iter()
        .enumerate()
        .map(|(index, state)| read(index, state))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut adopted = Vec::new();
    for state in states {
        let request_id = state.0.request_id.clone();
        match take_over(leader, jobs, state, keep_alive, next) {
            Ok(response) => adopted.push(response),
            Err(error) => {
                warn!(
                    %request_id,
                    error = %error,
                    "a response of the handoff cannot be taken over; it ends"
                );
            }
        }
    }
    Ok(adopted)
}

fn read(
    index: usize,
    state: &[u8],
) -> anyhow::Result<(handoff::Stream, handoff::Http, handoff::stream::Application)> {
    let mut state = handoff::Stream::decode(state)
        .with_context(|| format!("reading the state of response {index} of the handoff"))?;
    let http = state.http.take().with_context(|| {
        format!(
            "response {} of the handoff states no HTTP framing",
            state.request_id
        )
    })?;
    let application = state.application.take().with_context(|| {
        format!(
            "response {} of the handoff states no application",
            state.request_id
        )
    })?;
    Ok((state, http, application))
}

fn take_over(
    leader: &Arc<Leader>,
    jobs: &Arc<VideoJobs>,
    (record, http, application): (handoff::Stream, handoff::Http, handoff::stream::Application),
    keep_alive: std::time::Duration,
    next: &mut impl FnMut() -> anyhow::Result<OwnedFd>,
) -> anyhow::Result<Takeover> {
    let request_id = &record.request_id;
    let descriptor = next()?;
    let body = match application {
        handoff::stream::Application::Handled(handled) => {
            let events = leader.take_over_request(
                handled.engine_replica,
                &handled.engine_request_id,
                handled.consumed_events,
                handled.acknowledgement.as_ref(),
                &handled.request,
            )?;
            let started = crate::api::output::started_instant(
                handled
                    .assembly
                    .as_ref()
                    .map_or(0, |assembly| assembly.started_unix_us),
            );
            let stats = leader.stat_logger(request_id, handled.engine_replica, started);
            let run = Handled::resume(
                &handled,
                leader.processors(),
                &leader.processor(),
                Box::new(events),
                Box::new(stats),
            )?;
            let keep_alive = handled.events.then_some(keep_alive);
            ResponseStream::start(Box::new(run), keep_alive)
        }
        handoff::stream::Application::VideoContent(content) => {
            let media = jobs.content(&content.job_id).with_context(|| {
                format!(
                    "the retained media of the handoff's job {} is not here",
                    content.job_id
                )
            })?;
            let run =
                VideoContentRun::new(content.job_id.clone(), content.content_type.clone(), media)
                    .resumed_at(usize::try_from(content.offset).unwrap_or(usize::MAX));
            ResponseStream::start(Box::new(run), None)
        }
    };
    info!(
        request_id = %record.request_id,
        stopped_ns = record.stopped_ns,
        "a response of the handoff is taken over"
    );
    Ok(Takeover {
        request_id: record.request_id.clone(),
        stopped_ns: record.stopped_ns,
        http,
        body,
        descriptor,
    })
}

/// Records that this image is serving one response of the handoff.
pub(crate) fn adopted(request_id: &str, stopped_ns: u64) {
    let at_ns = crate::http::handoff::now_ns();
    info!(
        request_id,
        stopped_ns, at_ns, "a response of the handoff is served here"
    );
    info!(
        "handoff adopted {}",
        serde_json::json!({
            "request_id": request_id,
            "pid": std::process::id(),
            "at_ns": at_ns,
            "stopped_ns": stopped_ns,
            "pause_ms": at_ns.saturating_sub(stopped_ns) / 1_000_000,
        })
    );
}

/// Records that this image finished writing one adopted response.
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

        let state = b"not a stream's handoff".to_vec();
        let mut socket_taken = false;
        let keep_alive = crate::config::ServerConfig::default().stream_keep_alive;
        let adoption = adopt(&leader, &[state], &jobs, keep_alive, &mut || {
            socket_taken = true;
            anyhow::bail!("a refused response must not take a descriptor")
        });

        let refused = format!("{:#}", adoption.err().expect("the handoff is refused"));
        assert!(refused.contains("response 0 of the handoff"), "{refused}");
        assert!(
            !socket_taken,
            "the image takes no socket of a response it did not take over"
        );
    }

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
        let state = handoff::Stream {
            request_id: "nameless-application".to_owned(),
            stopped_ns: 1,
            http: None,
            application: None::<Application>,
        }
        .encode_to_vec();

        let mut socket_taken = false;
        let keep_alive = crate::config::ServerConfig::default().stream_keep_alive;
        let adoption = adopt(&leader, &[state], &jobs, keep_alive, &mut || {
            socket_taken = true;
            anyhow::bail!("a refused response must not take a descriptor")
        });

        assert!(adoption.is_err(), "the handoff is refused");
        assert!(!socket_taken, "a response without framing does not move");
    }
}
