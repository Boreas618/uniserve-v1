//! Scheduling admission and per-choice `Handler::respond` probe timing clock.

use proto::request::wire;
use serde::{Deserialize, Serialize};

use crate::probes::Probing;
use crate::process::ingress::handlers::{self, RespondSpan};

use super::choice::Ended;

/// Scheduling admission state of a single choice: records the first `Event::Scheduled`
/// timestamp and prefix-cache hit count once, ignoring any subsequent duplicate notices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in super::super) enum Admission {
    /// Choice has not yet observed its first `Event::Scheduled`.
    Queued,
    /// Choice was scheduled with its initial admission timestamp and cached prompt tokens.
    Scheduled {
        admitted_at: u64,
        cached_tokens: u32,
    },
}

/// Per-choice probe timing clock driving `Handler::respond` TTFT, ITL, and completion spans.
///
/// Invariants:
/// - `emitted_at` starts at `arrived_at` and advances on every token run via
///   [`Self::close_token_span`].
/// - `admission` transitions at most once from [`Admission::Queued`] to
///   [`Admission::Scheduled`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(in super::super) struct ProbeClock {
    request_id: u64,
    priority: i32,
    arrived_at: u64,
    emitted_at: u64,
    admission: Admission,
}

impl ProbeClock {
    pub(in super::super) fn new(request_id: u64, priority: i32, arrived_at: u64) -> Self {
        Self {
            request_id,
            priority,
            arrived_at,
            emitted_at: arrived_at,
            admission: Admission::Queued,
        }
    }

    /// Transitions [`Admission::Queued`] to [`Admission::Scheduled`] on the first scheduling
    /// event; subsequent events leave the recorded admission timestamp and cached count intact.
    pub(in super::super) fn record_scheduled(&mut self, at_ns: u64, cached_tokens: usize) {
        if matches!(self.admission, Admission::Queued) {
            self.admission = Admission::Scheduled {
                admitted_at: at_ns,
                cached_tokens: u32::try_from(cached_tokens).unwrap_or(u32::MAX),
            };
        }
    }

    pub(in super::super) fn cached_tokens(&self) -> u32 {
        match self.admission {
            Admission::Queued => 0,
            Admission::Scheduled { cached_tokens, .. } => cached_tokens,
        }
    }

    fn admitted_at(&self) -> u64 {
        match self.admission {
            Admission::Queued => self.arrived_at,
            Admission::Scheduled { admitted_at, .. } => admitted_at,
        }
    }

    /// Closes one coalesced `Handler::respond` probe span (`TTFT` / `ITL`) asynchronously on the
    /// probe thread's request lane and advances `emitted_at` to `end_ns`.
    ///
    /// Carrying the timestamps the tokens reached the handler keeps measurements independent of
    /// when the probe thread closes the span, while avoiding blocking token streaming on probes.
    pub(in super::super) fn close_token_span(
        &mut self,
        probing: Option<&Probing>,
        prompt_len: u32,
        generated: u32,
        end_ns: u64,
        tokens: Vec<u32>,
    ) {
        handlers::close_respond_span_async(
            probing,
            RespondSpan {
                request_id: self.request_id,
                priority: self.priority,
                arrived_at: self.arrived_at,
                admitted_at: self.admitted_at(),
                emitted_at: self.emitted_at,
                end_ns,
                prompt: prompt_len,
                generated,
                pending: 1,
                tokens,
            },
        );
        self.emitted_at = end_ns;
    }

    /// Closes the terminal `Handler::respond` probe span synchronously and returns its samples.
    pub(super) fn close_finish_span(
        &self,
        probing: Option<&Probing>,
        ended: &Ended,
        end_ns: u64,
    ) -> Vec<wire::ProbeSample> {
        handlers::close_respond_span_sync(
            probing,
            RespondSpan {
                request_id: self.request_id,
                priority: self.priority,
                arrived_at: self.arrived_at,
                admitted_at: self.admitted_at(),
                emitted_at: self.emitted_at,
                end_ns,
                prompt: u32::try_from(ended.prompt_tokens).unwrap_or(u32::MAX),
                generated: u32::try_from(ended.completion_tokens).unwrap_or(u32::MAX),
                pending: 0,
                tokens: Vec::new(),
            },
        )
    }

    #[cfg(test)]
    pub(in super::super) fn admission(&self) -> Admission {
        self.admission
    }

    #[cfg(test)]
    pub(in super::super) fn emitted_at(&self) -> u64 {
        self.emitted_at
    }
}
