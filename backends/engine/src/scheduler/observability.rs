//! Scheduler output channel, batch outbox ordering, statistics accumulators,
//! warning rate-limiters, metrics store, and probe runtime.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crossbeam_channel::Sender;
use proto::report::SchedulerStats;
use proto::request::{Event, RequestId};

use super::stats;
use super::types::Output;

/// Owns all scheduler outbound reporting, batch-scoped event coalescing (`outbox`),
/// statistics accumulators, edge-triggered idle reporting, warning rate limiters, and probe
/// handles so non-event outputs can never overtake buffered batch events.
pub(super) struct Observability {
    output: Sender<Output>,
    /// While a batch's output is applied, the events it produced, which leave together.
    outbox: Option<Vec<(RequestId, Event)>>,
    pub(super) stats: SchedulerStats,
    /// The tokens committed since `stats` started counting, which leave as vLLM's token counters
    /// (`stats::Committed`).
    pub(super) committed: stats::Committed,
    /// When `stats` started counting.
    pub(super) published: Instant,
    /// Whether a cross-epoch handoff occupancy transition (`Admit` of a lent request or
    /// `End::Handed`) occurred since the last `Output::Stats` report and should flush immediately
    /// at the end of the current step rather than waiting for `report_period`.
    pub(super) stats_dirty: bool,
    /// Whether the scheduler held no request when its last step ended, as it last reported
    /// ([`Output::Idle`]).
    idle: bool,
    /// Per-request rate-limiting state `(last_warned, suppressed)` for `record_shortage` warnings
    /// so prolonged capacity stalls do not flood logs while keeping first-occurrence visibility.
    pub(super) shortage_warned: HashMap<RequestId, (Instant, u64)>,
    /// Rate-limiting state `(last_warned, last_kept_count, suppressed)` for kept-block `aside`
    /// warnings in `Completion::Evicted`.
    pub(super) aside_warned: Option<(Instant, usize, u64)>,
    /// Slot-owned metrics store drained into periodic statistics reports.
    pub(super) store: Arc<crate::stats::Store>,
    /// Slot-owned probe runtime observing `Schedule::pick`, `Runner::run`, and `kv.block_event`.
    pub(super) probing: Option<Arc<crate::probes::Probing>>,
    /// Optional shared-memory lock-free atomic counter page read directly by a local daemon on
    /// `/metrics` scrapes (`proto::report::live`). `None` in standalone tests without a daemon.
    pub(super) live_page: Option<Arc<service::AtomicPage>>,
    /// Prefix-cache hit tokens already mirrored to `live_page` in the current reporting interval,
    /// reset when `stats` rolls over in `publish_stats_now`.
    pub(super) live_synced_prefix_hits: u64,
}

impl Observability {
    pub(super) fn new(
        output: Sender<Output>,
        published: Instant,
        store: Arc<crate::stats::Store>,
        probing: Option<Arc<crate::probes::Probing>>,
    ) -> Self {
        Self {
            output,
            outbox: None,
            stats: stats::empty(),
            committed: stats::Committed::default(),
            published,
            stats_dirty: false,
            idle: true,
            shortage_warned: HashMap::new(),
            aside_warned: None,
            store,
            probing,
            live_page: None,
            live_synced_prefix_hits: 0,
        }
    }

    /// Opens a batch-scoped event outbox so events emitted while applying a batch leave together.
    pub(super) fn begin_outbox(&mut self) {
        self.outbox = Some(Vec::new());
    }

    /// Flushes and closes the batch-scoped outbox if it collected any events.
    pub(super) fn flush_outbox(&mut self) {
        if let Some(events) = self.outbox.take()
            && !events.is_empty()
        {
            let _ = self.output.send(Output::Events(events));
        }
    }

    /// Sends an output other than a request's event, flushing any buffered outbox events first so
    /// control outputs (`Stats`, `Idle`, `ExpandArena`, `Shrunk`, `Failed`) never overtake events
    /// produced earlier in the same batch pass.
    pub(super) fn emit(&mut self, output: Output) {
        if let Some(events) = self.outbox.as_mut().filter(|events| !events.is_empty()) {
            let events = std::mem::take(events);
            let _ = self.output.send(Output::Events(events));
        }
        let _ = self.output.send(output);
    }

    /// Sends a single event, buffering it in the active outbox if one is open.
    pub(super) fn send_unheld(&mut self, id: RequestId, event: Event) {
        match &mut self.outbox {
            Some(events) => events.push((id, event)),
            None => {
                let _ = self.output.send(Output::Events(vec![(id, event)]));
            }
        }
    }

    /// Sends a frame of events for `id`, coalescing into the active outbox when open.
    pub(super) fn send_events_frame(&mut self, id: RequestId, events: Vec<Event>) {
        match &mut self.outbox {
            Some(outbox) => {
                outbox.extend(events.into_iter().map(|event| (id, event)));
            }
            None => {
                let events = events.into_iter().map(|event| (id, event)).collect();
                let _ = self.output.send(Output::Events(events));
            }
        }
    }

    /// Sends an event directly on the output channel without touching the outbox (used during
    /// terminal fault/abort teardown after the outbox has already been flushed).
    pub(super) fn send_direct(&self, id: RequestId, event: Event) {
        let _ = self.output.send(Output::Events(vec![(id, event)]));
    }

    /// Edge-triggered idle notification: emits [`Output::Idle`] only when `idle` changes.
    pub(super) fn report_idle(&mut self, idle: bool) {
        if idle != self.idle {
            self.idle = idle;
            self.emit(Output::Idle(idle));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proto::request::FinishReason;

    #[test]
    fn emit_flushes_buffered_outbox_events_before_control_output() {
        let (tx, rx) = crossbeam_channel::unbounded();
        let mut obs = Observability::new(
            tx,
            Instant::now(),
            Arc::new(crate::stats::Store::new()),
            None,
        );

        obs.begin_outbox();
        obs.send_unheld(
            RequestId(1),
            Event::Finished {
                reason: FinishReason::Stop,
                stop_reason: None,
                prompt_tokens: 4,
                completion_tokens: 1,
            },
        );
        obs.emit(Output::Idle(false));
        obs.flush_outbox();

        let first = rx.try_recv().ok();
        let second = rx.try_recv().ok();
        assert!(matches!(first, Some(Output::Events(ref ev)) if ev.len() == 1));
        assert!(matches!(second, Some(Output::Idle(false))));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn report_idle_emits_only_on_state_transitions() {
        let (tx, rx) = crossbeam_channel::unbounded();
        let mut obs = Observability::new(
            tx,
            Instant::now(),
            Arc::new(crate::stats::Store::new()),
            None,
        );

        // Starts idle=true, so reporting true emits nothing.
        obs.report_idle(true);
        assert!(rx.try_recv().is_err());

        obs.report_idle(false);
        assert!(matches!(rx.try_recv(), Ok(Output::Idle(false))));

        obs.report_idle(false);
        assert!(rx.try_recv().is_err());

        obs.report_idle(true);
        assert!(matches!(rx.try_recv(), Ok(Output::Idle(true))));
    }
}
