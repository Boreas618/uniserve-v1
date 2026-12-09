//! The scheduler's probe points: the functions of the interfaces the loop
//! calls, observed by reading the clock around the call.
//!
//! - `Schedule::pick`: the step's decision of every group's batch ([`Scheduler::dispatch`]), its
//!   span holding the queue it decided over;
//! - `Runner::run`: a batch's execution, from its submission to its output, its span holding the
//!   batch's work;
//! - `kv.block_event`: a change of a cached block of the first appended context, its span's
//!   record the JSON the KV event probes read ([`BlockEvent`]).
//!
//! A span is recorded only while a probe attached to its function (`crate::probes::attached`),
//! and passed to the probe thread, so the step never waits for a probe. The request records a
//! span names state what the scheduler knows of each request.

use hlse::probe::Function;
use hlse::probe::{Batch as Computed, Work};
use hlse::request::{Request as View, RequestId as ViewId};
use hlse::schedule::{Group, Queue};
use hlse::time::Instant as At;
use proto::config::KvEventsConfig;
use proto::request::RequestId;
use registry::{Closed, Record};

use super::Scheduler;
use super::entry::Entry;
use crate::batch::{BatchOutput, CallStatus, ScheduleOutput};

/// The function of the step's decision.
const PICK: &str = "Schedule::pick";

/// The function of a batch's execution.
const RUN: &str = "Runner::run";

impl Scheduler {
    /// Whether a probe attached to `Schedule::pick`: the step then records its decision's span.
    pub(super) fn picks_observed(&self) -> bool {
        self.obs
            .probing
            .as_ref()
            .is_some_and(|probing| probing.attached(PICK))
    }

    /// Closes the span of the step's decision, which began at `start` (nanoseconds since the
    /// UNIX epoch): the queue it decided over, every request the machine holds and every waiting
    /// one with its record, and the groups.
    pub(super) fn close_pick(&self, start: u64) {
        let end = registry::clock::now();
        let view = |id: &RequestId| {
            let entry = self.requests.get(id)?;
            let group = self.requests.homes.get(id).copied();
            Some((
                View::new(ViewId(id.0), group),
                self.record(*id, entry, None),
            ))
        };
        let mut held: Vec<RequestId> = self.requests.homes.keys().copied().collect();
        held.sort_unstable();
        let running: Vec<(View, Record)> = held.iter().filter_map(view).collect();
        let waiting: Vec<(View, Record)> = self.requests.waiting.iter().filter_map(view).collect();
        let groups = self
            .groups
            .iter()
            .map(|group| Group::new(usize::from(group.id().0), 0, Vec::new()))
            .collect();

        let mut closed = Closed::new(Function::new(PICK, false), start, end, self.exec.step);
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
        if let Some(probing) = &self.obs.probing {
            probing.close(closed);
        }
    }

    /// Closes the span of `batch`'s execution, which `output` ended now: from its submission, its
    /// output's roundtrip before now, to now, with the batch's work.
    pub(super) fn close_run(&self, batch: &ScheduleOutput, output: &BatchOutput) {
        let Some(probing) = &self.obs.probing else {
            return;
        };
        if !probing.attached(RUN) {
            return;
        }
        let timing = output.timing;
        let roundtrip_us = [timing.device_us, timing.copy_us, timing.host_us]
            .into_iter()
            .fold(timing.queued_us, u64::saturating_add);
        let end = registry::clock::now();
        let start = end.saturating_sub(roundtrip_us.saturating_mul(1_000));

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
                    .serving
                    .view(id.0)
                    .is_some_and(|view| view.generated == 0)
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
                let entry = self.requests.get(id)?;
                let emitted = output.calls.get(index).and_then(|call| {
                    (call.status == CallStatus::Ok && !call.tokens.is_empty())
                        .then_some((end, u32::try_from(call.tokens.len()).unwrap_or(u32::MAX)))
                });
                Some(self.record(*id, entry, emitted))
            })
            .collect();
        closed.batch = Some(Computed::computed(
            usize::from(batch.group.0),
            work,
            prefill,
        ));
        probing.close(closed);
    }

    /// What the base records of request `id`, as a probe reads it: its clocks from its entry, its
    /// counts from the machine's view of it, with `newly_emitted` tokens at that instant.
    fn record(&self, id: RequestId, entry: &Entry, newly_emitted: Option<(u64, u32)>) -> Record {
        let arrived = registry::clock::at(entry.timing.arrival);
        let admitted = entry
            .timing
            .admitted
            .map_or(arrived, |at| registry::clock::at(at).max(arrived));
        let view = self.serving.view(id.0);
        let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        let generated = view.map_or(0, |view| count(view.generated));
        let (emitted_at, added) = match newly_emitted {
            Some((at, tokens)) => (at.max(admitted), tokens),
            None => (registry::clock::at(entry.timing.emitted).max(arrived), 0),
        };
        Record {
            id: id.0,
            priority: entry.input.priority,
            arrived_at: arrived,
            admitted_at: admitted,
            emitted_at,
            prompt: count(entry.prompt.len()),
            generated: generated.saturating_add(added),
            pending: self.serving.stated(id.0).unwrap_or(0),
        }
    }
}

/// A change of a cached block, as the KV event probes read it from a `kv.block_event` span's
/// record (`packages/protocols/kv-events` `SpanEvent`): JSON tagged
/// by `op`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BlockEvent {
    /// A block is published under `key` at block `position` of its request's record: `tokens`
    /// are the block's own tokens, `previous` the key of the block before it, whose offer came
    /// first.
    Offer {
        key: [u8; 32],
        previous: Option<[u8; 32]>,
        position: usize,
        tokens: Vec<u32>,
        isolation: Option<u64>,
    },
    /// The tiers that hold the block (bit 0 the device), as they are now.
    Changed { key: [u8; 32], tiers: u8 },
    /// The block's publication ended: a block no tier holds is forgotten.
    Settled { key: [u8; 32] },
    /// The events since the last flush are one batch, which the probes publish as the
    /// deployment's `kv_events_config` states.
    Flush,
}

/// The device tier's bit in [`BlockEvent::Changed`].
pub(super) const DEVICE: u8 = 1;

impl BlockEvent {
    /// The span record of the event of the deployment's scheduler `scheduler`: every record
    /// names it, since one probe thread reads every scheduler's events, and a flush states where
    /// the batch is published, as `config` states it for this scheduler (its ports offset by
    /// `scheduler`, [`KvEventsConfig::address`]): `endpoint` (a `<host>:<port>`), whether the
    /// publisher binds it (`bind`, [`KvEventsConfig::binds`]), the `replay` socket's address,
    /// the `topic` and the batches kept for replay (`buffer`).
    pub(super) fn record(&self, scheduler: u32, config: Option<&KvEventsConfig>) -> Vec<u8> {
        let value = match self {
            Self::Offer {
                key,
                previous,
                position,
                tokens,
                isolation,
            } => serde_json::json!({
                "op": "offer",
                "key": key,
                "previous": previous,
                "position": position,
                "tokens": tokens,
                "isolation": isolation,
            }),
            Self::Changed { key, tiers } => {
                serde_json::json!({ "op": "changed", "key": key, "tiers": tiers })
            }
            Self::Settled { key } => serde_json::json!({ "op": "settled", "key": key }),
            Self::Flush => match config {
                Some(config) => serde_json::json!({
                    "op": "flush",
                    "endpoint": config
                        .endpoint
                        .as_deref()
                        .and_then(|endpoint| KvEventsConfig::address(endpoint, scheduler)),
                    "bind": config.endpoint.as_deref().is_some_and(KvEventsConfig::binds),
                    "replay": config
                        .replay_endpoint
                        .as_deref()
                        .and_then(|endpoint| KvEventsConfig::address(endpoint, scheduler)),
                    "topic": config.topic,
                    "buffer": config.buffer_steps,
                }),
                None => serde_json::json!({ "op": "flush" }),
            },
        };
        let mut value = value;
        value["scheduler"] = scheduler.into();
        serde_json::to_vec(&value).unwrap_or_default()
    }
}

impl Scheduler {
    /// Whether the scheduler states its blocks' changes: only when the deployment states
    /// `kv_events_config.endpoint` and a probe attached to `kv.block_event`, so a deployment
    /// that asks for no KV events spends nothing on them.
    pub(super) fn block_events_observed(&self) -> bool {
        self.blocks.kv_events.is_some()
            && self
                .obs
                .probing
                .as_ref()
                .is_some_and(|probing| probing.attached(crate::probes::BLOCK_EVENT))
    }

    /// Closes the span of `event`, now.
    pub(super) fn close_block_event(&self, event: &BlockEvent) {
        let Some(probing) = &self.obs.probing else {
            return;
        };
        let now = registry::clock::now();
        let mut closed = Closed::new(
            Function::new(crate::probes::BLOCK_EVENT, false),
            now,
            now,
            self.exec.step,
        );
        closed.record = event.record(self.policy.ordinal, self.blocks.kv_events.as_ref());
        probing.close(closed);
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::{BlockEvent, DEVICE};

    /// The record of a `kv.block_event` span as `packages/protocols/kv-events` reads it
    /// (`SpanEvent`, tagged by `op`).
    #[derive(Debug, Deserialize, PartialEq, Eq)]
    #[serde(tag = "op", rename_all = "snake_case")]
    enum Read {
        Offer {
            key: [u8; 32],
            previous: Option<[u8; 32]>,
            position: usize,
            tokens: Vec<u32>,
            isolation: Option<u64>,
        },
        Changed {
            key: [u8; 32],
            tiers: u8,
        },
        Settled {
            key: [u8; 32],
        },
        Flush,
    }

    /// Every block event's record reads back, field for field, as the KV event probes read a
    /// `kv.block_event` span's record.
    #[test]
    fn a_block_event_s_record_is_what_the_kv_event_probes_read() {
        let key = [7u8; 32];
        let cases = [
            (
                BlockEvent::Offer {
                    key,
                    previous: Some([3u8; 32]),
                    position: 1,
                    tokens: (5..=8).collect(),
                    isolation: Some(9),
                },
                Read::Offer {
                    key,
                    previous: Some([3u8; 32]),
                    position: 1,
                    tokens: (5..=8).collect(),
                    isolation: Some(9),
                },
            ),
            (
                BlockEvent::Changed { key, tiers: DEVICE },
                Read::Changed { key, tiers: 1 },
            ),
            (BlockEvent::Settled { key }, Read::Settled { key }),
            (BlockEvent::Flush, Read::Flush),
        ];
        for (event, read) in cases {
            let record = event.record(0, None);
            assert_eq!(serde_json::from_slice::<Read>(&record).unwrap(), read);
            let value: serde_json::Value = serde_json::from_slice(&record).unwrap();
            assert!(
                value
                    .get("op")
                    .and_then(serde_json::Value::as_str)
                    .is_some()
            );
        }
    }
}
