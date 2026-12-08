//! The worker's publishers on Dynamo's event plane: each scheduler's KV events and load, which
//! Dynamo's KV-aware router subscribes to, as Dynamo's direct ZMQ transport carries them.
//!
//! The deployment's scheduler `n` is Dynamo's data-parallel rank `n` of the worker. Its pages'
//! changes (`kv.block_event` spans) are tracked as SGLang's publisher tracks them
//! ([`kv_events::Tracker`]): a content is stored on a medium when its first holder enters it and
//! removed when its last holder leaves it. At each flush the rank's events become one message
//! on topic [`wire::KV_EVENTS`], an array of `RouterEvent`s numbered contiguously from 0 (a gap
//! makes a router forget the rank's blocks), each block named by its SGLang chain hash and its
//! tokens' hash as the router computes it ([`wire::tokens_hash`]); its load (the distinct
//! contents the device holds) follows on topic [`wire::KV_METRICS`]. Both go out on the rank's
//! ZMQ PUB socket, a listener of the base's on every interface of the leader's node at
//! [`Settings::events`] plus `n`.
//!
//! A router finds the socket in etcd: per rank, an `EventChannel` record for each topic and an
//! `EventSource` record naming the rank's KV events publisher the source of the worker's rank
//! `n`, all held by the worker's lease, whose id is the worker's instance id. The plane looks the
//! instance up at the worker's address ([`crate::worker::registered`]) every third of the
//! lease's time to live and writes the records again then. A publisher's id is unique to the
//! process and rank that made it and grows with its start (milliseconds since the UNIX epoch in
//! its high bits), so of two processes publishing the same rank across an update the later one
//! keeps the rank: the earlier deletes nothing and stops publishing once it sees the later's
//! records, and the later deletes the records the earlier left.

use std::collections::HashMap;

use hlse::abi::Level;
use hlse::base;
use hlse::probe::{Function, Probe, Span};
use kv_events::{KvEvent, Medium, SpanEvent, Tracker, zmtp};
use serde_json::Value;

use crate::etcd::Etcd;
use crate::wire::{self, Block, Envelope, KvData, Load, Removed, RouterEvent, Stored};
use crate::worker::{self, Settings};

/// The largest publisher id: Dynamo's records state it as a JSON number, exact up to 2^53 - 1.
const PUBLISHER_IDS: u64 = (1 << 53) - 1;

/// The low bits of a publisher id that name its rank and topic below its start.
const PUBLISHER_LOW_BITS: u32 = 11;

/// Nanoseconds in a millisecond.
const MILLISECOND: u64 = 1_000_000;

/// Maximum supported data-parallel ranks encoded in the 10-bit rank field of [`publisher_id`].
pub const MAX_DP_RANKS: u32 = 1 << 10;

/// Maximum per-call etcd timeout permitted on the shared probe thread, preventing multi-second
/// network stalls from blocking synchronous response-close spans (`CloseSync`).
const PROBE_ETCD_MAX_TIMEOUT: hlse::time::Duration = hlse::time::Duration::from_millis(500);

/// Initial retry backoff after an etcd refresh failure on the event plane (1 second).
const INITIAL_RETRY_BACKOFF_NS: u64 = 1_000_000_000;

/// Maximum exponential backoff shift (`2^4 = 16x` initial retry backoff, capped at lease refresh
/// period).
const MAX_RETRY_SHIFT: u32 = 4;

/// The storage tier Dynamo's router names `medium` by.
fn storage_tier(medium: Medium) -> &'static str {
    match medium {
        Medium::Device => "device",
        Medium::Host => "host_pinned",
        Medium::Remote => "external",
    }
}

/// The id of the publisher of `topic` (0 KV events, 1 load) of rank `rank`, started at `now`
/// (nanoseconds since the UNIX epoch): the start in milliseconds above 10 bits of the rank and
/// the topic's bit, so a later start has the larger id.
///
/// Returns `None` if `rank >= MAX_DP_RANKS` (1024), preventing silent 10-bit truncation collisions
/// across distinct data-parallel ranks.
fn publisher_id(now: u64, rank: u32, topic: u64) -> Option<u64> {
    if rank >= MAX_DP_RANKS {
        return None;
    }
    let low = (u64::from(rank) << 1) | (topic & 1);
    Some((((now / MILLISECOND) << PUBLISHER_LOW_BITS) | low) & PUBLISHER_IDS)
}

/// One publisher of one topic: its id and the sequence of its next message.
#[derive(Debug)]
struct Publisher {
    id: u64,
    sequence: u64,
}

impl Publisher {
    fn new(id: u64) -> Self {
        Self { id, sequence: 0 }
    }

    /// The frames of the next message on `topic`, of `payload`, published at `now_ms`.
    fn message(&mut self, topic: &str, payload: Vec<u8>, now_ms: u64) -> Option<[Vec<u8>; 4]> {
        let envelope = Envelope {
            publisher_id: self.id,
            sequence: self.sequence,
            published_at: now_ms,
            topic,
            payload,
        };
        let frames = wire::frames(&envelope).ok()?;
        self.sequence += 1;
        Some(frames)
    }
}

/// What one rank publishes as: its two publishers and the id of its next KV event.
#[derive(Debug)]
pub struct Publishers {
    events: Publisher,
    metrics: Publisher,
    event: u64,
}

impl Publishers {
    /// The publishers of rank `rank` started at `now` (nanoseconds since the UNIX epoch), or
    /// `None` if `rank >= MAX_DP_RANKS`.
    pub fn try_new(rank: u32, now: u64) -> Option<Self> {
        Some(Self {
            events: Publisher::new(publisher_id(now, rank, 0)?),
            metrics: Publisher::new(publisher_id(now, rank, 1)?),
            event: 0,
        })
    }

    /// The publishers of rank `rank` started at `now` (nanoseconds since the UNIX epoch).
    ///
    /// # Panics
    ///
    /// Panics if `rank >= MAX_DP_RANKS`.
    #[cfg(test)]
    pub fn new(rank: u32, now: u64) -> Self {
        Self::try_new(rank, now).expect("rank must be below MAX_DP_RANKS (1024)")
    }

    /// The id of the publisher of the rank's KV events.
    pub fn events_id(&self) -> u64 {
        self.events.id
    }

    /// The id of the publisher of the rank's load.
    pub fn metrics_id(&self) -> u64 {
        self.metrics.id
    }

    /// The messages of the rank `rank` of the worker `worker` for `events`, with `held` the
    /// distinct contents its device holds, at `now_ms`: the events as one KV events message and
    /// the load after it; nothing when there is no event.
    pub fn messages(
        &mut self,
        worker: u64,
        rank: u32,
        events: Vec<KvEvent>,
        held: usize,
        now_ms: u64,
    ) -> Vec<[Vec<u8>; 4]> {
        if events.is_empty() {
            return Vec::new();
        }
        let routed: Vec<RouterEvent> = events
            .into_iter()
            .map(|event| {
                let (medium, data) = router_data(event);
                let event_id = self.event;
                self.event += 1;
                RouterEvent {
                    worker_id: worker,
                    storage_tier: storage_tier(medium),
                    event: wire::KvEvent {
                        event_id,
                        data,
                        dp_rank: rank,
                    },
                }
            })
            .collect();
        let load = Load {
            worker_id: worker,
            dp_rank: rank,
            active_decode_blocks: None,
            active_prefill_tokens: None,
            kv_used_blocks: Some(u64::try_from(held).unwrap_or(u64::MAX)),
        };

        let mut messages = Vec::with_capacity(2);
        if let Ok(payload) = rmp_serde::to_vec_named(&routed)
            && let Some(frames) = self.events.message(wire::KV_EVENTS, payload, now_ms)
        {
            messages.push(frames);
        }
        if let Ok(payload) = rmp_serde::to_vec_named(&load)
            && let Some(frames) = self.metrics.message(wire::KV_METRICS, payload, now_ms)
        {
            messages.push(frames);
        }
        messages
    }
}

/// The medium of an SGLang event and its data as Dynamo's router reads it. Each stored block
/// is named by its chain hash, reinterpreted unsigned, with the hash of its own tokens; a
/// clearing names the device.
fn router_data(event: KvEvent) -> (Medium, KvData) {
    match event {
        KvEvent::Stored {
            hashes,
            parent,
            tokens,
            block_size,
            medium,
        } => {
            let size = usize::try_from(block_size.max(1)).unwrap_or(usize::MAX);
            let blocks = hashes
                .iter()
                .zip(tokens.chunks(size))
                .map(|(&hash, tokens)| Block {
                    block_hash: hash as u64,
                    tokens_hash: wire::tokens_hash(tokens),
                    mm_extra_info: None,
                })
                .collect();
            let stored = Stored {
                parent_hash: parent.map(|parent| parent as u64),
                start_position: None,
                blocks,
            };
            (medium, KvData::Stored(stored))
        }
        KvEvent::Removed { hashes, medium } => {
            let block_hashes = hashes.iter().map(|&hash| hash as u64).collect();
            (medium, KvData::Removed(Removed { block_hashes }))
        }
        KvEvent::Cleared => (Medium::Device, KvData::Cleared),
    }
}

/// One rank: its pages, its PUB socket and its publishers.
struct Rank {
    tracker: Tracker,
    socket: Option<zmtp::Pub>,
    /// The socket's endpoint as routers dial it (`tcp://<host>:<port>`).
    endpoint: String,
    publishers: Publishers,
    /// Whether the rank's records stand under the worker's lease as of the last refresh.
    recorded: bool,
}

/// The worker's event plane: a probe of every scheduler's `kv.block_event` spans.
pub struct EventPlane {
    settings: Settings,
    etcd: Etcd,
    /// The worker's instance (its lease), once found.
    worker: Option<u64>,
    /// Earliest instant (nanoseconds since the UNIX epoch) at which etcd refresh may run again,
    /// enforcing lease-period spacing and exponential backoff on failure so etcd outages never
    /// trigger per-step blocking retries on the probe thread.
    next_refresh_ns: u64,
    /// Consecutive etcd refresh failures for exponential retry backoff.
    refresh_failures: u32,
    ranks: HashMap<u32, Rank>,
}

impl EventPlane {
    /// The event plane of the worker of `settings`, whose [`Settings::events`] states its port.
    pub fn new(settings: Settings) -> Self {
        let probe_timeout = settings.timeout.min(PROBE_ETCD_MAX_TIMEOUT);
        Self {
            etcd: Etcd::new(settings.etcd.clone(), probe_timeout),
            settings,
            worker: None,
            next_refresh_ns: 0,
            refresh_failures: 0,
            ranks: HashMap::new(),
        }
    }

    fn log(level: Level, message: &str) {
        base::log(level, &format!("dynamo event plane: {message}"));
    }

    /// Takes scheduler `scheduler`'s change `event` at `now` (nanoseconds since the UNIX epoch):
    /// a flush publishes the rank's events since the last one.
    fn take(&mut self, scheduler: u32, event: &SpanEvent, now: u64) {
        let Some(base_port) = self.settings.events else {
            return;
        };
        if !self.ranks.contains_key(&scheduler) {
            let Some(port) = u16::try_from(scheduler)
                .ok()
                .and_then(|offset| base_port.checked_add(offset))
            else {
                Self::log(
                    Level::Warn,
                    &format!("rank {scheduler} has no port above {base_port}"),
                );
                return;
            };
            let Some(publishers) = Publishers::try_new(scheduler, now) else {
                Self::log(
                    Level::Warn,
                    &format!(
                        "rank {scheduler} exceeds maximum supported dp_rank ({MAX_DP_RANKS}); skipping event plane"
                    ),
                );
                return;
            };
            let host = self
                .settings
                .address
                .rsplit_once(':')
                .map_or(self.settings.address.as_str(), |(host, _)| host);
            self.ranks.insert(
                scheduler,
                Rank {
                    tracker: Tracker::default(),
                    socket: Some(zmtp::Pub::new(format!("0.0.0.0:{port}"), true)),
                    endpoint: format!("tcp://{host}:{port}"),
                    publishers,
                    recorded: false,
                },
            );
            // A newly discovered rank schedules an immediate refresh unless currently backing off.
            if self.refresh_failures == 0 {
                self.next_refresh_ns = 0;
            }
        }
        if !matches!(event, SpanEvent::Flush { .. }) {
            if let Some(rank) = self.ranks.get_mut(&scheduler) {
                rank.tracker.apply(event);
            }
            return;
        }

        self.refresh(now);
        let Some(worker) = self.worker else {
            return;
        };
        let Some(rank) = self.ranks.get_mut(&scheduler) else {
            return;
        };
        let events = rank.tracker.take();
        let held = rank.tracker.held(Medium::Device);
        let Some(socket) = &mut rank.socket else {
            return;
        };
        socket.admit();
        for message in rank
            .publishers
            .messages(worker, scheduler, events, held, now / MILLISECOND)
        {
            socket.send(&message);
        }
    }

    /// Finds the worker's instance and writes every rank's records under its lease, every third
    /// of the lease's time to live and once for each newly seen rank, with bounded exponential
    /// backoff on etcd failure so an outage never stalls every step flush on the probe thread.
    fn refresh(&mut self, now: u64) {
        if now < self.next_refresh_ns {
            return;
        }
        let period = u64::try_from(self.settings.lease_ttl.as_nanos() / 3).unwrap_or(u64::MAX);
        let schedule_backoff = |failures: &mut u32, next_refresh_ns: &mut u64| {
            let shift = (*failures).min(MAX_RETRY_SHIFT);
            *failures = failures.saturating_add(1);
            let delay = INITIAL_RETRY_BACKOFF_NS
                .saturating_mul(1u64 << shift)
                .min(period.max(INITIAL_RETRY_BACKOFF_NS));
            *next_refresh_ns = now.saturating_add(delay);
        };

        let worker = match worker::registered(&self.etcd, &self.settings) {
            Ok(instances) => instances.first().copied(),
            Err(error) => {
                Self::log(
                    Level::Warn,
                    &format!("finding the worker's instance: {error}"),
                );
                schedule_backoff(&mut self.refresh_failures, &mut self.next_refresh_ns);
                return;
            }
        };
        if worker != self.worker {
            for (&n, rank) in &mut self.ranks {
                if let Some(publishers) = Publishers::try_new(n, now) {
                    rank.publishers = publishers;
                    rank.recorded = false;
                }
            }
            self.worker = worker;
        }
        let Some(worker) = worker else {
            schedule_backoff(&mut self.refresh_failures, &mut self.next_refresh_ns);
            return;
        };
        let ranks: Vec<u32> = self.ranks.keys().copied().collect();
        let mut had_error = false;
        for n in ranks {
            if let Err(error) = self.record(worker, n) {
                had_error = true;
                Self::log(Level::Warn, &format!("recording rank {n}: {error}"));
            }
        }
        if had_error {
            schedule_backoff(&mut self.refresh_failures, &mut self.next_refresh_ns);
        } else {
            self.refresh_failures = 0;
            self.next_refresh_ns = now.saturating_add(period);
        }
    }

    /// Writes the records of rank `n` under the lease of worker `worker`, after deleting the
    /// records an earlier publisher of the rank left; stops the rank's publishing when a later
    /// publisher's records stand.
    fn record(&mut self, worker: u64, n: u32) -> hlse::Result<()> {
        let settings = &self.settings;
        let Some(rank) = self.ranks.get_mut(&n) else {
            return Ok(());
        };
        if rank.socket.is_none() {
            return Ok(());
        }
        let namespace = &settings.namespace;
        let component = wire::Kind::Aggregated.component();
        let ours = [rank.publishers.events_id(), rank.publishers.metrics_id()];

        // The records of other publishers of this rank: of its socket, or of its KV state.
        let mut others = Vec::new();
        for bucket in [EVENT_CHANNELS, EVENT_SOURCES] {
            let prefix = wire::event_prefix(bucket, namespace, component);
            for (key, value) in self.etcd.range(&prefix)? {
                let Ok(record) = serde_json::from_slice::<Value>(&value) else {
                    continue;
                };
                let publisher = record
                    .get("instance_id")
                    .or_else(|| record.get("publisher_id"))
                    .and_then(Value::as_u64);
                let at_endpoint = record
                    .pointer("/transport/config/endpoint")
                    .and_then(Value::as_str)
                    == Some(rank.endpoint.as_str());
                let of_rank = record
                    .pointer("/metadata/worker/worker_id")
                    .and_then(Value::as_u64)
                    == Some(worker)
                    && record
                        .pointer("/metadata/worker/dp_rank")
                        .and_then(Value::as_u64)
                        == Some(u64::from(n));
                if let Some(publisher) = publisher
                    && !ours.contains(&publisher)
                    && (at_endpoint || of_rank)
                {
                    others.push((key, publisher));
                }
            }
        }
        if others.iter().any(|&(_, publisher)| publisher > ours[0]) {
            Self::log(
                Level::Info,
                &format!("a later publisher took rank {n}: this one stops publishing"),
            );
            rank.socket = None;
            return Ok(());
        }
        for (key, _) in &others {
            self.etcd.delete(key)?;
        }

        let lease = i64::try_from(worker)
            .map_err(|_| hlse::Error::new(format!("instance {worker:x} is no etcd lease id")))?;
        let (events, metrics) = (ours[0], ours[1]);
        let records = [
            (
                wire::event_key(
                    EVENT_CHANNELS,
                    namespace,
                    component,
                    wire::KV_EVENTS,
                    events,
                ),
                wire::event_channel(
                    namespace,
                    component,
                    wire::KV_EVENTS,
                    events,
                    &rank.endpoint,
                ),
            ),
            (
                wire::event_key(EVENT_SOURCES, namespace, component, wire::KV_EVENTS, events),
                wire::event_source(namespace, component, events, worker, n),
            ),
            (
                wire::event_key(
                    EVENT_CHANNELS,
                    namespace,
                    component,
                    wire::KV_METRICS,
                    metrics,
                ),
                wire::event_channel(
                    namespace,
                    component,
                    wire::KV_METRICS,
                    metrics,
                    &rank.endpoint,
                ),
            ),
        ];
        for (key, record) in &records {
            self.etcd
                .put_leased(key, record.to_string().as_bytes(), lease)?;
        }
        rank.recorded = true;
        Ok(())
    }
}

/// The bucket of the records of event channels (their transports).
const EVENT_CHANNELS: &str = "v1/event_channels";

/// The bucket of the records of event sources (whose state a topic's publisher carries).
const EVENT_SOURCES: &str = "v1/event_sources";

impl Probe for EventPlane {
    fn enabled(&self, function: &Function) -> bool {
        function.is("kv.block_event")
    }

    fn on_close(&mut self, span: &Span) {
        if let Some(event) = SpanEvent::of(span) {
            self.take(event.scheduler(), &event, base::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde_json::json;

    use super::*;

    /// The envelope a subscriber decodes from a message's last frame.
    #[derive(Debug, Deserialize)]
    struct Read {
        publisher_id: u64,
        sequence: u64,
        published_at: u64,
        topic: String,
        #[serde(with = "serde_bytes")]
        payload: Vec<u8>,
    }

    /// The envelope of `frames`, checked against the frames before it.
    fn envelope(frames: &[Vec<u8>; 4]) -> Read {
        let last = &frames[3];
        assert_eq!(last[0], 1, "the envelope's version");
        let length = u32::from_be_bytes(last[1..5].try_into().unwrap());
        assert_eq!(usize::try_from(length).unwrap(), last.len() - 5);
        let read: Read = rmp_serde::from_slice(&last[5..]).unwrap();
        assert_eq!(frames[0], read.topic.as_bytes());
        assert_eq!(frames[1], read.publisher_id.to_be_bytes());
        assert_eq!(frames[2], read.sequence.to_be_bytes());
        read
    }

    /// Two chained pages entering the device and the first leaving it are, for rank 1 of worker
    /// `0x1234`, KV events numbered 0, 1, 2 across two messages of the rank's KV events
    /// publisher, as Dynamo's `RouterEvent`s: each block its chain hash and its own tokens'
    /// XXH3 hash, the second chained from the first, no residency domain; each message followed
    /// by the rank's load on its own publisher.
    #[test]
    fn a_ranks_events_are_dynamo_router_events_numbered_without_gaps() {
        let pages: [&[u32]; 2] = [&[1, 2, 3, 4], &[5, 6, 7, 8]];
        let keys = [[1u8; 32], [2u8; 32]];
        let mut tracker = Tracker::default();
        for (position, page) in pages.iter().enumerate() {
            let previous = position.checked_sub(1).map(|before| &keys[before]);
            tracker.offer(keys[position], previous, position, page, None);
            tracker.changed(&keys[position], kv_events::DEVICE);
        }
        let first = kv_events::Chain::next(None, pages[0]);
        let second = kv_events::Chain::next(Some(&first), pages[1]);
        let (first, second) = (first.hash() as u64, second.hash() as u64);

        let now = 1_764_806_400_000 * MILLISECOND;
        let mut publishers = Publishers::new(1, now);
        let held = tracker.held(Medium::Device);
        let messages = publishers.messages(0x1234, 1, tracker.take(), held, 1_764_806_400_000);
        let [events, load] = messages.as_slice() else {
            panic!("a KV events message and a load message: {messages:?}");
        };

        let read = envelope(events);
        assert_eq!(read.topic, "kv-events");
        assert_eq!(read.publisher_id, publishers.events_id());
        assert_eq!(read.sequence, 0);
        assert_eq!(read.published_at, 1_764_806_400_000);
        let stored = |event_id: u64, parent: Option<u64>, hash: u64, tokens: &[u32]| {
            json!({
                "worker_id": 0x1234,
                "storage_tier": "device",
                "event": {
                    "event_id": event_id,
                    "data": {"stored": {
                        "parent_hash": parent,
                        "start_position": null,
                        "blocks": [{
                            "block_hash": hash,
                            "tokens_hash": wire::tokens_hash(tokens),
                            "mm_extra_info": null,
                        }],
                    }},
                    "dp_rank": 1,
                },
            })
        };
        let payload: Value = rmp_serde::from_slice(&read.payload).unwrap();
        assert_eq!(
            payload,
            json!([
                stored(0, None, first, pages[0]),
                stored(1, Some(first), second, pages[1])
            ])
        );

        let read = envelope(load);
        assert_eq!(read.topic, "kv_metrics");
        assert_eq!(read.publisher_id, publishers.metrics_id());
        assert_ne!(read.publisher_id, publishers.events_id());
        let payload: Value = rmp_serde::from_slice(&read.payload).unwrap();
        assert_eq!(
            payload,
            json!({"worker_id": 0x1234, "dp_rank": 1, "active_decode_blocks": null,
                   "active_prefill_tokens": null, "kv_used_blocks": 2})
        );

        tracker.changed(&keys[0], 0);
        let held = tracker.held(Medium::Device);
        let messages = publishers.messages(0x1234, 1, tracker.take(), held, 1_764_806_400_001);
        let read = envelope(&messages[0]);
        assert_eq!(read.sequence, 1);
        let payload: Value = rmp_serde::from_slice(&read.payload).unwrap();
        assert_eq!(
            payload,
            json!([{"worker_id": 0x1234, "storage_tier": "device",
                    "event": {"event_id": 2, "data": {"removed": {"block_hashes": [first]}},
                              "dp_rank": 1}}])
        );
        let read = envelope(&messages[1]);
        let payload: Value = rmp_serde::from_slice(&read.payload).unwrap();
        assert_eq!(payload["kv_used_blocks"], 1);

        assert!(publishers.messages(0x1234, 1, Vec::new(), 1, 0).is_empty());
    }

    /// The envelope's fields are a MessagePack map in Dynamo's order, which its codec reads by
    /// name.
    #[test]
    fn an_envelope_is_a_named_map_in_dynamos_field_order() {
        let mut publisher = Publisher::new(7);
        let frames = publisher.message("kv-events", vec![0x90], 5).unwrap();
        let mut expected = vec![0x85];
        for (name, value) in [("publisher_id", 7u8), ("sequence", 0), ("published_at", 5)] {
            expected.push(0xa0 | u8::try_from(name.len()).unwrap());
            expected.extend_from_slice(name.as_bytes());
            expected.push(value);
        }
        expected.extend_from_slice(b"\xa5topic\xa9kv-events\xa7payload\xc4\x01\x90");
        assert_eq!(&frames[3][5..], expected.as_slice());
    }

    /// A publisher started later has the larger id, for every rank and topic, and every id is a
    /// JSON number Dynamo reads exactly.
    #[test]
    fn a_later_publisher_has_the_larger_id() {
        let now = 1_764_806_400_000 * MILLISECOND;
        let earlier = Publishers::new(1023, now);
        let later = Publishers::new(0, now + MILLISECOND);
        assert!(later.events_id() > earlier.metrics_id());
        assert!(earlier.events_id() <= PUBLISHER_IDS && later.metrics_id() <= PUBLISHER_IDS);
        assert_ne!(earlier.events_id(), earlier.metrics_id());
        assert!(Publishers::try_new(MAX_DP_RANKS, now).is_none());
    }
}
