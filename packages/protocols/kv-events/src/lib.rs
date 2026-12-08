//! SGLang KV events [`Probe`](hlse::probe::Probe) package.
//!
//! Each scheduler that states its pages' changes (`kv.block_event`, while the deployment states
//! `kv_events_config.endpoint`) is one SGLang publisher: its [`Tracker`] chains the pages'
//! block hashes and counts each hash's holders per medium, and at each flush the events since
//! the last make one MessagePack `[timestamp, events, rank]` batch, framed
//! `[topic, sequence, payload]` and sent over the scheduler's ZMQ PUB socket, which binds the
//! scheduler's endpoint for subscribers to dial or dials a subscriber that binds, as SGLang
//! decides ([`zmtp::Pub`]). The publisher keeps the last batches (`buffer_steps`) for its replay
//! ROUTER socket, whose requests it answers at each flush ([`replay`]). The sockets are the
//! base's connections and listeners (`hlse::base::listen`, `connect`), on the leader's
//! node.

pub mod zmtp;

use std::collections::{HashMap, VecDeque};

pub use hlse::kv::Medium;
use hlse::probe::{Function, Probe, Span};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

/// Tier bits matching `engine::scheduler::kv`.
pub const DEVICE: u8 = 1 << 0;
pub const HOST: u8 = 1 << 1;
pub const REMOTE: u8 = 1 << 2;

/// End-of-replay sentinel sequence number (`u64::MAX`).
pub const END: u64 = u64::MAX;

/// SGLang wire label for a storage [`Medium`].
pub fn medium_name(medium: Medium) -> &'static str {
    match medium {
        Medium::Device => "GPU",
        Medium::Host => "CPU",
        Medium::Remote => "EXTERNAL",
    }
}

fn medium_tag(medium: Medium) -> u8 {
    match medium {
        Medium::Device => 0,
        Medium::Host => 1,
        Medium::Remote => 2,
    }
}

const MEDIA: [(u8, Medium); 3] = [
    (DEVICE, Medium::Device),
    (HOST, Medium::Host),
    (REMOTE, Medium::Remote),
];

/// SHA-256 block hash chain (`Chain` from `storage::events`), matching SGLang's block hashing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Chain {
    digest: [u8; 32],
}

impl Chain {
    /// Computes the next block digest from optional predecessor `parent` and `tokens`.
    pub fn next(parent: Option<&Self>, tokens: &[u32]) -> Self {
        let mut hasher = Sha256::new();
        if let Some(prev) = parent {
            hasher.update(prev.digest);
        }
        for &token in tokens {
            hasher.update(token.to_le_bytes());
        }
        let digest: [u8; 32] = hasher.finalize().into();
        Self { digest }
    }

    /// Truncated signed 64-bit block hash.
    pub fn hash(&self) -> i64 {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&self.digest[..8]);
        i64::from_le_bytes(bytes)
    }

    /// Namespaces `hash` by an optional request isolation key.
    pub fn namespaced(hash: i64, isolation: Option<u64>) -> i64 {
        match isolation {
            None => hash,
            Some(iso) => {
                let mut hasher = Sha256::new();
                hasher.update(hash.to_le_bytes());
                hasher.update(iso.to_le_bytes());
                let out: [u8; 32] = hasher.finalize().into();
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(&out[..8]);
                i64::from_le_bytes(bytes)
            }
        }
    }
}

/// One SGLang KV cache event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvEvent {
    Stored {
        hashes: Vec<i64>,
        parent: Option<i64>,
        tokens: Vec<u32>,
        block_size: u32,
        medium: Medium,
    },
    Removed {
        hashes: Vec<i64>,
        medium: Medium,
    },
    Cleared,
}

/// One step's KV event batch encoded as MessagePack `[timestamp, events, dp_rank]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub time: f64,
    pub events: Vec<KvEvent>,
    pub rank: Option<u32>,
}

impl Batch {
    /// Encodes this batch as SGLang MessagePack `[timestamp, events, dp_rank]`.
    ///
    /// # Errors
    ///
    /// Returns an error if any array length overflows `u32` or if MessagePack serialization fails.
    pub fn encode(&self) -> hlse::Result<Vec<u8>> {
        use rmp::encode::{
            write_array_len, write_f64, write_i64, write_map_len, write_nil, write_str, write_uint,
        };
        let len_u32 = |len: usize, what: &str| -> hlse::Result<u32> {
            u32::try_from(len)
                .map_err(|_| hlse::Error::new(format!("kv-events {what} length {len} exceeds u32")))
        };
        fn encode_err(err: impl std::fmt::Display) -> hlse::Error {
            hlse::Error::new(format!("kv-events msgpack encode failed: {err}"))
        }

        let mut out = Vec::new();
        write_array_len(&mut out, 3).map_err(encode_err)?;
        write_f64(&mut out, self.time).map_err(encode_err)?;
        write_array_len(&mut out, len_u32(self.events.len(), "events")?).map_err(encode_err)?;
        for event in &self.events {
            match event {
                KvEvent::Stored {
                    hashes,
                    parent,
                    tokens,
                    block_size,
                    medium,
                } => {
                    write_map_len(&mut out, 6).map_err(encode_err)?;
                    write_str(&mut out, "type").map_err(encode_err)?;
                    write_str(&mut out, "BlockStored").map_err(encode_err)?;
                    write_str(&mut out, "block_hashes").map_err(encode_err)?;
                    write_array_len(&mut out, len_u32(hashes.len(), "block_hashes")?)
                        .map_err(encode_err)?;
                    for &h in hashes {
                        write_i64(&mut out, h).map_err(encode_err)?;
                    }
                    write_str(&mut out, "parent_block_hash").map_err(encode_err)?;
                    match parent {
                        Some(p) => write_i64(&mut out, *p).map_err(encode_err)?,
                        None => write_nil(&mut out).map_err(encode_err)?,
                    }
                    write_str(&mut out, "token_ids").map_err(encode_err)?;
                    write_array_len(&mut out, len_u32(tokens.len(), "token_ids")?)
                        .map_err(encode_err)?;
                    for &t in tokens {
                        write_uint(&mut out, u64::from(t)).map_err(encode_err)?;
                    }
                    write_str(&mut out, "block_size").map_err(encode_err)?;
                    write_uint(&mut out, u64::from(*block_size)).map_err(encode_err)?;
                    write_str(&mut out, "medium").map_err(encode_err)?;
                    write_str(&mut out, medium_name(*medium)).map_err(encode_err)?;
                }
                KvEvent::Removed { hashes, medium } => {
                    write_map_len(&mut out, 3).map_err(encode_err)?;
                    write_str(&mut out, "type").map_err(encode_err)?;
                    write_str(&mut out, "BlockRemoved").map_err(encode_err)?;
                    write_str(&mut out, "block_hashes").map_err(encode_err)?;
                    write_array_len(&mut out, len_u32(hashes.len(), "block_hashes")?)
                        .map_err(encode_err)?;
                    for &h in hashes {
                        write_i64(&mut out, h).map_err(encode_err)?;
                    }
                    write_str(&mut out, "medium").map_err(encode_err)?;
                    write_str(&mut out, medium_name(*medium)).map_err(encode_err)?;
                }
                KvEvent::Cleared => {
                    write_map_len(&mut out, 1).map_err(encode_err)?;
                    write_str(&mut out, "type").map_err(encode_err)?;
                    write_str(&mut out, "AllBlocksCleared").map_err(encode_err)?;
                }
            }
        }
        match self.rank {
            Some(rank) => {
                write_uint(&mut out, u64::from(rank)).map_err(encode_err)?;
            }
            None => {
                write_nil(&mut out).map_err(encode_err)?;
            }
        }
        Ok(out)
    }
}

/// Three ZMQ frames of one KV event batch: `[topic, sequence_be_u64, payload]`.
pub fn frames(topic: &str, sequence: u64, payload: Vec<u8>) -> [Vec<u8>; 3] {
    [
        topic.as_bytes().to_vec(),
        sequence.to_be_bytes().to_vec(),
        payload,
    ]
}

struct Page {
    chain: Chain,
    hash: i64,
    parent: Option<i64>,
    tokens: Box<[u32]>,
    tiers: u8,
}

/// One scheduler's cached pages as SGLang states them: each page's chained block hash, the
/// holders of each hash on each medium (several requests' pages may hold the same content), and
/// the events stated since the last batch was taken.
///
/// A hash is stored on a medium when its first holder enters it and removed when its last holder
/// leaves it, so an event names a change of what the medium holds, never of one request's page.
#[derive(Default)]
pub struct Tracker {
    pages: HashMap<[u8; 32], Page>,
    holders: HashMap<(i64, u8), u32>,
    /// The distinct hashes each medium holds, by its tag.
    held: [usize; 3],
    pending: Vec<KvEvent>,
}

impl Tracker {
    /// Offers a newly committed page: its own `tokens`, its block `position` in its request's
    /// record and the key of the page before it (`previous`). The page's hash chains from the
    /// page before it, which was offered first; a page whose predecessor this tracker was never
    /// offered (one committed before the scheduler stated events) cannot be hashed as SGLang
    /// hashes it and is left out, so it and the pages after it state no event, which costs a
    /// router a reuse and never names a wrong page.
    pub fn offer(
        &mut self,
        key: [u8; 32],
        previous: Option<&[u8; 32]>,
        position: usize,
        tokens: &[u32],
        isolation: Option<u64>,
    ) {
        if tokens.is_empty() || self.pages.contains_key(&key) {
            return;
        }
        let before = match previous.and_then(|k| self.pages.get(k)) {
            Some(page) => Some(page.chain),
            None if position == 0 => None,
            None => return,
        };
        let chain = Chain::next(before.as_ref(), tokens);
        self.pages.insert(
            key,
            Page {
                chain,
                hash: Chain::namespaced(chain.hash(), isolation),
                parent: before.map(|b| Chain::namespaced(b.hash(), isolation)),
                tokens: tokens.into(),
                tiers: 0,
            },
        );
    }

    /// Updates the cached tier bitmask of `key`, stating `Stored` on 0->1 holders and `Removed`
    /// on 1->0 holders.
    pub fn changed(&mut self, key: &[u8; 32], after: u8) {
        let Some(page) = self.pages.get_mut(key) else {
            return;
        };
        let (entered, left) = (after & !page.tiers, page.tiers & !after);
        page.tiers = after;
        for &(bit, medium) in &MEDIA {
            let tag = medium_tag(medium);
            if entered & bit != 0 {
                let count = self.holders.entry((page.hash, tag)).or_default();
                *count += 1;
                if *count == 1 {
                    self.held[usize::from(tag)] += 1;
                    self.pending.push(KvEvent::Stored {
                        hashes: vec![page.hash],
                        parent: page.parent,
                        tokens: page.tokens.to_vec(),
                        block_size: u32::try_from(page.tokens.len()).unwrap_or(u32::MAX),
                        medium,
                    });
                }
            }
            if left & bit != 0
                && let Some(count) = self.holders.get_mut(&(page.hash, tag))
            {
                *count -= 1;
                if *count == 0 {
                    self.holders.remove(&(page.hash, tag));
                    self.held[usize::from(tag)] -= 1;
                    self.pending.push(KvEvent::Removed {
                        hashes: vec![page.hash],
                        medium,
                    });
                }
            }
        }
        if after == 0 {
            self.pages.remove(key);
        }
    }

    /// Drops an offered page whose commit settled with zero resident tiers.
    pub fn settled(&mut self, key: &[u8; 32]) {
        if self.pages.get(key).is_some_and(|p| p.tiers == 0) {
            self.pages.remove(key);
        }
    }

    /// Applies the change a `kv.block_event` span's record states; a flush is the caller's.
    pub fn apply(&mut self, event: &SpanEvent) {
        match event {
            SpanEvent::Offer {
                key,
                previous,
                position,
                tokens,
                isolation,
                ..
            } => self.offer(*key, previous.as_ref(), *position, tokens, *isolation),
            SpanEvent::Changed { key, tiers, .. } => self.changed(key, *tiers),
            SpanEvent::Settled { key, .. } => self.settled(key),
            SpanEvent::Flush { .. } => {}
        }
    }

    /// The distinct contents `medium` holds: the hashes stored on it and not removed since.
    pub fn held(&self, medium: Medium) -> usize {
        self.held[usize::from(medium_tag(medium))]
    }

    /// The events stated since the last call, in order.
    pub fn take(&mut self) -> Vec<KvEvent> {
        std::mem::take(&mut self.pending)
    }
}

/// Where one scheduler's batches are published, as its flush states it
/// (`kv_events_config`, its ports offset by the scheduler's number).
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
pub struct Publication {
    /// The `<host>:<port>` the PUB socket binds or dials; none publishes without it.
    #[serde(default)]
    pub endpoint: Option<String>,
    /// Whether the PUB socket binds `endpoint` (subscribers dial it) rather than dialing it.
    #[serde(default)]
    pub bind: bool,
    /// The `<host>:<port>` the replay ROUTER socket binds.
    #[serde(default)]
    pub replay: Option<String>,
    /// The topic every batch is published under.
    #[serde(default)]
    pub topic: String,
    /// The batches kept for replay.
    #[serde(default)]
    pub buffer: usize,
}

/// One scheduler's SGLang publisher: its batches' sequence, the batches it keeps for replay,
/// and its PUB and replay sockets.
#[derive(Default)]
struct Publisher {
    sequence: u64,
    replay: VecDeque<(u64, Vec<u8>)>,
    publish: Option<zmtp::Pub>,
    router: Option<zmtp::Router>,
}

impl Publisher {
    /// Numbers the batch `payload`, keeps it for replay within `publication.buffer`, and returns
    /// its three frames.
    fn sequence(&mut self, publication: &Publication, payload: Vec<u8>) -> [Vec<u8>; 3] {
        let sequence = self.sequence;
        self.sequence = self.sequence.saturating_add(1);
        let parts = frames(&publication.topic, sequence, payload.clone());
        self.replay.push_back((sequence, payload));
        while self.replay.len() > publication.buffer.max(1) {
            self.replay.pop_front();
        }
        parts
    }

    /// The sockets `publication` states, kept while it states the same addresses.
    fn bind(&mut self, publication: &Publication) {
        let publish = publication.endpoint.as_deref();
        let kept = match (&self.publish, publish) {
            (Some(socket), Some(address)) => socket.is_at(address, publication.bind),
            (None, None) => true,
            _ => false,
        };
        if !kept {
            self.publish =
                publish.map(|address| zmtp::Pub::new(address.to_owned(), publication.bind));
        }
        let replay = publication.replay.as_deref();
        if self.router.as_ref().map(zmtp::Router::address) != replay {
            self.router = replay.map(|address| zmtp::Router::new(address.to_owned()));
        }
    }
}

/// The replay messages answering a request whose last frame is the first sequence number asked
/// for, big-endian (SGLang's `[identity, "", start_seq]` as a ROUTER reads it, here without the
/// identity, which the connection is), from the batches `kept`: `["", sequence, payload]` for
/// each kept batch from it on, then `["", END, ""]`. A request of another shape is answered by
/// nothing.
pub fn replay(kept: &VecDeque<(u64, Vec<u8>)>, request: &[Vec<u8>]) -> Vec<Vec<Vec<u8>>> {
    let Some(start) = request
        .last()
        .and_then(|frame| <[u8; 8]>::try_from(frame.as_slice()).ok())
    else {
        return Vec::new();
    };
    let start = u64::from_be_bytes(start);
    kept.iter()
        .filter(|(sequence, _)| *sequence >= start)
        .map(|(sequence, payload)| {
            vec![Vec::new(), sequence.to_be_bytes().to_vec(), payload.clone()]
        })
        .chain(std::iter::once(vec![
            Vec::new(),
            END.to_be_bytes().to_vec(),
            Vec::new(),
        ]))
        .collect()
}

/// One scheduler's pages and publisher.
#[derive(Default)]
struct Scheduler {
    tracker: Tracker,
    publisher: Publisher,
}

/// The `kv.block_event` probe publishing every scheduler's KV events as SGLang's publisher
/// does: each flush's events one batch, sent on the scheduler's PUB socket and kept for its
/// replay socket, whose requests are answered at each flush.
#[derive(Default)]
pub struct KvEventsProbe {
    schedulers: HashMap<u32, Scheduler>,
}

impl KvEventsProbe {
    /// A probe that has published nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes scheduler `scheduler`'s change `event`; a flush makes the events since the last
    /// one a batch at `timestamp_secs`, published as it states, and returns the batch's three
    /// frames (none when no event was stated).
    pub fn take(
        &mut self,
        scheduler: u32,
        event: &SpanEvent,
        timestamp_secs: f64,
    ) -> Option<[Vec<u8>; 3]> {
        let state = self.schedulers.entry(scheduler).or_default();
        let SpanEvent::Flush { publication, .. } = event else {
            state.tracker.apply(event);
            return None;
        };
        state.publisher.bind(publication);
        let events = state.tracker.take();
        let parts = if events.is_empty() {
            None
        } else {
            match (Batch {
                time: timestamp_secs,
                events,
                rank: Some(scheduler),
            })
            .encode()
            {
                Ok(payload) => Some(state.publisher.sequence(publication, payload)),
                Err(error) => {
                    hlse::base::log(
                        hlse::abi::Level::Warn,
                        &format!("kv-events: dropping unencodable batch: {error}"),
                    );
                    None
                }
            }
        };
        // Every flush admits the subscribers that dialed since the last, so one that dials while
        // the scheduler states no event receives the next batch whole.
        if let Some(publish) = &mut state.publisher.publish {
            publish.admit();
            if let Some(parts) = &parts {
                publish.send(parts);
            }
        }
        let Publisher {
            replay: kept,
            router,
            ..
        } = &mut state.publisher;
        if let Some(router) = router {
            router.serve(|request| replay(kept, request));
        }
        parts
    }
}

/// The record of a `kv.block_event` span (the engine's scheduler, `BlockEvent`): JSON tagged by
/// `op`, each naming the deployment's scheduler that stated it.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SpanEvent {
    Offer {
        #[serde(default)]
        scheduler: u32,
        key: [u8; 32],
        previous: Option<[u8; 32]>,
        position: usize,
        tokens: Vec<u32>,
        isolation: Option<u64>,
    },
    Changed {
        #[serde(default)]
        scheduler: u32,
        key: [u8; 32],
        tiers: u8,
    },
    Settled {
        #[serde(default)]
        scheduler: u32,
        key: [u8; 32],
    },
    Flush {
        #[serde(default)]
        scheduler: u32,
        #[serde(flatten)]
        publication: Publication,
    },
}

impl SpanEvent {
    /// The deployment's scheduler that stated the event.
    pub fn scheduler(&self) -> u32 {
        match self {
            Self::Offer { scheduler, .. }
            | Self::Changed { scheduler, .. }
            | Self::Settled { scheduler, .. }
            | Self::Flush { scheduler, .. } => *scheduler,
        }
    }

    /// The event a span's record states, when it states one.
    pub fn of(span: &Span) -> Option<Self> {
        let record = span.record();
        if record.is_empty() {
            return None;
        }
        serde_json::from_slice(&record).ok()
    }
}

impl Probe for KvEventsProbe {
    fn enabled(&self, function: &Function) -> bool {
        function.is("kv.block_event")
    }

    fn on_close(&mut self, span: &Span) {
        if let Some(event) = SpanEvent::of(span) {
            let secs = span.end().as_nanos() as f64 / 1e9;
            let _ = self.take(event.scheduler(), &event, secs);
        }
    }
}

/// Registers the built-in KV events probe.
pub fn register() {
    hlse::register::protocol::probe("kv-events", KvEventsProbe::new());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flush that names no socket: the batch is framed and kept, nothing is sent.
    fn flush(scheduler: u32, topic: &str, buffer: usize) -> SpanEvent {
        SpanEvent::Flush {
            scheduler,
            publication: Publication {
                topic: topic.to_owned(),
                buffer,
                ..Publication::default()
            },
        }
    }

    /// One scheduler's change `record`, as the engine's scheduler states it.
    fn event(record: serde_json::Value) -> SpanEvent {
        serde_json::from_value(record).unwrap()
    }

    /// The content of one page enters the device under two requests' pages: one `BlockStored`,
    /// and one `BlockRemoved` once the last holder left. Batches are numbered from 0 under the
    /// stated topic, and a replay request answers the kept batches from the sequence it asks
    /// for, then the end marker, as SGLang's ROUTER does.
    #[test]
    fn multi_seed_refcounting_and_replay_preserve_sglang_semantics() {
        let mut probe = KvEventsProbe::new();
        let tokens = [10u32, 20, 30, 40];
        for key in [[1u8; 32], [2u8; 32]] {
            let offer = event(
                serde_json::json!({"op": "offer", "scheduler": 3, "key": key,
                "previous": null, "position": 0, "tokens": tokens, "isolation": null}),
            );
            assert!(probe.take(3, &offer, 0.0).is_none());
            let stored = event(
                serde_json::json!({"op": "changed", "scheduler": 3, "key": key,
                "tiers": DEVICE}),
            );
            assert!(probe.take(3, &stored, 0.0).is_none());
        }
        let first = probe.take(3, &flush(3, "kv", 2), 100.0).unwrap();
        assert_eq!(first[0], b"kv");
        assert_eq!(first[1], 0u64.to_be_bytes());
        assert!(
            first[2]
                .windows(b"BlockStored".len())
                .any(|w| w == b"BlockStored")
        );

        let left =
            |key: [u8; 32]| event(serde_json::json!({"op": "changed", "key": key, "tiers": 0}));
        probe.take(3, &left([1u8; 32]), 0.0);
        assert!(
            probe.take(3, &flush(3, "kv", 2), 101.0).is_none(),
            "a holder remains"
        );
        probe.take(3, &left([2u8; 32]), 0.0);
        let second = probe.take(3, &flush(3, "kv", 2), 102.0).unwrap();
        assert_eq!(second[1], 1u64.to_be_bytes());
        assert!(
            second[2]
                .windows(b"BlockRemoved".len())
                .any(|w| w == b"BlockRemoved")
        );

        let kept = &probe.schedulers[&3].publisher.replay;
        let replayed = replay(kept, &[Vec::new(), 1u64.to_be_bytes().to_vec()]);
        assert_eq!(
            replayed,
            vec![
                vec![Vec::new(), 1u64.to_be_bytes().to_vec(), second[2].clone()],
                vec![Vec::new(), END.to_be_bytes().to_vec(), Vec::new()],
            ]
        );
        assert!(replay(kept, &[b"junk".to_vec()]).is_empty());
    }

    /// A flush's record states the scheduler's publication beside its op, as the engine's
    /// scheduler writes it.
    #[test]
    fn a_flush_record_states_its_publication() {
        let flushed = event(serde_json::json!({"op": "flush", "scheduler": 2,
            "endpoint": "0.0.0.0:5559", "bind": true, "replay": "0.0.0.0:5562", "topic": "t",
            "buffer": 10000}));
        let SpanEvent::Flush {
            scheduler,
            publication,
        } = flushed
        else {
            panic!("a flush");
        };
        assert_eq!(scheduler, 2);
        assert_eq!(
            publication,
            Publication {
                endpoint: Some("0.0.0.0:5559".to_owned()),
                bind: true,
                replay: Some("0.0.0.0:5562".to_owned()),
                topic: "t".to_owned(),
                buffer: 10000,
            }
        );
    }

    /// The `(block_hashes, parent_block_hash)` of each `BlockStored` of a published batch's
    /// payload (SGLang's MessagePack `[timestamp, events, dp_rank]`).
    fn stored(payload: &[u8]) -> Vec<(Vec<i64>, Option<i64>)> {
        use rmp::decode::{
            read_array_len, read_f64, read_int, read_map_len, read_marker, read_str_len,
        };
        let mut bytes = payload;
        let text = |bytes: &mut &[u8]| {
            let len = read_str_len(bytes).unwrap() as usize;
            let (head, rest) = bytes.split_at(len);
            *bytes = rest;
            String::from_utf8(head.to_vec()).unwrap()
        };
        assert_eq!(read_array_len(&mut bytes).unwrap(), 3);
        read_f64(&mut bytes).unwrap();
        let mut out = Vec::new();
        for _ in 0..read_array_len(&mut bytes).unwrap() {
            let mut kind = String::new();
            let mut hashes = Vec::new();
            let mut parent = None;
            for _ in 0..read_map_len(&mut bytes).unwrap() {
                match text(&mut bytes).as_str() {
                    "type" | "medium" => {
                        let value = text(&mut bytes);
                        if kind.is_empty() {
                            kind = value;
                        }
                    }
                    "block_hashes" => {
                        for _ in 0..read_array_len(&mut bytes).unwrap() {
                            hashes.push(read_int(&mut bytes).unwrap());
                        }
                    }
                    "parent_block_hash" => {
                        if bytes.first() == Some(&0xc0) {
                            read_marker(&mut bytes).unwrap();
                        } else {
                            parent = Some(read_int(&mut bytes).unwrap());
                        }
                    }
                    "token_ids" => {
                        for _ in 0..read_array_len(&mut bytes).unwrap() {
                            read_int::<u64, _>(&mut bytes).unwrap();
                        }
                    }
                    _ => {
                        read_int::<u64, _>(&mut bytes).unwrap();
                    }
                }
            }
            if kind == "BlockStored" {
                out.push((hashes, parent));
            }
        }
        out
    }

    /// The hash of each page of a prefix chained from its first page ([`Chain::next`] over the
    /// whole prefix, page by page): what the pages' events must state.
    fn prefix_hashes(pages: &[&[u32]]) -> Vec<i64> {
        let mut chain: Option<Chain> = None;
        let mut out = Vec::new();
        for page in pages {
            let next = Chain::next(chain.as_ref(), page);
            out.push(next.hash());
            chain = Some(next);
        }
        out
    }

    /// Pages offered with their own tokens alone are hashed as the prefix they end, each
    /// chained from the page before it, and stored with that page's hash as their
    /// parent; a page whose predecessor the probe was never offered states no event, nor do
    /// the pages after it.
    #[test]
    fn pages_offered_with_their_own_tokens_chain_from_the_page_before_them() {
        let pages: [&[u32]; 3] = [&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]];
        let keys = [[1u8; 32], [2u8; 32], [3u8; 32]];
        let mut tracker = Tracker::default();
        for (position, page) in pages.iter().enumerate() {
            let previous = position.checked_sub(1).map(|before| &keys[before]);
            tracker.offer(keys[position], previous, position, page, None);
            tracker.changed(&keys[position], DEVICE);
        }
        let payload = Batch {
            time: 1.0,
            events: tracker.take(),
            rank: Some(0),
        }
        .encode()
        .expect("encode batch");
        let frames = [Vec::new(), Vec::new(), payload];
        let expected = prefix_hashes(&pages);
        assert_eq!(
            stored(&frames[2]),
            vec![
                (vec![expected[0]], None),
                (vec![expected[1]], Some(expected[0])),
                (vec![expected[2]], Some(expected[1])),
            ]
        );

        // A page after one the probe was never offered, and the page after it.
        let mut late = Tracker::default();
        late.offer(keys[1], Some(&keys[0]), 1, pages[1], None);
        late.offer(keys[2], Some(&keys[1]), 2, pages[2], None);
        late.changed(&keys[1], DEVICE);
        late.changed(&keys[2], DEVICE);
        assert!(late.take().is_empty());
    }
}
