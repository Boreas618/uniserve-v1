//! SGLang KV events [`Probe`](uniserve::probe::Probe) package (`specs/core.md` §3.6, §8 C6).
//!
//! Replaces `crates/engine/src/scheduler/kv/events.rs` (moving ZMQ / tokio / background thread out
//! of the engine scheduler): tracks block chains, multi-seed holder reference counts, encodes
//! SGLang MessagePack `[timestamp, events, rank]` batches and ZMTP 3.0 PUB / replay frames, and
//! pushes them over outbound connections provided by the daemon's `Connections` OS backend.

pub mod zmtp;

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use uniserve::probe::{Function, Probe, Span};

/// Tier bits matching `engine::scheduler::kv`.
pub const DEVICE: u8 = 1 << 0;
pub const HOST: u8 = 1 << 1;
pub const REMOTE: u8 = 1 << 2;

/// End-of-replay sentinel sequence number (`u64::MAX`).
pub const END: u64 = u64::MAX;

/// Storage medium advertised in SGLang KV events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Medium {
    Gpu,
    CpuPinned,
    Disk,
    External,
}

impl Medium {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gpu => "GPU",
            Self::CpuPinned => "CPU",
            Self::Disk => "DISK",
            Self::External => "EXTERNAL",
        }
    }
}

const MEDIA: [(u8, Medium); 3] = [
    (DEVICE, Medium::Gpu),
    (HOST, Medium::CpuPinned),
    (REMOTE, Medium::External),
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

    /// Chains every full page of `block` tokens in `tokens`.
    pub fn of(tokens: &[u32], block: usize) -> Vec<Self> {
        if block == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(tokens.len() / block);
        let mut prev: Option<Self> = None;
        for chunk in tokens.chunks_exact(block) {
            let next = Self::next(prev.as_ref(), chunk);
            out.push(next);
            prev = Some(next);
        }
        out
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
    pub fn encode(&self) -> Vec<u8> {
        use rmp::encode::{
            write_array_len, write_f64, write_i64, write_map_len, write_nil, write_str, write_uint,
        };
        let mut out = Vec::new();
        let _ = write_array_len(&mut out, 3);
        let _ = write_f64(&mut out, self.time);
        let _ = write_array_len(&mut out, self.events.len() as u32);
        for event in &self.events {
            match event {
                KvEvent::Stored {
                    hashes,
                    parent,
                    tokens,
                    block_size,
                    medium,
                } => {
                    let _ = write_map_len(&mut out, 6);
                    let _ = write_str(&mut out, "type");
                    let _ = write_str(&mut out, "BlockStored");
                    let _ = write_str(&mut out, "block_hashes");
                    let _ = write_array_len(&mut out, hashes.len() as u32);
                    for &h in hashes {
                        let _ = write_i64(&mut out, h);
                    }
                    let _ = write_str(&mut out, "parent_block_hash");
                    match parent {
                        Some(p) => {
                            let _ = write_i64(&mut out, *p);
                        }
                        None => {
                            let _ = write_nil(&mut out);
                        }
                    }
                    let _ = write_str(&mut out, "token_ids");
                    let _ = write_array_len(&mut out, tokens.len() as u32);
                    for &t in tokens {
                        let _ = write_uint(&mut out, u64::from(t));
                    }
                    let _ = write_str(&mut out, "block_size");
                    let _ = write_uint(&mut out, u64::from(*block_size));
                    let _ = write_str(&mut out, "medium");
                    let _ = write_str(&mut out, medium.as_str());
                }
                KvEvent::Removed { hashes, medium } => {
                    let _ = write_map_len(&mut out, 3);
                    let _ = write_str(&mut out, "type");
                    let _ = write_str(&mut out, "BlockRemoved");
                    let _ = write_str(&mut out, "block_hashes");
                    let _ = write_array_len(&mut out, hashes.len() as u32);
                    for &h in hashes {
                        let _ = write_i64(&mut out, h);
                    }
                    let _ = write_str(&mut out, "medium");
                    let _ = write_str(&mut out, medium.as_str());
                }
                KvEvent::Cleared => {
                    let _ = write_map_len(&mut out, 1);
                    let _ = write_str(&mut out, "type");
                    let _ = write_str(&mut out, "AllBlocksCleared");
                }
            }
        }
        match self.rank {
            Some(rank) => {
                let _ = write_uint(&mut out, u64::from(rank));
            }
            None => {
                let _ = write_nil(&mut out);
            }
        }
        out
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

/// Scheduler KV-cache lifecycle tracker and ZMTP 3.0 event publisher probe.
pub struct KvEventsProbe {
    ordinal: u32,
    topic: String,
    endpoint: Option<String>,
    connection: Option<u32>,
    buffer_limit: usize,
    sequence: u64,
    pages: HashMap<[u8; 32], Page>,
    holders: HashMap<(i64, Medium), u32>,
    pending: Vec<KvEvent>,
    replay: VecDeque<(u64, Vec<u8>)>,
}

impl KvEventsProbe {
    /// Creates a new KV events probe for scheduler `ordinal`.
    pub fn new(ordinal: u32, topic: impl Into<String>, buffer_limit: usize) -> Self {
        Self {
            ordinal,
            topic: topic.into(),
            endpoint: None,
            connection: None,
            buffer_limit: buffer_limit.max(1),
            sequence: 0,
            pages: HashMap::new(),
            holders: HashMap::new(),
            pending: Vec::new(),
            replay: VecDeque::new(),
        }
    }

    /// Configures an outbound endpoint (`host:port`) to push ZMTP 3.0 PUB messages to.
    pub fn set_endpoint(&mut self, endpoint: Option<String>) {
        if let Some(conn) = self.connection.take() {
            let _ = uniserve::base::connection_close(conn);
        }
        self.endpoint = endpoint;
    }

    /// Offers a newly committed page with its tokens and optional predecessor key.
    pub fn offer(
        &mut self,
        key: [u8; 32],
        previous: Option<&[u8; 32]>,
        position: usize,
        block: usize,
        tokens: &[u32],
        isolation: Option<u64>,
    ) {
        if self.pages.contains_key(&key) {
            return;
        }
        let start = position * block;
        let Some(own) = tokens.get(start..start + block) else {
            return;
        };
        let before = match previous.and_then(|k| self.pages.get(k)) {
            Some(page) => Some(page.chain),
            None if position == 0 => None,
            None => Chain::of(&tokens[..start], block).last().copied(),
        };
        let chain = Chain::next(before.as_ref(), own);
        self.pages.insert(
            key,
            Page {
                chain,
                hash: Chain::namespaced(chain.hash(), isolation),
                parent: before.map(|b| Chain::namespaced(b.hash(), isolation)),
                tokens: own.into(),
                tiers: 0,
            },
        );
    }

    /// Updates the cached tier bitmask of `key`, emitting `Stored` on 0->1 holders and `Removed`
    /// on 1->0 holders.
    pub fn changed(&mut self, key: &[u8; 32], after: u8) {
        let Some(page) = self.pages.get_mut(key) else {
            return;
        };
        let (entered, left) = (after & !page.tiers, page.tiers & !after);
        page.tiers = after;
        for &(bit, medium) in &MEDIA {
            if entered & bit != 0 {
                let count = self.holders.entry((page.hash, medium)).or_default();
                *count += 1;
                if *count == 1 {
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
                && let Some(count) = self.holders.get_mut(&(page.hash, medium))
            {
                *count -= 1;
                if *count == 0 {
                    self.holders.remove(&(page.hash, medium));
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

    /// Flushes accumulated step events into one sequenced ZMTP 3.0 multipart message and appends
    /// it to the replay ring buffer. Returns the encoded ZMTP wire bytes if any events existed.
    pub fn flush(&mut self, timestamp_secs: f64) -> Option<Vec<u8>> {
        if self.pending.is_empty() {
            return None;
        }
        let events = std::mem::take(&mut self.pending);
        let payload = Batch {
            time: timestamp_secs,
            events,
            rank: Some(self.ordinal),
        }
        .encode();
        let seq = self.sequence;
        self.sequence = self.sequence.saturating_add(1);
        let parts = frames(&self.topic, seq, payload.clone());
        let wire = zmtp::encode_multipart(&parts);

        self.replay.push_back((seq, payload));
        while self.replay.len() > self.buffer_limit {
            self.replay.pop_front();
        }

        if let Some(endpoint) = self.endpoint.clone() {
            let conn = match self.connection {
                Some(c) => Some(c),
                None => match uniserve::base::connect(&endpoint) {
                    Ok(c) => {
                        let mut handshake = zmtp::encode_greeting();
                        handshake.extend_from_slice(&zmtp::encode_ready("PUB"));
                        let _ = uniserve::base::connection_write(c, &handshake);
                        self.connection = Some(c);
                        Some(c)
                    }
                    Err(_) => None,
                },
            };
            if let Some(c) = conn
                && uniserve::base::connection_write(c, &wire).is_err()
            {
                let _ = uniserve::base::connection_close(c);
                self.connection = None;
            }
        }
        Some(wire)
    }

    /// Builds replay messages for every buffered batch from `start` onwards, followed by the `END`
    /// sentinel frame.
    pub fn replay_from(&self, start: u64) -> Vec<[Vec<u8>; 3]> {
        let mut out: Vec<[Vec<u8>; 3]> = self
            .replay
            .iter()
            .filter(|(seq, _)| *seq >= start)
            .map(|(seq, payload)| frames(&self.topic, *seq, payload.clone()))
            .collect();
        out.push([Vec::new(), END.to_be_bytes().to_vec(), Vec::new()]);
        out
    }
}

/// Wire JSON record emitted on `kv.block_event` spans consumed by [`KvEventsProbe`].
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum SpanEvent {
    Offer {
        key: [u8; 32],
        previous: Option<[u8; 32]>,
        position: usize,
        block: usize,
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

impl Probe for KvEventsProbe {
    fn enabled(&self, function: &Function) -> bool {
        function.is("kv.block_event") || function.is("Schedule::pick")
    }

    fn on_close(&mut self, span: &Span) {
        let record = span.record();
        if !record.is_empty()
            && let Ok(event) = serde_json::from_slice::<SpanEvent>(&record)
        {
            match event {
                SpanEvent::Offer {
                    key,
                    previous,
                    position,
                    block,
                    tokens,
                    isolation,
                } => self.offer(key, previous.as_ref(), position, block, &tokens, isolation),
                SpanEvent::Changed { key, tiers } => self.changed(&key, tiers),
                SpanEvent::Settled { key } => self.settled(&key),
                SpanEvent::Flush => {
                    let secs = span.end().as_nanos() as f64 / 1e9;
                    let _ = self.flush(secs);
                }
            }
        }
    }
}

/// Registers the built-in KV events probe.
pub fn register() {
    uniserve::register::probe("kv-events", KvEventsProbe::new(0, "kv-events", 1024));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_seed_refcounting_and_replay_preserve_sglang_semantics() {
        let mut probe = KvEventsProbe::new(0, "kv-events", 8);
        let tokens = [10u32, 20, 30, 40];
        let k1 = [1u8; 32];
        let k2 = [2u8; 32];
        probe.offer(k1, None, 0, 4, &tokens, None);
        probe.offer(k2, None, 0, 4, &tokens, None);

        // First seed enters GPU -> emits BlockStored.
        probe.changed(&k1, DEVICE);
        // Second seed of same tokens enters GPU -> refcount 2, no duplicate BlockStored.
        probe.changed(&k2, DEVICE);
        let wire1 = probe.flush(100.0).unwrap();
        let decoded1 = zmtp::decode_multipart(&wire1).unwrap();
        assert_eq!(decoded1.len(), 3);
        assert_eq!(decoded1[0], b"kv-events");
        assert_eq!(u64::from_be_bytes(decoded1[1].clone().try_into().unwrap()), 0);
        assert!(decoded1[2].windows(b"BlockStored".len()).any(|w| w == b"BlockStored"));

        // First seed evicted -> holder count 1, nothing emitted.
        probe.changed(&k1, 0);
        assert!(probe.flush(101.0).is_none());

        // Second seed evicted -> holder count 0 -> emits BlockRemoved.
        probe.changed(&k2, 0);
        let wire2 = probe.flush(102.0).unwrap();
        let decoded2 = zmtp::decode_multipart(&wire2).unwrap();
        assert_eq!(u64::from_be_bytes(decoded2[1].clone().try_into().unwrap()), 1);
        assert!(decoded2[2].windows(b"BlockRemoved".len()).any(|w| w == b"BlockRemoved"));

        // Replay from 0 yields both batches plus END sentinel.
        let replayed = probe.replay_from(0);
        assert_eq!(replayed.len(), 3);
        assert_eq!(replayed[2][1], END.to_be_bytes().to_vec());
    }
}
