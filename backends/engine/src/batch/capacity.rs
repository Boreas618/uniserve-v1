//! What a worker group's workers serve, stated once by them when they are ready.
//!
//! A rank builds its group's statement from its runners, its buckets and its cache; the
//! scheduler that drives the group schedules within it. The statement crosses processes when a
//! group has ranks on another host: the peer's response to the session the scheduler node relays
//! carries what its ranks state (`MainProcessResponse::Placed`).

use std::collections::BTreeMap;

use proto::config::KvCacheConfig;
use proto::request::ImageEncoder;
use serde::{Deserialize, Serialize};

use super::cache::ContextPolicy;
use super::{Batch, Shape};

mod serde_keys {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        keys: &[storage::Key],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let raw: Vec<[u8; 32]> = keys.iter().map(|k| k.0).collect();
        raw.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<storage::Key>, D::Error> {
        let raw = Vec::<[u8; 32]>::deserialize(deserializer)?;
        Ok(raw.into_iter().map(storage::Key).collect())
    }
}

/// What a worker group's workers serve, stated once by them when they are ready.
///
/// Immutable after construction, and every rank of a group states the same value. The sizes are
/// the workers' for the model, from which the scheduler sizes every sized block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Capacity {
    /// Per served function name, the requests the stage serving it holds at once: the slots of
    /// a token function, one for an exclusive stage, or the tasks of a host task pool. Every
    /// served function states at least one row.
    pub functions: BTreeMap<String, u32>,
    /// Request slots the group holds at once.
    pub slots: u32,
    /// The cache groups with their kind, block size, window and seeds, and the state and boundary
    /// intervals, from which keys and the block rules are computed; `None` for a group that holds
    /// no cache.
    pub kv_cache: Option<KvCacheConfig>,
    /// The model's cache groups, in class order: class `c` of the session is cache group `c`,
    /// with its retention kind (a sliding window's window) and its block size in tokens. Empty
    /// for a group that holds no cache.
    pub cache_groups: Vec<(ContextPolicy, u32)>,
    /// The page seed of each cache group, in class order (`storage::key::page_seed` of the
    /// group's page identity: the weights that compute its pages and their layout), which,
    /// bound to the numerics the serving kernels compute with (`super::Numerics::key`), roots
    /// the key chains of the group's blocks. Empty for a group that holds no cache.
    #[serde(with = "serde_keys")]
    pub seeds: Vec<storage::Key>,
    /// The shapes the group's workers captured; a batch must fit one of them.
    pub buckets: Vec<Shape>,
    /// The longest sequence a request may reach on the group, in tokens.
    pub max_model_len: u32,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    /// The token ids before a row's first token the group's model reads
    /// (`nn::family::TokenHistory::width`), which a request's first row on a slot states
    /// (`crate::batch::NewSlot::context`); zero for a model that reads no token ids.
    pub token_history: u32,
    /// The bytes of one token of an encoder output the group computes; 0 when it encodes nothing.
    pub feature_bytes: u32,
    /// The identity of the weights that compute the group's encoder outputs (a chat image's
    /// features): `storage::key::encoder_output`'s `identity`.
    pub encoder_identity: String,
    /// The calls of one request the group holds unresolved at once: the bound on a request's
    /// pipelined decodes, `min(queue_depth * calls, max(queue_depth, 2))` for batches of up to
    /// `calls` calls (`crate::memory::division::call_window`).
    pub call_window: u32,
    /// Encoder functions served by this group, keyed by [`ImageEncoder`] kind.
    #[serde(default)]
    pub encoders: BTreeMap<ImageEncoder, String>,
}

impl Capacity {
    /// Whether the workers serve `function`.
    pub fn serves(&self, function: &str) -> bool {
        self.functions.contains_key(function)
    }

    /// Maximum concurrent requests held by the stage serving `function` (0 if unserved).
    pub fn rows(&self, function: &str) -> u32 {
        self.functions.get(function).copied().unwrap_or(0)
    }

    /// The ingest (prefill) function name served by this group, if any.
    pub fn ingest_function(&self) -> Option<&str> {
        self.buckets
            .iter()
            .find(|shape| shape.is_prefill() && self.serves(shape.function.as_ref()))
            .map(|shape| shape.function.as_ref())
    }

    /// The progress (decode or speculative verify) function name served by this group, if any.
    pub fn progress_function(&self) -> Option<&str> {
        self.buckets
            .iter()
            .find(|shape| shape.mode.progress && self.serves(shape.function.as_ref()))
            .map(|shape| shape.function.as_ref())
    }

    /// The speculative verification function name served by this group, if any.
    pub fn verify_function(&self) -> Option<&str> {
        self.buckets
            .iter()
            .find(|shape| {
                shape.mode.progress
                    && shape.tokens > shape.rows
                    && self.serves(shape.function.as_ref())
            })
            .map(|shape| shape.function.as_ref())
    }

    /// The encoder function name serving `kind`, if this group serves it.
    pub fn encoder_function(&self, kind: ImageEncoder) -> Option<&str> {
        self.encoders
            .get(&kind)
            .filter(|name| self.serves(name))
            .map(String::as_str)
    }

    /// Whether this group serves any encoder function.
    pub fn serves_encoder(&self) -> bool {
        self.encoders.values().any(|name| self.serves(name))
    }

    /// Whether `function` is an ingest function on this group.
    pub fn is_ingest(&self, function: &str) -> bool {
        self.buckets
            .iter()
            .any(|shape| shape.function == function && shape.is_prefill())
    }

    /// Whether `function` is a progress (decode or verify) function on this group.
    pub fn is_progress(&self, function: &str) -> bool {
        self.buckets
            .iter()
            .any(|shape| shape.function == function && shape.mode.progress)
    }

    /// Whether `function` is a speculative verification function on this group.
    pub fn is_verify(&self, function: &str) -> bool {
        self.buckets.iter().any(|shape| {
            shape.function == function && shape.mode.progress && shape.tokens > shape.rows
        })
    }

    /// Whether `function` is an encoder function on this group.
    pub fn is_encoder(&self, function: &str) -> bool {
        self.encoders.values().any(|name| name == function)
            || self
                .buckets
                .iter()
                .any(|shape| shape.function == function && shape.mode.host)
    }

    /// The [`ImageEncoder`] kind served by `function`, if any.
    pub fn encoder_kind(&self, function: &str) -> Option<ImageEncoder> {
        self.encoders
            .iter()
            .find_map(|(kind, name)| (name == function).then_some(*kind))
    }

    /// Whether `function` is a device token-step function (ingest or progress) on this group.
    pub fn is_token_function(&self, function: &str) -> bool {
        self.is_ingest(function) || self.is_progress(function)
    }

    /// Whether this group serves at least one token-step function.
    pub fn serves_tokens(&self) -> bool {
        self.ingest_function().is_some() || self.progress_function().is_some()
    }

    /// Whether `batch`, a batch of `function` being formed, still fits a bucket the workers
    /// captured with one more call (SD §7.1, "Rows of a batch"): its rows stay within
    /// `max(1, min(largest rows, slots))`, the largest rows over the buckets of the function. A
    /// function no bucket names runs one call per batch. A host stage's bucket bounds nothing,
    /// since the stage serves however many calls arrive one after another. The batch's tokens
    /// are bounded by the step's token budget, which is within the widest bucket.
    pub fn holds(&self, batch: &Batch, function: &str) -> bool {
        if self.is_encoder(function) {
            return true;
        }
        let serving = || {
            self.buckets
                .iter()
                .filter(move |shape| shape.function == function)
        };
        if serving().any(|shape| shape.mode.host) {
            return true;
        }

        let largest = serving().map(|shape| shape.rows).max().unwrap_or(0);
        let rows = u32::try_from(batch.requests.len()).unwrap_or(u32::MAX);
        rows < largest.min(self.slots).max(1)
    }
}
