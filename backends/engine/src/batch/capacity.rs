//! What a worker group's workers serve, stated once by them when they are ready.
//!
//! A rank builds its group's statement from its runners, its buckets and its cache; the
//! scheduler that drives the group schedules within it. The statement crosses processes when a
//! group has ranks on another host: the peer's response to the session the scheduler node relays
//! carries what its ranks state (`MainProcessResponse::Placed`).

use std::collections::BTreeMap;

use anyhow::Context as _;
use proto::config::{DEFAULT_BLOCK, KvCacheConfig, Partition, WorkerGroupConfig};
use serde::{Deserialize, Serialize};
use uniserve::video::{Phase, Pipeline};

use super::cache::ContextPolicy;
use super::{Batch, Shape};

/// Host-executed media blocks that a video deployment places alongside its pipeline's model
/// blocks (`media_reader`, `video_codec`, `muxer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum HostBlock {
    /// Reads a request's condition media into its condition products, on one rank.
    MediaReader,
    /// Encodes each decoded media unit on the host that decoded it, one unit per rank of a round.
    VideoCodec,
    /// Encodes the soundtrack and assembles the encoded units into the artifact, on one rank.
    Muxer,
}

impl HostBlock {
    pub(crate) const ALL: [Self; 3] = [Self::MediaReader, Self::VideoCodec, Self::Muxer];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::MediaReader => "media_reader",
            Self::VideoCodec => "video_codec",
            Self::Muxer => "muxer",
        }
    }

    pub(crate) fn of(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|block| block.name() == name)
    }

    pub(crate) const fn phases(self) -> &'static [Phase] {
        match self {
            Self::MediaReader => &[Phase::MediaRead],
            Self::VideoCodec => &[Phase::VideoEncode],
            Self::Muxer => &[Phase::AudioEncode, Phase::Mux],
        }
    }

    pub(crate) const fn partition(self) -> Partition {
        match self {
            Self::MediaReader | Self::Muxer => Partition::Group,
            Self::VideoCodec => Partition::Units { carries: false },
        }
    }
}

fn block_role<'a>(pipeline: &'a Pipeline, name: &str) -> anyhow::Result<(&'a [Phase], Partition)> {
    if name == DEFAULT_BLOCK {
        return Ok((&pipeline.phases, Partition::Group));
    }
    if let Some(host) = HostBlock::of(name) {
        return Ok((host.phases(), host.partition()));
    }
    let block = pipeline.block(name).with_context(|| {
        let declared: Vec<&str> = pipeline
            .blocks
            .iter()
            .map(|block| block.name.as_str())
            .chain(HostBlock::ALL.iter().map(|host| host.name()))
            .collect();
        format!(
            "block {name} is no part of the pipeline the model family declares (blocks {})",
            declared.join(", ")
        )
    })?;
    Ok((&block.phases, block.partition))
}

/// The phases position `position` of `group` serves in a media deployment.
pub(crate) fn served_phases(
    pipeline: &Pipeline,
    group: &WorkerGroupConfig,
    position: usize,
) -> anyhow::Result<Vec<Phase>> {
    let mut phases: Vec<Phase> = Vec::new();
    for (name, block) in &group.blocks {
        let (named, partition) = block_role(pipeline, name)?;
        let holds = match partition {
            Partition::First => block.ranks.first() == Some(&position),
            _ => block.ranks.contains(&position),
        };
        if holds {
            for phase in named {
                if !phases.contains(phase) {
                    phases.push(*phase);
                }
            }
        }
    }
    phases.sort_by_key(|phase| phase.index());
    Ok(phases)
}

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

/// Maps a scheduled function name to the bucket function name that serves it.
///
/// A `"refill"` chunk runs in a `"prefill"` bucket and an `"encode_latent"` image call shares
/// `"encode_image"` buckets; every other function name maps to itself.
pub fn bucket_function(function: &str) -> &str {
    match function {
        "refill" => "prefill",
        "encode_latent" => "encode_image",
        other => other,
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
    /// group's page identity: the weights that compute its pages and their layout), which roots
    /// the key chains of the group's blocks. Empty for a group that holds no cache.
    #[serde(with = "serde_keys")]
    pub seeds: Vec<storage::Key>,
    /// The shapes the group's workers captured; a batch must fit one of them.
    pub buckets: Vec<Shape>,
    /// The longest sequence a request may reach on the group, in tokens.
    pub max_model_len: u32,
    /// The denoising steps of a video request; 0 for a group that denoises nothing.
    #[serde(default)]
    pub denoise_steps: u32,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    /// The token ids before a row's first token the group's model reads
    /// (`nn::family::TokenHistory::width`), which a request's first row on a slot states
    /// (`crate::batch::NewSlot::context`); zero for a model that reads no token ids.
    pub token_history: u32,
    /// The bytes of one token of an encoder output the group computes; 0 when it encodes nothing.
    pub feature_bytes: u32,
    /// The identity of the weights that compute the group's encoder outputs (a chat image's
    /// features, a video's conditioning): `storage::key::encoder_output`'s `identity`.
    pub encoder_identity: String,
    /// The seed of the keys of the trajectories the group stores (`storage::key::latent_seed`);
    /// 0 for a group that denoises nothing.
    #[serde(default)]
    pub latent_seed: u64,
    /// Per captured media shape of a group that denoises: the bytes of a slot's trajectory, and
    /// of each product kind's block in the order of the product classes.
    #[serde(default)]
    pub media_bytes: Vec<(Shape, u64, Vec<u64>)>,
    /// The media pipeline the group's ranks serve a part of; `None` for a text deployment.
    #[serde(default)]
    pub pipeline: Option<Pipeline>,
    /// The calls of one request the group holds unresolved at once: the bound on a request's
    /// pipelined decodes, `min(queue_depth * calls, max(queue_depth, 2))` for batches of up to
    /// `calls` calls (`crate::memory::division::call_window`).
    pub call_window: u32,
}

impl Capacity {
    /// Whether the workers serve `function`.
    pub fn serves(&self, function: &str) -> bool {
        self.functions.contains_key(function)
    }

    /// Whether the workers serve video pipeline `phase` (`phase.name()`).
    pub fn serves_phase(&self, phase: Phase) -> bool {
        self.serves(phase.name())
    }

    /// Maximum concurrent requests held by the stage serving `function` (0 if unserved).
    pub fn rows(&self, function: &str) -> u32 {
        self.functions.get(function).copied().unwrap_or(0)
    }

    /// Maximum concurrent requests held by the stage serving video pipeline `phase`.
    pub fn phase_rows(&self, phase: Phase) -> u32 {
        self.rows(phase.name())
    }

    /// Whether `batch`, a batch of `function` being formed, still fits a bucket the workers
    /// captured with one more call (SD §7.1, "Rows of a batch"): its rows stay within
    /// `max(1, min(largest rows, slots))`, the largest rows over the buckets of the function. A
    /// function no bucket names runs one call per batch. A host stage's bucket bounds nothing,
    /// since the stage serves however many calls arrive one after another. The batch's tokens
    /// are bounded by the step's token budget, which is within the widest bucket.
    pub fn holds(&self, batch: &Batch, function: &str) -> bool {
        let target = bucket_function(function);
        let serving = || {
            self.buckets
                .iter()
                .filter(move |shape| shape.function == target)
        };
        if serving().any(|shape| shape.mode.host) {
            return true;
        }

        let largest = serving().map(|shape| shape.rows).max().unwrap_or(0);
        let rows = u32::try_from(batch.requests.len()).unwrap_or(u32::MAX);
        rows < largest.min(self.slots).max(1)
    }
}
