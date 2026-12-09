//! Cross-epoch `GoldenRef` reference published on the host's Storage Server for a successor epoch.
//!
//! When an epoch update preserves the checkpoint weights and format (same-layout or cross-layout
//! such as TP4 -> TP8), the predecessor's sanitizer publishes its pinned Gen 0 `GoldenRef`
//! outputs and `B/2 + B/2` self-calibration baseline (`eps_nat_max`, `eps_nat_mean`) on the exact
//! real [`ReplayBatch`] selected from `ReplayBuffer`. The successor epoch's sanitizer replays that
//! exact real `ReplayBatch` (with `0x7FC0_0000` `PoisonPool` and `D = 4` teacher-forced follow-up
//! decode) and evaluates the exact same [`super::numeric_gate::evaluate_gate`].
//!
//! When a new epoch changes the checkpoint weights or format, [`Identity::uncompared`] reports
//! that the predecessor reference does not apply and the successor rebuilds its own Gen 0
//! `GoldenRef` after passing all hard gates on real `ReplayBuffer` traffic.

use std::collections::BTreeSet;
use std::os::unix::fs::FileExt as _;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, bail};
use proto::config::{EngineConfig, WorkerGroupRole};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use storage::protocol::Sharing;
use storage::{Key, Location, Mode, TensorRecord};

use crate::storage::client::{StorageClient, StorageLaunch};

use super::numeric_gate::CalibrationBaseline;
use super::replay::{ReplayBatch, StepOutputs, SuiteOutputs};

/// Worker group of the scope a sanitizer publishes its cross-epoch reference under.
const BASELINE_GROUP: &str = proto::SANITIZER_BASELINE_GROUP;

/// Identity of a published cross-epoch `GoldenRef` reference: checkpoint path, weight/load
/// format, real replay batch digest, and parallel reduction layout.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Identity {
    /// Checkpoint path the ranks loaded weights from.
    pub(crate) checkpoint: String,
    /// Checkpoint weight / load format (`load_config.format`, `dtype`).
    pub(crate) format: String,
    /// Digest of the real [`ReplayBatch`] on which the reference outputs were computed.
    pub(crate) batch_digest: [u8; 32],
    /// Parallel layout under which reductions ran ([`layout`]).
    pub(crate) layout: String,
}

/// Canonical description of a deployment's parallel reduction layout, including tensor/pipeline
/// group sharding and routed-expert parallelism (`moe.expert_parallel` and expert-union width).
pub(crate) fn layout(config: &EngineConfig) -> String {
    let groups: BTreeSet<String> = config
        .parallel
        .worker_groups
        .iter()
        .map(|group| {
            let blocks: Vec<String> = group
                .blocks
                .iter()
                .map(|(name, block)| {
                    format!(
                        "{name} tp{} pp{} {:?} {:?}",
                        block.tensor_parallel_size,
                        block.pipeline_parallel_size,
                        block.sequence_parallel,
                        block.distribution
                    )
                })
                .collect();
            format!("{:?} [{}]", group.role, blocks.join(", "))
        })
        .collect();

    let base = groups.into_iter().collect::<Vec<_>>().join("; ");
    if !config.moe.expert_parallel {
        return base;
    }

    let ep = if config.expert_union() {
        let dedicated_expert_ranks: usize = config
            .parallel
            .worker_groups
            .iter()
            .filter(|group| group.role == WorkerGroupRole::Experts)
            .map(|group| group.ranks.len())
            .sum();
        let expert_ranks = if dedicated_expert_ranks > 0 {
            dedicated_expert_ranks
        } else {
            config.parallel.data_parallel_size.get()
        };
        format!("ep=union{expert_ranks}")
    } else {
        "ep=group".to_owned()
    };

    if base.is_empty() {
        ep
    } else {
        format!("{base}; {ep}")
    }
}

impl Identity {
    /// Returns `Some(reason)` when `self` and `theirs` do not share the same checkpoint or weight
    /// format (so `GoldenRef` must be rebuilt for the new epoch rather than cross-compared).
    pub(crate) fn uncompared(&self, theirs: &Self, predecessor: u64) -> Option<String> {
        if self.checkpoint != theirs.checkpoint {
            return Some(format!(
                "the checkpoint changed from epoch {predecessor}'s {} to {}: rebuilding GoldenRef",
                theirs.checkpoint, self.checkpoint
            ));
        }
        if self.format != theirs.format {
            return Some(format!(
                "the weight/load format changed from epoch {predecessor}'s {} to {}: rebuilding \
                 GoldenRef",
                theirs.format, self.format
            ));
        }
        if self.batch_digest != theirs.batch_digest {
            return Some(format!(
                "the real replay batch changed from epoch {predecessor}'s reference: rebuilding \
                 GoldenRef"
            ));
        }
        None
    }

    /// Returns a diagnostic note when two epochs share weights/format but use different parallel
    /// reduction layouts (e.g., TP4 -> TP8, TP8 -> TEP8, DP2xTP4 -> DP2xTEP4, or DEP4 -> DEP8).
    pub(crate) fn reordered(&self, theirs: &Self, predecessor: u64) -> Option<String> {
        (self.layout != theirs.layout).then(|| {
            format!(
                "cross-layout reduction order: epoch {predecessor} computed under {}, target \
                 under {}",
                theirs.layout, self.layout
            )
        })
    }
}

/// Magic prefix identifying the compact binary sanitizer reference wire format (`HSB1`):
/// 4-byte magic + little-endian `u32` header length + MessagePack header (`BinaryHeader`) + raw
/// contiguous little-endian `f32` bytes for every step's `logits`.
const BINARY_MAGIC: &[u8; 4] = b"HSB1";

/// Metadata of one replay step stored alongside raw `f32` logits in the `HSB1` binary format.
#[derive(Serialize, Deserialize)]
struct StepHeader {
    rows: usize,
    chosen: Vec<u32>,
    logits_len: usize,
    futures: Vec<Vec<u32>>,
    lengths: Vec<u32>,
    scored: bool,
}

/// Borrowed view of [`StepHeader`] for zero-copy encoding.
#[derive(Serialize)]
struct StepHeaderRef<'a> {
    rows: usize,
    chosen: &'a [u32],
    logits_len: usize,
    futures: &'a [Vec<u32>],
    lengths: &'a [u32],
    scored: bool,
}

/// Header of an `HSB1`-encoded sanitizer reference.
#[derive(Deserialize)]
struct BinaryHeader {
    identity: Identity,
    batch: ReplayBatch,
    calibration: CalibrationBaseline,
    steps: Vec<StepHeader>,
}

/// Borrowed header for encoding an `HSB1` sanitizer reference without cloning `Identity`, `batch`,
/// or step vectors.
#[derive(Serialize)]
struct BinaryHeaderRef<'a> {
    identity: &'a Identity,
    batch: &'a ReplayBatch,
    calibration: &'a CalibrationBaseline,
    steps: Vec<StepHeaderRef<'a>>,
}

/// Encodes `(identity, batch, outputs, calibration)` in the compact `HSB1` format (raw contiguous
/// little-endian `f32` logits instead of per-element MessagePack float tags).
pub(super) fn encode_published(
    identity: &Identity,
    batch: &ReplayBatch,
    outputs: &SuiteOutputs,
    calibration: &CalibrationBaseline,
) -> Result<Vec<u8>> {
    let steps = outputs
        .steps
        .iter()
        .map(|step| StepHeaderRef {
            rows: step.rows,
            chosen: &step.chosen,
            logits_len: step.logits.len(),
            futures: &step.futures,
            lengths: &step.lengths,
            scored: step.scored,
        })
        .collect();
    let header = service::msgpack::encode(&BinaryHeaderRef {
        identity,
        batch,
        calibration,
        steps,
    })
    .context("encoding the sanitizer reference header")?;
    let header_len =
        u32::try_from(header.len()).context("sanitizer reference header exceeds 4 GiB")?;
    let logits_bytes: usize = outputs
        .steps
        .iter()
        .map(|step| step.logits.len().saturating_mul(std::mem::size_of::<f32>()))
        .sum();
    let mut bytes = Vec::with_capacity(BINARY_MAGIC.len() + 4 + header.len() + logits_bytes);
    bytes.extend_from_slice(BINARY_MAGIC);
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(&header);
    for step in &outputs.steps {
        #[cfg(target_endian = "little")]
        bytes.extend_from_slice(bytemuck::cast_slice(&step.logits));
        #[cfg(not(target_endian = "little"))]
        for &value in &step.logits {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

/// Decodes an `HSB1` compact binary sanitizer reference.
pub(super) fn decode_published(bytes: &[u8]) -> Result<Published> {
    if bytes.len() < 8 || !bytes.starts_with(BINARY_MAGIC) {
        bail!("invalid or truncated HSB1 sanitizer reference");
    }
    let header_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap_or_default()) as usize;
    let payload_start = 8_usize
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .context("HSB1 sanitizer reference header length past payload")?;
    let header: BinaryHeader = service::msgpack::decode(&bytes[8..payload_start])
        .context("decoding the HSB1 sanitizer reference header")?;
    let mut cursor = payload_start;
    let mut steps = Vec::with_capacity(header.steps.len());
    for step in header.steps {
        let byte_len = step
            .logits_len
            .checked_mul(std::mem::size_of::<f32>())
            .context("HSB1 logits byte length overflows")?;
        let end = cursor
            .checked_add(byte_len)
            .filter(|&end| end <= bytes.len())
            .context("truncated HSB1 sanitizer reference logits payload")?;
        let raw = &bytes[cursor..end];
        cursor = end;
        let mut logits = vec![0.0_f32; step.logits_len];
        #[cfg(target_endian = "little")]
        bytemuck::cast_slice_mut::<f32, u8>(&mut logits).copy_from_slice(raw);
        #[cfg(not(target_endian = "little"))]
        for (dst, chunk) in logits.iter_mut().zip(raw.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        steps.push(StepOutputs {
            rows: step.rows,
            chosen: step.chosen,
            logits,
            futures: step.futures,
            lengths: step.lengths,
            scored: step.scored,
        });
    }
    if cursor != bytes.len() {
        bail!(
            "HSB1 sanitizer reference has {} trailing bytes",
            bytes.len().saturating_sub(cursor)
        );
    }
    Ok(Published {
        identity: header.identity,
        batch: header.batch,
        outputs: SuiteOutputs { steps },
        calibration: header.calibration,
    })
}

/// Published cross-epoch `GoldenRef` reference payload stored in host RAM on the Storage Server.
#[derive(Clone, Debug)]
pub(crate) struct Published {
    pub(crate) identity: Identity,
    /// Exact real `ReplayBatch` captured from `ReplayBuffer` on which `outputs` and `calibration`
    /// were computed, replayed verbatim by the successor epoch.
    pub(crate) batch: ReplayBatch,
    /// Pinned Gen 0 `GoldenRef` full-batch outputs on `batch`.
    pub(crate) outputs: SuiteOutputs,
    /// Matched-sample `B/2 + B/2` self-calibration baseline measured on `GoldenRef`.
    pub(crate) calibration: CalibrationBaseline,
}

fn name_prefix(epoch: u64) -> String {
    format!("{BASELINE_GROUP}/epoch-{epoch}/")
}

/// Storage Server publisher/reader for cross-epoch `GoldenRef` references.
pub(crate) struct Publisher {
    storage: StorageLaunch,
    rank: u32,
    client: Option<Arc<StorageClient>>,
    last_published_seq: u128,
}

impl Publisher {
    pub(crate) fn new(storage: StorageLaunch, rank: u32) -> Self {
        Self {
            storage,
            rank,
            client: None,
            last_published_seq: 0,
        }
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.storage.epoch
    }

    fn client(&mut self) -> Result<Arc<StorageClient>> {
        if let Some(client) = &self.client {
            return Ok(Arc::clone(client));
        }
        let client = StorageClient::connect_rank(
            &self.storage,
            BASELINE_GROUP,
            self.rank,
            super::SANITIZER_ENGINE_ID,
        )
        .context("connecting the sanitizer's baseline scope to the Storage Server")?;
        self.client = Some(Arc::clone(&client));
        Ok(client)
    }

    /// Publishes the pinned Gen 0 `GoldenRef` outputs and calibration baseline on `batch` to host
    /// storage on the Storage Server, releasing any earlier publication of this epoch.
    pub(crate) fn publish(
        &mut self,
        identity: &Identity,
        batch: &ReplayBatch,
        outputs: &SuiteOutputs,
        calibration: &CalibrationBaseline,
    ) -> Result<()> {
        let began = std::time::Instant::now();
        let client = self.client()?;
        let bytes = encode_published(identity, batch, outputs, calibration)?;
        let encode_ms = began.elapsed().as_millis() as u64;
        let length = bytes.len() as u64;
        // Include the epoch number in the content-addressed storage key so a same-layout successor
        // with bitwise-identical logits stores its own `sanitizer-baseline/epoch-{epoch}/...`
        // record instead of deduplicating under its predecessor's epoch-N record name (which would
        // disappear when the older epoch retires).
        let mut hasher = Sha256::new();
        hasher.update(self.storage.epoch.to_le_bytes());
        hasher.update(&bytes);
        let key = Key(hasher.finalize().into());
        let at = || Location::Host { numa_node: None };

        let (storage, _, descriptor) = client.allocate(
            "creating the sanitizer reference's host storage",
            at(),
            length,
            None,
        )?;
        std::fs::File::from(descriptor)
            .write_all_at(&bytes, 0)
            .context("writing the sanitizer reference to its host storage")?;
        // Ensure strictly monotonic publication ordering even if wall-clock NTP steps backwards.
        let wall_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        let published_seq = wall_ns.max(self.last_published_seq.saturating_add(1));
        self.last_published_seq = published_seq;
        let record = TensorRecord {
            key,
            name: format!("{}{published_seq}", name_prefix(self.storage.epoch)),
            storage: 0,
            offset: 0,
            bytes: length,
            dtype: "uint8".into(),
            shape: vec![length],
            strides: vec![1],
            access: Sharing::Shared,
        };
        client.put(
            "publishing the sanitizer reference",
            vec![storage],
            vec![record],
        )?;
        client.retain(
            "releasing the earlier sanitizer reference",
            vec![key],
            vec![at()],
        )?;
        tracing::info!(
            epoch = self.storage.epoch,
            bytes = length,
            encode_ms,
            total_ms = began.elapsed().as_millis() as u64,
            batch_seq = batch.seq,
            rows = batch.rows.len(),
            eps_nat_max = calibration.eps_nat_max,
            eps_nat_mean = calibration.eps_nat_mean,
            "sanitizer published its Gen 0 GoldenRef reference on the host"
        );
        Ok(())
    }

    /// Reads the latest Gen 0 `GoldenRef` reference published by `epoch` on this host, if any.
    pub(crate) fn read(&mut self, epoch: u64) -> Result<Option<Published>> {
        let client = self.client()?;
        let listing = client.list("listing the host's sanitizer references")?;
        let prefix = name_prefix(epoch);
        let latest = listing
            .tensors
            .iter()
            .filter(|tensor| matches!(tensor.location, Location::Host { .. }))
            .filter_map(|tensor| {
                let published_ns: u128 = tensor.name.strip_prefix(&prefix)?.parse().ok()?;
                Some((published_ns, tensor.key))
            })
            .max_by_key(|(published_ns, _)| *published_ns);
        let Some((_, key)) = latest else {
            return Ok(None);
        };

        let (got, descriptors) = client.get(
            "reading the predecessor's sanitizer reference",
            vec![key],
            Mode::Read,
            vec![Location::Host { numa_node: None }],
        )?;
        let Some(tensor) = got.tensors.first() else {
            bail!("epoch {epoch}'s sanitizer reference was released as it was read");
        };
        let descriptor = descriptors
            .into_iter()
            .nth(tensor.storage as usize)
            .context("the sanitizer reference's storage came with no descriptor")?;
        let mut bytes = vec![0_u8; tensor.bytes as usize];
        let read_result = std::fs::File::from(descriptor)
            .read_exact_at(&mut bytes, tensor.offset)
            .context("reading the sanitizer reference from its host storage");
        // `client.get` retains `key` under this caller's `(scope, self.storage.epoch)`. When
        // reading a predecessor epoch's reference, unretain ONLY that borrowed key so we neither
        // pin the predecessor's 67 MiB host buffer past retirement nor wipe out a sibling
        // replica's already-published reference for `self.storage.epoch`. When reading our own
        // epoch (`epoch == self.storage.epoch`, e.g. multi-replica dedup or same-epoch `verify`),
        // keep `key` retained.
        if epoch != self.storage.epoch {
            let unretain_result = client.unretain(
                "releasing the predecessor's sanitizer reference",
                vec![key],
                vec![Location::Host { numa_node: None }],
            );
            read_result?;
            unretain_result?;
        } else {
            read_result?;
        }
        let published = decode_published(&bytes)?;
        Ok(Some(published))
    }
}
