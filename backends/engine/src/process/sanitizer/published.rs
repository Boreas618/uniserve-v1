//! Cross-epoch `GoldenRef` reference published on the host's Storage Server for a successor epoch.
//!
//! When an epoch update preserves the checkpoint weights and format (same-layout or cross-layout
//! such as TP4 -> TP8), the predecessor's sanitizer publishes its pinned Gen 0 `GoldenRef`
//! outputs on the exact real [`ReplayBatch`] selected from `ReplayBuffer`, and its
//! self-calibration baseline (`eps_nat_max`, `eps_nat_mean`) with the sample it was measured on:
//! that batch and the further real batches of the session, each bisected. The successor epoch's
//! sanitizer replays that exact real `ReplayBatch` (with `0x7FC0_0000` `PoisonPool` and
//! [`super::replay::FOLLOWUP_DECODE_STEPS`]
//! teacher-forced follow-up decode) and evaluates the exact same
//! [`super::numeric_gate::evaluate_gate`].
//!
//! When a new epoch changes the checkpoint weights or format, [`Identity::uncompared`] reports
//! that the predecessor reference does not apply and the successor rebuilds its own Gen 0
//! `GoldenRef` after passing all hard gates on real `ReplayBuffer` traffic.

use std::collections::BTreeSet;
use std::os::unix::fs::FileExt as _;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, bail};
use hlse::progress::{Drafting, Rule};
use proto::config::{EngineConfig, GraphOptions, WorkerGroupRole};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use storage::protocol::Sharing;
use storage::{Key, Location, Mode, TensorRecord};

use crate::storage::client::{StorageClient, StorageLaunch};

use super::numeric_gate::CalibrationBaseline;
use super::replay::{ReplayBatch, RowPlace, StepOutputs, SuiteOutputs};

/// Worker group of the scope a sanitizer publishes its cross-epoch reference under.
const BASELINE_GROUP: &str = proto::SANITIZER_BASELINE_GROUP;

/// Identity of a published cross-epoch `GoldenRef` reference: canonical checkpoint path,
/// weight/load format, real replay batch digest, parallel reduction layout, and canonical digests
/// of all weight-determining fields, numerical execution config, compiler/device build, active
/// kernels, and numerical graph options (for isomorphic skip-reverification).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Identity {
    /// Canonical checkpoint path the ranks loaded weights from ([`checkpoint_of`]).
    pub(crate) checkpoint: String,
    /// Checkpoint weight / load format (`load_config.format`, `dtype`).
    pub(crate) format: String,
    /// Digest of the real [`ReplayBatch`] on which the reference outputs were computed.
    pub(crate) batch_digest: [u8; 32],
    /// Parallel layout under which reductions ran ([`layout`]).
    pub(crate) layout: String,
    /// Canonical SHA-256 digest of all weight-determining fields (`model.model`, `model.base`,
    /// `model.lora_path`, `model.locks`, `model.root`, `load.format`, `model.dtype`).
    /// Zero (`[0; 32]`) means unavailable (never skips verification).
    #[serde(default)]
    pub(crate) weights_digest: [u8; 32],
    /// Canonical SHA-256 digest of all weight- and numerical-execution-determining fields of
    /// [`EngineConfig`] (`executable`, `model.*`, `load`, `kv_cache.{dtype,dtypes,block_size}`,
    /// `moe.{expert_parallel,beside_rows,expert_order}`, `builder.{read_only_roots,writable_root}`,
    /// `device.device`, `layout`). Zero (`[0; 32]`) means unavailable (never skips verification).
    #[serde(default)]
    pub(crate) config_digest: [u8; 32],
    /// Canonical SHA-256 digest of the compiler/target/device [`builder::Build`] (`toolchain`,
    /// `target`, `device`, and per-kind toolchains). Zero (`[0; 32]`) means unavailable (never
    /// skips verification).
    #[serde(default)]
    pub(crate) build_digest: [u8; 32],
    /// Canonical SHA-256 digest of all resolved kernel keys / module artifacts for this epoch.
    /// Zero (`[0; 32]`) means unavailable (never skips verification).
    #[serde(default)]
    pub(crate) kernel_digest: [u8; 32],
    /// Canonical SHA-256 digest of numerical [`GraphOptions`] (excluding pure runtime knobs).
    /// Zero (`[0; 32]`) means unavailable (never skips verification).
    #[serde(default)]
    pub(crate) options_digest: [u8; 32],
    /// The speculative decoding the reference was replayed under, which a successor of another
    /// speculative decoding replays its cross-epoch comparison under so that both replays run the
    /// same steps. `None` for a reference published by a build that did not state it.
    #[serde(default)]
    pub(crate) speculative: Option<Speculation>,
}

/// The speculative decoding a replay runs under: the options of [`GraphOptions`] that decide its
/// decode steps (how many drafts each verifies, how they are accepted, and who proposes them).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Speculation {
    /// Drafts each verification step carries per slot (`num_speculative_tokens`; zero does not
    /// speculate).
    pub(crate) drafts: u32,
    /// How a verification accepts its drafts (`rejection_sample_method`).
    pub(crate) rejection: Rule,
    /// How the drafter chooses its drafts (`draft_sample_method`).
    pub(crate) drafting: Drafting,
    /// Mean tokens a verification commits under the synthetic rule
    /// (`synthetic_acceptance_length`).
    pub(crate) acceptance_length: Option<f32>,
    /// The drafter's own checkpoint directory (`drafter`); `None` drafts with the drafter the
    /// model's checkpoint carries.
    pub(crate) drafter: Option<String>,
}

// A stated acceptance length is a finite number (`SpeculativeConfig` validation), so equality of
// speculations is reflexive.
impl Eq for Speculation {}

impl Speculation {
    /// The speculative decoding `options` open the model under.
    pub(crate) fn of(options: &GraphOptions) -> Self {
        Self {
            drafts: options.num_speculative_tokens,
            rejection: options.rejection_sample_method,
            drafting: options.draft_sample_method,
            acceptance_length: options.synthetic_acceptance_length,
            drafter: options.drafter.clone(),
        }
    }
}

/// Normalizes a filesystem path string identically across `Identity`, `Session`, and Tier 1
/// isomorphic skip: canonicalizes when the path exists on disk, otherwise normalizes lexical
/// path components (removing redundant `.` and trailing separators).
fn canonical_path_string(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let path = std::path::Path::new(raw);
    let normalized = std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.components().collect::<std::path::PathBuf>());
    normalized.display().to_string()
}

/// Canonical resolved checkpoint string for `config`.
pub(crate) fn checkpoint_of(config: &EngineConfig) -> String {
    canonical_path_string(&config.model.model)
}

/// Canonical weight/load format string for `config`.
pub(crate) fn format_of(config: &EngineConfig) -> String {
    format!("{}:{:?}", config.load.format, config.model.dtype)
}

/// Computes a canonical SHA-256 digest over all weight-determining fields of `config`
/// (canonicalized `model.model`, `model.base`, `model.lora_path`, `model.locks`, `model.root`,
/// `load.format`, `model.dtype`). Returns `[0; 32]` on serialization failure (fail-closed).
pub(crate) fn weights_digest_of(config: &EngineConfig) -> [u8; 32] {
    #[derive(Serialize)]
    struct WeightsKey<'a> {
        checkpoint: String,
        base: Option<String>,
        lora_path: Option<String>,
        locks: &'a proto::checkpoint::Locks,
        root: &'a Option<proto::checkpoint::RootFile>,
        load_format: &'a str,
        dtype: proto::request::ModelDtype,
    }

    let key = WeightsKey {
        checkpoint: checkpoint_of(config),
        base: config.model.base.as_deref().map(canonical_path_string),
        lora_path: config.model.lora_path.as_deref().map(canonical_path_string),
        locks: &config.model.locks,
        root: &config.model.root,
        load_format: &config.load.format,
        dtype: config.model.dtype,
    };
    let Ok(encoded) = service::msgpack::encode(&key) else {
        return [0; 32];
    };
    let mut hasher = Sha256::new();
    hasher.update(b"hlse-sanitizer-weights-v1\0");
    hasher.update(&encoded);
    hasher.finalize().into()
}

/// Computes a canonical SHA-256 digest over all weight- and numerical-execution-determining fields
/// of `config` (`executable`, `weights_digest`, `model.{max_model_len,generation_limits,bos,eos}`,
/// `layout`, `load`, `kv_cache.{dtype,dtypes,block_size}`,
/// `moe.{expert_parallel,beside_rows,expert_order}`, `builder.{read_only_roots,writable_root}`,
/// `device.device`). Returns `[0; 32]` if any sub-digest or serialization fails (fail-closed).
pub(crate) fn config_digest_of(config: &EngineConfig) -> [u8; 32] {
    let weights_digest = weights_digest_of(config);
    if weights_digest == [0; 32] {
        return [0; 32];
    }

    #[derive(Serialize)]
    struct ConfigKey<'a> {
        executable: &'a str,
        weights_digest: [u8; 32],
        max_model_len: u32,
        generation_limits: &'a proto::request::GenerationLimits,
        bos: u32,
        eos: &'a [u32],
        layout: String,
        load: &'a proto::config::LoadConfig,
        kv_dtype: Option<proto::request::PrefixCacheDtype>,
        kv_dtypes: &'a std::collections::BTreeMap<
            proto::config::ContextKind,
            proto::request::PrefixCacheDtype,
        >,
        kv_block_tokens: u32,
        moe_expert_parallel: bool,
        moe_beside_rows: u32,
        moe_redundant_experts: u32,
        moe_expert_order: &'a std::collections::BTreeMap<String, Vec<u32>>,
        builder_read_only_roots: Vec<String>,
        builder_writable_root: Option<String>,
        device_kind: proto::config::DeviceKind,
    }

    let key = ConfigKey {
        executable: &config.executable,
        weights_digest,
        max_model_len: config.model.max_model_len,
        generation_limits: &config.model.generation_limits,
        bos: config.model.bos,
        eos: &config.model.eos,
        layout: layout(config),
        load: &config.load,
        kv_dtype: config.kv_cache.dtype,
        kv_dtypes: &config.kv_cache.dtypes,
        kv_block_tokens: config.kv_cache.block_tokens(),
        moe_expert_parallel: config.moe.expert_parallel,
        moe_beside_rows: config.moe.beside_rows.get(),
        moe_redundant_experts: config.moe.redundant_experts,
        moe_expert_order: &config.moe.expert_order,
        builder_read_only_roots: config
            .builder
            .read_only_roots
            .iter()
            .map(|p| canonical_path_string(&p.to_string_lossy()))
            .collect(),
        builder_writable_root: config
            .builder
            .writable_root
            .as_ref()
            .map(|p| canonical_path_string(&p.to_string_lossy())),
        device_kind: config.device.device,
    };
    let Ok(encoded) = service::msgpack::encode(&key) else {
        return [0; 32];
    };
    let mut hasher = Sha256::new();
    hasher.update(b"hlse-sanitizer-config-v1\0");
    hasher.update(&encoded);
    hasher.finalize().into()
}

/// Computes a canonical SHA-256 digest of the compiler/target/device [`builder::Build`]
/// (`toolchain`, `target`, `device`, and per-kind toolchains). Returns `[0; 32]` when the build
/// lacks a populated toolchain or target (such as meta/uninitialized builds) or on encode error.
pub(crate) fn build_digest_of(build: &builder::Build) -> [u8; 32] {
    if build.toolchains.all.is_empty() || build.target.is_empty() {
        return [0; 32];
    }
    let key = (
        build.toolchains.all.as_str(),
        build.target.as_str(),
        build.device.as_str(),
        build.toolchains.for_kind(builder::Kind::Triton),
        build.toolchains.for_kind(builder::Kind::CuteDsl),
        build.toolchains.for_kind(builder::Kind::Nvcc),
    );
    let Ok(encoded) = service::msgpack::encode(&key) else {
        return [0; 32];
    };
    let mut hasher = Sha256::new();
    hasher.update(b"hlse-sanitizer-build-v1\0");
    hasher.update(&encoded);
    hasher.finalize().into()
}

/// Computes a canonical SHA-256 digest over a sorted set of resolved kernel descriptors (operator
/// keys, module build hashes, and package identifiers). Returns `[0; 32]` when `entries` is empty.
pub(crate) fn kernel_digest_of(entries: &BTreeSet<String>) -> [u8; 32] {
    if entries.is_empty() {
        return [0; 32];
    }
    let mut hasher = Sha256::new();
    hasher.update(b"hlse-sanitizer-kernels-v1\0");
    for entry in entries {
        hasher.update((entry.len() as u64).to_le_bytes());
        hasher.update(entry.as_bytes());
    }
    hasher.finalize().into()
}

/// Computes a canonical SHA-256 digest over the numerical fields of [`GraphOptions`] (drafting,
/// sampling rules, drafter path, builtin/package Wasm digests, and kernel source file digests),
/// excluding pure runtime knobs (`cuda_graph`, `max_logprobs`).
///
/// Strictly fail-closed: returns `[0; 32]` whenever `builtins` lacks a populated digest/kernels,
/// whenever `package` is `Some(pkg)` and `pkg` lacks a populated digest/kernels, or whenever
/// MessagePack encoding fails.
pub(crate) fn options_digest_of(options: &GraphOptions) -> [u8; 32] {
    let builtins_populated =
        !options.builtins.digest.is_empty() || !options.builtins.kernels.is_empty();
    let package_valid = match &options.package {
        None => true,
        Some(pkg) => !pkg.digest.is_empty() || !pkg.kernels.is_empty(),
    };
    if !builtins_populated || !package_valid {
        return [0; 32];
    }
    let mut normalized = options.clone();
    normalized.cuda_graph = proto::config::CudaGraphConfig::default();
    normalized.max_logprobs = 0;
    let Ok(encoded) = service::msgpack::encode(&normalized) else {
        return [0; 32];
    };
    let mut hasher = Sha256::new();
    hasher.update(b"hlse-sanitizer-options-v1\0");
    hasher.update(&encoded);
    hasher.finalize().into()
}

/// Evaluates whether a single-host successor epoch (`config`, `golden`, `own_build_digest`) is
/// cryptographically isomorphic to a predecessor's published calibrated `GoldenRef` for Tier 1
/// zero-GPU carry-forward. Fails closed (`false`) whenever any required digest or calibration
/// field is missing, zero, non-finite, or mismatched.
pub(crate) fn is_tier1_isomorphic(
    config: &EngineConfig,
    golden: &GraphOptions,
    own_build_digest: [u8; 32],
    predecessor: &Published,
) -> bool {
    let own_weights = weights_digest_of(config);
    let own_config = config_digest_of(config);
    let own_options = options_digest_of(golden);
    checkpoint_of(config) == predecessor.identity.checkpoint
        && format_of(config) == predecessor.identity.format
        && layout(config) == predecessor.identity.layout
        && own_weights != [0; 32]
        && own_weights == predecessor.identity.weights_digest
        && own_config != [0; 32]
        && own_config == predecessor.identity.config_digest
        && own_build_digest != [0; 32]
        && own_build_digest == predecessor.identity.build_digest
        && own_options != [0; 32]
        && own_options == predecessor.identity.options_digest
        && predecessor.identity.kernel_digest != [0; 32]
        && predecessor.calibration.rows > 0
        && predecessor.calibration.non_finite_rows == 0
        && predecessor.calibration.eps_nat_max.is_finite()
        && predecessor.calibration.eps_nat_mean.is_finite()
}

/// Explicit wire formatting for [`WorkerGroupRole`] in [`layout`].
///
/// Uses exhaustive pattern matching instead of `Debug` so layout keys remain immune to derive
/// changes while preserving the exact canonical cross-build wire spelling (`"Model"`, `"Experts"`).
fn format_role(role: WorkerGroupRole) -> &'static str {
    match role {
        WorkerGroupRole::Model => "Model",
        WorkerGroupRole::Experts => "Experts",
    }
}

/// Explicit wire formatting for [`proto::config::SequenceParallel`] in [`layout`].
///
/// Preserves the exact cross-build wire spelling emitted by predecessors without relying on
/// `#[derive(Debug)]`.
fn format_sequence_parallel(sp: &proto::config::SequenceParallel) -> String {
    use proto::config::{HeadProjection, SequenceParallel};
    match sp {
        SequenceParallel::Local => "Local".to_owned(),
        SequenceParallel::Ulysses {
            ulysses_degree,
            projection,
            projection_rows,
        } => {
            let proj = match projection {
                HeadProjection::Gather => "Gather",
                HeadProjection::Exchange => "Exchange",
            };
            let rows = match projection_rows {
                Some(rows) => format!("Some({rows})"),
                None => "None".to_owned(),
            };
            format!(
                "Ulysses {{ ulysses_degree: {ulysses_degree}, projection: {proj}, \
                 projection_rows: {rows} }}"
            )
        }
        SequenceParallel::Allgather { allgather_degree } => {
            format!("Allgather {{ allgather_degree: {allgather_degree} }}")
        }
        SequenceParallel::Hybrid {
            ulysses_degree,
            allgather_degree,
        } => format!(
            "Hybrid {{ ulysses_degree: {ulysses_degree}, allgather_degree: {allgather_degree} }}"
        ),
    }
}

/// Explicit wire formatting for `Option<BlockDistribution>` in [`layout`].
fn format_distribution(dist: Option<proto::config::BlockDistribution>) -> &'static str {
    match dist {
        None => "None",
        Some(proto::config::BlockDistribution::TemporalUnits) => "Some(TemporalUnits)",
    }
}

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
                        "{name} tp{} pp{} {} {}",
                        block.tensor_parallel_size,
                        block.pipeline_parallel_size,
                        format_sequence_parallel(&block.sequence_parallel),
                        format_distribution(block.distribution)
                    )
                })
                .collect();
            format!("{} [{}]", format_role(group.role), blocks.join(", "))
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
    /// Returns whether `self` and `theirs` load the exact same checkpoint weights (canonical
    /// checkpoint path, load/dtype format, and `weights_digest` covering `base`, `lora_path`,
    /// `locks`, and `root`).
    pub(crate) fn same_weights(&self, theirs: &Self) -> bool {
        self.checkpoint == theirs.checkpoint
            && self.format == theirs.format
            && self.weights_digest == theirs.weights_digest
    }

    /// Returns `Some(reason)` when `self` and `theirs` do not share the same checkpoint weights,
    /// weight format, or replay batch (so `GoldenRef` must be rebuilt for the new epoch rather
    /// than cross-compared).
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
        if self.weights_digest != theirs.weights_digest {
            return Some(format!(
                "the checkpoint weights (base, adapter, locks, or root) changed from epoch \
                 {predecessor}'s reference: rebuilding GoldenRef"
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

    /// Returns whether `self` and `theirs` have cryptographically identical weights (`checkpoint`,
    /// `format`, `weights_digest`), numerical execution configuration (`config_digest`), parallel
    /// reduction layout (`layout`), compiler/device build (`build_digest`), active kernels
    /// (`kernel_digest`), and numerical graph options (`options_digest`), allowing isomorphic
    /// reuse of the already-verified conclusion without re-running GPU replay.
    ///
    /// Returns `false` if either side lacks any populated digest (`[0; 32]`), ensuring unknown or
    /// partially-populated identities always run full `NumericGate` verification.
    pub(crate) fn isomorphic_to(&self, theirs: &Self) -> bool {
        self.checkpoint == theirs.checkpoint
            && self.format == theirs.format
            && self.layout == theirs.layout
            && self.weights_digest != [0; 32]
            && self.weights_digest == theirs.weights_digest
            && self.config_digest != [0; 32]
            && self.config_digest == theirs.config_digest
            && self.build_digest != [0; 32]
            && self.build_digest == theirs.build_digest
            && self.kernel_digest != [0; 32]
            && self.kernel_digest == theirs.kernel_digest
            && self.options_digest != [0; 32]
            && self.options_digest == theirs.options_digest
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
    /// Absent from a reference published by a build that recorded no places: decoded as none,
    /// which `NumericGate` aligns by scored step order.
    #[serde(default)]
    places: Vec<RowPlace>,
    #[serde(default)]
    inputs: Vec<u32>,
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
    places: &'a [RowPlace],
    inputs: &'a [u32],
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
            places: &step.places,
            inputs: &step.inputs,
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
            places: step.places,
            inputs: step.inputs,
        });
    }
    if cursor != bytes.len() {
        bail!(
            "HSB1 sanitizer reference has {} trailing bytes",
            bytes.len().saturating_sub(cursor)
        );
    }
    // A reference that does not state its speculative decoding cannot be replayed under it, so
    // a successor replays under its own, possibly running other steps. Its rows' places are
    // dropped: `NumericGate` then pairs its steps with the successor's in order, which holds when
    // both ran the same steps and is refused as such when they did not, and teacher forcing
    // follows it by scored step order. Rows are never paired across two step structures.
    if header.identity.speculative.is_none() {
        for step in &mut steps {
            step.places.clear();
            step.inputs.clear();
        }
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
    /// Matched-sample self-calibration baseline measured on `GoldenRef`, with the batches,
    /// bisections and rows it was measured on. A later session of the epoch and a successor epoch
    /// reuse it instead of calibrating again on fewer batches.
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
            crate::process::control::host::EpochContext::current().storage_context(),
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
            calibration_batches = calibration.batches,
            calibration_bisections = calibration.bisections,
            calibration_rows = calibration.rows,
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

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use proto::config::{BlockDistribution, HeadProjection, SequenceParallel, WorkerGroupConfig};

    #[test]
    fn layout_wire_format_matches_canonical_predecessor_spelling() {
        let mut config = testkit::serving::launch().engine_config;
        config.device.devices = vec![0, 1, 2, 3];
        config.parallel.tensor_parallel_size = NonZeroUsize::new(4).unwrap();
        config.parallel.data_parallel_size = NonZeroUsize::new(1).unwrap();
        config.parallel.worker_groups =
            WorkerGroupConfig::shorthand("host-0", &config.device, 4, 1).unwrap();
        assert_eq!(layout(&config), "Model [model tp4 pp1 Local None]");

        assert_eq!(format_role(WorkerGroupRole::Model), "Model");
        assert_eq!(format_role(WorkerGroupRole::Experts), "Experts");
        assert_eq!(format_sequence_parallel(&SequenceParallel::Local), "Local");
        assert_eq!(
            format_sequence_parallel(&SequenceParallel::Ulysses {
                ulysses_degree: 2,
                projection: HeadProjection::Exchange,
                projection_rows: Some(128),
            }),
            "Ulysses { ulysses_degree: 2, projection: Exchange, projection_rows: Some(128) }"
        );
        assert_eq!(
            format_sequence_parallel(&SequenceParallel::Allgather {
                allgather_degree: 4,
            }),
            "Allgather { allgather_degree: 4 }"
        );
        assert_eq!(
            format_sequence_parallel(&SequenceParallel::Hybrid {
                ulysses_degree: 2,
                allgather_degree: 2,
            }),
            "Hybrid { ulysses_degree: 2, allgather_degree: 2 }"
        );
        assert_eq!(format_distribution(None), "None");
        assert_eq!(
            format_distribution(Some(BlockDistribution::TemporalUnits)),
            "Some(TemporalUnits)"
        );
    }
}
