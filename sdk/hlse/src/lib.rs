//! The interface crate of HLSE packages.
//!
//! A package is a library crate that implements interfaces and registers its implementations in
//! one `register` function. A deployment is a program: its `main` calls the `register` of the
//! packages it is composed of. The base builds the deployment into one WebAssembly module and
//! runs `main` once in each instance of it.
//!
//! This crate holds only mechanism, standard interfaces, and the boundary ABI
//! ([The numerical library](../../docs/architecture.md#the-numerical-library)):
//!
//! - the one mechanism of the core, [`interface`](mod@interface), and operator/kernel dispatch,
//!   [`kernel`];
//! - the standard interfaces: [`tier::Tier`], [`model::Model`], [`handler::Handler`],
//!   [`schedule::Schedule`], [`runner::Runner`], [`controller::Controller`], [`probe::Probe`],
//!   [`kv::KvConnector`], and [`progress::Accept`];
//! - the placement of pages in the arenas of a host: [`allocator::Allocator`];
//! - the calls a package makes to the base: [`checkpoint`], [`compute`], [`stats`], [`tensor`],
//!   and [`mesh`];
//! - the operators the base calls a package's kernels for: the tensor primitives its tensor
//!   library computes with, [`primitives`].
//!
//! Numerical operators and neural network layers live in the independent `layers` crate.

// The handles of base objects (a checkpoint, a compiled module, a graph, a series) are read by
// the base functions, which exist inside a module only.
#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

extern crate self as hlse;

pub mod abi;
pub mod base;
#[cfg(target_arch = "wasm32")]
mod entropy;
pub mod kernel;
pub mod mesh;
pub mod noise;
pub mod objects;
pub mod observation;
pub mod prelude;
pub mod primitives;
pub mod register;
pub mod request;
mod runtime;
pub mod schedule;
pub mod stats;
pub mod tensor;
mod wire;

pub mod error {
    //! The error of a package's call.

    use std::fmt;

    use serde::{Deserialize, Serialize};

    /// Why a call of a package, or a call it made to the base, failed. It crosses the module
    /// boundary as its message.
    #[derive(Debug, Serialize, Deserialize)]
    #[serde(transparent)]
    pub struct Error {
        message: String,
    }

    impl Error {
        /// An error that states `message`.
        pub fn new(message: impl Into<String>) -> Self {
            Self {
                message: message.into(),
            }
        }
    }

    impl fmt::Display for Error {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(&self.message)
        }
    }

    impl std::error::Error for Error {}

    /// The result of a package's call.
    pub type Result<T> = std::result::Result<T, Error>;

    impl From<serde_json::Error> for Error {
        fn from(error: serde_json::Error) -> Self {
            Error::new(error.to_string())
        }
    }
}

pub mod time {
    //! The base's clock.

    pub use std::time::Duration;

    pub use crate::boundary::Instant;

    impl Instant {
        /// The base's clock now.
        pub fn now() -> Self {
            Self::from_nanos(crate::base::now())
        }
    }

    /// `seconds` whole seconds.
    pub const fn secs(seconds: u64) -> Duration {
        Duration::from_secs(seconds)
    }
}

pub use runtime::allocator;
pub use runtime::{
    checkpoint, compute, context, controller, handler, kv, media, model, probe, processor,
    progress, runner, sampling, tier,
};
pub use wire::{interface, options};

pub use error::{Error, Result};
/// Decisions the base lends a package: [`decision::Candidates`] in, [`decision::Pick`]s out.
pub use hlse_core::decision;
pub use hlse_macros::{Contexts, interface};

/// Soft-state persistence across live replacements and restarts, shared by the policy interfaces
/// ([`schedule::Schedule`], [`allocator::Allocator`], [`kv::KvConnector`],
/// [`controller::Controller`]).
///
/// A policy holds no request's authoritative state, only soft state that improves its decisions
/// (statistics, cached orderings, pacing cursors). The base calls [`Checkpointable::save`] on the
/// serving implementation when an update replaces it and passes the bytes to the replacement's
/// [`Checkpointable::restore`].
pub trait Checkpointable {
    /// Serializes the policy's soft state for the replacement implementation.
    fn save(&mut self) -> Vec<u8> {
        Vec::new()
    }

    /// Restores soft state produced by [`Checkpointable::save`].
    fn restore(&mut self, state: Vec<u8>) {
        let _ = state;
    }
}

/// Encodes versioned soft-state payload `value` under a 4-byte `tag` and `version` header for
/// [`Checkpointable::save`].
pub fn encode_checkpoint<T: serde::Serialize>(tag: [u8; 4], version: u8, value: &T) -> Vec<u8> {
    let Ok(payload) = abi::encode(value) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(5 + payload.len());
    out.extend_from_slice(&tag);
    out.push(version);
    out.extend_from_slice(&payload);
    out
}

/// Decodes a versioned soft-state payload produced by [`encode_checkpoint`], returning `None` on
/// mismatched tag, mismatched version, or malformed bytes.
pub fn decode_checkpoint<T: serde::de::DeserializeOwned>(
    tag: [u8; 4],
    version: u8,
    bytes: &[u8],
) -> Option<T> {
    if bytes.len() < 5 || bytes[..4] != tag || bytes[4] != version {
        return None;
    }
    abi::decode(&bytes[5..]).ok()
}

mod boundary {
    //! Serializable domain value types exchanged across the base/package boundary and
    //! re-exported at each type's canonical public module.

    use std::collections::BTreeMap;
    use std::ops::Sub;
    use std::time::Duration;

    use serde::{Deserialize, Serialize};

    use crate::Result;

    /// An instant of the base's clock: nanoseconds since the UNIX epoch, the one clock of every
    /// process and host of a deployment, so an instant one process states and one another states
    /// compare.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct Instant(pub(crate) u64);

    impl Instant {
        /// The instant `nanos` nanoseconds after the UNIX epoch.
        pub const fn from_nanos(nanos: u64) -> Self {
            Self(nanos)
        }

        /// Nanoseconds since the UNIX epoch.
        pub const fn as_nanos(self) -> u64 {
            self.0
        }
    }

    impl Sub for Instant {
        type Output = Duration;

        fn sub(self, earlier: Self) -> Duration {
            Duration::from_nanos(self.0.saturating_sub(earlier.0))
        }
    }

    /// Default absolute request-count spread above which cache-aware placement falls back to
    /// least-loaded routing (matching SGLang's cache-aware router default).
    pub const DEFAULT_BALANCE_ABS_THRESHOLD: u32 = 32;

    /// Default relative load ratio (`most > factor * least`) above which cache-aware placement
    /// falls back to least-loaded routing (matching SGLang's cache-aware router default).
    pub const DEFAULT_BALANCE_REL_THRESHOLD: f64 = 1.0001;

    fn default_balance_abs_threshold() -> u32 {
        DEFAULT_BALANCE_ABS_THRESHOLD
    }

    fn default_balance_rel_threshold() -> f64 {
        DEFAULT_BALANCE_REL_THRESHOLD
    }

    /// The options packages read. Their names and meanings are the base's, the names of vLLM's and
    /// SGLang's options; the root package states their values under `[package.metadata.hlse]`.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct Options {
        pub model: String,
        pub max_model_len: u32,
        pub max_num_batched_tokens: u32,
        pub max_running_requests: u32,
        pub chunked_prefill_size: u32,
        pub tensor_parallel_size: u32,
        pub data_parallel_size: u32,
        /// Absolute request-count spread (`most - least > abs`) required alongside
        /// `balance_rel_threshold` to override prefix affinity with least-loaded placement.
        #[serde(default = "default_balance_abs_threshold")]
        pub balance_abs_threshold: u32,
        /// Relative load ratio (`most > rel * least`) required alongside `balance_abs_threshold`
        /// to override prefix affinity with least-loaded placement.
        #[serde(default = "default_balance_rel_threshold")]
        pub balance_rel_threshold: f64,
        /// Additional named deployment options exposed to controllers (such as an update's step
        /// options and the side of a trial a call judges).
        #[serde(default)]
        pub extra: BTreeMap<String, String>,
    }

    impl Options {
        /// Returns the extra option named `key`, if present.
        pub fn extra(&self, key: &str) -> Option<&str> {
            self.extra.get(key).map(String::as_str)
        }
    }

    /// Which phase of an active update a controller is judging.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub enum TrialPhase {
        /// Paired-forward comparison during preparation: returning `Some(trial.kept)` abandons the
        /// update before it switches.
        Preparing,
        /// Serving trial after switch: returning `Some(trial.kept)` rolls back to the kept side
        /// without starting another update.
        Trial,
    }

    /// The update currently preparing or on trial, as [`crate::controller::trial`] exposes it to
    /// controllers.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct Trial {
        /// The kept side's options. Returning `Some(trial.kept)` instructs the base to keep that side
        /// (abandon during [`TrialPhase::Preparing`], roll back during [`TrialPhase::Trial`]).
        pub kept: Options,
        /// Monotonic base instant when this phase began.
        pub since: Instant,
        /// Whether the update is preparing or on trial.
        pub phase: TrialPhase,
        /// Inference requests that ended since the trial began. This is zero during preparation.
        pub requests_ended: u64,
        /// Failed inference requests since the trial began, included in `requests_ended`.
        pub requests_failed: u64,
    }

    /// One lifecycle event of the deployment, as Kubernetes' `Event` records one of an object: what
    /// happened, to what, and when.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Event {
        /// When the base recorded it, on the clock of `Instant::now`.
        pub at: Instant,
        /// What it happened to: `update` (an update entered a phase), `engine` (a replica's engine
        /// changed its serving state), `node` (the deployment came up or down), `process` (an engine
        /// process changed its state) or `revision` (a configuration revision ended).
        pub source: String,
        /// What happened to it: the phase an update entered (`preparing`, `trial`, `committed`,
        /// `rolled_back`, ...), the state an engine or a process entered (`serving`, `failed`, ...),
        /// an update's target process lost (`lost`), or how a revision ended.
        pub kind: String,
        /// What names it and what the base states of it, such as `update`, `replica`, `host`,
        /// `group`, `rank`, `epoch`, `side` (`target` or `kept`) and `reason`.
        pub labels: BTreeMap<String, String>,
    }

    impl Event {
        /// The value of label `name`, if the event states it.
        pub fn label(&self, name: &str) -> Option<&str> {
            self.labels.get(name).map(String::as_str)
        }
    }

    pub use hlse_core::storage::{Medium, Page};

    /// One arena of the host, as the allocator sees it.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Arena {
        /// The arena's number, which a [`Page`] and a demand name it by.
        pub index: u32,
        pub medium: Medium,
        /// The arena's bytes: no page is placed past them. Pages the base holds may lie past them
        /// while it waits for those pages to leave before it takes a lower quota (a bound); the
        /// allocator places no new page there, nor in a vacant slot of its own past them.
        pub bytes: u64,
        /// Every page size `(bytes, align)` the deployment places in the arena, as the session's
        /// layout states its pages before any is placed, each once; none when the base states no
        /// page. An allocator that lays the arena out in units every size fits (the built-in
        /// `slab`'s cells) reads them the first time it names the arena, both to size its cells
        /// and to adopt held pages at their aligned slot size.
        pub pages: Vec<(u64, u64)>,
        /// Backing allocation granularity of this arena in bytes, queried from the device/OS
        /// runtime (`0` when unspecified by the host).
        #[serde(default)]
        pub granularity: u64,
        /// Sorted, non-overlapping byte intervals `[start, end)` within the arena where no new
        /// page may be placed (hole fences, e.g. borrowed slots awaiting return). Pages already
        /// held inside a fenced interval stay tracked until freed.
        #[serde(default)]
        pub fenced: Vec<(u64, u64)>,
    }

    /// How a symmetric buffer's memory is filled once, when it is reserved: the state the protocol of
    /// the kernel that reserves it starts from.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Fill {
        /// Every byte zero (a barrier's flags, a sequence counter).
        Zero,
        /// Every 16-bit word this pattern (`0x8000`: every BF16 element `-0.0`, a Lamport buffer's
        /// empty slots).
        Bits16(u16),
        /// Every 32-bit word this pattern (`0x8000_0000`: every FP32 element `-0.0`).
        Bits32(u32),
    }

    impl Fill {
        /// The fill's code at the module boundary: the word width in bits (0 for zeros) and the
        /// pattern.
        pub const fn code(self) -> (u32, u32) {
            match self {
                Self::Zero => (0, 0),
                Self::Bits16(bits) => (16, bits as u32),
                Self::Bits32(bits) => (32, bits),
            }
        }

        /// The fill of the code `code` ([`Self::code`]), `None` for a code no fill has.
        pub const fn of((width, bits): (u32, u32)) -> Option<Self> {
            match width {
                0 if bits == 0 => Some(Self::Zero),
                16 if bits <= u16::MAX as u32 => Some(Self::Bits16(bits as u16)),
                32 => Some(Self::Bits32(bits)),
                _ => None,
            }
        }
    }

    /// Static facts about the rank's compute device, used to choose tactics and grid sizes.
    ///
    /// A profile run on the meta device and a capture on the GPU are handed the same properties, those
    /// of the rank's GPU, so a tactic chosen from them launches the same grid on both sides and the
    /// two launch tables agree.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Properties {
        /// The compute capability, `(major, minor)`: `(10, 0)` for a data-center Blackwell GPU.
        pub capability: (u32, u32),
        /// The streaming multiprocessors one grid's blocks are spread over.
        pub multiprocessors: u32,
        /// The device memory's peak bandwidth, in bytes per second: what reading a weight once
        /// costs a product whose time its weight reads govern.
        pub memory_bandwidth: u64,
        /// The tensor cores' peak dense throughput of BF16 operands, in multiply-adds per second:
        /// what a product's arithmetic costs where its arithmetic governs its time. `None` for a
        /// device whose architecture the platform's hardware description does not state.
        pub bf16_throughput: Option<u64>,
        /// The tensor cores' peak dense throughput of NVFP4 operands, in multiply-adds per
        /// second; `None` for a device whose tensor cores compute none, or whose architecture
        /// the hardware description does not state.
        pub nvfp4_throughput: Option<u64>,
    }

    /// How the base lays out a weight it reads: the arrangement the kernel that reads the weight is
    /// written for. The base arranges the weight once, at the load boundary, so the weight is a
    /// plain tensor in that arrangement for the whole life of the model, and the arrangement is a
    /// function of the checkpoint's bytes alone: every rank, start and model generation that reads
    /// the same entries in the same layout maps one copy of them.
    ///
    /// A layout is three transforms of each matrix of the read (its last two axes, every leading
    /// axis a stack of them, such as experts), applied in order: the order its rows are stored in
    /// ([`Rows`]), the zeros that extend it to whole multiples of its kernel's tiles ([`Padding`]),
    /// then how the elements of the rows are stored ([`Tiles`]). The kernels a layout serves are
    /// trtllm-gen's and CUTLASS's, and each transform is a step of FlashInfer's weight preparation
    /// for them.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Layout {
        pub rows: Rows,
        pub padding: Padding,
        pub tiles: Tiles,
    }

    /// The order a matrix's rows are stored in.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub enum Rows {
        /// The checkpoint's own order.
        #[default]
        Stored,
        /// Permuted for trtllm-gen's 128-row epilogue tile (`shuffle_matrix_a`): within each block
        /// of 32 rows, row `r` moves to `(r mod 4) · 8 + r / 4`. `gated` states a gated activation's
        /// first product, whose two halves of rows (the up rows, then the gate rows) are first
        /// interleaved row by row so the epilogue meets each output's pair
        /// (`reorder_rows_for_gated_act_gemm`): row `i` of the first half at `2i`, of the second at
        /// `2i + 1`. Rows are a multiple of 32.
        Shuffled { gated: bool },
        /// Each stored row stated `block` times in turn, so the read holds `block` times the stored
        /// rows: the block scales of a weight whose scales cover blocks of `block` weight rows, one
        /// row per weight row, as a block-scaled tensor-core product reads its weight's scales
        /// (cuBLASLt's `VEC32_UE8M0` operand, the step `expand_swizzle_w_scale` takes per call).
        Expanded { block: u32 },
        /// Split the rows into two halves and take adjacent groups alternately from the second and first.
        /// The row count in each half must be a multiple of `block`.
        Interleaved { block: u32 },
    }

    /// How the elements of a matrix's rows are stored, in its row order.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub enum Tiles {
        /// Row after row.
        #[default]
        RowMajor,
        /// The contraction (the columns) in blocks of 64 elements stored block after block
        /// (`convert_to_block_layout`, trtllm-gen's `MatrixLayout::BlockMajorK`): `[rows, columns]`
        /// is held as `[columns / 64, rows, 64]`. Columns, padded ([`Padding`]), are a multiple of
        /// 64.
        BlockMajorK,
        /// The 128x4 scale-factor atom block-scaled tensor cores read a matrix of E4M3 block scales
        /// in (CUTLASS's and trtllm-gen's `SfLayout::R128c4`, `block_scale_interleave`): rows
        /// padded to 128 and columns to 4 with zeros, entry `(r, c)` stored at
        /// `c mod 4 + (c / 4) · 512 + (r mod 32) · 16 + ((r mod 128) / 32) · 4 + (r / 128) · 128 ·
        /// padded columns`. Its extents are the padded ones ([`Layout::extents`]).
        Swizzled,
        /// Use the same within-tile permutation as `Swizzled` and store tiles in column order.
        SwizzledK,
        /// Partition the matrix into rectangular tiles and split each tile into strips of `width` columns.
        /// Store each strip in row order. Edge tiles occupy only the space their elements require.
        Blocked {
            rows: u32,
            columns: u32,
            width: u32,
            column_major: bool,
        },
        /// Store column tiles within each row tile. Each row contains two vectors of `width` elements.
        /// Swap the vectors every `period` rows to change the bank mapping between adjacent row groups.
        Xor { rows: u32, width: u32, period: u32 },
    }

    /// The multiples a matrix's rows and columns are extended to with zeros, after its rows are
    /// ordered: rows past the matrix's own after its last one, columns past them at the end of each
    /// row. A kernel that tiles both axes without bounds reads a matrix so, so every tile it reads
    /// lies inside the matrix and a product over the zeros adds nothing: the 128-row weight tiles
    /// and 64-element contraction steps of trtllm-gen's routed products read an expert of any width
    /// a tensor split leaves a rank.
    ///
    /// A gated matrix ([`Rows::Shuffled`] with `gated`) extended by `2 · p` rows holds each of its
    /// two halves extended by `p` zero rows, interleaved and shuffled as the rows are: its interleaved
    /// rows fill whole blocks of 32, so the zero rows' interleaving and shuffle keep them past every
    /// row of the matrix (FlashInfer's padding of each half of an expert's gate and up rows).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Padding {
        pub rows: u32,
        pub columns: u32,
    }

    impl Padding {
        /// No padding: every extent is a multiple of one.
        pub const NONE: Self = Self {
            rows: 1,
            columns: 1,
        };

        /// The extents of a matrix of `rows` by `columns` extended to whole multiples of the
        /// padding's (a multiple of zero pads as one does).
        pub fn whole(self, (rows, columns): (usize, usize)) -> (usize, usize) {
            let whole =
                |extent: usize, multiple: u32| extent.next_multiple_of(multiple.max(1) as usize);
            (whole(rows, self.rows), whole(columns, self.columns))
        }
    }

    impl Default for Padding {
        fn default() -> Self {
            Self::NONE
        }
    }

    impl Layout {
        /// The checkpoint's own arrangement.
        pub const ROW_MAJOR: Self = Self {
            rows: Rows::Stored,
            padding: Padding::NONE,
            tiles: Tiles::RowMajor,
        };

        /// The layout of `tiles` over rows in `rows`, unpadded.
        pub const fn new(rows: Rows, tiles: Tiles) -> Self {
            Self {
                rows,
                padding: Padding::NONE,
                tiles,
            }
        }

        /// The same layout with each matrix extended with zeros to whole multiples of `rows` rows and
        /// `columns` columns ([`Padding`]).
        pub const fn padded(self, rows: u32, columns: u32) -> Self {
            Self {
                padding: Padding { rows, columns },
                ..self
            }
        }

        /// The extents a read of logical extents `dims` is held in: expanded rows multiply the rows,
        /// the last two axes are extended to the padding's multiples, then to the 128x4 scale tiles'
        /// for [`Tiles::Swizzled`]; every other axis is kept.
        pub fn extents(self, dims: &[usize]) -> Vec<usize> {
            let mut held = dims.to_vec();
            if let [.., rows, columns] = held.as_mut_slice() {
                if let Rows::Expanded { block } = self.rows {
                    *rows *= block as usize;
                }
                (*rows, *columns) = self.padding.whole((*rows, *columns));
                if matches!(self.tiles, Tiles::Swizzled | Tiles::SwizzledK) {
                    *rows = rows.div_ceil(128) * 128;
                    *columns = columns.div_ceil(4) * 4;
                }
            }
            held
        }
    }

    /// How a verification decides which of its drafts stand
    /// (`speculative_config.rejection_sample_method`, vLLM 0.34.0's names).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Rule {
        /// The target's own choice: a draft stands when the token the target samples at its parent
        /// is the draft itself, which keeps the target's distribution for a drafter that proposes its
        /// argmax. Given the drafter's distributions, speculative sampling (Leviathan et al., 2023):
        /// a draft `x` drawn from `q` stands with probability `min(1, p(x) / q(x))`, `p` the target's
        /// distribution at its parent, and the token after the drafts that stand is drawn from
        /// `max(p - q, 0)` normalized where a draft was rejected.
        #[default]
        Standard,
        /// vLLM's synthetic method: the draft at depth `j + 1` stands when its parent's acceptance
        /// draw is below `rates[j]`, whatever the tokens.
        Synthetic,
        /// Block verification (Sun et al., 2024): the chain's drafts are judged together, keeping the
        /// longest prefix whose joint acceptance a draw admits, and the token after them is drawn
        /// from the block residual. The committed tokens are distributed as the target's, and the
        /// drafts kept are at least as many in expectation as speculative sampling's.
        Block,
    }

    impl Rule {
        /// The rule's number in `AcceptArgs::rule`'s launch argument.
        pub const fn code(self) -> usize {
            match self {
                Self::Standard => 0,
                Self::Synthetic => 1,
                Self::Block => 2,
            }
        }

        /// The rule numbered `code`.
        ///
        /// # Errors
        ///
        /// A number no rule has.
        pub fn of(code: usize) -> Result<Self> {
            match code {
                0 => Ok(Self::Standard),
                1 => Ok(Self::Synthetic),
                2 => Ok(Self::Block),
                other => Err(crate::Error::new(format!(
                    "no acceptance rule is numbered {other}"
                ))),
            }
        }

        /// Whether the rule reads the target's distribution at every position when the drafter
        /// states its own or, for [`Rule::Block`], always.
        pub const fn reads_distributions(self, drafted: bool) -> bool {
            match self {
                Self::Standard => drafted,
                Self::Synthetic => false,
                Self::Block => true,
            }
        }
    }

    /// How a drafter chooses each draft (`speculative_config.draft_sample_method`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub enum Drafting {
        /// Its most likely token at every depth: a verification judges the drafts by the target's
        /// choices ([`Rule::Standard`]) or one-hot draft distributions ([`Rule::Block`]).
        #[default]
        #[serde(rename = "greedy")]
        Argmax,
        /// A draw from its own distribution at every depth, under the request's sampling
        /// temperature: the drafter keeps the distribution each draft was drawn from, which the
        /// verification reads.
        #[serde(rename = "probabilistic")]
        Sampled,
    }

    impl Drafting {
        /// Whether this is the default (`Argmax` / `"greedy"`), omitted during serialization for
        /// wire compatibility with earlier daemons whose `SpeculativeConfig` rejects unknown
        /// fields.
        pub fn is_default(&self) -> bool {
            *self == Self::Argmax
        }
    }

    /// How the deployment's verifications accept drafts, as a model reads it when it opens
    /// (`Checkpoint::acceptance`): the rule, how the drafter drafts, and the synthetic rule's rates.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct Acceptance {
        pub rule: Rule,
        pub drafting: Drafting,
        /// The conditional acceptance rate of each draft depth under [`Rule::Synthetic`]; empty
        /// under every other rule.
        pub rates: Vec<f32>,
    }

    impl Acceptance {
        /// Whether the deployment's verifications read the distributions the drafts were drawn from:
        /// the drafter draws its drafts ([`Drafting::Sampled`]) and the rule reads distributions
        /// ([`Rule::reads_distributions`]). The base then keeps each slot's proposed drafts'
        /// distributions beside them, from the step that proposes them to the one that verifies them.
        pub fn keeps_distributions(&self) -> bool {
            self.drafting == Drafting::Sampled && self.rule.reads_distributions(true)
        }

        /// The rule of a model whose drafter proposes its argmax and whose verification reads the
        /// target's choices alone, no distribution: the standard or the synthetic rule.
        ///
        /// # Errors
        ///
        /// The deployment drafts by sampling (`draft_sample_method = "probabilistic"`) or verifies
        /// by block verification (`rejection_sample_method = "block"`), which read the distributions
        /// such a model does not compute.
        pub fn by_choices(&self) -> Result<Rule> {
            if self.drafting == Drafting::Sampled {
                return Err(crate::Error::new(
                    "this model's drafter proposes its argmax: speculative_config.draft_sample_method \
                     = \"probabilistic\" is not served",
                ));
            }
            match self.rule {
                Rule::Block => Err(crate::Error::new(
                    "this model's verification reads the target's choices, not its distribution: \
                     speculative_config.rejection_sample_method = \"block\" is not served",
                )),
                rule => Ok(rule),
            }
        }
    }

    impl Default for Acceptance {
        /// The standard rule over argmax drafts.
        fn default() -> Self {
            Self {
                rule: Rule::Standard,
                drafting: Drafting::Argmax,
                rates: Vec::new(),
            }
        }
    }

    /// A media generation request as a processor lowered it: what it generates, the prompt its text
    /// encoder reads, its conditions, and the capacities the deployment computes it in.
    #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
    pub struct Media {
        /// The generated video's width and height, in pixels.
        pub width: u32,
        pub height: u32,
        /// The generated video's frames and its frame rate, in frames per second.
        pub frames: u32,
        pub fps: u32,
        /// The seed every draw of the request's noise starts from.
        pub seed: u64,
        /// The denoising steps of the request's schedule: one call of the network each.
        pub steps: u32,
        /// The temporal units the video decodes in (a VAE's clips): one decode call each, which a
        /// block of `Partition::Units` deals over its ranks.
        pub units: u32,
        /// The token ids of the prompt the model's text encoder reads, vision blocks included.
        pub prompt: Vec<u32>,
        /// The rows of [`Self::prompt`] that are vision blocks of the conditions, in prompt order.
        pub vision_spans: Vec<Span>,
        /// The conditions, in the order the processor lowered them. Their containers travel with the
        /// request; the base decodes each as [`Condition::decode`] states before a function of it
        /// runs.
        pub conditions: Vec<Condition>,
        /// The denoiser rows the request's conditions take.
        pub condition_rows: u32,
        /// The capacities the deployment computes the request in.
        pub capacity: Capacity,
    }

    /// Rows `[first, first + rows)` of a prompt.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Span {
        pub first: u32,
        pub rows: u32,
    }

    /// One condition of a media request: its role, the extents it is read at, and how the base
    /// decodes its container.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct Condition {
        pub role: Role,
        /// The frames, height and width, in pixels, the condition is read at: one frame for an image,
        /// none for audio alone.
        pub frames: u32,
        pub height: u32,
        pub width: u32,
        /// The samples of its soundtrack, per channel, at the model's sample rate; zero without one.
        pub audio_samples: u32,
        /// How the base decodes the condition's container into what the model's denoiser reads.
        pub decode: Decode,
        /// What the model's text encoder reads of the condition, when the prompt presents it as a
        /// vision block; `None` for a condition the prompt does not present.
        pub vision: Option<Vision>,
    }

    /// A condition as a vision encoder reads it: the frames of the container at the generated
    /// video's frame rate (one for an image) at `width` by `height`, which the encoder patches into
    /// `grid` (`[time, rows, columns]` patches).
    #[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Vision {
        pub grid: [u32; 3],
        pub width: u32,
        pub height: u32,
        pub frames: Vec<u32>,
    }

    /// How a condition relates to the generated video.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub enum Role {
        /// A keyframe anchoring the first generated frame.
        FirstFrame,
        /// A keyframe anchoring the last generated frame.
        LastFrame,
        /// A reference conditioning the generation as a whole.
        Reference,
    }

    /// How the base decodes a condition's container, as its media object's decoders take it
    /// (`hlse::media`).
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub enum Decode {
        /// An image resized with LANCZOS to `resized` (`(width, height)`), of which the window
        /// `crop` (`(left, top, width, height)`) is kept: `[height, width, 3]` RGB.
        Image {
            resized: (u32, u32),
            crop: (u32, u32, u32, u32),
        },
        /// A video's `frames` frames from `start_frame`, at `fps`, scaled to `width` by `height`:
        /// `[frames, height, width, 3]` RGB; and its soundtrack, when the model reads one.
        Video {
            fps: u32,
            width: u32,
            height: u32,
            start_frame: u32,
            frames: u32,
            soundtrack: Option<AudioDecode>,
        },
        /// An audio track.
        Audio(AudioDecode),
    }

    /// An audio track's samples as the base decodes them: planar F32 stereo, resampled from
    /// `native_rate` to `target_rate` Hz, `samples` per channel from `start_sample`, of which
    /// `source_samples` are read from the container.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct AudioDecode {
        pub native_rate: u32,
        pub target_rate: u32,
        pub start_sample: u64,
        pub source_samples: u64,
        pub samples: u64,
    }

    /// The capacities a deployment computes a media request in: the shapes its graphs are captured
    /// at, which the base chooses from the deployment's options (`video_config`) and states with
    /// each request.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Capacity {
        /// The prompt rows of the request's text capacity: the smallest of the deployment's text
        /// capacities that holds its prompt.
        pub text_rows: u32,
        /// The condition rows of the request's rung.
        pub condition_rows: u32,
        /// The most condition rows any request of the deployment takes.
        pub max_condition_rows: u32,
        /// The most frames any request of the deployment generates.
        pub max_frames: u32,
    }

    /// A conversation to render, as JSON: `messages` as the client sent them; `tools`, the tools
    /// the model may call, absent when it may call none; `chat_template_kwargs`, the request's
    /// template arguments, which a processor binds over the deployment's
    /// ([`ChatOptions::template_kwargs`]); `reasoning_effort`; and
    /// `add_generation_prompt` and `continue_final_message`, how the prompt ends after the
    /// conversation, absent when the request states none.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Messages {
        json: Vec<u8>,
    }

    /// The shape a chat template takes message `content` in (`chat_config.template_content_format`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ContentFormat {
        /// Content is one string.
        #[default]
        String,
        /// Content is a list of typed parts, as OpenAI states it.
        OpenAi,
        /// String content stays a string and a list stays a list.
        Preserve,
    }

    /// Whether a chat processor parses a completion's reasoning apart from its content
    /// (`chat_config.reasoning_parser`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ReasoningParser {
        /// The model's reasoning format splits `reasoning_content` from `content`.
        #[default]
        Auto,
        /// Nothing is parsed as reasoning: the reasoning delimiters and what they enclose are
        /// content.
        None,
    }

    /// How the deployment renders and parses its chat requests (`chat_config`), which a chat
    /// processor reads when it opens (`Checkpoint::chat`).
    #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
    pub struct ChatOptions {
        /// The Jinja source of the chat template every request renders with, in place of the
        /// checkpoint's own; `None` renders the checkpoint's.
        pub template: Option<String>,
        /// Keyword arguments bound into every render, beneath a request's own
        /// `chat_template_kwargs` of the same name. They cross the boundary as one JSON
        /// document, since the boundary's encoding (postcard) does not describe itself and so
        /// cannot carry a JSON value of any shape.
        #[serde(with = "json_object")]
        pub template_kwargs: serde_json::Map<String, serde_json::Value>,
        /// The shape message content renders in; `None` detects it from the template.
        pub content_format: Option<ContentFormat>,
        /// Whether completions are parsed into reasoning and content.
        pub reasoning_parser: ReasoningParser,
    }

    /// A JSON object as a field encodes it: its JSON text, its names in order, so that equal
    /// objects encode alike (an engine configuration's identity hashes the text).
    mod json_object {
        use std::collections::BTreeMap;

        use serde::{Deserialize, Deserializer, Serialize, Serializer};

        pub(super) fn serialize<S: Serializer>(
            object: &serde_json::Map<String, serde_json::Value>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            let ordered: BTreeMap<&String, &serde_json::Value> = object.iter().collect();
            serde_json::to_string(&ordered)
                .map_err(serde::ser::Error::custom)?
                .serialize(serializer)
        }

        pub(super) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<serde_json::Map<String, serde_json::Value>, D::Error> {
            let text = String::deserialize(deserializer)?;
            serde_json::from_str(&text).map_err(serde::de::Error::custom)
        }
    }

    impl Messages {
        /// The conversation `json`.
        pub fn new(json: Vec<u8>) -> Self {
            Self { json }
        }

        /// The conversation as JSON.
        pub fn json(&self) -> &[u8] {
            &self.json
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::progress::Rule;

    #[test]
    fn acceptance_rule_keeps_wire_codes_snake_case_serde_and_postcard_round_trip() {
        assert_eq!(Rule::default(), Rule::Standard);
        for (rule, code, text) in [
            (Rule::Standard, 0, "\"standard\""),
            (Rule::Synthetic, 1, "\"synthetic\""),
            (Rule::Block, 2, "\"block\""),
        ] {
            assert_eq!(rule.code(), code);
            assert_eq!(Rule::of(code).unwrap(), rule);
            assert_eq!(serde_json::to_string(&rule).unwrap(), text);
            assert_eq!(serde_json::from_str::<Rule>(text).unwrap(), rule);
            let encoded = crate::abi::encode(&rule).unwrap();
            assert_eq!(crate::abi::decode::<Rule>(&encoded).unwrap(), rule);
        }
        assert!(Rule::of(3).is_err());
    }
}
