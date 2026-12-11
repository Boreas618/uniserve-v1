//! Core numerical operators for transformer and causal-LM layers.

use hlse::checkpoint::{Layout, Rows, Tiles};

/// Declares an operator whose arguments are named fields of one kind each:
///
/// - `read`: `&Tensor` that may be unbound (`Arg::read_bound` / `Arg::bound`),
/// - `req`: `&Tensor` that must be bound (`Arg::Read` / `Arg::read`),
/// - `write`: `&mut Tensor` written in place (`Arg::Write` / `Arg::write`),
/// - `clobber`: `&mut Tensor` consumed as scratch (`Arg::Clobber` / `Arg::clobbered`),
/// - `output`: unbound `&mut Tensor` bound by the kernel (`Arg::Output` / `Arg::output`),
/// - `opt_write`: `Option<&mut Tensor>` optional in-place write (`Arg::write_bound` / `Arg::bound_mut`),
/// - `opt_output`: `Option<&mut Tensor>` optional write or unbound output (`Write` / `Output` / `0`),
/// - `float`: `f32`,
/// - `integer`: `usize`,
/// - `flag`: `bool` encoded as `usize`,
/// - `text`: `&str` (`Arg::Text` / `Arg::text`).
///
/// An optional `, key = (|args| <expr>)` clause supplies a custom `Op::key` implementation.
#[macro_export]
macro_rules! operator {
    (
        $(#[$meta:meta])*
        $op:ident, $args:ident = $name:literal $(, key = (|$key_arg:ident| $key_body:expr))? {
            $($(#[$field_meta:meta])* $field:ident: $kind:ident),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $op;

        #[doc = concat!("The arguments of [`", stringify!($op), "`].")]
        pub struct $args<'a> {
            $($(#[$field_meta])* pub $field: $crate::operator!(@type 'a, $kind),)*
        }

        impl hlse::kernel::Op for $op {
            const NAME: &'static str = $name;
            type Args<'a> = $args<'a>;

            $(
            fn key($key_arg: &$args<'_>) -> String {
                $key_body
            }
            )?

            fn arguments<'a>(arguments: &'a mut $args<'_>) -> Vec<hlse::kernel::Arg<'a>> {
                vec![$($crate::operator!(@arg $kind, arguments.$field)),*]
            }

            fn from_arguments<'a>(
                arguments: Vec<hlse::kernel::Arg<'a>>,
            ) -> hlse::Result<$args<'a>> {
                let [$($field),*] = hlse::kernel::listed(Self::NAME, arguments)?;
                Ok($args {
                    $($field: $crate::operator!(@from $kind, Self::NAME, $field),)*
                })
            }
        }
    };

    (@type $lifetime:lifetime, read) => { &$lifetime hlse::tensor::Tensor };
    (@type $lifetime:lifetime, req) => { &$lifetime hlse::tensor::Tensor };
    (@type $lifetime:lifetime, write) => { &$lifetime mut hlse::tensor::Tensor };
    (@type $lifetime:lifetime, clobber) => { &$lifetime mut hlse::tensor::Tensor };
    (@type $lifetime:lifetime, output) => { &$lifetime mut hlse::tensor::Tensor };
    (@type $lifetime:lifetime, opt_write) => { Option<&$lifetime mut hlse::tensor::Tensor> };
    (@type $lifetime:lifetime, opt_output) => { Option<&$lifetime mut hlse::tensor::Tensor> };
    (@type $lifetime:lifetime, float) => { f32 };
    (@type $lifetime:lifetime, integer) => { usize };
    (@type $lifetime:lifetime, flag) => { bool };
    (@type $lifetime:lifetime, text) => { &$lifetime str };

    // A `read` may be unbound (such as an absent bias): it crosses an instance boundary as no
    // handle and is read back as unbound. A `req` read must be bound.
    (@arg read, $value:expr) => { hlse::kernel::Arg::read_bound($value) };
    (@arg req, $value:expr) => { hlse::kernel::Arg::Read($value) };
    (@arg write, $value:expr) => { hlse::kernel::Arg::Write(&mut *$value) };
    (@arg clobber, $value:expr) => { hlse::kernel::Arg::Clobber(&mut *$value) };
    (@arg output, $value:expr) => { hlse::kernel::Arg::Output(&mut *$value) };
    (@arg opt_write, $value:expr) => { hlse::kernel::Arg::write_bound($value.as_deref_mut()) };
    (@arg opt_output, $value:expr) => {
        match $value.as_deref_mut() {
            Some(out) if out.is_bound() => hlse::kernel::Arg::Write(out),
            Some(out) => hlse::kernel::Arg::Output(out),
            None => hlse::kernel::Arg::Integer(0),
        }
    };
    (@arg float, $value:expr) => { hlse::kernel::Arg::from($value) };
    (@arg integer, $value:expr) => { hlse::kernel::Arg::from($value) };
    (@arg flag, $value:expr) => { hlse::kernel::Arg::from(usize::from($value)) };
    (@arg text, $value:expr) => { hlse::kernel::Arg::Text($value) };

    (@from read, $_name:expr, $value:ident) => { $value.bound()? };
    (@from req, $_name:expr, $value:ident) => { $value.read()? };
    (@from write, $_name:expr, $value:ident) => { $value.write()? };
    (@from clobber, $_name:expr, $value:ident) => { $value.clobbered()? };
    (@from output, $_name:expr, $value:ident) => { $value.output()? };
    (@from opt_write, $_name:expr, $value:ident) => { $value.bound_mut()? };
    (@from opt_output, $name:expr, $value:ident) => {
        match $value {
            hlse::kernel::Arg::Integer(0) => None,
            hlse::kernel::Arg::Write(tensor) | hlse::kernel::Arg::Output(tensor) => Some(tensor),
            other => {
                return Err(hlse::Error::new(format!(
                    "{}: expected out tensor or 0, got {other:?}",
                    $name
                )));
            }
        }
    };
    (@from float, $_name:expr, $value:ident) => { $value.float()? };
    (@from integer, $_name:expr, $value:ident) => { $value.integer()? };
    (@from flag, $_name:expr, $value:ident) => { $value.integer::<u64>()? != 0 };
    (@from text, $_name:expr, $value:ident) => { $value.text()? };
}

operator! {
    /// `into = x + into`.
    Add, AddArgs = "scaled_add" {
        x: req,
        into: write,
    }
}

operator! {
    /// `out = [left, right]` along the last axis.
    Cat, CatArgs = "cat" {
        left: req,
        right: req,
        out: write,
    }
}

operator! {
    /// `out[i] = table[ids[i] - first]`, and zeros for an id outside the table's rows.
    Embedding, EmbeddingArgs = "embedding" {
        ids: req,
        table: req,
        /// The vocabulary id of the table's first row.
        first: integer,
        out: write,
    }
}

operator! {
    /// Vocabulary-parallel embedding lookup across `axis`: each rank holds rows
    /// `[first, first + table.len())` of a `vocab`-row table and outputs `[ids.len(), table.width()]`
    /// in `out.dtype()` (bit-exact with local lookup + optional cast + all-reduce).
    VocabEmbedding, VocabEmbeddingArgs = "vocab_embedding" {
        axis: integer,
        ids: req,
        table: req,
        first: integer,
        vocab: integer,
        out: write,
    }
}

pub use hlse::primitives::{Gemm, GemmArgs, WeightOrder};

operator! {
    /// Block-scaled MXFP8 dense product: `out[:, g] = (codes[:, g] · a_scale) · (weight[g] ·
    /// w_scale[g])ᵀ` over `groups` channel groups, E4M3 codes with UE8M0 scales of 32 elements.
    ///
    /// `w_scale` is either the weight's scales as the checkpoint states them, `[groups · n / b, k /
    /// 32]` for one scale row per `b` weight rows (`b` 1 or 32), which the product arranges into its
    /// tensor cores' layout on every call, or that arrangement itself, made once as the weight loads
    /// ([`Mxfp8Gemm::WEIGHT_SCALES`] of `[groups, n / 32, k / 32]`, viewed 1D): then the product
    /// launches nothing for them.
    Mxfp8Gemm, Mxfp8GemmArgs = "mxfp8_gemm", key = (|arguments| arguments.out.dtype().name().to_owned()) {
        codes: req,
        a_scale: req,
        weight: req,
        w_scale: req,
        groups: integer,
        out: write,
    }
}

impl Mxfp8Gemm {
    /// The layout the product reads a weight's 32x32 block scales in without arranging them per
    /// call: one row per weight row, in the 128x4 scale atom.
    pub const WEIGHT_SCALES: Layout = Layout::new(Rows::Expanded { block: 32 }, Tiles::Swizzled);
}

operator! {
    /// `out[i] = x[indices[i]]` along the first axis.
    IndexSelect, IndexSelectArgs = "index_select" {
        x: req,
        indices: req,
        out: write,
    }
}

operator! {
    /// Chooses each request's next token from its logits, under its sampling parameters and seed.
    Sample, SampleArgs = "sample" {
        logits: req,
        /// Each request's temperature, top-p, top-k and seed, from its record.
        sampling: req,
        tokens: write,
    }
}

operator! {
    /// Overwrites each row's logits with the distribution [`Sample`] draws that row's token from,
    /// under the same sampling record the step lends (`hlse::sampling::lent`).
    ///
    /// The logits are contiguous `[rows, vocabulary]` F32. Row `r` becomes the probability of each
    /// token: a token of the row's kept set (its shaping, then top-k, nucleus and min-p, ties at the
    /// boundary kept lowest token id first) holds its mass over the kept total, and every other token
    /// zero. A step whose rows are all greedy, which `sample` serves by each row's largest shaped
    /// logit, gets one-hot rows at that choice (an all-zero row where the row holds no numeric
    /// logit). In a step that draws, a row whose kept set is unusable becomes all zero, and the
    /// record's validity reports it as `sample` reports it. A step that lends no record (a
    /// drafter's) gets one-hot rows at each row's largest raw logit.
    ///
    /// The operator reads the logits before it overwrites them, so a step that also samples or
    /// scores the same logits calls those operators first.
    Distribution, DistributionArgs = "distribution" {
        /// `[rows, vocabulary]` F32, contiguous: read as the rows' logits, written as their
        /// distributions.
        logits: write,
    }
}

operator! {
    /// A sublayer's boundary over an FP32 residual stream with sandwich norms and a gated
    /// residual (Ergo's), per row and in FP32:
    ///
    /// ```text
    /// shared   = bf16(rmsnorm(shared) · shared_weight)         when `shared` is bound
    /// branch   = bf16(branch + shared)                          when `shared` is bound
    /// branch   = rmsnorm(branch) · post_weight
    /// c        = sigmoid(gate)
    /// residual = c · branch + sqrt(1 − c²) · residual           in place
    /// next     = rmsnorm(residual) · next_weight                 rounded to next's type
    /// ```
    ///
    /// `rmsnorm(x) = x / sqrt(mean(x²) + eps)`, every weight applied as stored, the residual
    /// coefficient evaluated without the cancellation of `1 − c²` at large `gate`
    /// (`c · sqrt(2 e^−gate + e^−2·gate)` from `gate = 1` on). `branch` and `shared` are
    /// `[rows, width]` BF16 (the sublayer's reduced output, the shared expert's before its norm),
    /// `residual` `[rows, width]` F32, the weights and `gate` `[width]` F32, `next` `[rows,
    /// width]` (the next projection's input). With `branch` unbound the operator normalizes the
    /// residual alone into `next`, the stack's first norm, and leaves the residual as it is.
    GatedResidualNorm, GatedResidualNormArgs = "gated_residual_norm" {
        branch: read,
        shared: read,
        shared_weight: read,
        post_weight: read,
        gate: read,
        residual: write,
        next_weight: read,
        eps: float,
        next: write,
    }
}

operator! {
    /// `residual = x + residual`, then `out = rms_norm(residual) · weight` (or `· (1 + weight)`).
    AddRmsNorm, AddRmsNormArgs = "add_rms_norm" {
        x: req,
        residual: write,
        weight: req,
        eps: float,
        centred: flag,
        out: write,
    }
}

operator! {
    /// `x = all_reduce(x)` along `axis`.
    AllReduce, AllReduceArgs = "all_reduce" {
        axis: integer,
        x: write,
    }
}

operator! {
    /// `residual = all_reduce(x) + residual` along `axis`, then `out = rms_norm(residual) · weight`
    /// (or `· (1 + weight)`). `x`, the partial sum, is consumed: a kernel may reduce it in place or
    /// leave it as it was, so its content after the call is no part of the result
    /// (`Arg::Clobber`).
    AllReduceAddRmsNorm, AllReduceAddRmsNormArgs = "all_reduce_add_rms_norm" {
        axis: integer,
        x: clobber,
        residual: write,
        weight: req,
        eps: float,
        centred: flag,
        out: write,
    }
}

operator! {
    /// `branch = all_reduce(partial[..rows])` (and `shared = all_reduce(partial[rows..])` when
    /// `shared_weight` is bound) along `axis`, fused with [`GatedResidualNorm`] over `residual` and
    /// `next` (and optional strided BF16 `captured` copy of the updated `residual`). `partial` is
    /// `[rows, width]` BF16 without a shared branch or `[2 * rows, width]` BF16 (`[branch; shared]`)
    /// with one, and is consumed (`Arg::Clobber`).
    AllReduceGatedResidualNorm, AllReduceGatedResidualNormArgs = "all_reduce_gated_residual_norm" {
        axis: integer,
        partial: clobber,
        shared_weight: read,
        post_weight: req,
        gate: req,
        residual: write,
        next_weight: req,
        eps: float,
        next: write,
        /// Optional `[rows, width]` BF16 view (possibly strided along axis 0) receiving
        /// `bf16_rn(residual)` after the gated residual update.
        captured: opt_write,
        /// Pre-publish mode from an immediately preceding producer kernel: `0` = publish here,
        /// `1` = Path 1 Lamport 1-shot pre-published, `2` = Path 2 BT 2-shot Stage-1 pre-published.
        skip_publish: integer,
    }
}

operator! {
    /// Gathers each rank's `[rows, block]` column shard along `axis` into `[rows, ranks * block]`
    /// and applies RMSNorm (`weight`, `eps`, `centred`) in one fused collective operation.
    AllGatherRmsNorm, AllGatherRmsNormArgs = "all_gather_rms_norm" {
        axis: integer,
        x: req,
        weight: req,
        eps: float,
        centred: flag,
        out: write,
    }
}

operator! {
    /// `out = rms_norm(x) · weight` (or `· (1 + weight)`).
    RmsNorm, RmsNormArgs = "rms_norm" {
        x: req,
        weight: req,
        eps: float,
        centred: flag,
        out: write,
    }
}

operator! {
    /// `out = silu(gate) · up`.
    SiluAndMul, SiluAndMulArgs = "silu_and_mul" {
        gate: req,
        up: req,
        out: write,
    }
}

operator! {
    /// Inverse frequencies of a rotary embedding over `dim` channels of base `theta`, repeated
    /// over `axes` axes (`axes.max(1)`), FP32 `[axes * (dim / axes / 2)]`.
    InvFreq, InvFreqArgs = "inv_freq" {
        theta: float,
        dim: integer,
        axes: integer,
        out: output,
    }
}

operator! {
    /// Rotation factor tables of a batch's positions: `cos` and `sin`, FP32 `[tokens, dim / 2]`.
    Rotary, RotaryArgs = "rotary" {
        positions: req,
        inv_freq: req,
        cos: write,
        sin: write,
    }
}

operator! {
    /// Each head of `query` and `key`, `[tokens, heads, head_dim]`, RMS-normalized over the whole
    /// head (optionally scaled by one `[head_dim]` weight per side when `key_weight` is bound, or
    /// unweighted when both `query_weight` and `key_weight` are unbound), then rotated in place by
    /// the token's rotary factors: the leading `2 · cos.width()` channels of every head turn.
    QkNormRope, QkNormRopeArgs = "qk_norm_rope" {
        /// `[tokens, q_heads, head_dim]` queries to normalize and rotate in place; `None` normalizes
        /// and rotates `key` alone.
        query: opt_write,
        key: write,
        /// `[head_dim]` query RMSNorm weight; unbound when `query` is `None` or unweighted.
        query_weight: read,
        /// `[head_dim]` key RMSNorm weight; unbound together with `query_weight` for unweighted
        /// RMS normalization + RoPE.
        key_weight: read,
        /// `[tokens, pairs]` cosine factors, one per turned channel pair; unbound for a layer with
        /// no position encoding (NoPE), whose heads are normalized and not rotated. Bound exactly
        /// when `sin` is.
        cos: read,
        /// `[tokens, pairs]` sine factors; unbound exactly when `cos` is.
        sin: read,
        eps: float,
        centred: flag,
        /// Which channels turn together: adjacent pairs `(2i, 2i + 1)` when set (GPT-J's layout,
        /// Hugging Face's `is_neox_style=False`), split halves `(i, i + pairs)` otherwise
        /// (GPT-NeoX's). A call without factors turns none, whatever this states.
        interleaved: flag,
    }
}

/// Sentinel [`PagedAttentionArgs::span`] requesting the lent context's own step span.
pub const DEFAULT_SPAN: usize = i32::MAX as usize;

operator! {
    /// Writes a step's `key` and `value` into the [`KEYS`](crate::ops::KEYS) and
    /// [`VALUES`](crate::ops::VALUES) of layer `layer` of the appended context whose present half is
    /// `present`, then attends each of the step's `query` tokens causally over the positions its row
    /// holds: `out` is `[tokens, heads, head_dim]` in the query's type, each query head reading the
    /// key-value head of its group. `max_kv_len` is the longest key run the deployment serves.
    ///
    /// A query at position `p` sees the keys `[p − window + 1, p]` of its row, itself included, as
    /// a sliding-window layer attends (Hugging Face's sliding mask, vLLM's
    /// `per_layer_sliding_window`); `window` 0 is unbounded, every key up to `p`. A windowed call
    /// reads no key before the earliest window of its queries, so the context may release the
    /// blocks wholly before it (`Context::window` of at least `window` positions), whose table
    /// entries then name no page.
    PagedAttention, PagedAttentionArgs = "paged_attention" {
        query: req,
        key: req,
        value: req,
        past: req,
        present: write,
        layer: integer,
        scale: float,
        max_kv_len: integer,
        out: write,
        /// Optional override for each row's visible KV length (`[rows]` U32); unbound uses the lent
        /// context's default.
        lengths: read,
        /// Optional override for packed row query offsets (`[rows + 1]` U32); unbound uses the lent
        /// context's default.
        offsets: read,
        /// Optional override for each row's query count (`[rows]` U32); unbound uses the lent
        /// context's default.
        queries: read,
        /// Optional override for each token's cache write slot (`[tokens]` U32); unbound uses the
        /// lent context's default. The base writes a stated slot only where it is the slot the
        /// token's row's table gives the token's position (`lengths`, `offsets`, `queries`), in a
        /// block the step may write; any other writes nothing.
        slots: read,
        /// Step span override (`0` packed/prefill, `>= 1` strided decode/verify, [`DEFAULT_SPAN`]
        /// for the lent context's default).
        span: integer,
        /// The keys each query sees, its own included: `[p − window + 1, p]` for a query at
        /// position `p`; `0` for every key up to `p`.
        window: integer,
    }
}

operator! {
    /// Attends pre-staged `query` tokens over keys and values already written into `present` (for
    /// example by [`RopeKvStage`]). When `unstage` is true, verification outputs are un-staged back
    /// into dense token order; when false, outputs remain in the kernel's native staged layout for a
    /// fused consumer such as [`GatedScatter`].
    StagedAttention, StagedAttentionArgs = "staged_attention" {
        query: req,
        past: req,
        present: write,
        layer: integer,
        scale: float,
        max_kv_len: integer,
        out: write,
        lengths: read,
        offsets: read,
        queries: read,
        slots: read,
        span: integer,
        /// Keys each query sees, its own included (`0` for every earlier key).
        window: integer,
        /// Whether to un-stage verification outputs into dense token order (`true`) or leave them
        /// right-aligned in the kernel's staged layout (`false`).
        unstage: flag,
    }
}

operator! {
    /// Fused Q/K RMSNorm + optional RoPE (split-half or adjacent-pair) + paged KV cache write +
    /// query staging for paged attention. Unbound `cos`/`sin` select normalization without rotation.
    RopeKvStage, RopeKvStageArgs = "rope_kv_stage" {
        /// `[tokens, q_heads, head_dim]` queries to normalize, rotate and stage; unbound writes `key`
        /// and `value` into the cache alone (`Attention::write`).
        query: read,
        key: req,
        value: req,
        /// `[head_dim]` query RMSNorm weight; unbound when `query` is unbound.
        query_weight: read,
        key_weight: req,
        cos: read,
        sin: read,
        eps: float,
        centred: flag,
        /// Adjacent-pair (`true`) or split-half (`false`) rotation when `cos`/`sin` are bound.
        interleaved: flag,
        past: req,
        present: write,
        layer: integer,
        /// Optional override for each row's visible KV length (`[rows]` U32), as
        /// [`PagedAttentionArgs::lengths`]: with `offsets` and `queries`, what places each token at
        /// its row's position, the position whose slot of the row's table a stated slot must be.
        lengths: read,
        /// Optional override for packed row query offsets (`[rows + 1]` U32).
        offsets: read,
        queries: read,
        /// Optional override for each token's cache write slot (`[tokens]` U32); the base writes a
        /// stated slot only where it is the token's own in a block the step may write.
        slots: read,
        span: integer,
        /// `[tokens, q_heads, head_dim]` staged query output; `None` when `query` is unbound.
        out: opt_output,
    }
}

operator! {
    /// Fused multi-layer key RMSNorm + optional RoPE (split-half or adjacent-pair) + paged KV cache
    /// write from one stacked `[tokens, layers * 2 * kv_heads, head_dim]` projection (`[K_0, V_0,
    /// K_1, V_1, ...]`) and `[layers, head_dim]` key RMSNorm weights. Unbound `cos`/`sin` select
    /// normalization without rotation.
    RopeKvWrite, RopeKvWriteArgs = "rope_kv_write" {
        /// `[tokens, layers * 2 * kv_heads, head_dim]` stacked per-layer keys and values.
        kv: req,
        /// `[layers, head_dim]` key RMSNorm gain per layer.
        key_weights: req,
        cos: read,
        sin: read,
        eps: float,
        centred: flag,
        /// Adjacent-pair (`true`) or split-half (`false`) rotation when `cos`/`sin` are bound.
        interleaved: flag,
        past: req,
        present: write,
        first_layer: integer,
        layers: integer,
        kv_heads: integer,
    }
}

operator! {
    /// Fused attention output un-staging (matching [`RopeKvStage`]) + sigmoid gating `attended * sigmoid(gate)`.
    GatedScatter, GatedScatterArgs = "gated_scatter" {
        attended: req,
        gate: req,
        past: req,
        present: write,
        layer: integer,
        queries: read,
        span: integer,
        out: write,
    }
}

operator! {
    /// Computes each TP rank's local `(max_val_f32_bits, min_global_idx)` over `[rows, shard]`
    /// logits in BF16/FP16/FP32 and writes `[rows, 2]` I32 for distributed greedy argmax.
    LocalArgmax, LocalArgmaxArgs = "local_argmax" {
        local_logits: read,
        out_best: write,
        valid_cols: integer,
        rank_base: integer,
    }
}

operator! {
    /// Reduces rank-major `[ranks, rows, 2]` I32 local `(max_val, global_idx)` pairs into
    /// `[rows]` U32 global argmax token IDs.
    ReduceArgmax, ReduceArgmaxArgs = "reduce_argmax" {
        all_best: read,
        out_tok: write,
        ranks: integer,
        vocab: integer,
    }
}

operator! {
    /// Computes global greedy argmax over TP-sharded `[rows, shard]` logits across `axis` in one
    /// fused NVSwitch `multimem` launch (falling back to `local_argmax` + `all_gather` +
    /// `reduce_argmax`), writing `[rows]` U32 global token IDs.
    AllReduceArgmax, AllReduceArgmaxArgs = "all_reduce_argmax" {
        axis: integer,
        local_logits: read,
        out_tok: write,
        valid_cols: integer,
        rank_base: integer,
        ranks: integer,
        vocab: integer,
    }
}

operator! {
    /// Fused BF16 vocabulary-parallel `lm_head` projection + greedy argmax across `axis` in one
    /// PDL launch without materializing `[rows, shard]` logits in HBM, writing `[rows]` U32
    /// global token IDs.
    LmHeadArgmax, LmHeadArgmaxArgs = "lm_head_argmax" {
        axis: integer,
        hidden: read,
        weight: read,
        out_tok: write,
        valid_cols: integer,
        rank_base: integer,
        ranks: integer,
        vocab: integer,
    }
}

operator! {
    /// Unpads vocabulary shards into FP32 `[rows, vocabulary]` logits.
    VocabUnpad, VocabUnpadArgs = "vocab_unpad" {
        projected: req,
        vocabulary: integer,
        ranks: integer,
        out: write,
    }
}

operator! {
    /// `out = x` with its elements in row-major contiguous order.
    Contiguous, ContiguousArgs = "contiguous" {
        x: req,
        out: output,
    }
}

/// The activations [`ActAndMul`] and [`super::FusedMoe`] apply.
pub mod activation {
    pub const SILU: usize = 0;
    pub const GELU: usize = 1;
    pub const GELU_TANH: usize = 2;
    pub const SIGMOID: usize = 3;
    /// `relu(x)²`, a non-gated activation: the expert's first product has no gate rows and
    /// the activation applies to its one product (`up`) alone.
    pub const RELU2: usize = 4;

    /// Whether `activation` gates a second product (`act(gate) · up`) rather than applying to
    /// one product alone.
    pub const fn gated(activation: usize) -> bool {
        activation != RELU2
    }
}

operator! {
    /// `out = activation(gate) · value`.
    ActAndMul, ActAndMulArgs = "act_and_mul" {
        gate: req,
        value: read,
        activation: integer,
        stepwise: integer,
        out: output,
    }
}

operator! {
    /// `out = rms_norm(x) · weight · act(gate)` per row.
    GatedRmsNorm, GatedRmsNormArgs = "gated_rms_norm" {
        x: req,
        gate: req,
        weight: req,
        eps: float,
        sigmoid: flag,
        out: write,
    }
}

operator! {
    /// Fused ungated activation followed by a dense linear projection:
    /// `out = activation(input) · weight` when `transposed` (`weight` is `[K, N]`), or
    /// `out = activation(input) · weightᵀ` otherwise (`weight` is `[N, K]`).
    ActLinear, ActLinearArgs = "act_linear" {
        input: req,
        weight: req,
        activation: integer,
        transposed: flag,
        out: write,
    }
}
