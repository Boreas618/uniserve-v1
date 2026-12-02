//! Core numerical operators for transformer and causal-LM layers.

use evoserve::checkpoint::{Layout, Rows, Tiles};
use evoserve::kernel::{Arg, Op, listed};
use evoserve::tensor::Tensor;

/// Declares an operator whose arguments are named fields of one kind each: `read` (`&Tensor`),
/// `write` (`&mut Tensor`), `output` (an unbound `&mut Tensor` the kernel binds), `float` (`f32`),
/// and `integer` (`usize`).
macro_rules! operator {
    (
        $(#[$meta:meta])*
        $op:ident, $args:ident = $name:literal {
            $($(#[$field_meta:meta])* $field:ident: $kind:ident),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $op;

        #[doc = concat!("The arguments of [`", stringify!($op), "`].")]
        pub struct $args<'a> {
            $($(#[$field_meta])* pub $field: operator!(@type 'a, $kind),)*
        }

        impl evoserve::kernel::Op for $op {
            const NAME: &'static str = $name;
            type Args<'a> = $args<'a>;

            fn arguments<'a>(arguments: &'a mut $args<'_>) -> Vec<evoserve::kernel::Arg<'a>> {
                vec![$(operator!(@arg $kind, arguments.$field)),*]
            }

            fn from_arguments<'a>(
                arguments: Vec<evoserve::kernel::Arg<'a>>,
            ) -> evoserve::Result<$args<'a>> {
                let [$($field),*] = evoserve::kernel::listed(Self::NAME, arguments)?;
                Ok($args {
                    $($field: operator!(@from $kind, $field),)*
                })
            }
        }
    };

    (@type $lifetime:lifetime, read) => { &$lifetime evoserve::tensor::Tensor };
    (@type $lifetime:lifetime, write) => { &$lifetime mut evoserve::tensor::Tensor };
    (@type $lifetime:lifetime, output) => { &$lifetime mut evoserve::tensor::Tensor };
    (@type $lifetime:lifetime, float) => { f32 };
    (@type $lifetime:lifetime, integer) => { usize };

    // A read may be unbound (a field the base lends none of, such as an absent bias): it crosses
    // an instance boundary as no handle and is read back as unbound.
    (@arg read, $value:expr) => { evoserve::kernel::Arg::read_bound($value) };
    (@arg write, $value:expr) => { evoserve::kernel::Arg::Write(&mut *$value) };
    (@arg output, $value:expr) => { evoserve::kernel::Arg::Output(&mut *$value) };
    (@arg float, $value:expr) => { evoserve::kernel::Arg::from($value) };
    (@arg integer, $value:expr) => { evoserve::kernel::Arg::from($value) };

    (@from read, $value:ident) => { $value.bound()? };
    (@from write, $value:ident) => { $value.write()? };
    (@from output, $value:ident) => { $value.output()? };
    (@from float, $value:ident) => { $value.float()? };
    (@from integer, $value:ident) => { $value.integer()? };
}

/// `into = x + into`.
pub struct Add;

pub struct AddArgs<'a> {
    pub x: &'a Tensor,
    pub into: &'a mut Tensor,
}

impl Op for Add {
    const NAME: &'static str = "scaled_add";
    type Args<'a> = AddArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AddArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::Read(arguments.x), Arg::Write(arguments.into)]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<AddArgs<'a>> {
        let [x, into] = listed(Self::NAME, arguments)?;
        Ok(AddArgs {
            x: x.read()?,
            into: into.write()?,
        })
    }
}

/// `out = [left, right]` along the last axis.
pub struct Cat;

pub struct CatArgs<'a> {
    pub left: &'a Tensor,
    pub right: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for Cat {
    const NAME: &'static str = "cat";
    type Args<'a> = CatArgs<'a>;

    fn arguments<'a>(arguments: &'a mut CatArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.left),
            Arg::Read(arguments.right),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<CatArgs<'a>> {
        let [left, right, out] = listed(Self::NAME, arguments)?;
        Ok(CatArgs {
            left: left.read()?,
            right: right.read()?,
            out: out.write()?,
        })
    }
}

/// `out[i] = table[ids[i] - first]`, and zeros for an id outside the table's rows.
pub struct Embedding;

pub struct EmbeddingArgs<'a> {
    pub ids: &'a Tensor,
    pub table: &'a Tensor,
    /// The vocabulary id of the table's first row.
    pub first: usize,
    pub out: &'a mut Tensor,
}

impl Op for Embedding {
    const NAME: &'static str = "embedding";
    type Args<'a> = EmbeddingArgs<'a>;

    fn arguments<'a>(arguments: &'a mut EmbeddingArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.ids),
            Arg::Read(arguments.table),
            Arg::from(arguments.first),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<EmbeddingArgs<'a>> {
        let [ids, table, first, out] = listed(Self::NAME, arguments)?;
        Ok(EmbeddingArgs {
            ids: ids.read()?,
            table: table.read()?,
            first: first.integer()?,
            out: out.write()?,
        })
    }
}

/// Vocabulary-parallel embedding lookup across `axis`: each rank holds rows
/// `[first, first + table.len())` of a `vocab`-row table and outputs `[ids.len(), table.width()]`
/// in `out.dtype()` (bit-exact with local lookup + optional cast + all-reduce).
pub struct VocabEmbedding;

pub struct VocabEmbeddingArgs<'a> {
    pub axis: usize,
    pub ids: &'a Tensor,
    pub table: &'a Tensor,
    pub first: usize,
    pub vocab: usize,
    pub out: &'a mut Tensor,
}

impl Op for VocabEmbedding {
    const NAME: &'static str = "vocab_embedding";
    type Args<'a> = VocabEmbeddingArgs<'a>;

    fn arguments<'a>(arguments: &'a mut VocabEmbeddingArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::from(arguments.axis),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.table),
            Arg::from(arguments.first),
            Arg::from(arguments.vocab),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<VocabEmbeddingArgs<'a>> {
        let [axis, ids, table, first, vocab, out] = listed(Self::NAME, arguments)?;
        Ok(VocabEmbeddingArgs {
            axis: axis.integer()?,
            ids: ids.read()?,
            table: table.read()?,
            first: first.integer()?,
            vocab: vocab.integer()?,
            out: out.write()?,
        })
    }
}

pub use evoserve::primitives::{Gemm, GemmArgs, WeightOrder};

/// Block-scaled MXFP8 dense product: `out[:, g] = (codes[:, g] · a_scale) · (weight[g] ·
/// w_scale[g])ᵀ` over `groups` channel groups, E4M3 codes with UE8M0 scales of 32 elements.
///
/// `w_scale` is either the weight's scales as the checkpoint states them, `[groups · n / b, k /
/// 32]` for one scale row per `b` weight rows (`b` 1 or 32), which the product arranges into its
/// tensor cores' layout on every call, or that arrangement itself, made once as the weight loads
/// ([`Mxfp8Gemm::WEIGHT_SCALES`] of `[groups, n / 32, k / 32]`, viewed 1D): then the product
/// launches nothing for them.
pub struct Mxfp8Gemm;

impl Mxfp8Gemm {
    /// The layout the product reads a weight's 32x32 block scales in without arranging them per
    /// call: one row per weight row, in the 128x4 scale atom.
    pub const WEIGHT_SCALES: Layout = Layout::new(Rows::Expanded { block: 32 }, Tiles::Swizzled);
}

pub struct Mxfp8GemmArgs<'a> {
    pub codes: &'a Tensor,
    pub a_scale: &'a Tensor,
    pub weight: &'a Tensor,
    pub w_scale: &'a Tensor,
    pub groups: usize,
    pub out: &'a mut Tensor,
}

impl Op for Mxfp8Gemm {
    const NAME: &'static str = "mxfp8_gemm";
    type Args<'a> = Mxfp8GemmArgs<'a>;

    fn key(arguments: &Mxfp8GemmArgs<'_>) -> String {
        arguments.out.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut Mxfp8GemmArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.codes),
            Arg::Read(arguments.a_scale),
            Arg::Read(arguments.weight),
            Arg::Read(arguments.w_scale),
            Arg::from(arguments.groups),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<Mxfp8GemmArgs<'a>> {
        let [codes, a_scale, weight, w_scale, groups, out] = listed(Self::NAME, arguments)?;
        Ok(Mxfp8GemmArgs {
            codes: codes.read()?,
            a_scale: a_scale.read()?,
            weight: weight.read()?,
            w_scale: w_scale.read()?,
            groups: groups.integer()?,
            out: out.write()?,
        })
    }
}

/// `out[i] = x[indices[i]]` along the first axis.
pub struct IndexSelect;

pub struct IndexSelectArgs<'a> {
    pub x: &'a Tensor,
    pub indices: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for IndexSelect {
    const NAME: &'static str = "index_select";
    type Args<'a> = IndexSelectArgs<'a>;

    fn arguments<'a>(arguments: &'a mut IndexSelectArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.indices),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<IndexSelectArgs<'a>> {
        let [x, indices, out] = listed(Self::NAME, arguments)?;
        Ok(IndexSelectArgs {
            x: x.read()?,
            indices: indices.read()?,
            out: out.write()?,
        })
    }
}

/// Chooses each request's next token from its logits, under its sampling parameters and seed.
pub struct Sample;

pub struct SampleArgs<'a> {
    pub logits: &'a Tensor,
    /// Each request's temperature, top-p, top-k and seed, from its record.
    pub sampling: &'a Tensor,
    pub tokens: &'a mut Tensor,
}

impl Op for Sample {
    const NAME: &'static str = "sample";
    type Args<'a> = SampleArgs<'a>;

    fn arguments<'a>(arguments: &'a mut SampleArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.logits),
            Arg::Read(arguments.sampling),
            Arg::Write(arguments.tokens),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<SampleArgs<'a>> {
        let [logits, sampling, tokens] = listed(Self::NAME, arguments)?;
        Ok(SampleArgs {
            logits: logits.read()?,
            sampling: sampling.read()?,
            tokens: tokens.write()?,
        })
    }
}

/// Overwrites each row's logits with the distribution [`Sample`] draws that row's token from,
/// under the same sampling record the step lends (`evoserve::sampling::lent`).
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
pub struct Distribution;

pub struct DistributionArgs<'a> {
    /// `[rows, vocabulary]` F32, contiguous: read as the rows' logits, written as their
    /// distributions.
    pub logits: &'a mut Tensor,
}

impl Op for Distribution {
    const NAME: &'static str = "distribution";
    type Args<'a> = DistributionArgs<'a>;

    fn arguments<'a>(arguments: &'a mut DistributionArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::Write(arguments.logits)]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<DistributionArgs<'a>> {
        let [logits] = listed(Self::NAME, arguments)?;
        Ok(DistributionArgs {
            logits: logits.write()?,
        })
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

/// `residual = x + residual`, then `out = rms_norm(residual) · weight` (or `· (1 + weight)`).
pub struct AddRmsNorm;

pub struct AddRmsNormArgs<'a> {
    pub x: &'a Tensor,
    pub residual: &'a mut Tensor,
    pub weight: &'a Tensor,
    pub eps: f32,
    pub centred: bool,
    pub out: &'a mut Tensor,
}

impl Op for AddRmsNorm {
    const NAME: &'static str = "add_rms_norm";
    type Args<'a> = AddRmsNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AddRmsNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Write(arguments.residual),
            Arg::Read(arguments.weight),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.centred)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<AddRmsNormArgs<'a>> {
        let [x, residual, weight, eps, centred, out] = listed(Self::NAME, arguments)?;
        Ok(AddRmsNormArgs {
            x: x.read()?,
            residual: residual.write()?,
            weight: weight.read()?,
            eps: eps.float()?,
            centred: centred.integer::<u64>()? != 0,
            out: out.write()?,
        })
    }
}

/// `x = all_reduce(x)` along `axis`.
pub struct AllReduce;

pub struct AllReduceArgs<'a> {
    pub axis: usize,
    pub x: &'a mut Tensor,
}

impl Op for AllReduce {
    const NAME: &'static str = "all_reduce";
    type Args<'a> = AllReduceArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AllReduceArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::from(arguments.axis), Arg::Write(arguments.x)]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<AllReduceArgs<'a>> {
        let [axis, x] = listed(Self::NAME, arguments)?;
        Ok(AllReduceArgs {
            axis: axis.integer()?,
            x: x.write()?,
        })
    }
}

/// `residual = all_reduce(x) + residual` along `axis`, then `out = rms_norm(residual) · weight`
/// (or `· (1 + weight)`). `x`, the partial sum, is consumed: a kernel may reduce it in place or
/// leave it as it was, so its content after the call is no part of the result
/// ([`Arg::Clobber`]).
pub struct AllReduceAddRmsNorm;

pub struct AllReduceAddRmsNormArgs<'a> {
    pub axis: usize,
    pub x: &'a mut Tensor,
    pub residual: &'a mut Tensor,
    pub weight: &'a Tensor,
    pub eps: f32,
    pub centred: bool,
    pub out: &'a mut Tensor,
}

impl Op for AllReduceAddRmsNorm {
    const NAME: &'static str = "all_reduce_add_rms_norm";
    type Args<'a> = AllReduceAddRmsNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AllReduceAddRmsNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::from(arguments.axis),
            Arg::Clobber(arguments.x),
            Arg::Write(arguments.residual),
            Arg::Read(arguments.weight),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.centred)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<Arg<'a>>,
    ) -> evoserve::Result<AllReduceAddRmsNormArgs<'a>> {
        let [axis, x, residual, weight, eps, centred, out] = listed(Self::NAME, arguments)?;
        Ok(AllReduceAddRmsNormArgs {
            axis: axis.integer()?,
            x: x.clobbered()?,
            residual: residual.write()?,
            weight: weight.read()?,
            eps: eps.float()?,
            centred: centred.integer::<u64>()? != 0,
            out: out.write()?,
        })
    }
}

/// `branch = all_reduce(partial[..rows])` (and `shared = all_reduce(partial[rows..])` when
/// `shared_weight` is bound) along `axis`, fused with [`GatedResidualNorm`] over `residual` and
/// `next` (and optional strided BF16 `captured` copy of the updated `residual`). `partial` is
/// `[rows, width]` BF16 without a shared branch or `[2 * rows, width]` BF16 (`[branch; shared]`)
/// with one, and is consumed ([`Arg::Clobber`]).
pub struct AllReduceGatedResidualNorm;

pub struct AllReduceGatedResidualNormArgs<'a> {
    pub axis: usize,
    pub partial: &'a mut Tensor,
    pub shared_weight: &'a Tensor,
    pub post_weight: &'a Tensor,
    pub gate: &'a Tensor,
    pub residual: &'a mut Tensor,
    pub next_weight: &'a Tensor,
    pub eps: f32,
    pub next: &'a mut Tensor,
    /// Optional `[rows, width]` BF16 view (possibly strided along axis 0) receiving
    /// `bf16_rn(residual)` after the gated residual update.
    pub captured: Option<&'a mut Tensor>,
    /// Pre-publish mode from an immediately preceding producer kernel: `0` = publish here,
    /// `1` = Path 1 Lamport 1-shot pre-published, `2` = Path 2 BT 2-shot Stage-1 pre-published.
    pub skip_publish: usize,
}

impl Op for AllReduceGatedResidualNorm {
    const NAME: &'static str = "all_reduce_gated_residual_norm";
    type Args<'a> = AllReduceGatedResidualNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AllReduceGatedResidualNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::from(arguments.axis),
            Arg::Clobber(arguments.partial),
            Arg::read_bound(arguments.shared_weight),
            Arg::Read(arguments.post_weight),
            Arg::Read(arguments.gate),
            Arg::Write(arguments.residual),
            Arg::Read(arguments.next_weight),
            Arg::from(arguments.eps),
            Arg::Write(arguments.next),
            Arg::write_bound(arguments.captured.as_deref_mut()),
            Arg::from(arguments.skip_publish),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<Arg<'a>>,
    ) -> evoserve::Result<AllReduceGatedResidualNormArgs<'a>> {
        let [
            axis,
            partial,
            shared_weight,
            post_weight,
            gate,
            residual,
            next_weight,
            eps,
            next,
            captured,
            skip_publish,
        ] = listed(Self::NAME, arguments)?;
        Ok(AllReduceGatedResidualNormArgs {
            axis: axis.integer()?,
            partial: partial.clobbered()?,
            shared_weight: shared_weight.bound()?,
            post_weight: post_weight.read()?,
            gate: gate.read()?,
            residual: residual.write()?,
            next_weight: next_weight.read()?,
            eps: eps.float()?,
            next: next.write()?,
            captured: captured.bound_mut()?,
            skip_publish: skip_publish.integer()?,
        })
    }
}

/// Gathers each rank's `[rows, block]` column shard along `axis` into `[rows, ranks * block]`
/// and applies RMSNorm (`weight`, `eps`, `centred`) in one fused collective operation.
pub struct AllGatherRmsNorm;

pub struct AllGatherRmsNormArgs<'a> {
    pub axis: usize,
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub eps: f32,
    pub centred: bool,
    pub out: &'a mut Tensor,
}

impl Op for AllGatherRmsNorm {
    const NAME: &'static str = "all_gather_rms_norm";
    type Args<'a> = AllGatherRmsNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AllGatherRmsNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::from(arguments.axis),
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.centred)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<Arg<'a>>,
    ) -> evoserve::Result<AllGatherRmsNormArgs<'a>> {
        let [axis, x, weight, eps, centred, out] = listed(Self::NAME, arguments)?;
        Ok(AllGatherRmsNormArgs {
            axis: axis.integer()?,
            x: x.read()?,
            weight: weight.read()?,
            eps: eps.float()?,
            centred: centred.integer::<u64>()? != 0,
            out: out.write()?,
        })
    }
}

/// `out = rms_norm(x) · weight` (or `· (1 + weight)`).
pub struct RmsNorm;

pub struct RmsNormArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub eps: f32,
    pub centred: bool,
    pub out: &'a mut Tensor,
}

impl Op for RmsNorm {
    const NAME: &'static str = "rms_norm";
    type Args<'a> = RmsNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RmsNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.centred)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<RmsNormArgs<'a>> {
        let [x, weight, eps, centred, out] = listed(Self::NAME, arguments)?;
        Ok(RmsNormArgs {
            x: x.read()?,
            weight: weight.read()?,
            eps: eps.float()?,
            centred: centred.integer::<u64>()? != 0,
            out: out.write()?,
        })
    }
}

/// `out = silu(gate) · up`.
pub struct SiluAndMul;

pub struct SiluAndMulArgs<'a> {
    pub gate: &'a Tensor,
    pub up: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for SiluAndMul {
    const NAME: &'static str = "silu_and_mul";
    type Args<'a> = SiluAndMulArgs<'a>;

    fn arguments<'a>(arguments: &'a mut SiluAndMulArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.gate),
            Arg::Read(arguments.up),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<SiluAndMulArgs<'a>> {
        let [gate, up, out] = listed(Self::NAME, arguments)?;
        Ok(SiluAndMulArgs {
            gate: gate.read()?,
            up: up.read()?,
            out: out.write()?,
        })
    }
}

/// Inverse frequencies of a rotary embedding over `dim` channels of base `theta`, FP32 `[dim / 2]`.
pub struct InvFreq;

pub struct InvFreqArgs<'a> {
    pub theta: f32,
    pub dim: usize,
    pub out: &'a mut Tensor,
}

impl Op for InvFreq {
    const NAME: &'static str = "inv_freq";
    type Args<'a> = InvFreqArgs<'a>;

    fn arguments<'a>(arguments: &'a mut InvFreqArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::from(arguments.theta),
            Arg::from(arguments.dim),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<InvFreqArgs<'a>> {
        let [theta, dim, out] = listed(Self::NAME, arguments)?;
        Ok(InvFreqArgs {
            theta: theta.float()?,
            dim: dim.integer()?,
            out: out.output()?,
        })
    }
}

/// Rotation factor tables of a batch's positions: `cos` and `sin`, FP32 `[tokens, dim / 2]`.
pub struct Rotary;

pub struct RotaryArgs<'a> {
    pub positions: &'a Tensor,
    pub inv_freq: &'a Tensor,
    pub cos: &'a mut Tensor,
    pub sin: &'a mut Tensor,
}

impl Op for Rotary {
    const NAME: &'static str = "rotary";
    type Args<'a> = RotaryArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RotaryArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.positions),
            Arg::Read(arguments.inv_freq),
            Arg::Write(arguments.cos),
            Arg::Write(arguments.sin),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<RotaryArgs<'a>> {
        let [positions, inv_freq, cos, sin] = listed(Self::NAME, arguments)?;
        Ok(RotaryArgs {
            positions: positions.read()?,
            inv_freq: inv_freq.read()?,
            cos: cos.write()?,
            sin: sin.write()?,
        })
    }
}

/// Each head of `query` and `key`, `[tokens, heads, head_dim]`, RMS-normalized over the whole
/// head with one `[head_dim]` weight per side, then rotated in place by the token's rotary
/// factors: the leading `2 · cos.width()` channels of every head turn.
pub struct QkNormRope;

pub struct QkNormRopeArgs<'a> {
    /// `[tokens, q_heads, head_dim]` queries to normalize and rotate in place; `None` normalizes
    /// and rotates `key` alone.
    pub query: Option<&'a mut Tensor>,
    pub key: &'a mut Tensor,
    /// `[head_dim]` query RMSNorm weight; unbound when `query` is `None`.
    pub query_weight: &'a Tensor,
    pub key_weight: &'a Tensor,
    /// `[tokens, pairs]` cosine factors, one per turned channel pair; unbound for a layer with
    /// no position encoding (NoPE), whose heads are normalized and not rotated. Bound exactly
    /// when `sin` is.
    pub cos: &'a Tensor,
    /// `[tokens, pairs]` sine factors; unbound exactly when `cos` is.
    pub sin: &'a Tensor,
    pub eps: f32,
    pub centred: bool,
    /// Which channels turn together: adjacent pairs `(2i, 2i + 1)` when set (GPT-J's layout,
    /// Hugging Face's `is_neox_style=False`), split halves `(i, i + pairs)` otherwise
    /// (GPT-NeoX's). A call without factors turns none, whatever this states.
    pub interleaved: bool,
}

impl Op for QkNormRope {
    const NAME: &'static str = "qk_norm_rope";
    type Args<'a> = QkNormRopeArgs<'a>;

    fn arguments<'a>(arguments: &'a mut QkNormRopeArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::write_bound(arguments.query.as_deref_mut()),
            Arg::Write(arguments.key),
            Arg::read_bound(arguments.query_weight),
            Arg::Read(arguments.key_weight),
            Arg::read_bound(arguments.cos),
            Arg::read_bound(arguments.sin),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.centred)),
            Arg::from(usize::from(arguments.interleaved)),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<QkNormRopeArgs<'a>> {
        let [
            query,
            key,
            query_weight,
            key_weight,
            cos,
            sin,
            eps,
            centred,
            interleaved,
        ] = listed(Self::NAME, arguments)?;
        Ok(QkNormRopeArgs {
            query: query.bound_mut()?,
            key: key.write()?,
            query_weight: query_weight.bound()?,
            key_weight: key_weight.read()?,
            cos: cos.bound()?,
            sin: sin.bound()?,
            eps: eps.float()?,
            centred: centred.integer::<u64>()? != 0,
            interleaved: interleaved.integer::<u64>()? != 0,
        })
    }
}

/// Sentinel [`PagedAttentionArgs::span`] requesting the lent context's own step span.
pub const DEFAULT_SPAN: usize = i32::MAX as usize;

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
pub struct PagedAttention;

pub struct PagedAttentionArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub scale: f32,
    pub max_kv_len: usize,
    pub out: &'a mut Tensor,
    /// Optional override for each row's visible KV length (`[rows]` U32); unbound uses the lent
    /// context's default.
    pub lengths: &'a Tensor,
    /// Optional override for packed row query offsets (`[rows + 1]` U32); unbound uses the lent
    /// context's default.
    pub offsets: &'a Tensor,
    /// Optional override for each row's query count (`[rows]` U32); unbound uses the lent
    /// context's default.
    pub queries: &'a Tensor,
    /// Optional override for each token's cache write slot (`[tokens]` U32); unbound uses the
    /// lent context's default. The base writes a stated slot only where it is the slot the
    /// token's row's table gives the token's position (`lengths`, `offsets`, `queries`), in a
    /// block the step may write; any other writes nothing.
    pub slots: &'a Tensor,
    /// Step span override (`0` packed/prefill, `>= 1` strided decode/verify, [`DEFAULT_SPAN`]
    /// for the lent context's default).
    pub span: usize,
    /// The keys each query sees, its own included: `[p − window + 1, p]` for a query at
    /// position `p`; `0` for every key up to `p`.
    pub window: usize,
}

impl Op for PagedAttention {
    const NAME: &'static str = "paged_attention";
    type Args<'a> = PagedAttentionArgs<'a>;

    fn arguments<'a>(arguments: &'a mut PagedAttentionArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.query),
            Arg::Read(arguments.key),
            Arg::Read(arguments.value),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::from(arguments.scale),
            Arg::from(arguments.max_kv_len),
            Arg::Write(arguments.out),
            Arg::read_bound(arguments.lengths),
            Arg::read_bound(arguments.offsets),
            Arg::read_bound(arguments.queries),
            Arg::read_bound(arguments.slots),
            Arg::from(arguments.span),
            Arg::from(arguments.window),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<PagedAttentionArgs<'a>> {
        let [
            query,
            key,
            value,
            past,
            present,
            layer,
            scale,
            max_kv_len,
            out,
            lengths,
            offsets,
            queries,
            slots,
            span,
            window,
        ] = listed(Self::NAME, arguments)?;
        Ok(PagedAttentionArgs {
            query: query.read()?,
            key: key.read()?,
            value: value.read()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            scale: scale.float()?,
            max_kv_len: max_kv_len.integer()?,
            out: out.write()?,
            lengths: lengths.bound()?,
            offsets: offsets.bound()?,
            queries: queries.bound()?,
            slots: slots.bound()?,
            span: span.integer()?,
            window: window.integer()?,
        })
    }
}

/// Attends pre-staged `query` tokens over keys and values already written into `present` (for
/// example by [`RopeKvStage`]). When `unstage` is true, verification outputs are un-staged back
/// into dense token order; when false, outputs remain in the kernel's native staged layout for a
/// fused consumer such as [`GatedScatter`].
pub struct StagedAttention;

pub struct StagedAttentionArgs<'a> {
    pub query: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub scale: f32,
    pub max_kv_len: usize,
    pub out: &'a mut Tensor,
    pub lengths: &'a Tensor,
    pub offsets: &'a Tensor,
    pub queries: &'a Tensor,
    pub slots: &'a Tensor,
    pub span: usize,
    /// Keys each query sees, its own included (`0` for every earlier key).
    pub window: usize,
    /// Whether to un-stage verification outputs into dense token order (`true`) or leave them
    /// right-aligned in the kernel's staged layout (`false`).
    pub unstage: bool,
}

impl Op for StagedAttention {
    const NAME: &'static str = "staged_attention";
    type Args<'a> = StagedAttentionArgs<'a>;

    fn arguments<'a>(arguments: &'a mut StagedAttentionArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.query),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::from(arguments.scale),
            Arg::from(arguments.max_kv_len),
            Arg::Write(arguments.out),
            Arg::read_bound(arguments.lengths),
            Arg::read_bound(arguments.offsets),
            Arg::read_bound(arguments.queries),
            Arg::read_bound(arguments.slots),
            Arg::from(arguments.span),
            Arg::from(arguments.window),
            Arg::from(usize::from(arguments.unstage)),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<StagedAttentionArgs<'a>> {
        let [
            query,
            past,
            present,
            layer,
            scale,
            max_kv_len,
            out,
            lengths,
            offsets,
            queries,
            slots,
            span,
            window,
            unstage,
        ] = listed(Self::NAME, arguments)?;
        Ok(StagedAttentionArgs {
            query: query.read()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            scale: scale.float()?,
            max_kv_len: max_kv_len.integer()?,
            out: out.write()?,
            lengths: lengths.bound()?,
            offsets: offsets.bound()?,
            queries: queries.bound()?,
            slots: slots.bound()?,
            span: span.integer()?,
            window: window.integer()?,
            unstage: unstage.integer::<u64>()? != 0,
        })
    }
}

/// Fused Q/K RMSNorm + optional RoPE (split-half or adjacent-pair) + paged KV cache write +
/// query staging for paged attention. Unbound `cos`/`sin` select normalization without rotation.
pub struct RopeKvStage;

pub struct RopeKvStageArgs<'a> {
    /// `[tokens, q_heads, head_dim]` queries to normalize, rotate and stage; unbound writes `key`
    /// and `value` into the cache alone (`Attention::write`).
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    /// `[head_dim]` query RMSNorm weight; unbound when `query` is unbound.
    pub query_weight: &'a Tensor,
    pub key_weight: &'a Tensor,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub eps: f32,
    pub centred: bool,
    /// Adjacent-pair (`true`) or split-half (`false`) rotation when `cos`/`sin` are bound.
    pub interleaved: bool,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    /// Optional override for each row's visible KV length (`[rows]` U32), as
    /// [`PagedAttentionArgs::lengths`]: with `offsets` and `queries`, what places each token at
    /// its row's position, the position whose slot of the row's table a stated slot must be.
    pub lengths: &'a Tensor,
    /// Optional override for packed row query offsets (`[rows + 1]` U32).
    pub offsets: &'a Tensor,
    pub queries: &'a Tensor,
    /// Optional override for each token's cache write slot (`[tokens]` U32); the base writes a
    /// stated slot only where it is the token's own in a block the step may write.
    pub slots: &'a Tensor,
    pub span: usize,
    /// `[tokens, q_heads, head_dim]` staged query output; `None` when `query` is unbound.
    pub out: Option<&'a mut Tensor>,
}

impl Op for RopeKvStage {
    const NAME: &'static str = "rope_kv_stage";
    type Args<'a> = RopeKvStageArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RopeKvStageArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::read_bound(arguments.query),
            Arg::Read(arguments.key),
            Arg::Read(arguments.value),
            Arg::read_bound(arguments.query_weight),
            Arg::Read(arguments.key_weight),
            Arg::read_bound(arguments.cos),
            Arg::read_bound(arguments.sin),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.centred)),
            Arg::from(usize::from(arguments.interleaved)),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::read_bound(arguments.lengths),
            Arg::read_bound(arguments.offsets),
            Arg::read_bound(arguments.queries),
            Arg::read_bound(arguments.slots),
            Arg::from(arguments.span),
            match arguments.out.as_deref_mut() {
                Some(out) if out.is_bound() => Arg::Write(out),
                Some(out) => Arg::Output(out),
                None => Arg::Integer(0),
            },
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<RopeKvStageArgs<'a>> {
        let [
            query,
            key,
            value,
            query_weight,
            key_weight,
            cos,
            sin,
            eps,
            centred,
            interleaved,
            past,
            present,
            layer,
            lengths,
            offsets,
            queries,
            slots,
            span,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(RopeKvStageArgs {
            query: query.bound()?,
            key: key.read()?,
            value: value.read()?,
            query_weight: query_weight.bound()?,
            key_weight: key_weight.read()?,
            cos: cos.bound()?,
            sin: sin.bound()?,
            eps: eps.float()?,
            centred: centred.integer::<u64>()? != 0,
            interleaved: interleaved.integer::<u64>()? != 0,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            lengths: lengths.bound()?,
            offsets: offsets.bound()?,
            queries: queries.bound()?,
            slots: slots.bound()?,
            span: span.integer()?,
            out: match out {
                Arg::Integer(0) => None,
                Arg::Write(tensor) | Arg::Output(tensor) => Some(tensor),
                other => {
                    return Err(evoserve::Error::new(format!(
                        "{}: expected out tensor or 0, got {other:?}",
                        Self::NAME
                    )));
                }
            },
        })
    }
}

/// Fused multi-layer key RMSNorm + optional RoPE (split-half or adjacent-pair) + paged KV cache
/// write from one stacked `[tokens, layers * 2 * kv_heads, head_dim]` projection (`[K_0, V_0,
/// K_1, V_1, ...]`) and `[layers, head_dim]` key RMSNorm weights. Unbound `cos`/`sin` select
/// normalization without rotation.
pub struct RopeKvWrite;

pub struct RopeKvWriteArgs<'a> {
    /// `[tokens, layers * 2 * kv_heads, head_dim]` stacked per-layer keys and values.
    pub kv: &'a Tensor,
    /// `[layers, head_dim]` key RMSNorm gain per layer.
    pub key_weights: &'a Tensor,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub eps: f32,
    pub centred: bool,
    /// Adjacent-pair (`true`) or split-half (`false`) rotation when `cos`/`sin` are bound.
    pub interleaved: bool,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub first_layer: usize,
    pub layers: usize,
    pub kv_heads: usize,
}

impl Op for RopeKvWrite {
    const NAME: &'static str = "rope_kv_write";
    type Args<'a> = RopeKvWriteArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RopeKvWriteArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.kv),
            Arg::Read(arguments.key_weights),
            Arg::read_bound(arguments.cos),
            Arg::read_bound(arguments.sin),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.centred)),
            Arg::from(usize::from(arguments.interleaved)),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.first_layer),
            Arg::from(arguments.layers),
            Arg::from(arguments.kv_heads),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<RopeKvWriteArgs<'a>> {
        let [
            kv,
            key_weights,
            cos,
            sin,
            eps,
            centred,
            interleaved,
            past,
            present,
            first_layer,
            layers,
            kv_heads,
        ] = listed(Self::NAME, arguments)?;
        Ok(RopeKvWriteArgs {
            kv: kv.read()?,
            key_weights: key_weights.read()?,
            cos: cos.bound()?,
            sin: sin.bound()?,
            eps: eps.float()?,
            centred: centred.integer::<u64>()? != 0,
            interleaved: interleaved.integer::<u64>()? != 0,
            past: past.read()?,
            present: present.write()?,
            first_layer: first_layer.integer()?,
            layers: layers.integer()?,
            kv_heads: kv_heads.integer()?,
        })
    }
}

/// Fused attention output un-staging (matching [`RopeKvStage`]) + sigmoid gating `attended * sigmoid(gate)`.
pub struct GatedScatter;

pub struct GatedScatterArgs<'a> {
    pub attended: &'a Tensor,
    pub gate: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub queries: &'a Tensor,
    pub span: usize,
    pub out: &'a mut Tensor,
}

impl Op for GatedScatter {
    const NAME: &'static str = "gated_scatter";
    type Args<'a> = GatedScatterArgs<'a>;

    fn arguments<'a>(arguments: &'a mut GatedScatterArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.attended),
            Arg::Read(arguments.gate),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::read_bound(arguments.queries),
            Arg::from(arguments.span),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<GatedScatterArgs<'a>> {
        let [attended, gate, past, present, layer, queries, span, out] =
            listed(Self::NAME, arguments)?;
        Ok(GatedScatterArgs {
            attended: attended.read()?,
            gate: gate.read()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            queries: queries.bound()?,
            span: span.integer()?,
            out: out.write()?,
        })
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

/// Unpads vocabulary shards into FP32 `[rows, vocabulary]` logits.
pub struct VocabUnpad;

pub struct VocabUnpadArgs<'a> {
    pub projected: &'a Tensor,
    pub vocabulary: usize,
    pub ranks: usize,
    pub out: &'a mut Tensor,
}

impl Op for VocabUnpad {
    const NAME: &'static str = "vocab_unpad";
    type Args<'a> = VocabUnpadArgs<'a>;

    fn arguments<'a>(arguments: &'a mut VocabUnpadArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.projected),
            Arg::from(arguments.vocabulary),
            Arg::from(arguments.ranks),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<VocabUnpadArgs<'a>> {
        let [projected, vocabulary, ranks, out] = listed(Self::NAME, arguments)?;
        Ok(VocabUnpadArgs {
            projected: projected.read()?,
            vocabulary: vocabulary.integer()?,
            ranks: ranks.integer()?,
            out: out.write()?,
        })
    }
}

/// `out = x` with its elements in row-major contiguous order.
pub struct Contiguous;

pub struct ContiguousArgs<'a> {
    pub x: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for Contiguous {
    const NAME: &'static str = "contiguous";
    type Args<'a> = ContiguousArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ContiguousArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::Read(arguments.x), Arg::Output(arguments.out)]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<ContiguousArgs<'a>> {
        let [x, out] = listed(Self::NAME, arguments)?;
        Ok(ContiguousArgs {
            x: x.read()?,
            out: out.output()?,
        })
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

/// `out = activation(gate) · value`.
pub struct ActAndMul;

pub struct ActAndMulArgs<'a> {
    pub gate: &'a Tensor,
    pub value: &'a Tensor,
    pub activation: usize,
    pub stepwise: usize,
    pub out: &'a mut Tensor,
}

impl Op for ActAndMul {
    const NAME: &'static str = "act_and_mul";
    type Args<'a> = ActAndMulArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ActAndMulArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.gate),
            Arg::read_bound(arguments.value),
            Arg::from(arguments.activation),
            Arg::from(arguments.stepwise),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<ActAndMulArgs<'a>> {
        let [gate, value, activation, stepwise, out] = listed(Self::NAME, arguments)?;
        Ok(ActAndMulArgs {
            gate: gate.read()?,
            value: value.bound()?,
            activation: activation.integer()?,
            stepwise: stepwise.integer()?,
            out: out.output()?,
        })
    }
}

/// `out = rms_norm(x) · weight · act(gate)` per row.
pub struct GatedRmsNorm;

pub struct GatedRmsNormArgs<'a> {
    pub x: &'a Tensor,
    pub gate: &'a Tensor,
    pub weight: &'a Tensor,
    pub eps: f32,
    pub sigmoid: bool,
    pub out: &'a mut Tensor,
}

impl Op for GatedRmsNorm {
    const NAME: &'static str = "gated_rms_norm";
    type Args<'a> = GatedRmsNormArgs<'a>;

    fn arguments<'a>(arguments: &'a mut GatedRmsNormArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.gate),
            Arg::Read(arguments.weight),
            Arg::from(arguments.eps),
            Arg::from(usize::from(arguments.sigmoid)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<GatedRmsNormArgs<'a>> {
        let [x, gate, weight, eps, sigmoid, out] = listed(Self::NAME, arguments)?;
        Ok(GatedRmsNormArgs {
            x: x.read()?,
            gate: gate.read()?,
            weight: weight.read()?,
            eps: eps.float()?,
            sigmoid: sigmoid.integer::<u64>()? != 0,
            out: out.write()?,
        })
    }
}

/// Fused ungated activation followed by a dense linear projection:
/// `out = activation(input) · weight` when `transposed` (`weight` is `[K, N]`), or
/// `out = activation(input) · weightᵀ` otherwise (`weight` is `[N, K]`).
pub struct ActLinear;

pub struct ActLinearArgs<'a> {
    pub input: &'a Tensor,
    pub weight: &'a Tensor,
    pub activation: usize,
    pub transposed: bool,
    pub out: &'a mut Tensor,
}

impl Op for ActLinear {
    const NAME: &'static str = "act_linear";
    type Args<'a> = ActLinearArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ActLinearArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.input),
            Arg::Read(arguments.weight),
            Arg::from(arguments.activation),
            Arg::from(usize::from(arguments.transposed)),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<ActLinearArgs<'a>> {
        let [input, weight, activation, transposed, out] = listed(Self::NAME, arguments)?;
        Ok(ActLinearArgs {
            input: input.read()?,
            weight: weight.read()?,
            activation: activation.integer()?,
            transposed: transposed.integer::<u64>()? != 0,
            out: out.write()?,
        })
    }
}
