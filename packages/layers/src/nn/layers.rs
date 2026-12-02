//! Core neural network layers with explicit weight shape declarations.

use evoserve::Result;
use std::ops::Range;

use evoserve::checkpoint::{Selection, Weights};
use evoserve::compute::{self, collective};
use evoserve::context::{Context, Slice};
use evoserve::kernel::call;
use evoserve::mesh::{Axis, DeviceMesh, Parallel, Projection, Split};
use evoserve::tensor::{DType, Tensor};

use super::quantized::{Share, Weight};
use crate::ops::{
    ActAndMul, ActAndMulArgs, ActLinear, ActLinearArgs, AddRmsNorm, AddRmsNormArgs,
    AllGatherRmsNorm, AllGatherRmsNormArgs, AllReduce, AllReduceAddRmsNorm,
    AllReduceAddRmsNormArgs, AllReduceArgmax, AllReduceArgmaxArgs, AllReduceArgs, Distribution,
    DistributionArgs, Embedding as EmbeddingOp, EmbeddingArgs, IndexSelect, IndexSelectArgs,
    InvFreq, InvFreqArgs, KEYS, LmHeadArgmax, LmHeadArgmaxArgs, LocalArgmax, LocalArgmaxArgs,
    ReduceArgmax, ReduceArgmaxArgs, RmsNorm as RmsNormOp, RmsNormArgs, RopeFrequencies,
    RopeFrequenciesArgs, RopeKvStage, RopeKvStageArgs, Rotary as RotaryOp, RotaryArgs,
    RotaryFactors, RotaryFactorsArgs, Sample, SampleArgs, SiluAndMul, SiluAndMulArgs,
    StagedAttention, StagedAttentionArgs, TensorExt, VALUES, VocabEmbedding, VocabEmbeddingArgs,
    VocabUnpad, VocabUnpadArgs, activation, concat, made,
};
use crate::quantization::{Quantization, Scheme};

/// Descriptor of a named multicast symmetric buffer whose two-shot window occupies `[4 MiB, 28 MiB)`.
#[derive(Clone, Copy)]
pub struct SymmetricStaging {
    pub name: &'static str,
    pub region_bytes: usize,
    pub local_bytes: usize,
}

/// Symmetric staging descriptor for [`crate::ops::AllReduceGatedResidualNorm`].
pub const AR_GRN_STAGING: SymmetricStaging = SymmetricStaging {
    name: "builtin-kernels/all_reduce_gated_residual_norm",
    region_bytes: 40 * 1024 * 1024 + 384,
    local_bytes: 768,
};

/// 3-ring BT two-shot symmetric descriptor for [`crate::ops::AllReduceGatedResidualNorm`].
pub const AR_GRN_BT_STAGING: SymmetricStaging = SymmetricStaging {
    name: "builtin-kernels/all_reduce_gated_residual_norm_bt",
    region_bytes: 108 * 1024 * 1024,
    local_bytes: 256,
};

/// Returns the direct epilogue publish mode (`0` = none, `2` = Path 2 BT 2-shot) supported for a
/// `[2 * tokens, hidden]` (`[branch; shared]`) BF16 input immediately consumed by
/// [`crate::ops::AllReduceGatedResidualNorm`] along `axis`. Path 1 Lamport (`total_bytes * ranks
/// <= 4 MiB`, e.g. BS=1) returns `0` because `all_reduce_gated_residual_norm`'s 1024-thread
/// single-pass `multimem.st` beats publishing from 512-thread `combine_normed`.
pub fn ar_grn_direct_publish_mode(axis: Axis, tokens: usize, hidden: usize) -> Result<usize> {
    const MIB: usize = 1024 * 1024;
    const LAMPORT_SLOT_BYTES: usize = 4 * MIB;
    const BT_BYTES: usize = 18 * MIB;

    if tokens == 0
        || hidden == 0
        || hidden > 8192
        || !hidden.is_multiple_of(8)
        || compute::properties()?.capability < (9, 0)
    {
        return Ok(0);
    }
    let Some(sym) = collective::symmetric(
        axis,
        AR_GRN_STAGING.name,
        AR_GRN_STAGING.region_bytes,
        AR_GRN_STAGING.local_bytes,
        collective::Fill::Zero,
    )?
    else {
        return Ok(0);
    };
    let ranks = sym.ranks as usize;
    if !matches!(ranks, 2 | 4 | 8) {
        return Ok(0);
    }
    let row_bytes = hidden * 2;
    let total_rows = 2 * tokens;
    let total_bytes = total_rows * row_bytes;
    if total_bytes * ranks <= LAMPORT_SLOT_BYTES {
        return Ok(0);
    }
    let owned_rows = total_rows.div_ceil(ranks);
    if total_bytes <= BT_BYTES
        && owned_rows * row_bytes <= BT_BYTES / ranks
        && collective::symmetric(
            axis,
            AR_GRN_BT_STAGING.name,
            AR_GRN_BT_STAGING.region_bytes,
            AR_GRN_BT_STAGING.local_bytes,
            collective::Fill::Bits16(0x8000),
        )?
        .is_some()
    {
        return Ok(2);
    }
    Ok(0)
}

/// Symmetric staging descriptor for [`crate::ops::AllReduceAddRmsNorm`].
pub const AR_ADD_RMS_NORM_STAGING: SymmetricStaging = SymmetricStaging {
    name: "builtin-kernels/all_reduce_add_rms_norm",
    region_bytes: 52 * 1024 * 1024 + 384,
    local_bytes: 768,
};

/// Returns a writable `[rows, hidden]` BF16 view into `spec`'s two-shot unicast window
/// (`[4 MiB, 28 MiB)`) when the immediately following fused multicast all-reduce will execute its
/// two-shot path directly on it (`1 MiB < bytes <= 24 MiB` on SM90+), eliminating Step-1 staging
/// copy traffic; otherwise allocates a normal temporary `[rows, hidden]` tensor.
///
/// Caller obligation: the returned tensor must be consumed by the matching fused all-reduce
/// collective before any subsequent call reuses the same symmetric buffer, so the collective's
/// exit barrier guarantees no peer rank still reads or writes this rank's unicast window.
pub fn symmetric_staging_or_temp(
    axis: Axis,
    spec: SymmetricStaging,
    rows: usize,
    hidden: usize,
    dtype: DType,
) -> Result<Tensor> {
    const MIB: usize = 1024 * 1024;
    const TWO_SHOT_OFFSET: usize = 4 * MIB;
    const TWO_SHOT_MIN: usize = MIB;
    const TWO_SHOT_MAX: usize = 24 * MIB;

    let bytes = rows.saturating_mul(hidden).saturating_mul(2);
    if dtype == DType::Bf16
        && hidden > 0
        && hidden <= 8192
        && hidden.is_multiple_of(8)
        && bytes > TWO_SHOT_MIN
        && bytes <= TWO_SHOT_MAX
        && compute::properties()?.capability >= (9, 0)
        && let Some(sym) = collective::symmetric(
            axis,
            spec.name,
            spec.region_bytes,
            spec.local_bytes,
            collective::Fill::Zero,
        )?
    {
        return sym
            .unicast
            .narrow(0, TWO_SHOT_OFFSET, bytes)?
            .view_as(DType::Bf16)?
            .reshape(&[rows, hidden]);
    }
    Ok(Tensor::temporary(&[rows, hidden], dtype))
}

/// A token embedding table, whole or split by vocabulary rows over the tensor axis.
pub struct Embedding {
    table: Tensor,
    first: usize,
    vocab: usize,
    split: bool,
}

impl Embedding {
    /// The whole table of `vocabulary` rows and `width` features at `weights`.
    pub fn new(weights: Weights<'_>, vocabulary: usize, width: usize) -> Result<Self> {
        Ok(Self {
            table: weights
                .at("weight")
                .tensor(&[vocabulary, width], Parallel::None)?,
            first: 0,
            vocab: vocabulary,
            split: false,
        })
    }

    /// The table at `weights` of `vocabulary` rows and `width` features, sharded by `split`.
    pub fn vocab_parallel(
        weights: Weights<'_>,
        vocabulary: usize,
        width: usize,
        split: Split,
    ) -> Result<Self> {
        let rows = split.range(vocabulary);
        let table = match split.parts {
            1 => weights
                .at("weight")
                .tensor(&[vocabulary, width], Parallel::None)?,
            _ => weights
                .at("weight")
                .select(&[rows.len(), width], &[(0, std::slice::from_ref(&rows))])?,
        };

        Ok(Self {
            table,
            first: rows.start,
            vocab: vocabulary,
            split: split.parts > 1,
        })
    }

    /// The element type of the table.
    pub fn dtype(&self) -> DType {
        self.table.dtype()
    }

    /// The whole `[vocabulary, width]` table when replicated on every rank (`None` when
    /// vocabulary-sharded across tensor ranks).
    pub fn table(&self) -> Option<&Tensor> {
        (!self.split && self.first == 0).then_some(&self.table)
    }

    /// The rows of `ids`, `[tokens, width]`, all-reduced when split.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        self.forward_as(ids, self.table.dtype())
    }

    /// The rows of `ids`, `[tokens, width]` in `dtype`, broadcasting each token's row directly
    /// from its single owning vocabulary shard when split (bit-exact with local lookup + optional
    /// cast + all-reduce).
    pub fn forward_as(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
        if self.split {
            let mut out = Tensor::temporary(&[ids.len(), self.table.width()], dtype);
            call::<VocabEmbedding>(VocabEmbeddingArgs {
                axis: Axis::Tensor.code() as usize,
                ids,
                table: &self.table,
                first: self.first,
                vocab: self.vocab,
                out: &mut out,
            })?;
            return Ok(out);
        }

        let mut out = Tensor::temporary(&[ids.len(), self.table.width()], self.table.dtype());

        call::<EmbeddingOp>(EmbeddingArgs {
            ids,
            table: &self.table,
            first: self.first,
            out: &mut out,
        })?;

        if dtype != self.table.dtype() {
            out = out.to_dtype(dtype)?;
        }
        Ok(out)
    }
}

/// The value of a layer whose ranks each computed an addend of it: the sum over the ranks of a
/// mesh axis of each rank's `addend`, the reduction not yet taken (PyTorch DTensor's `Partial`
/// sharding). A map whose contraction is split over an axis ([`RowLinear`]) outputs one; a
/// sum over no axis (a map no rank splits, a split of one rank) is its addend.
///
/// The consumer takes the reduction: [`Partial::reduce`] alone, or inside its own kernel, as
/// [`RmsNorm::add`] folds the sum into the residual stream it normalizes. Addends of the same
/// axis add before one reduction ([`Partial::addend`]), so a layer of several split maps reduces
/// once.
#[must_use = "a partial sum is reduced, by its consumer or `reduce`, before its value is read"]
#[derive(Debug)]
pub struct Partial {
    addend: Tensor,
    over: Option<Axis>,
}

impl Partial {
    /// The sum of each rank's `addend` over the ranks of `over`; over `None`, `addend` itself.
    pub fn new(addend: Tensor, over: Option<Axis>) -> Self {
        Self { addend, over }
    }

    /// The axis the sum runs over, `None` for a value every rank holds whole.
    pub fn over(&self) -> Option<Axis> {
        self.over
    }

    /// This rank's addend.
    pub fn value(&self) -> &Tensor {
        &self.addend
    }

    /// This rank's addend, which a kernel may add another addend of the same sum into.
    pub fn addend(&mut self) -> &mut Tensor {
        &mut self.addend
    }

    /// The sum, reduced in place over its axis.
    pub fn reduce(mut self) -> Result<Tensor> {
        if let Some(axis) = self.over {
            call::<AllReduce>(AllReduceArgs {
                axis: axis.code() as usize,
                x: &mut self.addend,
            })?;
        }
        Ok(self.addend)
    }
}

impl From<Tensor> for Partial {
    /// A value every rank holds whole: the sum over no axis.
    fn from(value: Tensor) -> Self {
        Self::new(value, None)
    }
}

/// A linear map from `input` features to `output` features, whole or split by its output
/// features over the tensor axis (`Parallel::Column`), with an optional bias: every rank's
/// output is its own columns of the value. A map split by its contraction is a [`RowLinear`].
///
/// Its weight is in the representation the checkpoint stores it in ([`Weight`]), as the
/// model's [`Quantization`] states it. A map of several projections stacked along their output
/// features ([`Linear::concat`]) holds one weight for each run of parts that share a
/// representation's product: the dense parts joined into one matrix, each encoded part its own,
/// whose outputs are joined in the parts' order.
pub struct Linear {
    parts: Vec<Weight>,
    bias: Option<Tensor>,
}

impl Linear {
    /// A linear map without bias from `input` features to `output` features at `weights`.
    ///
    /// # Errors
    ///
    /// A split of the contraction (`Parallel::Row`, a [`RowLinear`]'s), or the load's.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        input: usize,
        output: usize,
        parallel: Parallel,
    ) -> Result<Self> {
        let share = Share::of(whole_rows(parallel)?, (output, input));
        Ok(Self {
            parts: vec![Weight::load(&weights, quantization, &share)?],
            bias: None,
        })
    }

    /// A linear map without bias from `input` features to `output` features whose dense weight
    /// the checkpoint stores transposed at `position` (the tensor itself, `[input, output]`),
    /// its output features split by `parallel`.
    ///
    /// # Errors
    ///
    /// A split of the contraction (`Parallel::Row`, a [`RowLinear`]'s), or the load's.
    pub fn transposed(
        position: Weights<'_>,
        input: usize,
        output: usize,
        parallel: Parallel,
    ) -> Result<Self> {
        let share = Share::of(whole_rows(parallel)?, (output, input));
        Ok(Self {
            parts: vec![Weight::transposed(&position, &share)?],
            bias: None,
        })
    }

    /// A linear map with bias from `input` features to `output` features at `weights`.
    ///
    /// # Errors
    ///
    /// As [`Linear::new`].
    pub fn biased(
        weights: Weights<'_>,
        quantization: &Quantization,
        input: usize,
        output: usize,
        parallel: Parallel,
    ) -> Result<Self> {
        let parallel = whole_rows(parallel)?;
        Ok(Self {
            bias: Some(weights.at("bias").tensor(&[output], parallel)?),
            ..Self::new(weights, quantization, input, output, parallel)?
        })
    }

    /// The projections at `modules` stacked along their output features, each module's `rows`
    /// of its `[_, input]` weight in order: one map whose output is every part's, joined.
    ///
    /// Consecutive dense parts are read as one matrix (one product); an encoded part is its own
    /// weight, because each encoding's product reads one set of scales.
    ///
    /// # Errors
    ///
    /// A module's load.
    pub fn concat(
        quantization: &Quantization,
        input: usize,
        modules: &[(Weights<'_>, &[Range<usize>])],
    ) -> Result<Self> {
        let mut parts = Vec::new();
        // The pending dense parts: each module's weight and the runs of its rows it gives.
        let mut dense: Vec<(Weights<'_>, &[Range<usize>])> = Vec::new();
        let mut dense_rows = 0;
        let join = |dense: &mut Vec<(Weights<'_>, &[Range<usize>])>,
                    rows: &mut usize,
                    parts: &mut Vec<Weight>|
         -> Result<()> {
            if dense.is_empty() {
                return Ok(());
            }
            // Each part selects its runs along dimension 0, the rows.
            let selections: Vec<_> = dense.iter().map(|&(_, runs)| [(0, runs)]).collect();
            let selected: Vec<(Weights<'_>, Selection<'_>)> = dense
                .iter()
                .zip(&selections)
                .map(|((weights, _), selection)| (weights.clone(), &selection[..]))
                .collect();
            parts.push(Weight::Dense(Weights::concat(&[*rows, input], &selected)?));
            dense.clear();
            *rows = 0;
            Ok(())
        };

        for (module, rows) in modules {
            match quantization.scheme(module)? {
                Scheme::Dense => {
                    dense_rows += rows.iter().map(ExactSizeIterator::len).sum::<usize>();
                    dense.push((module.at("weight"), *rows));
                }
                _ => {
                    join(&mut dense, &mut dense_rows, &mut parts)?;
                    let share = Share::rows(rows.to_vec(), input);
                    parts.push(Weight::load(module, quantization, &share)?);
                }
            }
        }
        join(&mut dense, &mut dense_rows, &mut parts)?;

        Ok(Self { parts, bias: None })
    }

    /// A linear map over an already-loaded `[out_features, in_features]` dense weight tensor.
    pub fn from_weight(weight: Tensor) -> Self {
        Self {
            parts: vec![Weight::Dense(weight)],
            bias: None,
        }
    }

    /// A linear map over an already-loaded `[in_features, out_features]` transposed (`kxn`) dense
    /// weight tensor.
    pub fn from_transposed_weight(weight: Tensor) -> Self {
        Self {
            parts: vec![Weight::Transposed(weight)],
            bias: None,
        }
    }

    /// The raw `[in_features, out_features]` weight tensor when this unbiased single-part
    /// projection is stored transposed (`kxn`).
    pub fn transposed_weight(&self) -> Option<&Tensor> {
        if self.bias.is_some() {
            return None;
        }
        match self.parts.as_slice() {
            [Weight::Transposed(weight)] => Some(weight),
            _ => None,
        }
    }

    /// Attaches `bias` to an already-constructed linear map.
    pub fn with_bias(self, bias: Tensor) -> Self {
        Self {
            bias: Some(bias),
            ..self
        }
    }

    /// Zeros of `shape` and `dtype` on the device this projection's weight lies on.
    pub fn zeros(&self, shape: &[usize], dtype: DType) -> Result<Tensor> {
        self.tensor().zeros_on(shape, dtype)
    }

    /// Moves a host tensor onto the device this projection's weight lies on.
    pub fn to_device(&self, tensor: &Tensor) -> Result<Tensor> {
        tensor.to_device(self.tensor())
    }

    /// `x · weightᵀ + bias`, `[rows, out_features]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let bias = self.bias.as_ref();
        if let [weight] = self.parts.as_slice() {
            return weight.forward(x, bias);
        }

        let outputs = self
            .parts
            .iter()
            .map(|weight| weight.forward(x, None))
            .collect::<Result<Vec<_>>>()?;
        let joined = concat(&outputs.iter().collect::<Vec<_>>(), 1)?;
        match bias {
            None => Ok(joined),
            Some(bias) => joined.broadcast_add(bias),
        }
    }

    /// `x · weightᵀ` in `dtype` (an FP32 output keeps the product's FP32 accumulation).
    ///
    /// # Errors
    ///
    /// A map of several parts or of an encoded weight, whose products write their activations'
    /// type, or the product's.
    pub fn forward_as(&self, x: &Tensor, dtype: DType) -> Result<Tensor> {
        match self.parts.as_slice() {
            [weight] if self.bias.is_none() => weight.forward_as(x, None, dtype),
            _ => Err(evoserve::Error::new(
                "a typed output is computed by a map of one weight without bias alone",
            )),
        }
    }

    /// Output features on this rank.
    pub fn features(&self) -> usize {
        self.parts.iter().map(Weight::features).sum()
    }

    /// A zero-copy view of `len` output rows starting at `start` for a single dense unbiased
    /// weight (`None` for encoded, transposed, multi-part, or biased maps).
    pub fn narrow_rows(&self, start: usize, len: usize) -> Result<Option<Self>> {
        if self.bias.is_some() {
            return Ok(None);
        }
        match self.parts.as_slice() {
            [Weight::Dense(weight)] => Ok(Some(Self::from_weight(weight.narrow(0, start, len)?))),
            _ => Ok(None),
        }
    }

    /// The underlying dense `[out_features, in_features]` weight tensor when the map is a single
    /// unquantized, unbiased matrix; `None` for biased, split, or quantized maps.
    pub fn dense_weight(&self) -> Option<&Tensor> {
        match self.parts.as_slice() {
            [Weight::Dense(weight)] if self.bias.is_none() => Some(weight),
            _ => None,
        }
    }

    /// A tensor of the weight, whose device the map computes on.
    fn tensor(&self) -> &Tensor {
        self.parts[0].tensor()
    }
}

/// The shard of a [`Linear`]'s weight `parallel` states, which splits no contraction.
fn whole_rows(parallel: Parallel) -> Result<Parallel> {
    match parallel {
        Parallel::Row(split) if split.parts > 1 => Err(evoserve::Error::new(format!(
            "a linear map whose contraction is split over {} ranks outputs a partial sum: a \
             RowLinear",
            split.parts
        ))),
        Parallel::Row(_) => Ok(Parallel::None),
        parallel => Ok(parallel),
    }
}

/// A linear map from `input` features to `output` features whose contraction is split over
/// the ranks of the tensor axis (Megatron's row-parallel linear): each rank holds its block of
/// the input features' columns of the weight, in the representation the checkpoint stores it
/// in, reads its block of the input, and outputs its addend of `x · weightᵀ`, a [`Partial`] sum
/// over the axis. Over a split of one rank the addend is the value.
pub struct RowLinear {
    weight: Weight,
    over: Option<Axis>,
}

impl RowLinear {
    /// The map at `weights` from `input` features to `output` features, its contraction split
    /// by `split` over the tensor axis.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        input: usize,
        output: usize,
        split: Split,
    ) -> Result<Self> {
        let share = Share::of(Parallel::Row(split), (output, input));
        Ok(Self {
            weight: Weight::load(&weights, quantization, &share)?,
            over: (split.parts > 1).then_some(Axis::Tensor),
        })
    }

    /// The map whose dense weight the checkpoint stores transposed at `position` (the tensor
    /// itself, `[input, output]`), from `input` features to `output` features, its contraction
    /// split by `split` over the tensor axis.
    pub fn transposed(
        position: Weights<'_>,
        input: usize,
        output: usize,
        split: Split,
    ) -> Result<Self> {
        let share = Share::of(Parallel::Row(split), (output, input));
        Ok(Self {
            weight: Weight::transposed(&position, &share)?,
            over: (split.parts > 1).then_some(Axis::Tensor),
        })
    }

    /// Writes this rank's addend of `x · weightᵀ` into `out` (`[rows, out_features]` contiguous),
    /// returning the axis the sum runs over (`None` for a map no rank splits).
    pub fn forward_into(&self, x: &Tensor, out: &mut Tensor) -> Result<Option<Axis>> {
        self.weight.forward_into(x, None, out)?;
        Ok(self.over)
    }

    /// This rank's addend of `x · weightᵀ`, `[rows, out_features]`.
    pub fn forward(&self, x: &Tensor) -> Result<Partial> {
        let mut out = Tensor::temporary(&[x.len(), self.weight.features()], x.dtype());
        let over = self.forward_into(x, &mut out)?;
        Ok(Partial::new(out, over))
    }

    /// Output features of this projection.
    pub fn features(&self) -> usize {
        self.weight.features()
    }

    /// The axis the output's sum runs over, `None` for a map no rank splits.
    pub fn over(&self) -> Option<Axis> {
        self.over
    }

    /// The raw `[out_features, local_in_features]` weight tensor when this projection is dense.
    pub fn dense_weight(&self) -> Option<&Tensor> {
        match &self.weight {
            Weight::Dense(weight) => Some(weight),
            _ => None,
        }
    }

    /// The raw `[local_in_features, out_features]` weight tensor when stored transposed.
    pub fn transposed_weight(&self) -> Option<&Tensor> {
        match &self.weight {
            Weight::Transposed(weight) => Some(weight),
            _ => None,
        }
    }
}

/// RMS normalization over `width` features, alone or fused with residual addition.
pub struct RmsNorm {
    weight: Tensor,
    eps: f32,
    centred: bool,
}

impl RmsNorm {
    /// RMS normalization over `width` features with gain `weight`.
    pub fn new(weights: Weights<'_>, width: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[width], Parallel::None)?,
            eps,
            centred: false,
        })
    }

    /// Zero-centred RMS normalization over `width` features (`1 + weight`).
    pub fn centred(weights: Weights<'_>, width: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            centred: true,
            ..Self::new(weights, width, eps)?
        })
    }

    /// Returns normalized `x`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out = x.like();

        call::<RmsNormOp>(RmsNormArgs {
            x,
            weight: &self.weight,
            eps: self.eps,
            centred: self.centred,
            out: &mut out,
        })?;

        Ok(out)
    }

    /// Gathers each rank's `[rows, block]` column shard along `axis` into `[rows, ranks * block]`
    /// and returns its RMS-normalized output in one fused collective operation.
    pub fn gather_forward(&self, axis: Axis, local: &Tensor, ranks: usize) -> Result<Tensor> {
        let rows = local.len();
        let block = local.width();
        if ranks <= 1 || rows == 0 {
            return self.forward(local);
        }
        let mut out = Tensor::temporary(&[rows, ranks * block], local.dtype());
        call::<AllGatherRmsNorm>(AllGatherRmsNormArgs {
            axis: axis.code() as usize,
            x: local,
            weight: &self.weight,
            eps: self.eps,
            centred: self.centred,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// Adds the sum `x` into `residual`, the stream, and returns the normalized stream. A
    /// partial sum is reduced inside the same kernel (an all-reduce fused with the residual add
    /// and the norm): the stream every rank holds whole gains the whole sum.
    pub fn add(&self, mut x: Partial, residual: &mut Tensor) -> Result<Tensor> {
        let mut out = x.addend.like();

        match x.over {
            None => call::<AddRmsNorm>(AddRmsNormArgs {
                x: &x.addend,
                residual,
                weight: &self.weight,
                eps: self.eps,
                centred: self.centred,
                out: &mut out,
            })?,
            Some(axis) => call::<AllReduceAddRmsNorm>(AllReduceAddRmsNormArgs {
                axis: axis.code() as usize,
                x: &mut x.addend,
                residual,
                weight: &self.weight,
                eps: self.eps,
                centred: self.centred,
                out: &mut out,
            })?,
        }

        Ok(out)
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    pub fn is_centred(&self) -> bool {
        self.centred
    }
}

/// Pipeline-parallel stage over a decoder stack.
pub struct Pipeline {
    split: Split,
}

impl Pipeline {
    pub fn new(split: Split) -> Self {
        Self { split }
    }

    pub fn layers(
        &self,
        layers: usize,
        attends: impl Fn(usize) -> bool,
    ) -> Result<std::ops::Range<usize>> {
        let stages = self.split.parts.max(1) as usize;
        let share = layers / stages;
        let attention = |stage: usize| {
            (stage * share..(stage + 1) * share)
                .filter(|layer| attends(*layer))
                .count()
        };
        if !layers.is_multiple_of(stages)
            || share == 0
            || (1..stages).any(|stage| attention(stage) != attention(0))
        {
            return Err(evoserve::Error::new(format!(
                "a pipeline of {stages} stages over {layers} decoder layers: every stage holds as \
                 many layers, and as many attention layers, as every other"
            )));
        }
        let first = self.split.index as usize * share;
        Ok(first..first + share)
    }

    pub fn input(&self, hidden: Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let mut input = (hidden, None);
        for root in 0..self.split.index as usize {
            let (output, stream) = Self::handoff(root, (&input.0, &input.0))?;
            input = (output, Some(stream));
        }
        Ok(input)
    }

    /// Finishes the decoder stack on this stage: the last stage adds `hidden`, the last layer's
    /// output sum, into `residual` and normalizes the stream with `norm` (the sum's reduction
    /// inside the norm's kernel), and every stage returns the last stage's normalized rows. An
    /// earlier stage reduces its sum and hands the last layer's output and the stream on.
    pub fn output(&self, hidden: Partial, mut residual: Tensor, norm: &RmsNorm) -> Result<Tensor> {
        let (stage, last) = (
            self.split.index as usize,
            self.split.parts.max(1) as usize - 1,
        );
        if stage < last {
            let hidden = hidden.reduce()?;
            for root in stage..last {
                Self::handoff(root, (&hidden, &residual))?;
            }
            return collective::broadcast(Axis::Pipeline, &hidden, last);
        }

        let normalized = norm.add(hidden, &mut residual)?;
        match last {
            0 => Ok(normalized),
            _ => collective::broadcast(Axis::Pipeline, &normalized, last),
        }
    }

    fn handoff(root: usize, (output, stream): (&Tensor, &Tensor)) -> Result<(Tensor, Tensor)> {
        Ok((
            collective::broadcast(Axis::Pipeline, output, root)?,
            collective::broadcast(Axis::Pipeline, stream, root)?,
        ))
    }
}

/// Rotary position embedding and its `(cos, sin)` factor tables.
pub struct Rotary {
    inv_freq: Tensor,
    sections: Vec<usize>,
    interleaved: bool,
}

impl Rotary {
    pub fn new(theta: f32, dim: usize) -> Result<Self> {
        let mut inv_freq = Tensor::unbound();

        call::<InvFreq>(InvFreqArgs {
            theta,
            dim,
            out: &mut inv_freq,
        })?;

        Ok(Self {
            inv_freq,
            sections: Vec::new(),
            interleaved: false,
        })
    }

    pub fn repeated(theta: f32, dim: usize, axes: usize) -> Result<Self> {
        let inv_freq = made(|out| {
            call::<RopeFrequencies>(RopeFrequenciesArgs {
                theta,
                dim,
                axes,
                out,
            })
        })?;

        Ok(Self {
            inv_freq,
            sections: vec![dim / axes.max(1); axes],
            interleaved: false,
        })
    }

    pub fn interleaved(theta: f32, dim: usize, widths: &[usize]) -> Result<Self> {
        let Self { inv_freq, .. } = Self::new(theta, dim)?;

        Ok(Self {
            inv_freq,
            sections: widths.iter().map(|width| 2 * width).collect(),
            interleaved: true,
        })
    }

    /// The inverse frequencies the factors are computed from, F32: for a table of one axis
    /// ([`Self::new`], [`Self::interleaved`]) `[pairs]`, pair `i` of a token at position `p`
    /// turned by `p · inv_freq[i]` (on every axis, for a text token of a sectioned table). A
    /// kernel that turns its own channels reads them here rather than recomputing them.
    pub fn inv_freq(&self) -> &Tensor {
        &self.inv_freq
    }

    pub fn forward(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        if !self.sections.is_empty() {
            let sections = self
                .sections
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let mut cos = Tensor::unbound();
            let mut sin = Tensor::unbound();
            call::<RotaryFactors>(RotaryFactorsArgs {
                positions,
                inv_freq: &self.inv_freq,
                sections: &sections,
                interleaved: usize::from(self.interleaved),
                cos: &mut cos,
                sin: &mut sin,
            })?;
            return Ok((cos, sin));
        }

        let pairs = self.inv_freq.len();
        let mut cos = Tensor::temporary(&[positions.len(), pairs], DType::F32);
        let mut sin = Tensor::temporary(&[positions.len(), pairs], DType::F32);

        call::<RotaryOp>(RotaryArgs {
            positions,
            inv_freq: &self.inv_freq,
            cos: &mut cos,
            sin: &mut sin,
        })?;

        Ok((cos, sin))
    }
}

/// Attention head dimensions and KV context bound.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub max_kv_len: usize,
}

impl Heads {
    /// This rank's share of the heads under `split`: its block of the query heads, and the
    /// key/value heads those queries read ([`kv_split`]), a block of them or the one head
    /// several ranks share.
    ///
    /// # Errors
    ///
    /// As [`kv_split`].
    pub fn split(self, split: Split) -> Result<Self> {
        let kv = kv_split(split, self.heads, self.kv_heads)?;

        Ok(Self {
            heads: self.heads / split.parts.max(1) as usize,
            kv_heads: self.kv_heads / kv.parts as usize,
            ..self
        })
    }

    /// The key/value heads of the layer that a rank of `split` holds, as its context declares
    /// them ([`attention_context`]): its block of them, or the one head it shares with the
    /// ranks that replicate it ([`kv_split`]).
    ///
    /// # Errors
    ///
    /// As [`kv_split`].
    pub fn kv_slice(self, split: Split) -> Result<Slice> {
        let kv = kv_split(split, self.heads, self.kv_heads)?;
        Ok(Slice::of(kv, self.kv_heads))
    }
}

/// How an attention of `heads` query and `kv_heads` key/value heads splits them over the ranks
/// of `split`: the split of the key/value heads, whose `Split::range` names a rank's heads.
/// That is `split` itself when its parts divide the key/value heads, and when the parts
/// outnumber them, each head held whole by `parts / kv_heads` consecutive ranks ([`Split::over`],
/// vLLM's replicated key/value heads). The query heads are always divided, rank `index` holding
/// block `index` of `parts`.
///
/// Either way a rank holds the key/value heads its block of the query heads reads under
/// grouped-query attention, where query head `q` reads key/value head `q / (heads / kv_heads)`:
/// rank `index`'s `heads / parts` query heads start at `index · heads / parts`, so they read the
/// `max(1, kv_heads / parts)` heads from `⌊index · kv_heads / parts⌋`, which is the block
/// `Split::over` gives it. Every attention that splits its heads over a tensor or sequence split
/// takes its key/value heads from this rule.
///
/// # Errors
///
/// A split whose parts do not divide the query heads, or neither divide the key/value heads nor
/// are a multiple of them; the message names both head counts.
pub fn kv_split(split: Split, heads: usize, kv_heads: usize) -> Result<Split> {
    let parts = split.parts.max(1) as usize;
    if !heads.is_multiple_of(parts) {
        return Err(evoserve::Error::new(format!(
            "a split of {parts} ranks does not divide the {heads} query heads (of {kv_heads} \
             key/value heads)"
        )));
    }

    split.over(kv_heads).map_err(|_| {
        evoserve::Error::new(format!(
            "a split of {parts} ranks neither divides nor replicates the {kv_heads} key/value \
             heads (of {heads} query heads)"
        ))
    })
}

/// The appended context `layers` attention layers keep on a rank that holds `heads` of their
/// key/value heads, of `head_dim` elements each: each position's keys and values in `dtype`
/// ([`KEYS`], [`VALUES`]), `[heads.count, head_dim]` each, which [`crate::ops::PagedAttention`] writes and
/// attends. Both are split over the tensor-parallel group by their heads (`Context::shard`):
/// `heads` is the rank's slice of the layer's key/value heads, the one its projections compute,
/// which other ranks also hold when the group outnumbers the heads ([`kv_split`]).
pub fn attention_context(layers: usize, heads: Slice, head_dim: usize, dtype: DType) -> Context {
    let entry = [heads.count, head_dim];
    Context::append(layers, &[(KEYS, dtype, &entry), (VALUES, dtype, &entry)])
        .shard(KEYS, 0, &[heads])
        .shard(VALUES, 0, &[heads])
}

/// How an attention layer encodes the positions of its queries and keys after their per-head
/// norm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rotation {
    /// Rotary embedding turning channel `i` with channel `i + d/2` (GPT-NeoX's split halves,
    /// Hugging Face's `rotate_half`).
    #[default]
    Halves,
    /// Rotary embedding turning channel `2i` with channel `2i + 1` (GPT-J's adjacent pairs,
    /// Hugging Face's interleaved rotation, vLLM's `is_neox_style=False`).
    Pairs,
    /// No position encoding (NoPE): the queries and keys are normalized and not rotated.
    None,
}

/// Where one layer's queries of a step lie in its context in place of the coordinates the
/// context lends ([`Attention::forward_at`]): a drafter's block, which attends positions past
/// the step's own tokens. Each row holds `queries[r]` queries, the last at position
/// `lengths[r] − 1`, its keys through it; its queries begin at `offsets[r]` in the step's
/// layout, `span` a row when strided (0 packed); `slots` names each query token's cache slot in
/// the layer, which the layer writes its key and value at where the row's table gives the
/// token's position (`PagedAttentionArgs::slots`).
pub struct Placement<'a> {
    /// `[rows]` U32: the keys each row holds once the step's are written.
    pub lengths: &'a Tensor,
    /// `[rows + 1]` U32: where each row's queries begin, with the total after the last.
    pub offsets: &'a Tensor,
    /// `[rows]` U32: the queries each row holds.
    pub queries: &'a Tensor,
    /// `[tokens]` U32: each query token's cache slot in the layer, `u32::MAX` for none.
    pub slots: &'a Tensor,
    /// The tokens of a row in a strided layout, 0 for a packed one.
    pub span: usize,
}

/// How an attention layer stores its Q, K, and V input projections: one dense matrix
/// (`[queries | keys | values]`) whose output is sliced zero-copy, or three separate maps when
/// quantized or exchanging per-projection heads across sequence ranks.
enum Projections {
    Fused(Linear),
    Separate {
        query: Linear,
        key: Linear,
        value: Linear,
    },
}

/// Causal self-attention with per-head Q/K RMSNorm, a position encoding ([`Rotation`]) and a
/// paged KV context, attending every earlier key or a sliding window of them
/// ([`Attention::window`]).
pub struct Attention {
    projections: Projections,
    output: RowLinear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    heads: Heads,
    scale: f32,
    sequence: Split,
    projection: Projection,
    /// The members of the sequence split that share each key/value head when they outnumber
    /// the heads ([`kv_split`]), one otherwise: an exchanging member repeats each head of
    /// its rows' keys and values this many times, so that every member receives the head its
    /// queries read.
    kv_replicas: usize,
    rotation: Rotation,
    /// The keys each query sees, its own included; zero for every earlier key.
    window: usize,
}

/// The column-parallel sharding of a projection whose output features `split` divides: the
/// whole projection when the split has one part.
fn columns(split: Split) -> Parallel {
    match split.parts {
        0 | 1 => Parallel::None,
        _ => Parallel::Column(split),
    }
}

impl Attention {
    /// Attention over `hidden` features with full model head layout `heads`, sharded by
    /// `parallel`: each rank projects its block of the query heads and the key/value heads they
    /// read ([`kv_split`]), a block of them or, when the split outnumbers them, the one
    /// head it shares with consecutive ranks; the output projection sums the ranks' heads.
    ///
    /// # Errors
    ///
    /// A split that does not divide the query heads, or neither divides nor replicates the
    /// key/value heads; weights the checkpoint lacks.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        heads: Heads,
        parallel: Parallel,
        eps: f32,
    ) -> Result<Self> {
        let tensor = match parallel {
            Parallel::Column(split) | Parallel::Row(split) => split,
            Parallel::None => Split::WHOLE,
        };
        let kv = kv_split(tensor, heads.heads, heads.kv_heads)?;
        let query_width = heads.heads * heads.head_dim;
        let kv_width = heads.kv_heads * heads.head_dim;
        let (q_mod, k_mod, v_mod) = (
            weights.at("q_proj"),
            weights.at("k_proj"),
            weights.at("v_proj"),
        );
        let projections = if quantization.scheme(&q_mod)? == Scheme::Dense
            && quantization.scheme(&k_mod)? == Scheme::Dense
            && quantization.scheme(&v_mod)? == Scheme::Dense
        {
            let q_rows = [tensor.range(query_width)];
            let kv_rows = [kv.range(kv_width)];
            Projections::Fused(Linear::concat(
                quantization,
                hidden,
                &[
                    (q_mod, &q_rows[..]),
                    (k_mod, &kv_rows[..]),
                    (v_mod, &kv_rows[..]),
                ],
            )?)
        } else {
            Projections::Separate {
                query: Linear::new(q_mod, quantization, hidden, query_width, columns(tensor))?,
                key: Linear::new(k_mod, quantization, hidden, kv_width, columns(kv))?,
                value: Linear::new(v_mod, quantization, hidden, kv_width, columns(kv))?,
            }
        };

        Ok(Self {
            projections,
            output: RowLinear::new(
                weights.at("o_proj"),
                quantization,
                query_width,
                hidden,
                tensor,
            )?,
            query_norm: RmsNorm::new(weights.at("q_norm"), heads.head_dim, eps)?,
            key_norm: RmsNorm::new(weights.at("k_norm"), heads.head_dim, eps)?,
            heads: heads.split(tensor)?,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
            sequence: Split::WHOLE,
            projection: Projection::Gather,
            kv_replicas: 1,
            rotation: Rotation::default(),
            window: 0,
        })
    }

    /// Attention whose query, key and value projections the checkpoint stores as one fused
    /// matrix (`[queries | keys | values]` rows, as Ergo's `wqkv`) at `projections.0` and whose
    /// output projection is at `projections.1`, with its per-head norms at `q_norm` and `k_norm`
    /// in FP32, over `hidden` features with full head layout `heads`, sharded by `parallel`:
    /// each rank reads its heads' rows of each part of the fused matrix.
    pub fn fused(
        weights: Weights<'_>,
        projections: (&str, &str),
        quantization: &Quantization,
        hidden: usize,
        heads: Heads,
        parallel: Parallel,
        eps: f32,
    ) -> Result<Self> {
        let tensor_split = match parallel {
            Parallel::Column(split) | Parallel::Row(split) => split,
            Parallel::None => Split::WHOLE,
        };
        let query_width = heads.heads * heads.head_dim;
        let kv_width = heads.kv_heads * heads.head_dim;
        let local = heads.split(tensor_split)?;

        // Each rank's block of every part's rows: its query heads' rows, then the rows of the
        // key/value heads those queries read ([`kv_split`]: a block of them, or the one head
        // the rank shares when the split outnumbers them) in the keys' and the values' parts.
        let q_rows = tensor_split.range(query_width);
        let keys = kv_split(tensor_split, heads.heads, heads.kv_heads)?.range(kv_width);
        let part = |start: usize, rows: &Range<usize>| start + rows.start..start + rows.end;
        let k_rows = part(query_width, &keys);
        let v_rows = part(query_width + kv_width, &keys);
        let fused = weights.at(projections.0);
        let qkv = if quantization.scheme(&fused)? == Scheme::Dense {
            let runs = [q_rows, k_rows, v_rows];
            Projections::Fused(Linear::concat(quantization, hidden, &[(fused, &runs[..])])?)
        } else {
            let project = |rows: Range<usize>| -> Result<Linear> {
                Linear::concat(
                    quantization,
                    hidden,
                    &[(fused.clone(), std::slice::from_ref(&rows))],
                )
            };
            Projections::Separate {
                query: project(q_rows)?,
                key: project(k_rows)?,
                value: project(v_rows)?,
            }
        };
        let norm =
            |name: &str| RmsNorm::new(weights.at(name).with_dtype(DType::F32), heads.head_dim, eps);

        Ok(Self {
            projections: qkv,
            output: RowLinear::new(
                weights.at(projections.1),
                quantization,
                query_width,
                hidden,
                tensor_split,
            )?,
            query_norm: norm("q_norm")?,
            key_norm: norm("k_norm")?,
            heads: local,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
            sequence: Split::WHOLE,
            projection: Projection::Gather,
            kv_replicas: 1,
            rotation: Rotation::default(),
            window: 0,
        })
    }

    /// Ulysses sequence-parallel attention over `hidden` features with full head layout `heads`:
    /// each member of the sequence split attends its block of the query heads and the
    /// key/value heads they read, as a rank of a tensor split of as many parts holds them
    /// ([`Attention::new`]).
    ///
    /// # Errors
    ///
    /// As [`Attention::new`] for the sequence split.
    pub fn sequence(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        heads: Heads,
        eps: f32,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let split = mesh.sequence;
        let kv = kv_split(split, heads.heads, heads.kv_heads)?;
        // A gathering member projects its own heads of every row; an exchanging member projects
        // every head of its own rows.
        let (query_columns, kv_columns) = match mesh.projection {
            Projection::Gather => (columns(split), columns(kv)),
            Projection::Exchange => (Parallel::None, Parallel::None),
        };
        let query_width = heads.heads * heads.head_dim;
        let kv_width = heads.kv_heads * heads.head_dim;
        let (q_mod, k_mod, v_mod) = (
            weights.at("q_proj"),
            weights.at("k_proj"),
            weights.at("v_proj"),
        );
        let projections = if mesh.projection == Projection::Gather
            && quantization.scheme(&q_mod)? == Scheme::Dense
            && quantization.scheme(&k_mod)? == Scheme::Dense
            && quantization.scheme(&v_mod)? == Scheme::Dense
        {
            let q_rows = [split.range(query_width)];
            let kv_rows = [kv.range(kv_width)];
            Projections::Fused(Linear::concat(
                quantization,
                hidden,
                &[
                    (q_mod, &q_rows[..]),
                    (k_mod, &kv_rows[..]),
                    (v_mod, &kv_rows[..]),
                ],
            )?)
        } else {
            Projections::Separate {
                query: Linear::new(q_mod, quantization, hidden, query_width, query_columns)?,
                key: Linear::new(k_mod, quantization, hidden, kv_width, kv_columns)?,
                value: Linear::new(v_mod, quantization, hidden, kv_width, kv_columns)?,
            }
        };

        Ok(Self {
            projections,
            output: RowLinear::new(
                weights.at("o_proj"),
                quantization,
                query_width,
                hidden,
                Split::WHOLE,
            )?,
            query_norm: RmsNorm::new(weights.at("q_norm"), heads.head_dim, eps)?,
            key_norm: RmsNorm::new(weights.at("k_norm"), heads.head_dim, eps)?,
            heads: heads.split(split)?,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
            sequence: split,
            projection: mesh.projection,
            kv_replicas: split.parts.max(1) as usize / kv.parts as usize,
            rotation: Rotation::default(),
            window: 0,
        })
    }

    /// This layer's attention logits multiplied by `factor` beside `1 / sqrt(head_dim)` (a
    /// global layer's `global_attention_scale`).
    #[must_use]
    pub fn scaled(mut self, factor: f32) -> Self {
        self.scale *= factor;
        self
    }

    /// This layer encoding positions by `rotation` ([`Rotation::Halves`] unless stated).
    #[must_use]
    pub fn rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    /// This layer attending a sliding window of `positions` keys: a query at position `p` sees
    /// the keys `[p − positions + 1, p]`, its own included (Hugging Face's `sliding_window`,
    /// vLLM's `per_layer_sliding_window`); `0` sees every key up to `p`, as a layer does unless
    /// this states otherwise. The layer's context may keep as few as `positions` positions
    /// (`Context::window`).
    #[must_use]
    pub fn window(mut self, positions: usize) -> Self {
        self.window = positions;
        self
    }

    /// The layer's output over `x`: this rank's addend of the output projection's sum over the
    /// tensor axis.
    ///
    /// `rope` is the step's rotary factors, `[tokens, pairs]` cosine and sine tables over the
    /// whole sequence (every rank's tokens under a sequence split), which a rotating layer turns
    /// its queries and keys by; a layer of [`Rotation::None`] turns nothing and takes them, when
    /// given, only for the step's token count, which it otherwise reads from the context's lent
    /// write slots.
    ///
    /// # Errors
    ///
    /// A rotating layer given no factors, a context that keeps fewer positions than the layer's
    /// window, and any failure of the layer's operators.
    /// The axis the output's sum runs over, `None` for a map no rank splits.
    pub fn over(&self) -> Option<Axis> {
        self.output.over()
    }

    /// Local key/value head count on this rank.
    pub fn kv_heads(&self) -> usize {
        self.heads.kv_heads
    }

    /// Per-head feature dimension.
    pub fn head_dim(&self) -> usize {
        self.heads.head_dim
    }

    /// Key RMSNorm epsilon.
    pub fn key_norm_eps(&self) -> f32 {
        self.key_norm.eps()
    }

    /// Whether the key RMSNorm uses zero-centred (`1 + weight`) gains.
    pub fn key_norm_is_centred(&self) -> bool {
        self.key_norm.is_centred()
    }

    /// Whether this layer applies adjacent-pair (`Rotation::Pairs`) rotation.
    pub fn rotation_is_pairs(&self) -> bool {
        self.rotation == Rotation::Pairs
    }

    pub fn forward(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
    ) -> Result<Partial> {
        let mut out = Tensor::temporary(&[x.len(), self.output.features()], x.dtype());
        let over = self.attend_into(x, rope, context, layer, None, &mut out)?;
        Ok(Partial::new(out, over))
    }

    /// Writes this rank's addend of [`Attention::forward`] directly into `out` (`[rows, hidden]`),
    /// returning the axis the sum runs over.
    pub fn forward_into(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
        out: &mut Tensor,
    ) -> Result<Option<Axis>> {
        self.attend_into(x, rope, context, layer, None, out)
    }

    /// [`Attention::forward`] of queries `placement` places in the context: a drafter's block,
    /// past the positions the step's own tokens take. `rope` holds the queries' own factors.
    ///
    /// # Errors
    ///
    /// Those of [`Attention::forward`].
    pub fn forward_at(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
        placement: &Placement<'_>,
    ) -> Result<Partial> {
        let mut out = Tensor::temporary(&[x.len(), self.output.features()], x.dtype());
        let over = self.attend_into(x, rope, context, layer, Some(placement), &mut out)?;
        Ok(Partial::new(out, over))
    }

    /// Writes this rank's addend of [`Attention::forward_at`] directly into `out`
    /// (`[rows, hidden]`), returning the axis the sum runs over.
    pub fn forward_at_into(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
        placement: &Placement<'_>,
        out: &mut Tensor,
    ) -> Result<Option<Axis>> {
        self.attend_into(x, rope, context, layer, Some(placement), out)
    }

    /// Writes the keys and values of `x`'s rows into the context at the step's own tokens'
    /// slots, attending nothing: the context entries of a drafter that attends them from later
    /// queries (a DSpark drafter's projection of the target's hidden states). The keys are
    /// normalized and turned as [`Attention::forward`] turns them, by `rope` at the tokens'
    /// positions.
    ///
    /// # Errors
    ///
    /// A rotating layer given no factors, and any failure of the layer's operators.
    pub fn write(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
    ) -> Result<()> {
        let Heads {
            heads,
            kv_heads,
            head_dim,
            ..
        } = self.heads;
        let factors = self.factors(rope, layer)?;
        let tokens = x.len();

        let (key, value) = match &self.projections {
            Projections::Fused(qkv) => {
                let q_width = heads * head_dim;
                let kv_width = kv_heads * head_dim;
                let kv = match qkv.narrow_rows(q_width, 2 * kv_width)? {
                    Some(kv_proj) => {
                        kv_proj
                            .forward(x)?
                            .reshape(&[tokens, 2 * kv_heads, head_dim])?
                    }
                    None => qkv
                        .forward(x)?
                        .reshape(&[tokens, heads + 2 * kv_heads, head_dim])?
                        .narrow(1, heads, 2 * kv_heads)?,
                };
                (
                    kv.narrow(1, 0, kv_heads)?,
                    kv.narrow(1, kv_heads, kv_heads)?,
                )
            }
            Projections::Separate { key, value, .. } => (
                key.forward(x)?.reshape(&[tokens, kv_heads, head_dim])?,
                value.forward(x)?.reshape(&[tokens, kv_heads, head_dim])?,
            ),
        };

        // Fuse key RMSNorm + optional RoPE + paged KV cache write into a single launch.
        let unbound = Tensor::unbound();
        let (cos, sin) = factors.unwrap_or((&unbound, &unbound));
        let (past, present) = context.split();
        call::<RopeKvStage>(RopeKvStageArgs {
            query: &unbound,
            key: &key,
            value: &value,
            query_weight: &unbound,
            key_weight: self.key_norm.weight(),
            cos,
            sin,
            eps: self.key_norm.eps(),
            centred: self.key_norm.is_centred(),
            interleaved: self.rotation == Rotation::Pairs,
            past,
            present,
            layer,
            lengths: &unbound,
            offsets: &unbound,
            queries: &unbound,
            slots: &unbound,
            span: crate::ops::DEFAULT_SPAN,
            out: None,
        })
    }

    /// The rotary factors a layer of this rotation turns by: `rope` for a rotating layer, none
    /// for a layer of [`Rotation::None`].
    fn factors<'r>(
        &self,
        rope: Option<(&'r Tensor, &'r Tensor)>,
        layer: usize,
    ) -> Result<Option<(&'r Tensor, &'r Tensor)>> {
        match (self.rotation, rope) {
            (Rotation::None, _) => Ok(None),
            (_, Some(rope)) => Ok(Some(rope)),
            (rotation, None) => Err(evoserve::Error::new(format!(
                "attention layer {layer} rotates by {rotation:?} and was given no rotary factors"
            ))),
        }
    }

    /// The layer's output over `x` at the context's lent coordinates or at `placement`, written
    /// directly into `out`.
    fn attend_into(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
        placement: Option<&Placement<'_>>,
        out: &mut Tensor,
    ) -> Result<Option<Axis>> {
        let Heads {
            heads,
            head_dim,
            max_kv_len,
            ..
        } = self.heads;

        // A context that releases what lies before its window must keep every key the layer's
        // window reads: the kernels read from each query's window start and would find those
        // keys' blocks released.
        if let Some(kept) = context.kept()
            && (self.window == 0 || self.window > kept)
        {
            return Err(evoserve::Error::new(format!(
                "attention layer {layer} sees {} keys a query, and its context keeps the last \
                 {kept} positions",
                match self.window {
                    0 => "all earlier".to_owned(),
                    window => window.to_string(),
                },
            )));
        }

        let factors = self.factors(rope, layer)?;
        let own = x.len();
        let tokens = match (rope, placement) {
            (Some((cos, _)), _) => cos.len(),
            (None, Some(placed)) => placed.slots.len(),
            // The step writes one slot a token, its whole sequence's under a sequence split.
            (None, None) => evoserve::context::pages(context.split().1, layer, KEYS)?
                .slots
                .len(),
        };

        let [query, key, value] = self.project(x, tokens)?;

        // Unbound factors (NoPE) select per-head normalization without rotation.
        let unbound = Tensor::unbound();
        let (cos, sin) = factors.unwrap_or((&unbound, &unbound));
        let (past, present) = context.split();

        // The context's lent coordinates, or the ones the caller places the queries at.
        let (lengths, offsets, queries, slots, span) = match placement {
            Some(placed) => (
                placed.lengths,
                placed.offsets,
                placed.queries,
                placed.slots,
                placed.span,
            ),
            None => (
                &unbound,
                &unbound,
                &unbound,
                &unbound,
                crate::ops::DEFAULT_SPAN,
            ),
        };
        let out_dtype = query.dtype();
        let mut staged_q = Tensor::unbound();
        call::<RopeKvStage>(RopeKvStageArgs {
            query: &query,
            key: &key,
            value: &value,
            query_weight: self.query_norm.weight(),
            key_weight: self.key_norm.weight(),
            cos,
            sin,
            eps: self.query_norm.eps(),
            centred: self.query_norm.is_centred(),
            interleaved: self.rotation == Rotation::Pairs,
            past,
            present,
            layer,
            lengths,
            offsets,
            queries,
            slots,
            span,
            out: Some(&mut staged_q),
        })?;
        drop((query, key, value));

        let mut attended = Tensor::temporary(&[tokens, heads, head_dim], out_dtype);
        call::<StagedAttention>(StagedAttentionArgs {
            query: &staged_q,
            past,
            present,
            layer,
            scale: self.scale,
            max_kv_len,
            out: &mut attended,
            lengths,
            offsets,
            queries,
            slots,
            span,
            window: self.window,
            unstage: true,
        })?;
        drop(staged_q);

        self.project_out_into(&attended.reshape(&[tokens, heads * head_dim])?, own, out)
    }

    fn project(&self, x: &Tensor, rows: usize) -> Result<[Tensor; 3]> {
        let Heads {
            heads,
            kv_heads,
            head_dim,
            ..
        } = self.heads;
        let split_qkv = |input: &Tensor| -> Result<[Tensor; 3]> {
            match &self.projections {
                Projections::Fused(qkv) => {
                    let projected =
                        qkv.forward(input)?
                            .reshape(&[rows, heads + 2 * kv_heads, head_dim])?;
                    Ok([
                        projected.narrow(1, 0, heads)?,
                        projected.narrow(1, heads, kv_heads)?,
                        projected.narrow(1, heads + kv_heads, kv_heads)?,
                    ])
                }
                Projections::Separate { query, key, value } => Ok([
                    query.forward(input)?.reshape(&[rows, heads, head_dim])?,
                    key.forward(input)?.reshape(&[rows, kv_heads, head_dim])?,
                    value.forward(input)?.reshape(&[rows, kv_heads, head_dim])?,
                ]),
            }
        };
        let members = self.sequence.parts as usize;
        if members <= 1 {
            return split_qkv(x);
        }

        match self.projection {
            Projection::Gather => {
                let mut gathered = Tensor::temporary(&[members * x.len(), x.width()], x.dtype());
                collective::all_gather(Axis::Sequence, x, &mut gathered)?;
                let sequence = gathered.narrow(0, 0, rows)?;
                split_qkv(&sequence)
            }
            Projection::Exchange => {
                let Projections::Separate { query, key, value } = &self.projections else {
                    return Err(evoserve::Error::new(
                        "sequence-exchange attention requires separate Q, K, and V projections",
                    ));
                };
                let own = x.len();
                // Member `m` receives block `m` of each projection's features. A projection of
                // fewer heads than members (replicated key/value heads) repeats each head for
                // the `replicas` consecutive members that share it first, `[own, heads, head_dim]`
                // → `[own, heads · replicas, head_dim]`, so block `m` is head `m / replicas`.
                let deliver =
                    |projection: &Linear, replicas: usize, out_heads: usize| -> Result<Tensor> {
                        let mut projected = projection.forward(x)?;
                        if replicas > 1 {
                            let local_heads = projected.width() / head_dim;
                            projected = projected
                                .reshape(&[own, local_heads, 1, head_dim])?
                                .broadcast_as(&[own, local_heads, replicas, head_dim])?
                                .contiguous()?
                                .reshape(&[own, local_heads * replicas * head_dim])?;
                        }
                        let block = projected.width() / members;
                        let blocks = projected
                            .reshape(&[own, members, block])?
                            .transpose(0, 1)?
                            .contiguous()?;
                        let mut received = blocks.like();
                        collective::all_to_all(Axis::Sequence, &blocks, &mut received)?;

                        received
                            .reshape(&[members * own, block])?
                            .narrow(0, 0, rows)?
                            .reshape(&[rows, out_heads, head_dim])
                    };
                Ok([
                    deliver(query, 1, heads)?,
                    deliver(key, self.kv_replicas, kv_heads)?,
                    deliver(value, self.kv_replicas, kv_heads)?,
                ])
            }
        }
    }

    fn project_out_into(
        &self,
        attended: &Tensor,
        own: usize,
        out: &mut Tensor,
    ) -> Result<Option<Axis>> {
        let members = self.sequence.parts as usize;
        if members <= 1 {
            return self.output.forward_into(attended, out);
        }

        let (rows, width) = (attended.len(), attended.width());
        let padded = members * own;
        let padding;
        let send = match padded > rows {
            true => {
                padding = concat(
                    &[
                        attended,
                        &attended.zeros_on(&[padded - rows, width], attended.dtype())?,
                    ],
                    0,
                )?;
                &padding
            }
            false => attended,
        };

        let mut received = send.like();
        collective::all_to_all(Axis::Sequence, send, &mut received)?;
        let merged = received
            .reshape(&[members, own, width])?
            .transpose(0, 1)?
            .contiguous()?
            .reshape(&[own, members * width])?;
        self.output.forward_into(&merged, out)
    }
}

/// Gated feed-forward network: `down(silu(gate(x)) · up(x))`, its intermediate features split
/// over the tensor axis: `gate` and `up` by their output features, `down` by its contraction.
pub struct Mlp {
    /// Fused `[gate_proj | up_proj]` projection (`[2 * local_intermediate, hidden]`).
    gate_up: Linear,
    local_intermediate: usize,
    down: RowLinear,
}

impl Mlp {
    /// Network from `hidden` features through `intermediate` and back.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        intermediate: usize,
        parallel: Parallel,
    ) -> Result<Self> {
        let split = match parallel {
            Parallel::Column(split) | Parallel::Row(split) => split,
            Parallel::None => Split::WHOLE,
        };
        let rows = [split.range(intermediate)];
        let local_intermediate = rows[0].len();
        let gate_up = Linear::concat(
            quantization,
            hidden,
            &[
                (weights.at("gate_proj"), &rows[..]),
                (weights.at("up_proj"), &rows[..]),
            ],
        )?;

        Ok(Self {
            gate_up,
            local_intermediate,
            down: RowLinear::new(
                weights.at("down_proj"),
                quantization,
                intermediate,
                hidden,
                split,
            )?,
        })
    }

    /// The axis the output's sum runs over, `None` for a map no rank splits.
    pub fn over(&self) -> Option<Axis> {
        self.down.over()
    }

    /// Writes this rank's addend of `down(silu(gate(x)) · up(x))` into `out`
    /// (`[rows, hidden]` contiguous), returning the axis the sum runs over.
    pub fn forward_into(&self, x: &Tensor, out: &mut Tensor) -> Result<Option<Axis>> {
        let both = self.gate_up.forward(x)?;
        let gate = both.narrow(1, 0, self.local_intermediate)?;
        let up = both.narrow(1, self.local_intermediate, self.local_intermediate)?;
        let mut hidden = Tensor::temporary(&[x.len(), self.local_intermediate], both.dtype());

        call::<SiluAndMul>(SiluAndMulArgs {
            gate: &gate,
            up: &up,
            out: &mut hidden,
        })?;
        drop((gate, up, both));

        self.down.forward_into(&hidden, out)
    }

    /// This rank's addend of `down(silu(gate(x)) · up(x))`, a sum over the tensor axis.
    pub fn forward(&self, x: &Tensor) -> Result<Partial> {
        let mut out = Tensor::temporary(&[x.len(), self.down.features()], x.dtype());
        let over = self.forward_into(x, &mut out)?;
        Ok(Partial::new(out, over))
    }

    pub(crate) fn gate_up_forward(&self, x: &Tensor) -> Result<Tensor> {
        self.gate_up.forward(x)
    }

    pub(crate) fn local_intermediate(&self) -> usize {
        self.local_intermediate
    }

    pub(crate) fn down_dense_weight(&self) -> Option<&Tensor> {
        self.down.dense_weight()
    }
}

/// A feed-forward network without a gate: `down(act(up(x)))`, its intermediate features split
/// over the tensor axis (`up` by its output features, `down` by its contraction). The
/// activation is `relu(x)²` (Ergo's, Nemotron's), evaluated in FP32 and rounded once into the
/// activations' type.
pub struct UngatedMlp {
    up: Linear,
    down: RowLinear,
}

impl UngatedMlp {
    /// The network of the projections `up` (column-split) and `down` (contraction-split), which
    /// a model reads in whatever arrangement its checkpoint stores them.
    pub fn new((up, down): (Linear, RowLinear)) -> Self {
        Self { up, down }
    }

    /// The network's two projections read from their modules `up` and `down`, stored as
    /// projections (`[output, input]`).
    pub fn of_modules(
        (up, down): (Weights<'_>, Weights<'_>),
        quantization: &Quantization,
        (hidden, intermediate): (usize, usize),
        parallel: Parallel,
    ) -> Result<Self> {
        let split = match parallel {
            Parallel::Column(split) | Parallel::Row(split) => split,
            Parallel::None => Split::WHOLE,
        };
        Ok(Self::new((
            Linear::new(
                up,
                quantization,
                hidden,
                intermediate,
                Parallel::Column(split),
            )?,
            RowLinear::new(down, quantization, intermediate, hidden, split)?,
        )))
    }

    /// The axis this network's output sum runs over (`None` for a map no rank splits).
    pub fn over(&self) -> Option<Axis> {
        self.down.over()
    }

    /// Writes this rank's addend of `down(relu(up(x))²)` into `out` (contiguous `[rows, hidden]`),
    /// returning the axis the sum runs over.
    pub fn forward_into(&self, x: &Tensor, out: &mut Tensor) -> Result<Option<Axis>> {
        let up = self.up.forward(x)?;
        if let Some(weight) = self.down.transposed_weight() {
            call::<ActLinear>(ActLinearArgs {
                input: &up,
                weight,
                activation: activation::RELU2,
                transposed: true,
                out,
            })?;
            return Ok(self.down.over());
        }
        let unbound = Tensor::unbound();
        let mut activated = Tensor::unbound();
        call::<ActAndMul>(ActAndMulArgs {
            gate: &up,
            value: &unbound,
            activation: activation::RELU2,
            stepwise: 0,
            out: &mut activated,
        })?;
        drop(up);
        self.down.forward_into(&activated, out)
    }

    /// This rank's addend of `down(relu(up(x))²)`, a sum over the tensor axis.
    pub fn forward(&self, x: &Tensor) -> Result<Partial> {
        let mut out = Tensor::temporary(&[x.len(), self.down.features()], x.dtype());
        let over = self.forward_into(x, &mut out)?;
        Ok(Partial::new(out, over))
    }
}

/// Language model head projecting `[rows, hidden]` to FP32 `[rows, vocabulary]` logits.
pub struct Head {
    projection: Linear,
    vocabulary: usize,
    rank: usize,
    ranks: usize,
    /// The element type the projection writes before its FP32 logits: the activations' type
    /// unless the model states FP32 ([`Head::fp32`]).
    product: Option<DType>,
}

impl Head {
    /// Whole head of `[vocabulary, hidden]`.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        vocabulary: usize,
    ) -> Result<Self> {
        Self::vocab_parallel(weights, quantization, hidden, vocabulary, Split::WHOLE)
    }

    /// Vocabulary-sharded head of `[vocabulary, hidden]` under `split`.
    pub fn vocab_parallel(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        vocabulary: usize,
        split: Split,
    ) -> Result<Self> {
        let rows = split.range(vocabulary);
        let ranks = split.parts as usize;
        let rank = split.index as usize;
        if ranks > 1 && rows.len() != vocabulary.div_ceil(ranks) {
            return Err(evoserve::Error::new(format!(
                "a head of {vocabulary} rows over {ranks} ranks leaves rank {} a shorter shard",
                split.index
            )));
        }
        let projection = Linear::concat(quantization, hidden, &[(weights, &[rows][..])])?;

        Ok(Self {
            projection,
            vocabulary,
            rank,
            ranks,
            product: None,
        })
    }

    /// This head computing its logits in FP32 from its activations' type: the product
    /// accumulates in FP32 and writes FP32, never rounding a logit to the activations' type (a
    /// model whose reference serves FP32 logits from a BF16 product, as Ergo's).
    #[must_use]
    pub fn fp32(mut self) -> Self {
        self.product = Some(DType::F32);
        self
    }

    /// Pure-greedy distributed argmax over TP-sharded logits for gathered `rows`: each rank
    /// computes `(max_val, min_global_idx)` over its local shard and gathers only 8 bytes/row
    /// instead of `[rows, vocabulary]` logits (eliminating full-vocab `all_gather`, `VocabUnpad`,
    /// and FP32 `Sample`). Bit-exact with full-vocabulary greedy argmax.
    pub fn greedy_argmax(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let count = rows.len();
        let mut gathered = Tensor::temporary(&[count, hidden.width()], hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;
        self.greedy_argmax_rows(&gathered)
    }

    /// Pure-greedy distributed argmax over every row of `hidden` without a preceding row gather.
    /// Respects [`Head::fp32`] so models that keep logits in FP32 run the local argmax over the
    /// same FP32 product without rounding through the activations' type.
    pub fn greedy_argmax_rows(&self, hidden: &Tensor) -> Result<Tensor> {
        let count = hidden.len();
        let shard_step = self.vocabulary.div_ceil(self.ranks);
        let rank_base = self.rank * shard_step;
        let valid_cols = shard_step.min(self.vocabulary.saturating_sub(rank_base));

        let mut tokens = Tensor::temporary(&[count], DType::U32);
        // Physical gate for fused 256-bit PDL `lm_head` + argmax: bandwidth-bound decode/draft
        // batches (`<= 8` rows) avoid materializing `[rows, shard]` logits in HBM and eliminate
        // the non-PDL cuBLASLt GEMM -> `AllReduceArgmax` drain boundary. The fused kernel rounds
        // each logit to BF16 before comparing, so it serves only a head whose logits are in the
        // activations' type; an FP32-product head ([`Head::fp32`]) compares its FP32 logits below.
        let k = hidden.width();
        if count > 0
            && self.product.is_none()
            && count <= 8
            && hidden.dtype() == DType::Bf16
            && k >= 64
            && k.is_multiple_of(64)
            && valid_cols > 0
            && let Some(weight) = self.projection.dense_weight()
            && weight.dtype() == DType::Bf16
            && weight.width() == k
            && weight.len() >= valid_cols
        {
            call::<LmHeadArgmax>(LmHeadArgmaxArgs {
                axis: Axis::Tensor as usize,
                hidden,
                weight,
                out_tok: &mut tokens,
                valid_cols,
                rank_base,
                ranks: self.ranks,
                vocab: self.vocabulary,
            })?;
            return Ok(tokens);
        }

        let local_logits = match self.product {
            Some(dtype) => self.projection.forward_as(hidden, dtype)?,
            None => self.projection.forward(hidden)?,
        };

        if self.ranks == 1 {
            let mut local_best = Tensor::temporary(&[count, 2], DType::I32);
            call::<LocalArgmax>(LocalArgmaxArgs {
                local_logits: &local_logits,
                out_best: &mut local_best,
                valid_cols,
                rank_base,
            })?;
            drop(local_logits);
            call::<ReduceArgmax>(ReduceArgmaxArgs {
                all_best: &local_best,
                out_tok: &mut tokens,
                ranks: 1,
                vocab: self.vocabulary,
            })?;
        } else {
            call::<AllReduceArgmax>(AllReduceArgmaxArgs {
                axis: Axis::Tensor as usize,
                local_logits: &local_logits,
                out_tok: &mut tokens,
                valid_cols,
                rank_base,
                ranks: self.ranks,
                vocab: self.vocabulary,
            })?;
            drop(local_logits);
        }
        Ok(tokens)
    }

    /// The rows of the vocabulary this rank's logits hold: the first token id of its shard and
    /// the shard's held columns, `(first, columns)`; the whole vocabulary on one rank.
    pub fn shard(&self) -> (usize, usize) {
        let step = self.vocabulary.div_ceil(self.ranks);
        let first = self.rank * step;
        (first, step.min(self.vocabulary.saturating_sub(first)))
    }

    /// The rows of the whole vocabulary.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// The ranks the vocabulary is split over.
    pub fn ranks(&self) -> usize {
        self.ranks
    }

    /// This rank's logits of every row of `hidden` over its shard of the vocabulary ([`Head::shard`]),
    /// `[rows, shard]` in the head's product type, gathering nothing: what a computation that
    /// reduces over the vocabulary on each rank (a distributed argmax, a drafter's chain) reads.
    pub fn local(&self, hidden: &Tensor) -> Result<Tensor> {
        match self.product {
            None => self.projection.forward(hidden),
            Some(dtype) => self.projection.forward_as(hidden, dtype),
        }
    }

    /// The whole logits of `local` rows, every rank's shard of them ([`Head::local`]) gathered
    /// over the tensor axis, `[rows, vocabulary]` F32.
    pub fn gather(&self, local: &Tensor) -> Result<Tensor> {
        let rows = local.len();
        let gathered;
        let shards = match self.ranks {
            1 => local,
            ranks => {
                let mut shards = Tensor::temporary(&[rows, local.width() * ranks], local.dtype());
                collective::all_gather(Axis::Tensor, local, &mut shards)?;
                gathered = shards;
                &gathered
            }
        };
        let mut logits = Tensor::temporary(&[rows, self.vocabulary], DType::F32);
        call::<VocabUnpad>(VocabUnpadArgs {
            projected: shards,
            vocabulary: self.vocabulary,
            ranks: self.ranks,
            out: &mut logits,
        })?;
        Ok(logits)
    }

    pub fn forward(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let mut gathered = Tensor::temporary(&[rows.len(), hidden.width()], hidden.dtype());

        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;

        self.project(&gathered)
    }

    pub fn project(&self, hidden: &Tensor) -> Result<Tensor> {
        self.gather(&self.local(hidden)?)
    }
}

/// Chooses each row's token from its logits.
pub fn sample(logits: &Tensor, sampling: &Tensor) -> Result<Tensor> {
    let mut tokens = Tensor::temporary(&[logits.len()], DType::U32);

    call::<Sample>(SampleArgs {
        logits,
        sampling,
        tokens: &mut tokens,
    })?;

    Ok(tokens)
}

/// Overwrites each row of `logits` (contiguous `[rows, vocabulary]` F32) with the distribution
/// [`sample`] draws its token from ([`Distribution`]). Call it after every operator that reads
/// the same logits as logits.
pub fn distribution(logits: &mut Tensor) -> Result<()> {
    call::<Distribution>(DistributionArgs { logits })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The heads of a model of `heads` query and `kv_heads` key/value heads of 128 elements.
    fn heads(heads: usize, kv_heads: usize) -> Heads {
        Heads {
            heads,
            kv_heads,
            head_dim: 128,
            max_kv_len: 4096,
        }
    }

    /// Rank `index` of a split of `parts`.
    fn rank(parts: u32, index: u32) -> Split {
        Split { parts, index }
    }

    /// The key/value heads the query heads of rank `index` of a split of `parts` read under the
    /// whole model's grouped-query attention, where query head `q` reads key/value head
    /// `q / (heads / kv_heads)`, and the rank's query heads are the block `index` of `parts`.
    fn read_by_queries(model: Heads, parts: usize, index: usize) -> Vec<usize> {
        let (local, group) = (model.heads / parts, model.heads / model.kv_heads);
        let mut read: Vec<usize> = (index * local..(index + 1) * local)
            .map(|query| query / group)
            .collect();
        read.dedup();
        read
    }

    /// Qwen3-30B-A3B's 32 query and 4 key/value heads: a split that divides the key/value heads
    /// gives each rank its block of them; a split of 8 or 16 holds each key/value head on 2 or 4
    /// consecutive ranks, each rank keeping that one head.
    #[test]
    fn key_value_heads_are_divided_or_replicated_by_the_split() {
        let model = heads(32, 4);
        // Each rank's key/value heads, `(start, count)`, in rank order.
        type Held = &'static [(usize, usize)];
        let cases: [(u32, usize, Held); 4] = [
            (1, 32, &[(0, 4)]),
            (2, 16, &[(0, 2), (2, 2)]),
            (4, 8, &[(0, 1), (1, 1), (2, 1), (3, 1)]),
            (
                8,
                4,
                &[
                    (0, 1),
                    (0, 1),
                    (1, 1),
                    (1, 1),
                    (2, 1),
                    (2, 1),
                    (3, 1),
                    (3, 1),
                ],
            ),
        ];
        for (parts, local_heads, held) in cases {
            for (index, &(start, count)) in held.iter().enumerate() {
                let split = rank(parts, index as u32);
                let local = model.split(split).unwrap();
                assert_eq!(
                    (local.heads, local.kv_heads, local.head_dim),
                    (local_heads, count, 128),
                    "rank {index} of {parts}"
                );
                assert_eq!(
                    model.kv_slice(split).unwrap(),
                    Slice {
                        extent: 4,
                        start,
                        count
                    },
                    "rank {index} of {parts}"
                );
            }
        }

        let sixteen = (0..16)
            .map(|index| model.kv_slice(rank(16, index)).unwrap().start)
            .collect::<Vec<_>>();
        assert_eq!(sixteen, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);
    }

    /// Every rank of every split a model's heads admit holds exactly the key/value heads its
    /// query heads read under the whole model's grouped-query attention, and as many as it
    /// attends over: the mapping of a rank's local query heads to its local key/value heads is
    /// the model's.
    #[test]
    fn a_rank_holds_the_key_value_heads_its_query_heads_read() {
        for (query, kv) in [(32, 4), (4, 2), (64, 8), (16, 1), (40, 8), (12, 4)] {
            let model = heads(query, kv);
            for parts in (1..=query).filter(|parts| query.is_multiple_of(*parts)) {
                let admitted = kv.is_multiple_of(parts) || parts.is_multiple_of(kv);
                for index in 0..parts {
                    let split = rank(parts as u32, index as u32);
                    let what =
                        format!("{query} query and {kv} key/value heads, rank {index} of {parts}");
                    if !admitted {
                        assert!(model.split(split).is_err(), "{what}");
                        continue;
                    }

                    let slice = model.kv_slice(split).unwrap();
                    let held: Vec<usize> = (slice.start..slice.start + slice.count).collect();
                    assert_eq!(held, read_by_queries(model, parts, index), "{what}");

                    // The rank's attention groups its local query heads over its local
                    // key/value heads (local query `i` reads local head `i / (heads /
                    // kv_heads)`), which must name the model's head for each of its queries.
                    let local = model.split(split).unwrap();
                    assert_eq!(local.kv_heads, slice.count, "{what}");
                    let group = local.heads / local.kv_heads;
                    for i in 0..local.heads {
                        let global = (index * local.heads + i) / (query / kv);
                        assert_eq!(slice.start + i / group, global, "{what}, local query {i}");
                    }
                }
            }
        }
    }

    /// A split that does not divide the query heads, or neither divides the key/value heads
    /// nor is a multiple of them, is refused, naming both head counts.
    #[test]
    fn a_split_that_neither_divides_nor_replicates_the_heads_is_refused() {
        let refusals = [
            // 6 does not divide 32 query heads.
            (
                heads(32, 4),
                6,
                "does not divide the 32 query heads (of 4 key/value heads)",
            ),
            // 64 ranks outnumber the 32 query heads.
            (
                heads(32, 4),
                64,
                "does not divide the 32 query heads (of 4 key/value heads)",
            ),
            // 6 divides 24 query heads but neither divides 4 key/value heads nor is a multiple.
            (
                heads(24, 4),
                6,
                "neither divides nor replicates the 4 key/value heads (of 24 query heads)",
            ),
            (
                heads(12, 6),
                4,
                "neither divides nor replicates the 6 key/value heads (of 12 query heads)",
            ),
        ];
        for (model, parts, reason) in refusals {
            for index in [0, parts - 1] {
                let split = rank(parts, index);
                let refused = model.split(split).unwrap_err().to_string();
                assert!(
                    refused.contains(&format!("a split of {parts} ranks {reason}")),
                    "{refused}"
                );
                assert!(model.kv_slice(split).is_err(), "{parts} ranks");
            }
        }
    }
}
