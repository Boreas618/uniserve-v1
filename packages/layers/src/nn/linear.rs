//! Linear projections (`Linear`, `RowLinear`) and unreduced distributed sums (`Partial`).

use std::ops::Range;

use hlse::Result;
use hlse::checkpoint::{Selection, Weights};
use hlse::kernel::call;
use hlse::mesh::{Axis, Parallel, Split};
use hlse::tensor::{DType, Tensor};

use super::quantized::{ProjectionShard, Weight};
use crate::ops::{AllReduce, AllReduceArgs, TensorExt, concat};
use crate::quantization::{Quantization, Scheme};

/// Extracts the [`Split`] from a parallel sharding specification (`Split::WHOLE` for `None`).
pub(super) fn split_of(parallel: Parallel) -> Split {
    match parallel {
        Parallel::Column(split) | Parallel::Row(split) => split,
        Parallel::None => Split::WHOLE,
    }
}

/// The value of a layer whose ranks each computed an addend of it: the sum over the ranks of a
/// mesh axis of each rank's `addend`, the reduction not yet taken (PyTorch DTensor's `Partial`
/// sharding). A map whose contraction is split over an axis ([`RowLinear`]) outputs one; a
/// sum over no axis (a map no rank splits, a split of one rank) is its addend.
///
/// The consumer takes the reduction: [`Partial::reduce`] alone, or inside its own kernel, as
/// [`super::RmsNorm::add`] folds the sum into the residual stream it normalizes. Addends of the
/// same axis add before one reduction ([`Partial::addend`]), so a layer of several split maps
/// reduces once.
#[must_use = "a partial sum is reduced, by its consumer or `reduce`, before its value is read"]
#[derive(Debug)]
pub struct Partial {
    pub(super) addend: Tensor,
    pub(super) over: Option<Axis>,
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
        let share = ProjectionShard::of(whole_rows(parallel)?, (output, input));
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
        let share = ProjectionShard::of(whole_rows(parallel)?, (output, input));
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
                    let share = ProjectionShard::rows(rows.to_vec(), input);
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
            _ => Err(hlse::Error::new(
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
        Parallel::Row(split) if split.parts > 1 => Err(hlse::Error::new(format!(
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
        let share = ProjectionShard::of(Parallel::Row(split), (output, input));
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
        let share = ProjectionShard::of(Parallel::Row(split), (output, input));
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
