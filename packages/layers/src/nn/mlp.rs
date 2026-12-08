//! Dense feed-forward layers: gated SwiGLU (`Mlp`) and ungated ReLU² (`UngatedMlp`).

use hlse::Result;
use hlse::checkpoint::Weights;
use hlse::kernel::call;
use hlse::mesh::{Axis, Parallel};
use hlse::tensor::Tensor;

use super::linear::{Linear, Partial, RowLinear, split_of};
use crate::ops::{
    ActAndMul, ActAndMulArgs, ActLinear, ActLinearArgs, SiluAndMul, SiluAndMulArgs, activation,
};
use crate::quantization::Quantization;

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
        let split = split_of(parallel);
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

    /// This rank's addend of `down(silu(gate(x)) · up(x))`, a sum over the tensor axis.
    pub fn forward(&self, x: &Tensor) -> Result<Partial> {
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

        let mut out = Tensor::temporary(&[x.len(), self.down.features()], x.dtype());
        let over = self.down.forward_into(&hidden, &mut out)?;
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
        let split = split_of(parallel);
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

    /// This rank's addend of `down(relu(up(x))²)`, a sum over the tensor axis.
    pub fn forward(&self, x: &Tensor) -> Result<Partial> {
        let mut out = Tensor::temporary(&[x.len(), self.down.features()], x.dtype());
        let up = self.up.forward(x)?;
        if let Some(weight) = self.down.transposed_weight() {
            call::<ActLinear>(ActLinearArgs {
                input: &up,
                weight,
                activation: activation::RELU2,
                transposed: true,
                out: &mut out,
            })?;
            return Ok(Partial::new(out, self.down.over()));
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
        let over = self.down.forward_into(&activated, &mut out)?;
        Ok(Partial::new(out, over))
    }
}
