//! The weights of a routed block's held experts in the representation their checkpoint stores
//! them in ([`Stacks`]), and the routed product each representation computes with.
//!
//! A block's experts are two stacks over the experts a rank holds, in slot order
//! ([`crate::ops::moe`]): `up_gate`, each expert's up rows then its gate rows, and `down`. A
//! dense block's stacks are matrices in the BF16 routed product's layout ([`FusedMoe`]); an
//! encoded block's are its fields stacked expert by expert, each in the layout its product reads
//! ([`Nvfp4FusedMoe`], [`DequantFusedMoe`]), with every expert's tensor scales beside them. The
//! representation is the experts module's [`Scheme`], decided once at load. The layouts of the
//! trtllm-gen products ([`FusedMoe`], [`Nvfp4FusedMoe`]) pad an expert's share of its width with
//! zeros to their tiles as the base reads it, so the stacks of a rank of any tensor split hold
//! whole tiles and the products' intermediate rows are as wide as the padded stacks.

use std::ops::Range;

use evoserve::checkpoint::{Layout, Selection, Weights};
use evoserve::kernel::call;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result};

use super::moe::Held;
use crate::ops::{
    DequantFusedMoe, DequantFusedMoeArgs, DynamicScale, DynamicScaleArgs, FusedMoe, FusedMoeArgs,
    NVFP4_BLOCK, Nvfp4FusedMoe, Nvfp4FusedMoeArgs,
};
use crate::quantization::{Quantization, Scheme};

/// One encoded stack: its values, their block scales, and each held expert's tensor scales
/// (`[projections, held]` F32, unbound for an encoding without them).
pub struct Encoded {
    pub values: Tensor,
    pub scales: Tensor,
    pub scale: Tensor,
}

/// The held experts' two stacks in the representation the checkpoint stores them in.
pub enum Stacks {
    /// BF16 stacks in [`FusedMoe::UP_GATE`] and [`FusedMoe::DOWN`].
    Dense { up_gate: Tensor, down: Tensor },
    /// NVFP4 stacks with encoded activations, and the two products' activation scales (`[1]`
    /// F32 each, the largest calibrated scale over every expert of the block, so a token is
    /// encoded once whichever rank holds its experts).
    Nvfp4 {
        up_gate: Encoded,
        down: Encoded,
        hidden_scale: Tensor,
        gated_scale: Tensor,
    },
    /// Weight-only stacks decoded inside their products, each value scaled by the block of
    /// `block` (rows, columns) it lies in.
    Dequant {
        up_gate: Encoded,
        down: Encoded,
        block: (usize, usize),
    },
}

/// What a routed product reads beside the stacks: each row's routes, the leading rows that
/// hold a token, and the block's slot window.
pub struct Routes<'a> {
    pub hidden: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub live: &'a Tensor,
    pub experts: usize,
    pub first: usize,
    pub activation: usize,
}

impl Stacks {
    /// A tensor of the stacks, whose device every field lies on.
    pub fn tensor(&self) -> &Tensor {
        match self {
            Self::Dense { up_gate, .. } => up_gate,
            Self::Nvfp4 { up_gate, .. } | Self::Dequant { up_gate, .. } => &up_gate.values,
        }
    }

    /// The held experts' weighted sum of each routed row of `routes` into `out`.
    pub fn products(&self, routes: Routes<'_>, out: &mut Tensor) -> Result<()> {
        let Routes {
            hidden,
            ids,
            weights,
            live,
            experts,
            first,
            activation,
        } = routes;

        match self {
            Self::Dense { up_gate, down } => call::<FusedMoe>(FusedMoeArgs {
                hidden,
                up_gate,
                down,
                ids,
                weights,
                live,
                experts,
                first,
                activation,
                out,
            }),
            Self::Nvfp4 {
                up_gate,
                down,
                hidden_scale,
                gated_scale,
            } => call::<Nvfp4FusedMoe>(Nvfp4FusedMoeArgs {
                hidden,
                hidden_scale,
                up_gate: &up_gate.values,
                up_gate_scales: &up_gate.scales,
                up_gate_scale: &up_gate.scale,
                gated_scale,
                down: &down.values,
                down_scales: &down.scales,
                down_scale: &down.scale,
                ids,
                weights,
                live,
                experts,
                first,
                activation,
                out,
            }),
            Self::Dequant {
                up_gate,
                down,
                block: (block_rows, block_columns),
            } => call::<DequantFusedMoe>(DequantFusedMoeArgs {
                hidden,
                up_gate: &up_gate.values,
                up_gate_scales: &up_gate.scales,
                up_gate_scale: &up_gate.scale,
                down: &down.values,
                down_scales: &down.scales,
                down_scale: &down.scale,
                block_rows: *block_rows,
                block_columns: *block_columns,
                ids,
                weights,
                live,
                experts,
                first,
                activation,
                out,
            }),
        }
    }
}

/// The projections of an expert's first product, in the order its stack holds them.
const UP_GATE: [&str; 2] = ["up_proj", "gate_proj"];

impl Held {
    /// The held experts' stacks from a checkpoint that stores one module an expert at
    /// `experts` (`<experts>.<e>.{up,gate,down}_proj`, Mixtral's and Qwen3-MoE's `experts`
    /// modules), of `vocabulary` experts, in the representation `quantization` states for them:
    /// of each expert in slot order its up rows then its gate rows of `columns`, and the same
    /// columns of its down projection's contraction.
    ///
    /// # Errors
    ///
    /// A representation no routed product reads, a share of an encoded matrix that is not
    /// whole blocks of its encoding, or a load's.
    pub fn modules(
        &self,
        experts: &Weights<'_>,
        quantization: &Quantization,
        (vocabulary, hidden): (usize, usize),
        columns: &Range<usize>,
    ) -> Result<Stacks> {
        let first = self.experts.first().copied().unwrap_or(0);
        let scheme = quantization.scheme(&experts.at(first).at(UP_GATE[0]))?;
        let stack = Stack {
            held: self,
            experts,
            columns,
            hidden,
        };
        let fields = quantization.fields();

        match scheme {
            Scheme::Dense => Ok(Stacks::Dense {
                up_gate: stack.up_gate("weight", (1, 1), (experts.dtype(), FusedMoe::UP_GATE))?,
                down: stack.down("weight", (1, 1), (experts.dtype(), FusedMoe::DOWN))?,
            }),
            Scheme::Nvfp4 => {
                stack.whole(NVFP4_BLOCK)?;
                // The products tile the down stack's rows, the features, by 128. An expert's
                // width needs no such multiple: its layouts pad it ([`Nvfp4FusedMoe::UP_GATE`]).
                if !hidden.is_multiple_of(128) {
                    return Err(Error::new(format!(
                        "NVFP4 routed experts read rows of {hidden} features, which are no whole \
                         128-row tiles of their down stacks"
                    )));
                }
                let all: Vec<usize> = (0..vocabulary).collect();
                Ok(Stacks::Nvfp4 {
                    up_gate: Encoded {
                        values: stack.up_gate(
                            fields.values,
                            (1, 2),
                            (DType::U8, Nvfp4FusedMoe::UP_GATE),
                        )?,
                        scales: stack.up_gate(
                            fields.block_scale,
                            (1, NVFP4_BLOCK),
                            (DType::Fp8, Nvfp4FusedMoe::UP_GATE_SCALES),
                        )?,
                        scale: stack.scales(&self.experts, &UP_GATE, fields.tensor_scale)?,
                    },
                    down: Encoded {
                        values: stack.down(
                            fields.values,
                            (1, 2),
                            (DType::U8, Nvfp4FusedMoe::DOWN),
                        )?,
                        scales: stack.down(
                            fields.block_scale,
                            (1, NVFP4_BLOCK),
                            (DType::Fp8, Nvfp4FusedMoe::DOWN_SCALES),
                        )?,
                        scale: stack.down_scale(&self.experts, fields.tensor_scale)?,
                    },
                    hidden_scale: largest(&stack.scales(&all, &UP_GATE, fields.input_scale)?)?,
                    gated_scale: largest(&stack.scales(
                        &all,
                        &["down_proj"],
                        fields.input_scale,
                    )?)?,
                })
            }
            Scheme::Nvfp4WeightOnly => {
                stack.whole(NVFP4_BLOCK)?;
                Ok(Stacks::Dequant {
                    up_gate: Encoded {
                        values: stack.up_gate(
                            fields.values,
                            (1, 2),
                            (DType::U8, Layout::ROW_MAJOR),
                        )?,
                        scales: stack.up_gate(
                            fields.block_scale,
                            (1, NVFP4_BLOCK),
                            (DType::Fp8, Layout::ROW_MAJOR),
                        )?,
                        scale: stack.scales(&self.experts, &UP_GATE, fields.tensor_scale)?,
                    },
                    down: Encoded {
                        values: stack.down(
                            fields.values,
                            (1, 2),
                            (DType::U8, Layout::ROW_MAJOR),
                        )?,
                        scales: stack.down(
                            fields.block_scale,
                            (1, NVFP4_BLOCK),
                            (DType::Fp8, Layout::ROW_MAJOR),
                        )?,
                        scale: stack.down_scale(&self.experts, fields.tensor_scale)?,
                    },
                    block: (1, NVFP4_BLOCK),
                })
            }
            Scheme::Fp8Blocks { block } => {
                stack.whole(block)?;
                Ok(Stacks::Dequant {
                    up_gate: Encoded {
                        values: stack.up_gate("weight", (1, 1), (DType::Fp8, Layout::ROW_MAJOR))?,
                        scales: stack.up_gate(
                            "weight_scale",
                            (block, block),
                            (DType::F32, Layout::ROW_MAJOR),
                        )?,
                        scale: Tensor::unbound(),
                    },
                    down: Encoded {
                        values: stack.down("weight", (1, 1), (DType::Fp8, Layout::ROW_MAJOR))?,
                        scales: stack.down(
                            "weight_scale",
                            (block, block),
                            (DType::F32, Layout::ROW_MAJOR),
                        )?,
                        scale: Tensor::unbound(),
                    },
                    block: (block, block),
                })
            }
            Scheme::Fp8 => Err(Error::new(format!(
                "the experts at `{}` are stored as {scheme:?}, which no routed product reads",
                experts.path()
            ))),
        }
    }
}

/// The modules of a block's experts and the share of each a rank's stacks read.
struct Stack<'s, 'c> {
    held: &'s Held,
    experts: &'s Weights<'c>,
    columns: &'s Range<usize>,
    hidden: usize,
}

impl Stack<'_, '_> {
    /// Refuses a share of each expert's width that is not whole blocks of `block` elements.
    fn whole(&self, block: usize) -> Result<()> {
        match self.columns.start.is_multiple_of(block) && self.columns.len().is_multiple_of(block) {
            true => Ok(()),
            false => Err(Error::new(format!(
                "the experts at `{}`: columns {:?} of each expert are no whole blocks of {block}",
                self.experts.path(),
                self.columns
            ))),
        }
    }

    /// The `leaf` field of every held expert's up and gate projections, stacked: each
    /// projection's rows of the share, `[held, 2 · width, hidden]` in units of `per`
    /// (rows, columns) elements of the matrix.
    fn up_gate(
        &self,
        leaf: &str,
        (rows_per, columns_per): (usize, usize),
        (dtype, layout): (DType, Layout),
    ) -> Result<Tensor> {
        // One run of rows per expert projection: the share's columns of the expert's width.
        let rows = self.columns.start / rows_per..self.columns.end.div_ceil(rows_per);
        let selection = [(0, std::slice::from_ref(&rows))];
        let parts: Vec<(Weights<'_>, Selection<'_>)> = self
            .held
            .experts
            .iter()
            .flat_map(|&expert| {
                UP_GATE.map(|name| (self.field(expert, name, leaf, (dtype, layout)), &selection[..]))
            })
            .collect();
        let shape = [
            self.held.experts.len(),
            2 * rows.len(),
            self.hidden.div_ceil(columns_per),
        ];
        Weights::concat(&shape, &parts)
    }

    /// The `leaf` field of every held expert's down projection, stacked: each one's columns of
    /// the share, `[held, hidden, width]` in units of `per` (rows, columns) elements.
    fn down(
        &self,
        leaf: &str,
        (rows_per, columns_per): (usize, usize),
        (dtype, layout): (DType, Layout),
    ) -> Result<Tensor> {
        // One run of columns per expert's down projection: the share of its width.
        let columns = self.columns.start / columns_per..self.columns.end.div_ceil(columns_per);
        let selection = [(1, std::slice::from_ref(&columns))];
        let parts: Vec<(Weights<'_>, Selection<'_>)> = self
            .held
            .experts
            .iter()
            .map(|&expert| {
                (
                    self.field(expert, "down_proj", leaf, (dtype, layout)),
                    &selection[..],
                )
            })
            .collect();
        let shape = [
            self.held.experts.len(),
            self.hidden.div_ceil(rows_per),
            columns.len(),
        ];
        Weights::concat(&shape, &parts)
    }

    /// The tensor scale `leaf` of each of `experts`' down projection, one FP32 number each:
    /// `[experts]`, the `down_scale` both routed products of encoded stacks read
    /// ([`Nvfp4FusedMoe`], [`DequantFusedMoe`]). The down projection is one table, so the
    /// stack drops [`Self::scales`]' projection axis rather than passing a `[1, experts]` view.
    fn down_scale(&self, experts: &[usize], leaf: &str) -> Result<Tensor> {
        self.scales(experts, &["down_proj"], leaf)?
            .reshape(&[experts.len()])
    }

    /// The tensor scale `leaf` of each of `projections` of each of `experts`, one FP32 number
    /// each: `[projections, experts]`, each projection's table packed.
    fn scales(&self, experts: &[usize], projections: &[&str], leaf: &str) -> Result<Tensor> {
        let whole: Selection<'_> = &[];
        let parts: Vec<(Weights<'_>, Selection<'_>)> = projections
            .iter()
            .flat_map(|name| {
                experts.iter().map(move |&expert| {
                    (
                        self.field(expert, name, leaf, (DType::F32, Layout::ROW_MAJOR)),
                        whole,
                    )
                })
            })
            .collect();
        Weights::concat(&[projections.len() * experts.len()], &parts)?
            .reshape(&[projections.len(), experts.len()])
    }

    /// The field `leaf` of expert `expert`'s projection `name`, read as `dtype` in `layout`.
    fn field(&self, expert: usize, name: &str, leaf: &str, (dtype, layout): (DType, Layout)) -> Weights<'_> {
        self.experts
            .at(expert)
            .at(name)
            .at(leaf)
            .with_dtype(dtype)
            .layout(layout)
    }
}

/// The largest of the positive scales `scales`, `[1]` F32: one activation scale that encodes a
/// row for every expert of the block.
fn largest(scales: &Tensor) -> Result<Tensor> {
    let mut scale = Tensor::temporary(&[1], DType::F32);
    call::<DynamicScale>(DynamicScaleArgs {
        x: scales,
        range: 1.0,
        scale: &mut scale,
    })?;
    Ok(scale)
}
