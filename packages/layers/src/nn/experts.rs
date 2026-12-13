//! The weights of a routed block's held experts in the representation their checkpoint stores
//! them in ([`StackedExpertWeights`]), and the routed product each representation computes with.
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

use hlse::checkpoint::{AxisRuns, Layout, Weights};
use hlse::kernel::call;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

use crate::ops::{
    DequantFusedMoe, DequantFusedMoeArgs, DynamicScale, DynamicScaleArgs, FusedMoe, FusedMoeArgs,
    MX_BLOCK, Mxfp4FusedMoe, Mxfp4FusedMoeArgs, NVFP4_BLOCK, Nvfp4FusedMoe, Nvfp4FusedMoeArgs,
};
use crate::quantization::{Quantization, Scheme};

/// The experts of a routed block one rank holds.
#[derive(Clone, Debug)]
pub struct LocalExperts {
    /// The experts the rank's slots hold, in slot order: what its stacks are loaded from.
    pub experts: Vec<usize>,
    /// The first slot the rank holds: its slots are `first .. first + experts.len()`.
    pub first: usize,
    /// The slot of every expert of the block, `[experts]`: where the deployment's expert order
    /// puts it, the expert's own id without one.
    pub slots: Vec<u32>,
}

/// The runs of a checkpoint's expert axis a stack of `held`'s experts reads, in slot order: one
/// run of one expert per slot, which the deployment's expert order may permute.
pub fn expert_runs(held: &LocalExperts) -> Vec<Range<usize>> {
    held.experts
        .iter()
        .map(|expert| *expert..*expert + 1)
        .collect()
}

/// One encoded stack: its values, their block scales, and each held expert's tensor scales
/// (`[projections, held]` F32, unbound for an encoding without them).
pub struct Encoded {
    pub values: Tensor,
    pub scales: Tensor,
    pub scale: Tensor,
}

/// The held experts' two stacks in the representation the checkpoint stores them in.
pub enum StackedExpertWeights {
    /// BF16 stacks in [`FusedMoe::UP_GATE`] and [`FusedMoe::DOWN`].
    Dense { up_gate: Tensor, down: Tensor },
    /// NVFP4 stacks with encoded activations, and the two products' activation scales (`[1]`
    /// F32 each, the largest calibrated scale over every expert of the block, so a token is
    /// encoded once whichever rank holds its experts).
    Nvfp4 {
        product: Box<dyn Nvfp4Product>,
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
    /// MXFP4 stacks (E2M1 codes under UE8M0 block scales of 32) with MXFP8-encoded activations
    /// ([`Mxfp4FusedMoe`]); `up` holds a gated activation's up rows then gate rows, a non-gated
    /// one's rows alone. Their `scale` fields are unbound: the block scales are the whole
    /// scaling.
    Mxfp4 { up: Encoded, down: Encoded },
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
    /// Each held expert's RMSNorm weight of its routes' outputs (`[held, hidden]` F32) and the
    /// norm's epsilon, for a block whose experts normalize their outputs before the weighted
    /// sum; unbound for a block that does not.
    pub norm: (&'a Tensor, f32),
}

/// The expert product declares the value and block-scale layouts of both projections.
/// Fused and ordinary forwards share the matrices the loader registers in those layouts.
pub trait Nvfp4Product: Send + Sync {
    fn up_gate(&self) -> (Layout, Layout);
    fn down(&self) -> (Layout, Layout);
    fn forward(&self, args: Nvfp4FusedMoeArgs<'_>) -> Result<()>;
}

impl Nvfp4Product for Nvfp4FusedMoe {
    fn up_gate(&self) -> (Layout, Layout) {
        (Self::UP_GATE, Self::UP_GATE_SCALES)
    }

    fn down(&self) -> (Layout, Layout) {
        (Self::DOWN, Self::DOWN_SCALES)
    }

    fn forward(&self, args: Nvfp4FusedMoeArgs<'_>) -> Result<()> {
        call::<Self>(args)
    }
}

/// Fused kernels borrow the four matrices and their quantization scales from the expert product.
#[derive(Clone, Copy)]
pub struct Nvfp4Stacks<'a> {
    pub up_gate: &'a Encoded,
    pub down: &'a Encoded,
    pub hidden_scale: &'a Tensor,
    pub gated_scale: &'a Tensor,
}

impl StackedExpertWeights {
    /// The NVFP4 stacks when this block holds NVFP4 routed experts.
    pub fn nvfp4(&self) -> Option<Nvfp4Stacks<'_>> {
        match self {
            Self::Nvfp4 {
                up_gate,
                down,
                hidden_scale,
                gated_scale,
                ..
            } => Some(Nvfp4Stacks {
                up_gate,
                down,
                hidden_scale,
                gated_scale,
            }),
            _ => None,
        }
    }

    /// A tensor of the stacks, whose device every field lies on.
    pub fn tensor(&self) -> &Tensor {
        match self {
            Self::Dense { up_gate, .. } => up_gate,
            Self::Nvfp4 { up_gate, .. } | Self::Dequant { up_gate, .. } => &up_gate.values,
            Self::Mxfp4 { up, .. } => &up.values,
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
            norm: (norm, eps),
        } = routes;

        // Only the MXFP4 products normalize each route before the weighted sum.
        if norm.is_bound() && !matches!(self, Self::Mxfp4 { .. }) {
            return Err(Error::new(
                "a per-expert output norm is computed by the MXFP4 routed products alone",
            ));
        }
        match self {
            Self::Mxfp4 { up, down } => call::<Mxfp4FusedMoe>(Mxfp4FusedMoeArgs {
                hidden,
                up: &up.values,
                up_scales: &up.scales,
                down: &down.values,
                down_scales: &down.scales,
                ids,
                weights,
                live,
                norm,
                eps,
                experts,
                first,
                activation,
                out,
            }),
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
                product,
            } => product.forward(Nvfp4FusedMoeArgs {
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

impl LocalExperts {
    /// Direct expert indexing requires all experts on this rank in expert-id order.
    pub fn identity(&self, vocabulary: usize) -> bool {
        self.first == 0 && self.experts.iter().copied().eq(0..vocabulary)
    }

    /// The held experts' BF16 stacks from a Hugging Face checkpoint's own stacks at `experts`:
    /// `gate_up_proj` of `[vocabulary, 2 · intermediate, hidden]` (each expert's gate rows, then
    /// its up rows) and `down_proj` of `[vocabulary, hidden, intermediate]` (Qwen3.6's routed
    /// experts, Qwen3.8 Flash Next's drafter's). The first product reads each expert's up rows
    /// before its gate rows, so the stack is read with its halves in that order: the up rows
    /// (`intermediate..2 · intermediate`) then the gate rows (`0..intermediate`), both of the
    /// rank's `columns`, of the held experts in slot order and in the layout the routed product
    /// reads (`FusedMoe::UP_GATE`, `FusedMoe::DOWN`); and the same columns of `down_proj`'s
    /// contraction. The base arranges the weights once as it reads them.
    ///
    /// # Errors
    ///
    /// StackedExpertWeights the checkpoint lacks, or of other extents.
    pub fn stacked(
        &self,
        experts: &Weights<'_>,
        (hidden, intermediate): (usize, usize),
        columns: &Range<usize>,
    ) -> Result<StackedExpertWeights> {
        let width = columns.len();
        let runs = expert_runs(self);
        let halves = [
            intermediate + columns.start..intermediate + columns.end,
            columns.clone(),
        ];
        let up_gate = experts
            .at("gate_up_proj")
            .layout(FusedMoe::UP_GATE)
            .select(
                &[runs.len(), 2 * width, hidden],
                &[(0, runs.as_slice()), (1, halves.as_slice())],
            )?;
        let down = experts.at("down_proj").layout(FusedMoe::DOWN).select(
            &[runs.len(), hidden, width],
            &[(0, runs.as_slice()), (2, std::slice::from_ref(columns))],
        )?;
        Ok(StackedExpertWeights::Dense { up_gate, down })
    }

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
    ) -> Result<StackedExpertWeights> {
        self.modules_with(
            experts,
            quantization,
            (vocabulary, hidden),
            columns,
            Nvfp4FusedMoe,
        )
    }

    /// Only NVFP4 weights with NVFP4 activations use the supplied product and layouts.
    pub fn modules_with(
        &self,
        experts: &Weights<'_>,
        quantization: &Quantization,
        (vocabulary, hidden): (usize, usize),
        columns: &Range<usize>,
        product: impl Nvfp4Product + 'static,
    ) -> Result<StackedExpertWeights> {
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
            Scheme::Dense => Ok(StackedExpertWeights::Dense {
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
                let (up_gate, up_gate_scales) = product.up_gate();
                let (down, down_scales) = product.down();
                Ok(StackedExpertWeights::Nvfp4 {
                    product: Box::new(product),
                    up_gate: Encoded {
                        values: stack.up_gate(fields.values, (1, 2), (DType::U8, up_gate))?,
                        scales: stack.up_gate(
                            fields.block_scale,
                            (1, NVFP4_BLOCK),
                            (DType::Fp8, up_gate_scales),
                        )?,
                        scale: stack.scales(&self.experts, &UP_GATE, fields.tensor_scale)?,
                    },
                    down: Encoded {
                        values: stack.down(fields.values, (1, 2), (DType::U8, down))?,
                        scales: stack.down(
                            fields.block_scale,
                            (1, NVFP4_BLOCK),
                            (DType::Fp8, down_scales),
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
                Ok(StackedExpertWeights::Dequant {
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
                Ok(StackedExpertWeights::Dequant {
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
            Scheme::Fp8 | Scheme::Mxfp4 => Err(Error::new(format!(
                "the experts at `{}` are stored as {scheme:?}, which no per-module routed product \
                 reads",
                experts.path()
            ))),
        }
    }
}

/// The runs of one axis a read selects.
type Run<'r> = (usize, &'r [Range<usize>]);

/// The names a checkpoint stores a block's stacked MXFP4 experts under, beside the block's
/// module: one tensor a projection, `[experts, rows, columns / 2]` U8 E2M1 codes, and its UE8M0
/// block scales `[experts, rows, columns / 32]` U8 (Ergo's `up_proj` and `up_proj_scale`).
#[derive(Clone, Copy, Debug)]
pub struct StackedNames {
    /// The first product's codes and scales: a gated activation's up rows then gate rows, or a
    /// non-gated one's rows.
    pub up: (&'static str, &'static str),
    /// The second product's codes and scales.
    pub down: (&'static str, &'static str),
}

impl LocalExperts {
    /// The held experts' MXFP4 stacks from a checkpoint that stores each projection of a block's
    /// experts as one stacked tensor at `block` (`names`), the first product's rows for
    /// `activation`: of each expert in slot order its rows of `columns` of the width, and the
    /// same columns of its down projection's contraction, in the layouts the products read
    /// ([`Mxfp4FusedMoe`]).
    ///
    /// # Errors
    ///
    /// A share of each expert's width that is not whole scale blocks, or a load's.
    pub fn stacked_mxfp4(
        &self,
        block: &Weights<'_>,
        names: StackedNames,
        (hidden, width): (usize, usize),
        columns: &Range<usize>,
        activation: usize,
    ) -> Result<StackedExpertWeights> {
        if !columns.start.is_multiple_of(MX_BLOCK) || !columns.len().is_multiple_of(MX_BLOCK) {
            return Err(Error::new(format!(
                "the experts at `{}`: columns {columns:?} of each expert are no whole blocks of \
                 {MX_BLOCK}",
                block.path()
            )));
        }
        let gated = crate::ops::activation::gated(activation);
        let halves = if gated { 2 } else { 1 };

        // The first product: each expert's rows of the share (in each half of a gated stack),
        // whole along the hidden contraction; the second: each expert's columns of the share
        // along its contraction.
        let up_rows: Vec<Range<usize>> = (0..halves)
            .map(|half| half * width + columns.start..half * width + columns.end)
            .collect();
        let up = |leaf: &str, per: usize, layout: Layout| -> Result<Tensor> {
            let field = block.at(leaf).with_dtype(DType::U8).layout(layout);
            let shape = [self.experts.len(), halves * columns.len(), hidden / per];
            self.stacked_field(&field, (1, &up_rows), &shape)
        };
        let down = |leaf: &str, per: usize, layout: Layout| -> Result<Tensor> {
            let field = block.at(leaf).with_dtype(DType::U8).layout(layout);
            let share = columns.start / per..columns.end / per;
            let shape = [self.experts.len(), hidden, share.len()];
            self.stacked_field(&field, (2, std::slice::from_ref(&share)), &shape)
        };

        Ok(StackedExpertWeights::Mxfp4 {
            up: Encoded {
                values: up(names.up.0, 2, Mxfp4FusedMoe::up(activation))?,
                scales: up(names.up.1, MX_BLOCK, Mxfp4FusedMoe::up_scales(activation))?,
                scale: Tensor::unbound(),
            },
            down: Encoded {
                values: down(names.down.0, 2, Mxfp4FusedMoe::DOWN)?,
                scales: down(names.down.1, MX_BLOCK, Mxfp4FusedMoe::DOWN_SCALES)?,
                scale: Tensor::unbound(),
            },
        })
    }

    /// Each held expert's row of the per-expert table `field` (`[experts, width]`, such as each
    /// expert's output norm weight), in slot order: `[held, width]`.
    ///
    /// # Errors
    ///
    /// The load's.
    pub fn rows(&self, field: &Weights<'_>, width: usize) -> Result<Tensor> {
        let whole = 0..width;
        self.stacked_field(
            field,
            (1, std::slice::from_ref(&whole)),
            &[self.experts.len(), width],
        )
    }

    /// The held experts' entries of the stacked tensor `field`, in slot order, each its `runs`
    /// along `axis`, concatenated into `shape`.
    fn stacked_field(
        &self,
        field: &Weights<'_>,
        (axis, runs): Run<'_>,
        shape: &[usize],
    ) -> Result<Tensor> {
        let experts: Vec<Range<usize>> = self
            .experts
            .iter()
            .map(|&expert| expert..expert + 1)
            .collect();
        let selections: Vec<[Run<'_>; 2]> = experts
            .iter()
            .map(|expert| [(0, std::slice::from_ref(expert)), (axis, runs)])
            .collect();
        let parts: Vec<(Weights<'_>, AxisRuns<'_>)> = selections
            .iter()
            .map(|selection| (field.clone(), &selection[..]))
            .collect();
        Weights::concat(shape, &parts)
    }
}

/// The modules of a block's experts and the share of each a rank's stacks read.
struct Stack<'s, 'c> {
    held: &'s LocalExperts,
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
        let parts: Vec<(Weights<'_>, AxisRuns<'_>)> = self
            .held
            .experts
            .iter()
            .flat_map(|&expert| {
                UP_GATE.map(|name| {
                    (
                        self.field(expert, name, leaf, (dtype, layout)),
                        &selection[..],
                    )
                })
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
        let parts: Vec<(Weights<'_>, AxisRuns<'_>)> = self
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
        let whole: AxisRuns<'_> = &[];
        let parts: Vec<(Weights<'_>, AxisRuns<'_>)> = projections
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
    fn field(
        &self,
        expert: usize,
        name: &str,
        leaf: &str,
        (dtype, layout): (DType, Layout),
    ) -> Weights<'_> {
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
