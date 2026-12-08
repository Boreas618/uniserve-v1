//! A gated delta + routed experts layer over hyper-connected streams as one operator
//! ([`crate::ops::GatedDeltaMoe`]), on one rank of a tensor split whose ranks each hold a block
//! of every expert's intermediate columns, at every rank shape the operator's modules are built
//! for ([`crate::ops::DeltaShape`]).

use std::ops::Range;

use hlse::checkpoint::Weights;
use hlse::context::Context;
use hlse::kernel::call;
use hlse::mesh::{Axis, DeviceMesh, Parallel};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

use super::experts::Nvfp4Stacks;
use super::fused::{
    check_expert_placement, check_nvfp4_columns, load_hyper_projections, load_router_and_shared,
    serves_eps, serves_experts, serves_placement, serves_streams,
};
use super::gated_delta::GatedDeltaConfig;
use crate::ops::{
    DeltaShape, GatedDeltaMoe, GatedDeltaMoeArgs, GatedDeltaMoePack, GatedDeltaMoePackArgs,
    TensorExt,
};

/// The routed block's shape: its experts, those a token routes to, the width of each, and the
/// shared expert's width.
#[derive(Clone, Copy, Debug)]
pub struct ExpertShape {
    pub experts: usize,
    pub top: usize,
    pub width: usize,
    pub shared: usize,
}

/// The most tokens of a step a fused decoder layer ([`GatedDeltaMoeLayer`],
/// [`super::IndexedMoeLayer`]) serves, and the most tokens of one request in it: a decode or a
/// verification of up to three drafts, never a prompt.
pub const FUSED_STEP_TOKENS: usize = 256;
pub const FUSED_SPAN: usize = 4;

/// The streams' shape: their count, the width of each and the stream gate's rank.
#[derive(Clone, Copy, Debug)]
pub struct StreamShape {
    pub streams: usize,
    pub hidden: usize,
    pub rank: usize,
}

/// One gated delta + routed experts layer on one rank: its packed weights, which the operator's
/// kernels read whole.
pub struct GatedDeltaMoeLayer {
    weights: Tensor,
    streams: StreamShape,
}

impl GatedDeltaMoeLayer {
    /// Whether the operator's kernels serve this layer on this device and rank: the device and
    /// placement of a fused layer (each rank of the tensor axis a block of every expert's
    /// columns), four streams of 2560 with a stream gate of rank 320, 512 experts of which ten
    /// are routed a token, and the key heads, value heads and routed and shared experts'
    /// intermediate columns of the axis's [`DeltaShape`] (each rank the shape's share of each);
    /// heads of 128 with a convolution of width 4, a sigmoid output gate, its matrices stored
    /// `[value, key]` and norms of ε 10⁻⁶.
    #[must_use]
    pub fn serves(
        config: &GatedDeltaConfig,
        streams: StreamShape,
        experts: ExpertShape,
        mesh: &DeviceMesh,
    ) -> bool {
        let shape = DeltaShape::of_ranks(mesh.tensor.parts as usize).is_some_and(|shape| {
            let width = shape.columns * shape.ranks;
            (config.key_heads, config.value_heads)
                == (
                    shape.key_heads * shape.ranks,
                    shape.value_heads * shape.ranks,
                )
                && serves_experts(experts, width)
        });
        serves_placement(mesh)
            && shape
            && serves_streams(streams)
            && (config.key_dim, config.value_dim) == (128, 128)
            && config.width == 4
            && config.sigmoid_gate
            && config.axes == crate::ops::axes::VALUE_KEY
            && serves_eps(config.eps)
    }

    /// The layer at `weights` (`<stack>.layers.<index>`: its `attn_hyper_connection`,
    /// `linear_attn`, `mlp_hyper_connection` and `mlp`) on the rank `mesh` places, its weights
    /// packed by [`GatedDeltaMoePack`] from the rank's shards: its heads' rows and columns of the
    /// gated delta network, its block of every expert's and of the shared expert's intermediate
    /// columns, the replicated hyper-connections and router whole. The routed experts are NVFP4
    /// with block scales, tensor scales and calibrated input scales; the activation scale of each
    /// product is the largest calibrated one of the block, so a token is encoded once whichever
    /// experts it routes to.
    ///
    /// # Errors
    ///
    /// A mesh whose ranks do not each hold every expert's block of columns (`experts` whole on
    /// the rank, its intermediate width split as the tensor axis is) or whose tensor axis is of no
    /// [`DeltaShape`], a load's, or the packing kernel's refusal of a shape it does not serve.
    pub fn new(
        weights: Weights<'_>,
        config: &GatedDeltaConfig,
        streams: StreamShape,
        experts: ExpertShape,
        routed: Nvfp4Stacks<'_>,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let tensor = mesh.tensor;
        check_expert_placement(mesh, "a gated delta + routed experts layer")?;
        let ranks = tensor.parts as usize;
        if DeltaShape::of_ranks(ranks).is_none() {
            return Err(Error::new(format!(
                "a gated delta + routed experts layer runs at {:?} ranks, not {ranks}",
                DeltaShape::SUPPORTED.map(|shape| shape.ranks)
            )));
        }
        let width = streams.streams * streams.hidden;
        let hidden = streams.hidden;

        // The hyper-connections: down with the combine-logit rows under it, up, and the gain.
        let hyper = |at: Weights<'_>| -> Result<[Tensor; 3]> {
            let (down, up) = load_hyper_projections(at.clone(), streams)?;
            let norm = at
                .at("hc_norm")
                .at("weight")
                .with_dtype(DType::F32)
                .tensor(&[width], Parallel::None)?;
            Ok([down, up, norm])
        };
        let [attn_down, attn_up, attn_norm] = hyper(weights.at("attn_hyper_connection"))?;
        let [mlp_down, mlp_up, mlp_norm] = hyper(weights.at("mlp_hyper_connection"))?;

        // The gated delta network: the rank's query, key and value channels, its gate, b and a
        // rows, as `GatedDeltaNet` reads them.
        let delta = weights.at("linear_attn");
        let keys = config.key_heads * config.key_dim;
        let slices = config.channel_slices(tensor);
        let firsts = [0, keys, 2 * keys];
        let runs: [Range<usize>; 3] = std::array::from_fn(|index| {
            let start = firsts[index] + slices[index].start;
            start..start + slices[index].count
        });
        let channels = runs.iter().map(Range::len).sum::<usize>();
        let value_run = slices[2].start..slices[2].start + slices[2].count;
        let heads = tensor.range(config.value_heads);
        let in_proj = Weights::concat(
            &[channels + value_run.len() + 2 * heads.len(), hidden],
            &[
                (delta.at("in_proj_qkv").at("weight"), &[(0, &runs[..])]),
                (
                    delta.at("in_proj_z").at("weight"),
                    &[(0, std::slice::from_ref(&value_run))],
                ),
                (
                    delta.at("in_proj_b").at("weight"),
                    &[(0, std::slice::from_ref(&heads))],
                ),
                (
                    delta.at("in_proj_a").at("weight"),
                    &[(0, std::slice::from_ref(&heads))],
                ),
            ],
        )?;
        let conv = delta
            .at("conv1d")
            .at("weight")
            .with_dtype(DType::F32)
            .select(&[channels, 1, config.width], &[(0, &runs[..])])?
            .reshape(&[channels, config.width])?;
        let per_head = |name: &str| {
            delta
                .at(name)
                .with_dtype(DType::F32)
                .select(&[heads.len()], &[(0, std::slice::from_ref(&heads))])
        };
        let (a_log, dt_bias) = (per_head("A_log")?, per_head("dt_bias")?);
        let norm = delta
            .at("norm")
            .at("weight")
            .with_dtype(DType::F32)
            .tensor(&[config.value_dim], Parallel::None)?;
        let out_proj = delta.at("out_proj").at("weight").select(
            &[hidden, value_run.len()],
            &[(1, std::slice::from_ref(&value_run))],
        )?;

        // The router, the shared expert's gate and up rows of the rank and its gate row; its down
        // projection's columns of the rank.
        let (router, shared_down) =
            load_router_and_shared(weights.at("mlp"), experts, hidden, tensor)?;

        // The routed experts' NVFP4 shares of the rank's columns, borrowed from the block's
        // already-loaded `Nvfp4FusedMoe` stacks so the checkpoint is read once.
        check_nvfp4_columns(tensor, experts.width)?;

        let mut packed = Tensor::unbound();
        call::<GatedDeltaMoePack>(GatedDeltaMoePackArgs {
            attn_down: &attn_down,
            attn_up: &attn_up,
            attn_norm: &attn_norm,
            mlp_down: &mlp_down,
            mlp_up: &mlp_up,
            mlp_norm: &mlp_norm,
            in_proj: &in_proj,
            conv: &conv,
            a_log: &a_log,
            dt_bias: &dt_bias,
            norm: &norm,
            out_proj: &out_proj,
            router: &router,
            shared_down: &shared_down,
            up_gate: &routed.up_gate.values,
            up_gate_scales: &routed.up_gate.scales,
            down: &routed.down.values,
            down_scales: &routed.down.scales,
            up_gate_scale: &routed.up_gate.scale,
            down_scale: &routed.down.scale,
            hidden_scale: routed.hidden_scale,
            gated_scale: routed.gated_scale,
            ranks,
            packed: &mut packed,
        })?;

        Ok(Self {
            weights: packed,
            streams,
        })
    }

    /// The layer over `streams`, `[tokens, C · H]`, with the output and combine logits of the
    /// block before it `pending` on them (`None` for nothing pending), its gated delta state
    /// layer `layer` of `context`: `(streams, output, logits)`, the streams the routed block
    /// read, its output, `[tokens, H]`, and its combine logits, `[tokens, C]`, pending on them,
    /// as `HyperConnection::forward` leaves a block's.
    ///
    /// # Errors
    ///
    /// The operator's refusal of a step it does not serve (more than 256 tokens, requests of
    /// other than 1 to 4 positions, or an axis without symmetric buffers).
    pub fn forward(
        &self,
        streams: &Tensor,
        pending: Option<(Tensor, Tensor)>,
        context: &mut Context,
        layer: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let tokens = streams.len();
        let dtype = streams.dtype();
        let (hidden, count) = (self.streams.hidden, self.streams.streams);
        // Nothing pending is an output of zeros: the combine adds zero to every stream.
        let (output, logits) = match pending {
            Some(pending) => pending,
            None => (
                streams.zeros_on(&[tokens, hidden], dtype)?,
                streams.zeros_on(&[tokens, count], dtype)?,
            ),
        };

        let mut streams_out = Tensor::temporary(&[tokens, count * hidden], dtype);
        let mut output_out = Tensor::temporary(&[tokens, hidden], dtype);
        let mut logits_out = Tensor::temporary(&[tokens, count], dtype);
        let (_, present) = context.split();
        call::<GatedDeltaMoe>(GatedDeltaMoeArgs {
            streams,
            output: &output,
            logits: &logits,
            weights: &self.weights,
            present,
            layer,
            axis: Axis::Tensor.code() as usize,
            streams_out: &mut streams_out,
            output_out: &mut output_out,
            logits_out: &mut logits_out,
        })?;
        Ok((streams_out, output_out, logits_out))
    }
}
