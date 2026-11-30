//! A gated delta + routed experts layer over hyper-connected streams as one operator
//! ([`crate::ops::GatedDeltaMoe`]), on one rank of a tensor split whose ranks each hold a block
//! of every expert's intermediate columns.

use std::ops::Range;

use evoserve::checkpoint::Weights;
use evoserve::context::Context;
use evoserve::kernel::call;
use evoserve::mesh::{Axis, DeviceMesh, Parallel};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result};

use super::gated_delta::GatedDeltaConfig;
use super::packed::{Stack, largest};
use crate::ops::{
    GatedDeltaMoe, GatedDeltaMoeArgs, GatedDeltaMoePack, GatedDeltaMoePackArgs, NVFP4_BLOCK,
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

/// Whether the device and the rank's place in `mesh` serve the fused decoder layers: compute
/// capability 10.0 (their modules are built for `sm_100a`), a tensor axis of four ranks, and each
/// rank a block of every routed expert's columns. Whether a forward's axis has the symmetric
/// buffers the operators reduce through (multicast memory of one host's ranks) is the forward's
/// to ask (`collective::symmetric_ranks`).
pub(super) fn fused_device(mesh: &DeviceMesh) -> Result<bool> {
    let expert_tensor = mesh.expert_tensor();
    // A process that serves no GPU states no device properties (a CPU-only profile run): it
    // serves no fused layer.
    let sm100 =
        evoserve::compute::properties().is_ok_and(|properties| properties.capability == (10, 0));
    Ok(sm100
        && mesh.tensor.parts == 4
        && mesh.experts.parts == 1
        && (expert_tensor.parts, expert_tensor.index) == (mesh.tensor.parts, mesh.tensor.index))
}

/// Whether `experts` and `streams` are the shapes the fused layers' kernels are written for, at
/// four ranks: four streams of 2560 with a stream gate of rank 320, 512 experts of which ten are
/// routed a token, 160 of each expert's and of the shared expert's columns a rank.
pub(super) fn fused_blocks(streams: StreamShape, experts: ExpertShape) -> bool {
    (streams.streams, streams.hidden, streams.rank) == (4, 2560, 320)
        && (experts.experts, experts.top) == (512, 10)
        && (experts.width, experts.shared) == (4 * 160, 4 * 160)
}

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
    /// Whether the operator's kernels serve this layer on this device and rank
    /// ([`fused_device`]): the shapes they are written for ([`fused_blocks`]), 16 key heads and
    /// 48 value heads of 128 with a convolution of width 4, a sigmoid output gate, its matrices
    /// stored `[value, key]` and norms of ε 10⁻⁶.
    ///
    /// # Errors
    ///
    /// The device's properties unread.
    pub fn serves(
        config: &GatedDeltaConfig,
        streams: StreamShape,
        experts: ExpertShape,
        mesh: &DeviceMesh,
    ) -> Result<bool> {
        let delta = (
            config.key_heads,
            config.value_heads,
            config.key_dim,
            config.value_dim,
        );
        Ok(fused_device(mesh)?
            && fused_blocks(streams, experts)
            && delta == (16, 48, 128, 128)
            && config.width == 4
            && config.sigmoid_gate
            && config.axes == crate::ops::axes::VALUE_KEY
            && config.eps.to_bits() == 1e-6_f32.to_bits())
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
    /// the rank, its intermediate width split as the tensor axis is), a load's, or the packing
    /// kernel's refusal of a shape it does not serve.
    pub fn new(
        weights: Weights<'_>,
        config: &GatedDeltaConfig,
        streams: StreamShape,
        experts: ExpertShape,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let tensor = mesh.tensor;
        let expert_tensor = mesh.expert_tensor();
        if mesh.experts.parts != 1
            || (expert_tensor.parts, expert_tensor.index) != (tensor.parts, tensor.index)
        {
            return Err(Error::new(format!(
                "a gated delta + routed experts layer holds a block of every expert's columns on \
                 each rank of its tensor axis, not {} expert ranks of {} column blocks",
                mesh.experts.parts, expert_tensor.parts
            )));
        }
        let width = streams.streams * streams.hidden;
        let hidden = streams.hidden;

        // The hyper-connections: down with the combine-logit rows under it, up, and the gain.
        let hyper = |at: Weights<'_>| -> Result<[Tensor; 3]> {
            Ok([
                Weights::concat(
                    &[streams.rank + streams.streams, width],
                    &[
                        (at.at("input_mix_weight_down").at("weight"), &[]),
                        (at.at("block_inject_weight").at("weight"), &[]),
                    ],
                )?,
                at.at("input_mix_weight_up")
                    .at("weight")
                    .tensor(&[width, streams.rank], Parallel::None)?,
                at.at("hc_norm")
                    .at("weight")
                    .with_dtype(DType::F32)
                    .tensor(&[width], Parallel::None)?,
            ])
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
        let mlp = weights.at("mlp");
        let shared = mlp.at("shared_expert");
        let shared_columns = tensor.range(experts.shared);
        let shared_rows = [(0, std::slice::from_ref(&shared_columns))];
        let router = Weights::concat(
            &[experts.experts + 2 * shared_columns.len() + 1, hidden],
            &[
                (mlp.at("gate").at("weight"), &[]),
                (shared.at("gate_proj").at("weight"), &shared_rows),
                (shared.at("up_proj").at("weight"), &shared_rows),
                (mlp.at("shared_expert_gate").at("weight"), &[]),
            ],
        )?;
        let shared_down = shared.at("down_proj").at("weight").select(
            &[hidden, shared_columns.len()],
            &[(1, std::slice::from_ref(&shared_columns))],
        )?;

        // The routed experts' NVFP4 shares of the rank's columns.
        let columns = tensor.range(experts.width);
        if !columns.start.is_multiple_of(NVFP4_BLOCK) || !columns.len().is_multiple_of(NVFP4_BLOCK)
        {
            return Err(Error::new(format!(
                "the experts' columns {columns:?} of the rank are no whole NVFP4 blocks"
            )));
        }
        let stack = Stack {
            experts: mlp.at("experts"),
            count: experts.experts,
            columns: &columns,
            hidden,
        };
        let up_gate = stack.up_gate("weight", 2, DType::U8)?;
        let up_gate_scales = stack.up_gate("weight_scale", NVFP4_BLOCK, DType::Fp8)?;
        let down = stack.down("weight", 2, DType::U8)?;
        let down_scales = stack.down("weight_scale", NVFP4_BLOCK, DType::Fp8)?;
        let up_gate_scale = stack
            .scales(&["gate_proj", "up_proj"], "weight_scale_2")?
            .reshape(&[2, experts.experts])?;
        let down_scale = stack.scales(&["down_proj"], "weight_scale_2")?;
        let hidden_scale = largest(&stack.scales(&["gate_proj", "up_proj"], "input_scale")?)?;
        let gated_scale = largest(&stack.scales(&["down_proj"], "input_scale")?)?;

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
            up_gate: &up_gate,
            up_gate_scales: &up_gate_scales,
            down: &down,
            down_scales: &down_scales,
            up_gate_scale: &up_gate_scale,
            down_scale: &down_scale,
            hidden_scale: &hidden_scale,
            gated_scale: &gated_scale,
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
