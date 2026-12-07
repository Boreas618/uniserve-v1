//! One decoder layer of the stack (and the drafter's layer): its PLE layer, its token mixer and
//! its routed block, each read through a hyper-connection, or the same computation as one fused
//! operator where the device and the rank's place serve it.

use std::ops::Range;

use layers::nn::{
    Columns, ExpertShape, GatedDeltaMoeLayer, GatedDeltaNet, HyperConnection, IndexedMoeLayer,
    IndexedShape, Linear, Moe, PleLayer, Rotary, Routing, RowLinear, SparseMoe, StreamShape,
};
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::attention::{Attention, Placement};
use crate::config::{LayerType, TextConfig};

/// The contexts one decoder layer reads and writes: the decoder stack's, or the drafter's draft
/// cache and ring, which keep no recurrent state.
pub struct LayerContexts<'a> {
    pub kv: &'a mut Context,
    pub ring: &'a mut Context,
    /// The gated delta layers' and the PLE layers' contexts, which only the decoder stack keeps.
    pub recurrent: Option<(&'a mut Context, &'a mut Context)>,
}

/// What a decoder layer mixes its tokens with. Both mixers hold hundreds of bytes of weights'
/// handles and shapes, of very different sizes, so each is boxed and every layer's mixer is one
/// pointer.
enum Mixer {
    Attention(Box<Attention>),
    Linear(Box<GatedDeltaNet>),
}

/// A decoder layer's token mixer, routed block and both hyper-connection reads as one fused
/// operator, where the device, the rank's place and the layer's shapes serve it
/// ([`GatedDeltaMoeLayer::serves`], [`IndexedMoeLayer::serves`]). A step of one stride (a decode,
/// a verification) takes it; every other step, a prompt among them, takes the layer's modules.
enum Fused {
    GatedDelta(Box<GatedDeltaMoeLayer>),
    Indexed(Box<IndexedMoeLayer>),
}

/// One decoder layer over hyper-connected streams: its PLE layer when it holds one, a token
/// mixer and the routed feed-forward block, each read through its own hyper-connection, and the
/// same computation as one fused operator where it is served.
pub struct DecoderLayer {
    ple: Option<(PleLayer, usize)>,
    attn_hyper_connection: HyperConnection,
    mixer: Mixer,
    mlp_hyper_connection: HyperConnection,
    mlp: SparseMoe,
    fused: Option<Fused>,
    /// The layer's place among the layers of its mixer: its layer of the contexts it reads.
    ordinal: usize,
    /// The residual streams.
    streams: usize,
    /// M-RoPE coordinate axis count (used by fused indexed attention when rotary tables are skipped).
    mrope_axes: usize,
}

impl DecoderLayer {
    /// The layer at `weights` (`<stack>.layers.<index>`), mixing with `kind`, the `ordinal`-th
    /// layer of that kind, with the PLE layer of dense id `ple` when it holds one, at the rank
    /// `mesh` places. `block` names its routed block among the model's routed layers, or is
    /// empty for a layer outside the decoder stack (the drafter's), which keeps an attention ring
    /// of `capacity` rows and holds no fused operator.
    pub fn new(
        config: &TextConfig,
        weights: Weights<'_>,
        quantization: &Quantization,
        mesh: &DeviceMesh,
        (kind, ordinal, ple): (LayerType, usize, Option<usize>),
        (block, capacity): (String, usize),
    ) -> Result<Self> {
        let stacked = block.is_empty();
        let eps = config.rms_norm_eps;
        let shape = (config.hidden_size, config.hc_count, config.hc_lowrank);

        let mixer = match kind {
            LayerType::FullAttention => Mixer::Attention(Box::new(Attention::new(
                config,
                weights.at("self_attn"),
                quantization,
                mesh,
                capacity,
            )?)),
            LayerType::LinearAttention => Mixer::Linear(Box::new(GatedDeltaNet::new(
                config.gated_delta(weights.dtype()),
                weights.at("linear_attn"),
                quantization,
                config.hidden_size,
                mesh,
            )?)),
        };
        let mlp = sparse_moe(config, weights.at("mlp"), quantization, mesh, block)?;
        let fused = match (stacked, mlp.nvfp4_stacks()) {
            (false, Some(routed)) => fused(config, weights.clone(), kind, routed, mesh)?,
            _ => None,
        };
        let ple = match ple {
            Some(id) => Some((
                PleLayer::new(&config.ple_config(), weights.at("ple"), mesh.tensor)?,
                id,
            )),
            None => None,
        };

        Ok(Self {
            ple,
            attn_hyper_connection: HyperConnection::new(
                weights.at("attn_hyper_connection"),
                quantization,
                shape,
                eps,
                true,
            )?,
            mixer,
            mlp_hyper_connection: HyperConnection::new(
                weights.at("mlp_hyper_connection"),
                quantization,
                shape,
                eps,
                true,
            )?,
            mlp,
            fused,
            ordinal,
            streams: config.hc_count,
            mrope_axes: config.mrope_axes(),
        })
    }

    /// Whether the layer holds a PLE layer.
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    /// Whether the layer holds its fused operator.
    pub fn is_fused(&self) -> bool {
        self.fused.is_some()
    }

    /// The layer's routed block over `input`, `[tokens, H]`, the rows its hyper-connection read,
    /// reduced over the ranks: the block a fused attention stage leaves to compute, having mixed
    /// the tokens and read the block's input itself.
    pub(crate) fn feed_forward(&self, input: &Tensor) -> Result<Tensor> {
        self.mlp.forward(input)?.reduce()
    }

    /// The layer over `streams`, `[tokens, C · H]`, the streams the block before read, with
    /// that block's output and combine logits `pending` on them (`None` for a stack's first
    /// layer): `(streams, output, logits)`, the streams its feed-forward block read, the block's
    /// output, `[tokens, H]`, not yet folded into them, and the logits it is folded by.
    ///
    /// `rope` is the step's `(cos, sin)` factors of `coordinates` under `rotary`, `columns` its
    /// per-token columns and `context` each token's n-gram context, which a layer with a PLE
    /// layer reads. `fused` states that the step is one the fused operator serves, which a layer
    /// that holds it then computes with. An attention layer writes and reads `contexts` at the
    /// step's columns or those `placement` states (a drafter's chained pass).
    #[expect(
        clippy::too_many_arguments,
        reason = "the tensors a decoder layer reads and the contexts it writes"
    )]
    pub fn forward(
        &self,
        streams: Tensor,
        pending: Option<(Tensor, Tensor)>,
        rope: (&Tensor, &Tensor),
        rotary: &Rotary,
        coordinates: &Tensor,
        columns: &Columns,
        context: Option<&Tensor>,
        contexts: LayerContexts<'_>,
        (fused, placement): (bool, Placement<'_>),
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let LayerContexts {
            kv,
            ring,
            recurrent,
        } = contexts;
        let mut recurrent = recurrent;
        // A PLE layer reads the streams themselves, so what is pending on them is folded first.
        let (streams, pending) = match &self.ple {
            None => (streams, pending),
            Some((ple, id)) => {
                let folded = match pending {
                    Some((output, logits)) => {
                        HyperConnection::combine(&streams, &output, &logits, self.streams)?
                    }
                    None => streams,
                };
                let context =
                    context.ok_or_else(|| Error::new("a PLE layer reads an n-gram context"))?;
                let (_, windows) = recurrent
                    .as_mut()
                    .ok_or_else(|| Error::new("a PLE layer of a stack that keeps no windows"))?;
                let sum = ple.forward_add(&folded, context, windows, *id)?;
                (sum, None)
            }
        };

        match (&self.fused, fused) {
            (Some(Fused::GatedDelta(layer)), true) => {
                let (gdn, _) = recurrent
                    .as_mut()
                    .ok_or_else(|| Error::new("a gated delta layer of a stack of no state"))?;
                return layer
                    .forward(&streams, pending, gdn, self.ordinal)
                    .map_err(|error| at("the fused gated delta layer", error));
            }
            (Some(Fused::Indexed(layer)), true) => {
                let axes = match coordinates.is_bound() {
                    true => coordinates.shape()[0],
                    false => self.mrope_axes,
                };
                return layer
                    .forward(
                        &streams,
                        pending,
                        columns,
                        (rotary.inv_freq(), axes),
                        kv,
                        ring,
                        self.ordinal,
                    )
                    .map_err(|error| at("the fused indexed attention layer", error));
            }
            _ => {}
        }

        let (streams, input, logits) = self.attn_hyper_connection.forward(streams, pending)?;
        let logits = logits.ok_or_else(|| Error::new("a block's read states combine logits"))?;

        // The hyper connection mixes whole outputs: each sum is reduced before it.
        let mixed = match &self.mixer {
            Mixer::Linear(network) => {
                let (gdn, _) = recurrent
                    .as_mut()
                    .ok_or_else(|| Error::new("a gated delta layer of a stack of no state"))?;
                network
                    .forward(&input, gdn, self.ordinal)
                    .map_err(|error| at("the gated delta network", error))?
            }
            Mixer::Attention(attention) => attention
                .forward(
                    &input,
                    rope,
                    rotary,
                    coordinates,
                    columns,
                    kv,
                    ring,
                    self.ordinal,
                    placement,
                )
                .map_err(|error| at("the indexed attention", error))?,
        }
        .reduce()?;
        drop(input);

        let (streams, input, logits) = self
            .mlp_hyper_connection
            .forward(streams, Some((mixed, logits)))?;
        let logits = logits.ok_or_else(|| Error::new("a block's read states combine logits"))?;

        let output = self
            .mlp
            .forward(&input)
            .map_err(|error| at("the routed block", error))?
            .reduce()?;
        Ok((streams, output, logits))
    }
}

/// `error` of a decoder layer's `part`, named so a refusal points at the computation that made
/// it.
fn at(part: &str, error: Error) -> Error {
    Error::new(format!("{part}: {error}"))
}

/// The fused operator of the layer at `weights` mixing with `kind`, where its kernels serve the
/// layer on this device and rank; `None` otherwise.
fn fused(
    config: &TextConfig,
    weights: Weights<'_>,
    kind: LayerType,
    routed: layers::nn::Nvfp4Stacks<'_>,
    mesh: &DeviceMesh,
) -> Result<Option<Fused>> {
    let streams = StreamShape {
        streams: config.hc_count,
        hidden: config.hidden_size,
        rank: config.hc_lowrank,
    };
    let experts = ExpertShape {
        experts: config.num_experts,
        top: config.num_experts_per_tok,
        width: config.moe_intermediate_size,
        shared: config.shared_expert_intermediate_size,
    };
    Ok(match kind {
        LayerType::LinearAttention => {
            let delta = config.gated_delta(weights.dtype());
            match GatedDeltaMoeLayer::serves(&delta, streams, experts, mesh) {
                true => Some(Fused::GatedDelta(Box::new(GatedDeltaMoeLayer::new(
                    weights, &delta, streams, experts, routed, mesh,
                )?))),
                false => None,
            }
        }
        LayerType::FullAttention => {
            let attention = IndexedShape {
                heads: config.num_attention_heads,
                kv_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                index_heads: config.indexer_n_heads,
                index_dim: config.indexer_head_dim,
                ratio: config.indexer_compress_ratio,
                budget: config.indexer_budget,
                capacity: config.ring_capacity(),
            };
            let eps = config.rms_norm_eps;
            match IndexedMoeLayer::serves(streams, attention, experts, eps, mesh)? {
                true => Some(Fused::Indexed(Box::new(IndexedMoeLayer::new(
                    weights, streams, attention, experts, routed, mesh,
                )?))),
                false => None,
            }
        }
    })
}

/// A layer's routed experts and its shared expert at `weights` (`<layer>.mlp`), at the rank
/// `mesh` places: the experts one module an expert, the shared expert's gate and up projections
/// apart.
///
/// The rank holds the expert axis's window of the block's slots ([`DeviceMesh::experts`]), each
/// slot the expert the deployment's order places there, and its block of each expert's width
/// ([`DeviceMesh::expert_tensor`]); the shared expert is split as a dense layer is, over the
/// whole tensor group.
fn sparse_moe(
    config: &TextConfig,
    weights: Weights<'_>,
    quantization: &Quantization,
    mesh: &DeviceMesh,
    block: String,
) -> Result<SparseMoe> {
    let (experts, intermediate) = (config.num_experts, config.moe_intermediate_size);
    let width = mesh.expert_tensor();
    if !experts.is_multiple_of(mesh.experts.parts as usize)
        || !intermediate.is_multiple_of(width.parts as usize)
    {
        return Err(Error::new(format!(
            "{experts} experts of {intermediate} columns over {} expert and {} tensor ranks",
            mesh.experts.parts, width.parts
        )));
    }

    let routing = Routing {
        experts,
        top: config.num_experts_per_tok,
        // The router's weights are the softmax over the selected logits.
        renormalize: true,
        // The block routes one row of the hidden width a token, read through the layer's
        // hyper-connection: not the forward's streams, which are `hc_count` times as wide.
        hidden: config.hidden_size,
        block,
    };
    let columns = width.range(intermediate);
    let held = routing.held(mesh, columns.len())?;
    // The decoder stack's experts are stored one module an expert (NVFP4); the drafter's as
    // Hugging Face's two BF16 stacks.
    let stacks = weights.at("experts");
    let stacks = match stacks.at("gate_up_proj").holds()? {
        true => held.stacked(&stacks, (config.hidden_size, intermediate), &columns)?,
        false => held.modules(
            &stacks,
            quantization,
            (experts, config.hidden_size),
            &columns,
        )?,
    };
    // Fuse the MoE router (`[experts, hidden]`), shared-expert gate padded to 8 rows (keeping `N`
    // and every strided output slice 16-byte aligned for Blackwell `tcgen05` GEMM, `topk_softmax`,
    // and `silu_and_mul`), and shared-expert `gate_proj` + `up_proj` into one input projection
    // (eliminating two GEMMs per MTP/unfused layer).
    let shared_rows = mesh.tensor.range(config.shared_expert_intermediate_size);
    let local_shared = shared_rows.len();
    let gate_stride = (experts + 1).next_multiple_of(8) - experts;
    let gate_run = 0..experts;
    let shared_gate_runs: Vec<Range<usize>> = (0..gate_stride).map(|_| 0..1).collect();
    let shared_runs = std::slice::from_ref(&shared_rows);
    let shared_weights = weights.at("shared_expert");
    let fused_in = Linear::concat(
        quantization,
        config.hidden_size,
        &[
            (weights.at("gate"), std::slice::from_ref(&gate_run)),
            (
                weights.at("shared_expert_gate"),
                shared_gate_runs.as_slice(),
            ),
            (shared_weights.at("gate_proj"), shared_runs),
            (shared_weights.at("up_proj"), shared_runs),
        ],
    )?;
    let shared_down = RowLinear::new(
        shared_weights.at("down_proj"),
        quantization,
        config.shared_expert_intermediate_size,
        config.hidden_size,
        mesh.tensor,
    )?;

    Ok(SparseMoe::fused_with_shared(
        Moe::new(stacks, routing, &held, mesh)?,
        fused_in,
        gate_stride,
        local_shared,
        shared_down,
    ))
}
