//! The model: open, declare, next, forward.

use std::ops::Range;

use evoserve::compute::collective;
use evoserve::context;
use layers::nn::{
    Embedding, ExpertShape, FUSED_SPAN, FUSED_STEP_TOKENS, GatedDeltaMoeLayer, GatedDeltaNet, Head,
    IndexedMoeLayer, IndexedShape, Linear, Moe, Rotary, Routing, RowLinear, SparseMoe, StreamShape,
    kv_split, sample, token_history,
};
use layers::ops::MATRICES;
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::attention::{Attention, Placement};
use crate::config::{Config, LayerType, TextConfig};
use crate::hyper::{HyperConnection, HyperStreams};
use crate::mtp::{DraftContexts, Drafting, Mtp};
use crate::ngram::PleLayer;
use crate::step::{Columns, ngram_context};

/// What one request keeps on the device.
pub struct Qwen4ExpState {
    /// The attention layers' keys, values and index keys: one position a token, never changed
    /// once written.
    pub kv: Context,
    /// The gated delta layers' state: each layer's last convolution inputs and its matrices,
    /// overwritten by every step.
    pub gdn: Context,
    /// The PLE layers' convolution windows: each layer's last inputs, overwritten by every step.
    pub ple: Context,
    /// The indexers' rings: each attention layer's most recent raw index keys and their rotary
    /// coordinates, overwritten by every step.
    pub ring: Context,
    /// The multi-token-prediction drafter's keys, values and index keys (its draft cache), and
    /// its indexer's ring, declared when the checkpoint carries the drafter
    /// (`mtp_num_hidden_layers`), whether or not the deployment speculates.
    pub mtp: Option<(Context, Context)>,
}

impl Contexts for Qwen4ExpState {
    fn named(&mut self) -> Vec<(&'static str, &mut Context)> {
        let mut contexts = vec![
            ("kv", &mut self.kv),
            ("gdn", &mut self.gdn),
            ("ple", &mut self.ple),
            ("ring", &mut self.ring),
        ];
        if let Some((cache, ring)) = &mut self.mtp {
            contexts.push(("mtp", cache));
            contexts.push(("mtp_ring", ring));
        }
        contexts
    }
}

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

    /// The layer's routed experts block.
    pub(crate) fn mlp(&self) -> &SparseMoe {
        &self.mlp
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
            match GatedDeltaMoeLayer::serves(&delta, streams, experts, mesh)? {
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
            (weights.at("shared_expert_gate"), shared_gate_runs.as_slice()),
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

/// Qwen3.8 Flash Next's language model on one rank.
pub struct Qwen4Exp {
    config: TextConfig,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    /// The read-out of the streams: its norm and mix, without combine logits.
    hyper_connection_mixer: HyperConnection,
    lm_head: Head,
    /// The sectioned rotation of every step, over the time, row and column coordinates.
    rotary: Rotary,
    /// Bytes of a position of the attention cache.
    /// The key/value heads this rank keeps of every attention layer.
    kv_heads: usize,
    /// The tensor split the rank's gated delta layers split their heads over.
    tensor: Split,
    /// The element type of the activations the recurrent contexts keep.
    dtype: DType,
    /// The multi-token-prediction drafter, loaded when the deployment drafts
    /// (`checkpoint.drafts() > 0`).
    mtp: Option<Mtp>,
    /// Whether the checkpoint carries a drafter, whose draft cache and ring are declared whether
    /// or not it is loaded.
    drafter: bool,
}

impl Qwen4Exp {
    /// The checkpoint's language model configuration.
    pub fn config(&self) -> &TextConfig {
        &self.config
    }

    /// The model's embedding table, which a drafter reads too.
    pub fn embedding(&self) -> &Embedding {
        &self.embed_tokens
    }

    /// The model's head, which a drafter projects with too.
    pub fn head(&self) -> &Head {
        &self.lm_head
    }

    /// The step's rotary coordinates, `[axes, tokens]` I32: `positions` when a step of image
    /// tokens states them, and each token's position on every axis otherwise.
    pub fn coordinates(&self, positions: &Tensor) -> Result<Tensor> {
        if positions.shape().len() == 2 {
            return positions.reshape(&positions.shape());
        }
        let axes = self.config.mrope_axes();
        let tokens = positions.len();
        let row = positions.reshape(&[1, tokens])?;

        concat(&vec![&row; axes], 0)
    }

    /// The rotation of the step.
    pub fn rotary(&self) -> &Rotary {
        &self.rotary
    }

    /// Whether the step of `tokens` tokens is one the layers' fused operators serve: a forward
    /// whose tensor axis has symmetric buffers over its four ranks, which the operators reduce
    /// through, and a stride of at most [`FUSED_SPAN`] tokens a request (a decode, a
    /// verification) of at most [`FUSED_STEP_TOKENS`] tokens, read from the span the base lends
    /// the gated delta state's field. A packed step (a prompt, chunked or not), and a forward
    /// that meets no other rank, take the modules.
    fn fused_step(&self, state: &mut Qwen4ExpState, tokens: usize) -> Result<bool> {
        if !self.layers.iter().any(DecoderLayer::is_fused)
            || self.config.layers_of(LayerType::LinearAttention) == 0
            || tokens > FUSED_STEP_TOKENS
            || collective::symmetric_ranks(Axis::Tensor)? != Some(4)
        {
            return Ok(false);
        }
        let (_, present) = state.gdn.split();
        let span = context::field(present, 0, MATRICES)?.span;
        Ok((1..=FUSED_SPAN).contains(&span))
    }

    /// The decoder stack over the step's embeddings `hidden`, `[tokens, H]`, which every stream
    /// opens as: the streams after the last layer's output is folded in, `[tokens, C · H]`.
    pub fn decode(
        &self,
        hidden: Tensor,
        (ids, offsets, positions): (&Tensor, &Tensor, &Tensor),
        state: &mut Qwen4ExpState,
    ) -> Result<Tensor> {
        let fused = self.fused_step(state, hidden.len())?;
        let unbound = Tensor::unbound();
        let all_fused = fused && self.layers.iter().all(DecoderLayer::is_fused);
        let entry_rope = match all_fused {
            true => None,
            false => {
                let coordinates = self.coordinates(positions)?;
                let (cos, sin) = self.rotary.forward(&coordinates)?;
                Some((coordinates, cos, sin))
            }
        };
        let (coords_ref, rope_refs) = match &entry_rope {
            Some((c, cos, sin)) => (c, (cos, sin)),
            None => (&unbound, (&unbound, &unbound)),
        };
        self.decode_with_rope(hidden, (ids, offsets), coords_ref, rope_refs, fused, state)
    }

    fn decode_with_rope(
        &self,
        hidden: Tensor,
        (ids, offsets): (&Tensor, &Tensor),
        coordinates: &Tensor,
        rope: (&Tensor, &Tensor),
        fused: bool,
        state: &mut Qwen4ExpState,
    ) -> Result<Tensor> {
        let tokens = hidden.len();
        let streams = self.config.hc_count;

        // An appended context's past half is each entry's length.
        let columns = Columns::new(offsets, state.kv.split().0, tokens)?;
        let context = match self.layers.iter().any(DecoderLayer::has_ple) {
            true => {
                let before =
                    token_history(self.config.history(), self.config.eos_token_id as usize)?;
                Some(ngram_context(ids, &before, &columns)?)
            }
            false => None,
        };

        let mut residual =
            HyperStreams::new(streams, self.config.hidden_size).expand_flat(&hidden)?;
        drop(hidden);
        let mut pending: Option<(Tensor, Tensor)> = None;
        let unbound = Tensor::unbound();
        for (index, layer) in self.layers.iter().enumerate() {
            let contexts = LayerContexts {
                kv: &mut state.kv,
                ring: &mut state.ring,
                recurrent: Some((&mut state.gdn, &mut state.ple)),
            };
            let (folded, output, logits) = layer
                .forward(
                    residual,
                    pending.take(),
                    rope,
                    &self.rotary,
                    coordinates,
                    &columns,
                    context.as_ref(),
                    contexts,
                    (fused, Placement::step(&unbound)),
                )
                .map_err(|error| {
                    Error::new(format!(
                        "decoder layer {index} ({tokens} tokens, fused {fused}): {error}"
                    ))
                })?;
            (residual, pending) = (folded, Some((output, logits)));
        }

        // The last layer's output is folded in by the read-out.
        match pending {
            Some((output, logits)) => {
                HyperConnection::combine(&residual, &output, &logits, streams)
            }
            None => Ok(residual),
        }
    }
}

/// Qwen3.8 Flash Next computes text alone: it has no image context and no `encode`, so its
/// request processing refuses an image whatever image processor files its checkpoint holds.
impl qwen3_vl::Modalities for Qwen4Exp {
    const IMAGES: bool = false;
}

impl Model for Qwen4Exp {
    type Contexts = Qwen4ExpState;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        let (text, quantization) = (config.text_config, config.quantization);
        let quantization = &quantization;
        let dtype = text.dtype();
        let weights = checkpoint.weights(dtype).at("model").at("language_model");
        text.validate()?;

        // The layers are split over tensor and expert ranks alone: the hyper-connected streams
        // and the recurrent scans read every row of a request on one stage. Over a tensor split
        // a rank holds its share of the vocabulary, of the attention and gated delta heads, of
        // the shared expert and of the n-gram table; the hyper-connections and the indexers are
        // replicated.
        if mesh.pipeline.parts > 1 || mesh.sequence.parts > 1 {
            return Err(Error::new(format!(
                "a pipeline split over {} stages or a sequence split over {} members: the layers \
                 are split over tensor and expert ranks alone",
                mesh.pipeline.parts, mesh.sequence.parts
            )));
        }

        // A layer's ordinal counts the layers of its own kind before it: its layer of the
        // contexts its mixer reads.
        let layers = text
            .layer_kinds()
            .into_iter()
            .map(|(index, kind, ordinal, ple)| {
                DecoderLayer::new(
                    &text,
                    weights.at("layers").at(index),
                    quantization,
                    mesh,
                    (kind, ordinal, ple),
                    (format!("layers.{index}.mlp.experts"), text.ring_capacity()),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // Replicate the untied input embedding table across tensor-parallel ranks (773 MB BF16)
        // to avoid four `all_reduce` collectives per speculative step (target + three MTP passes).
        let embed_tokens = Embedding::new(
            weights.at("embed_tokens"),
            text.vocab_size,
            text.hidden_size,
        )?;
        // The key/value heads a rank holds: its share, or the one head its consecutive ranks
        // share when the split exceeds them. The gated delta layers' state is the rank's share
        // of their heads; the PLE windows and the rings are every rank's whole.
        let kv_heads = text.num_key_value_heads
            / kv_split(
                mesh.tensor,
                text.num_attention_heads,
                text.num_key_value_heads,
            )?
            .parts as usize;

        // The drafter reads the model's embedding and head; it is loaded only when the
        // deployment drafts, its contexts declared whenever the checkpoint carries it.
        let drafts = checkpoint.drafts();
        let drafter = text.mtp_num_hidden_layers > 0;
        let mtp = match drafts {
            0 => None,
            _ => Some(Mtp::open(&text, checkpoint, quantization, mesh, drafts)?),
        };

        Ok(Self {
            mtp,
            drafter,
            hyper_connection_mixer: HyperConnection::new(
                weights.at("hyper_connection_mixer"),
                quantization,
                (text.hidden_size, text.hc_count, text.hc_lowrank),
                text.rms_norm_eps,
                false,
            )?,
            lm_head: Head::vocab_parallel(
                checkpoint.weights(dtype).at("lm_head"),
                quantization,
                text.hidden_size,
                text.vocab_size,
                mesh.tensor,
            )?,
            rotary: text.rotary()?,
            kv_heads,
            tensor: mesh.tensor,
            dtype,
            embed_tokens,
            layers,
            config: text,
        })
    }

    fn contexts(&self) -> Qwen4ExpState {
        let drafts = self.mtp.as_ref().map_or(0, |mtp| mtp.chain().drafts());
        Qwen4ExpState {
            kv: self.config.attention_context(self.kv_heads, self.dtype),
            gdn: self.config.gated_delta_context(self.tensor, self.dtype),
            ple: self.config.ple_context(self.dtype),
            ring: self.config.ring_context(self.dtype),
            mtp: self.drafter.then(|| {
                (
                    layers::nn::draft_cache(
                        self.config
                            .attention_layers_context(1, self.kv_heads, self.dtype),
                        drafts,
                    ),
                    self.config
                        .rings_context(1, crate::mtp::RING_CAPACITY, self.dtype),
                )
            }),
        }
    }

    /// The prompt positions no step was issued for, as one prompt step; once every prompt
    /// position is issued, a verification of the token the request continues from and the
    /// drafter's proposals after it, or a decode of that token alone without a drafter. The
    /// choice reads the host's facts only (`unissued`), so it waits for no step in flight.
    fn next(&self, request: &Request) -> Option<Forward> {
        match (request.unissued(), &self.mtp) {
            (0, Some(mtp)) => Some(Forward::new("verify", mtp.chain().drafts() as u32 + 1)),
            (0, None) => Some(Forward::new("forward", 1)),
            (left, _) => Some(Forward::new("forward", left)),
        }
    }

    fn forward(&self, batch: &mut Batch<Qwen4ExpState>) -> Result<Outputs> {
        let hidden = self.embed_tokens.forward(batch.ids)?;
        let entry_fused = self.fused_step(batch.contexts, hidden.len())?;
        let needs_entry_rope = !entry_fused
            || !self.layers.iter().all(DecoderLayer::is_fused)
            || self.mtp.as_ref().is_some_and(|m| !m.has_fused_attention());
        let unbound = Tensor::unbound();
        let entry_rope = match needs_entry_rope {
            true => {
                let coordinates = self.coordinates(batch.positions)?;
                let (cos, sin) = self.rotary.forward(&coordinates)?;
                Some((coordinates, cos, sin))
            }
            false => None,
        };
        let (coords_ref, rope_refs) = match &entry_rope {
            Some((c, cos, sin)) => (c, (cos, sin)),
            None => (&unbound, (&unbound, &unbound)),
        };
        let streams = self.decode_with_rope(
            hidden,
            (batch.ids, batch.offsets),
            coords_ref,
            rope_refs,
            entry_fused,
            batch.contexts,
        )?;

        // The read-out is row-wise, so it runs on the rows whose tokens are chosen.
        let rows = streams.take(batch.logits, 0)?;
        let chosen = if batch.sampling.shape().len() == 2 && batch.sampling.width() == 0 {
            let mixer = &self.hyper_connection_mixer;
            let (mixed, _) = mixer.mix(&mixer.norm(&rows)?)?;
            self.lm_head.greedy_argmax_rows(&mixed)?
        } else {
            let logits = self.compute_logits(&rows)?;
            sample(&logits, batch.sampling)?
        };
        drop(rows);

        let Some(mtp) = &self.mtp else {
            drop(entry_rope);
            return Ok(Outputs::tokens(chosen).hidden(streams));
        };

        // The drafter reads the streams the stack leaves, at the step's own rotation.
        let verify = batch.function() == "verify";
        let symmetric_four = entry_fused || collective::symmetric_ranks(Axis::Tensor)? == Some(4);
        let (cache, ring) = batch
            .contexts
            .mtp
            .as_mut()
            .ok_or_else(|| Error::new("a drafter whose draft cache the step lends none of"))?;
        let mut contexts = DraftContexts { cache, ring };
        let drafter = Drafting {
            mtp,
            target: self,
            entry_fused,
            symmetric_four,
        };
        let (tokens, commit) = match verify {
            true => {
                let (commit, committed) = mtp.chain().accept(
                    &chosen,
                    batch.ids,
                    batch.parents,
                    batch.offsets,
                    batch.draws,
                )?;
                drop(chosen);
                (committed, Some(commit))
            }
            false => (chosen, None),
        };
        let proposal = mtp.chain().propose(
            &drafter,
            (batch.following, batch.logits),
            batch.positions,
            rope_refs,
            batch.offsets,
            &streams,
            &tokens,
            commit.as_ref(),
            &mut contexts,
        )?;
        drop(entry_rope);

        let outputs = Outputs::tokens(tokens).propose(proposal).hidden(streams);
        Ok(match commit {
            Some(commit) => outputs.commit(commit),
            None => outputs,
        })
    }

    /// The logits of `rows`, rows of the streams `[rows, C · H]` the forward returns, normalized
    /// and mixed by the read-out first.
    fn compute_logits(&self, rows: &Tensor) -> Result<Tensor> {
        let mixer = &self.hyper_connection_mixer;
        let (mixed, _) = mixer.mix(&mixer.norm(rows)?)?;

        self.lm_head.project(&mixed)
    }
}
