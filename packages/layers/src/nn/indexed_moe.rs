//! An indexed sparse attention + routed experts layer over hyper-connected streams as one
//! operator ([`crate::ops::SparseLayer`]), on one rank of a tensor split whose ranks each hold a
//! block of every expert's intermediate columns, at every rank shape the operator's module is
//! built for ([`crate::ops::SparseShape`]).

use hlse::checkpoint::Weights;
use hlse::context::Context;
use hlse::kernel::call;
use hlse::mesh::{Axis, DeviceMesh, Parallel};
use hlse::primitives::{CopyStrided, CopyStridedArgs, Fill, FillArgs};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

use super::columns::Columns;
use super::experts::Nvfp4Stacks;
use super::fused::serves_placement;
use super::gated_delta_moe::{ExpertShape, StreamShape};
use crate::ops::{
    NVFP4_BLOCK, PackDenseTiles, PackDenseTilesArgs, PackExperts, PackExpertsArgs, PackStreamGates,
    PackStreamGatesArgs, SPARSE_DOWN_ROWS, SparseLayer, SparseLayerArgs, SparseLayerAttention,
    SparseLayerAttentionArgs, SparseShape,
};

/// The attention block's shape: its query heads, key/value heads and the width of each, the
/// indexer's heads and the width of each, the positions one compressed index key stands for, the
/// positions a token selects, and the rows of a request's ring of raw index keys.
#[derive(Clone, Copy, Debug)]
pub struct IndexedShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub ratio: usize,
    pub budget: usize,
    pub capacity: usize,
}

/// A hyper-connection's weights as the operator reads them: the norm's gains, the down
/// projection with the next combine's logit rows and zero rows under it, the up projection and
/// its tiles.
struct Hyper {
    norm: Tensor,
    down: Tensor,
    up: Tensor,
    up_tiles: Tensor,
}

/// The fused indexed-attention and hyper-connection stages of a decoder layer on one rank
/// ([`crate::ops::SparseLayerAttention`]), shared between full NVFP4 layers ([`IndexedMoeLayer`]) and
/// layers whose routed experts run separately (such as a BF16 MTP drafter).
pub struct IndexedAttentionBlock {
    attention: Hyper,
    projection: Tensor,
    projection_tiles: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    index_q_norm: Tensor,
    index_k_norm: Tensor,
    o_proj: Tensor,
    o_proj_tiles: Tensor,
    moe: Hyper,
    /// The rows of a request's ring.
    capacity: usize,
}

impl IndexedAttentionBlock {
    /// Whether the fused attention and hyper-connection kernels serve this block on this device
    /// and rank: SM 10.0, a tensor axis and query heads of a [`SparseShape`] (each rank the
    /// shape's heads), four streams of 2560 with gate rank 320, query heads of 256 over 2
    /// key/value heads, an indexer of 4 heads of 128 keeping one key per 4 positions and
    /// selecting 2048 positions, a ring of at most 8 rows, norms of ε 10⁻⁶.
    pub fn serves(
        streams: StreamShape,
        attention: IndexedShape,
        eps: f32,
        mesh: &DeviceMesh,
    ) -> Result<bool> {
        let sm100 =
            hlse::compute::properties().is_ok_and(|properties| properties.capability == (10, 0));
        let ranks = mesh.tensor.parts as usize;
        let heads = SparseShape::of_ranks(ranks)
            .is_some_and(|shape| shape.heads * shape.ranks == attention.heads);
        let index = (attention.index_heads, attention.index_dim, attention.ratio);
        Ok(sm100
            && heads
            && (streams.streams, streams.hidden, streams.rank) == (4, 2560, 320)
            && (attention.kv_heads, attention.head_dim) == (2, 256)
            && index == (4, 128, 4)
            && attention.budget == 2048
            && (1..=8).contains(&attention.capacity)
            && eps.to_bits() == 1e-6_f32.to_bits())
    }

    /// Loads and packs the attention, indexer, and both hyper-connection weights at `weights`
    /// (`<stack>.layers.<index>`) for the rank `mesh` places.
    pub fn new(
        weights: Weights<'_>,
        streams: StreamShape,
        attention: IndexedShape,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let tensor = mesh.tensor;
        let parts = tensor.parts as usize;
        if !attention.heads.is_multiple_of(parts) {
            return Err(Error::new(format!(
                "a tensor split of {parts} does not divide {} query heads",
                attention.heads
            )));
        }
        let width = streams.streams * streams.hidden;
        let hidden = streams.hidden;
        let bf16_gain = |at: Weights<'_>, extent: usize| {
            at.at("weight")
                .with_dtype(DType::Bf16)
                .tensor(&[extent], Parallel::None)
        };

        // The hyper-connections: the down projection with the combine-logit rows and zero rows
        // under it, the up projection and its four-row tiles, the norm's gains.
        let hyper = |at: Weights<'_>| -> Result<Hyper> {
            let down = Weights::concat(
                &[streams.rank + streams.streams, width],
                &[
                    (at.at("input_mix_weight_down").at("weight"), &[]),
                    (at.at("block_inject_weight").at("weight"), &[]),
                ],
            )?;
            let up = at
                .at("input_mix_weight_up")
                .at("weight")
                .tensor(&[width, streams.rank], Parallel::None)?;
            let mut up_tiles = Tensor::unbound();
            call::<PackStreamGates>(PackStreamGatesArgs {
                up: &up,
                ranks: parts,
                out: &mut up_tiles,
            })?;
            Ok(Hyper {
                norm: bf16_gain(at.at("hc_norm"), width)?,
                down: padded(&down, SPARSE_DOWN_ROWS)?,
                up,
                up_tiles,
            })
        };

        // The attention block's dense projection: the rank's heads' `[query | gate]` rows, its
        // key/value head's key and value rows, the replicated index projection.
        let attn = weights.at("self_attn");
        let index = attn.at("indexer");
        let (heads, head_dim) = (attention.heads, attention.head_dim);
        let query_rows = tensor.range(2 * heads * head_dim);
        let kv = tensor.over(attention.kv_heads)?;
        let kv_rows = kv.range(attention.kv_heads * head_dim);
        let index_rows = (attention.index_heads + 1) * attention.index_dim;
        let projection = Weights::concat(
            &[query_rows.len() + 2 * kv_rows.len() + index_rows, hidden],
            &[
                (
                    attn.at("q_proj").at("weight"),
                    &[(0, std::slice::from_ref(&query_rows))],
                ),
                (
                    attn.at("k_proj").at("weight"),
                    &[(0, std::slice::from_ref(&kv_rows))],
                ),
                (
                    attn.at("v_proj").at("weight"),
                    &[(0, std::slice::from_ref(&kv_rows))],
                ),
                (index.at("index_qk_proj").at("weight"), &[]),
            ],
        )?;
        let value_columns = tensor.range(heads * head_dim);
        let o_proj = attn.at("o_proj").at("weight").select(
            &[hidden, value_columns.len()],
            &[(1, std::slice::from_ref(&value_columns))],
        )?;

        Ok(Self {
            attention: hyper(weights.at("attn_hyper_connection"))?,
            projection_tiles: pack_dense_tiles(&projection, parts)?,
            projection,
            q_norm: bf16_gain(attn.at("q_norm"), head_dim)?,
            k_norm: bf16_gain(attn.at("k_norm"), head_dim)?,
            index_q_norm: bf16_gain(index.at("q_layernorm"), attention.index_dim)?,
            index_k_norm: bf16_gain(index.at("k_layernorm"), attention.index_dim)?,
            o_proj_tiles: pack_dense_tiles(&o_proj, parts)?,
            o_proj,
            moe: hyper(weights.at("mlp_hyper_connection"))?,
            capacity: attention.capacity,
        })
    }

    /// Runs the attention hyper-connection, indexed sparse attention (with optional per-pass
    /// placement overrides `lengths`, `offsets`, `queries`, `slots`, `ring_override`), output
    /// projection + all-reduce, and the MoE hyper-connection, returning `(streams, moe_input,
    /// logits)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the tensors an attention block reads, its placement overrides, and the contexts"
    )]
    pub fn forward(
        &self,
        streams: &Tensor,
        pending: Option<(Tensor, Tensor)>,
        columns: &Columns,
        (inv_freq, axes): (&Tensor, usize),
        kv: &mut Context,
        ring: &mut Context,
        layer: usize,
        (lengths, offsets, queries, slots, ring_override): (
            &Tensor,
            &Tensor,
            &Tensor,
            &Tensor,
            &Tensor,
        ),
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let unbound = Tensor::unbound();
        let (block_output, logits) = match &pending {
            Some((output, logits)) => (output, logits),
            None => (&unbound, &unbound),
        };
        let (mut streams_out, mut moe_input, mut logits_out) =
            (Tensor::unbound(), Tensor::unbound(), Tensor::unbound());
        let (_, ring) = ring.split();
        let (kv_past, kv_present) = kv.split();
        call::<SparseLayerAttention>(SparseLayerAttentionArgs {
            hidden: streams,
            block_output,
            logits,
            attention_norm: &self.attention.norm,
            attention_down: &self.attention.down,
            attention_up: &self.attention.up,
            attention_up_tiles: &self.attention.up_tiles,
            projection: &self.projection,
            projection_tiles: &self.projection_tiles,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            index_q_norm: &self.index_q_norm,
            index_k_norm: &self.index_k_norm,
            o_proj: &self.o_proj,
            o_proj_tiles: &self.o_proj_tiles,
            moe_norm: &self.moe.norm,
            moe_down: &self.moe.down,
            moe_up: &self.moe.up,
            moe_up_tiles: &self.moe.up_tiles,
            entry: &columns.entry,
            position: &columns.position,
            state_entry: &columns.state_entry,
            live: &columns.live,
            leading: &columns.leading,
            trailing: &columns.trailing,
            lengths,
            offsets,
            queries,
            slots,
            ring_override,
            inv_freq,
            axes,
            kv_past,
            kv_present,
            ring,
            capacity: self.capacity,
            layer,
            axis: Axis::Tensor.code() as usize,
            hidden_out: &mut streams_out,
            moe_input: &mut moe_input,
            logits_out: &mut logits_out,
        })?;
        Ok((streams_out, moe_input, logits_out))
    }
}

/// One indexed attention + routed experts layer on one rank: the rank's weights as the operator
/// reads them, packed at open.
pub struct IndexedMoeLayer {
    block: IndexedAttentionBlock,
    gate: Tensor,
    gate_tiles: Tensor,
    shared_down: Tensor,
    first_tiles: Tensor,
    first_stream: Tensor,
    second_tiles: Tensor,
    first_scales: Tensor,
    second_scales: Tensor,
}

impl IndexedMoeLayer {
    /// Whether the operator's kernels serve this layer on this device and rank: the device and
    /// placement of a fused layer (each rank of the tensor axis a block of every expert's
    /// columns), the attention block [`IndexedAttentionBlock::serves`], 512 experts of which ten
    /// are routed a token, and the routed and shared experts' intermediate columns of the axis's
    /// [`SparseShape`] (each rank the shape's columns of each).
    ///
    /// # Errors
    ///
    /// The device's properties unread.
    pub fn serves(
        streams: StreamShape,
        attention: IndexedShape,
        experts: ExpertShape,
        eps: f32,
        mesh: &DeviceMesh,
    ) -> Result<bool> {
        let columns = SparseShape::of_ranks(mesh.tensor.parts as usize).is_some_and(|shape| {
            let width = shape.columns * shape.ranks;
            (experts.width, experts.shared) == (width, width)
        });
        Ok(serves_placement(mesh)
            && (experts.experts, experts.top) == (512, 10)
            && columns
            && IndexedAttentionBlock::serves(streams, attention, eps, mesh)?)
    }

    /// The layer at `weights` (`<stack>.layers.<index>`: its `attn_hyper_connection`,
    /// `self_attn`, `mlp_hyper_connection` and `mlp`) on the rank `mesh` places, its weights
    /// gathered and packed from the rank's shards: its query heads' `[query | gate]` rows, the
    /// rows of the key/value head its heads read (its share, or the one head consecutive ranks
    /// share), the replicated indexer, the output projection's columns of its heads; its block of
    /// every expert's and of the shared expert's intermediate columns, the replicated
    /// hyper-connections and router whole. Every norm gain is read in BF16, as the operator
    /// computes `1 + gain`. The routed experts are NVFP4: the first product's weight scale is the
    /// gate projection's (a ModelOpt export stores the fused gate and up pair under one scale),
    /// and the activation scale of each product the largest calibrated one of the block, so a
    /// token is encoded once whichever experts it routes to.
    ///
    /// # Errors
    ///
    /// A mesh whose ranks do not each hold every expert's block of columns, a split that does not
    /// divide the heads, a load's refusal, or a packing kernel's refusal of a shape it does not
    /// serve.
    pub fn new(
        weights: Weights<'_>,
        streams: StreamShape,
        attention: IndexedShape,
        experts: ExpertShape,
        routed: Nvfp4Stacks<'_>,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let tensor = mesh.tensor;
        let expert_tensor = mesh.expert_tensor();
        if mesh.experts.parts != 1
            || (expert_tensor.parts, expert_tensor.index) != (tensor.parts, tensor.index)
        {
            return Err(Error::new(format!(
                "an indexed attention + routed experts layer holds a block of every expert's \
                 columns on each rank of its tensor axis, not {} expert ranks of {} column blocks",
                mesh.experts.parts, expert_tensor.parts
            )));
        }
        let ranks = tensor.parts as usize;
        let shape = SparseShape::of_ranks(ranks).ok_or_else(|| {
            Error::new(format!(
                "an indexed attention + routed experts layer runs at {:?} ranks, not {ranks}",
                SparseShape::SUPPORTED.map(|shape| shape.ranks)
            ))
        })?;
        let block = IndexedAttentionBlock::new(weights.clone(), streams, attention, mesh)?;
        let hidden = streams.hidden;

        // The router, the shared expert's gate and up rows of the rank and its gate row, with
        // zero rows under them; the shared expert's down projection columns of the rank.
        let mlp = weights.at("mlp");
        let shared = mlp.at("shared_expert");
        let shared_columns = tensor.range(experts.shared);
        let shared_rows = [(0, std::slice::from_ref(&shared_columns))];
        let gate = Weights::concat(
            &[experts.experts + 2 * shared_columns.len() + 1, hidden],
            &[
                (mlp.at("gate").at("weight"), &[]),
                (shared.at("gate_proj").at("weight"), &shared_rows),
                (shared.at("up_proj").at("weight"), &shared_rows),
                (mlp.at("shared_expert_gate").at("weight"), &[]),
            ],
        )?;
        let gate = padded(&gate, shape.gate_rows())?;
        let shared_down = shared.at("down_proj").at("weight").select(
            &[hidden, shared_columns.len()],
            &[(1, std::slice::from_ref(&shared_columns))],
        )?;

        // The routed experts' NVFP4 shares of the rank's columns, borrowed from the block's
        // already-loaded `Nvfp4FusedMoe` stacks so the checkpoint is read once.
        let columns = tensor.range(experts.width);
        if !columns.start.is_multiple_of(NVFP4_BLOCK) || !columns.len().is_multiple_of(NVFP4_BLOCK)
        {
            return Err(Error::new(format!(
                "the experts' columns {columns:?} of the rank are no whole NVFP4 blocks"
            )));
        }
        let (mut first_tiles, mut first_stream, mut second_tiles) =
            (Tensor::unbound(), Tensor::unbound(), Tensor::unbound());
        let (mut first_scales, mut second_scales) = (Tensor::unbound(), Tensor::unbound());
        call::<PackExperts>(PackExpertsArgs {
            first: &routed.up_gate.values,
            first_scales: &routed.up_gate.scales,
            first_global: &routed.up_gate.scale,
            second: &routed.down.values,
            second_scales: &routed.down.scales,
            second_global: &routed.down.scale,
            input_scale: routed.hidden_scale,
            intermediate_scale: routed.gated_scale,
            ranks,
            first_tiles: &mut first_tiles,
            first_stream: &mut first_stream,
            second_tiles: &mut second_tiles,
            first_out_scales: &mut first_scales,
            second_out_scales: &mut second_scales,
        })?;

        Ok(Self {
            block,
            gate_tiles: pack_dense_tiles(&gate, ranks)?,
            gate,
            shared_down,
            first_tiles,
            first_stream,
            second_tiles,
            first_scales,
            second_scales,
        })
    }

    /// The layer over `streams`, `[tokens, C · H]`, with the output and combine logits of the
    /// block before it `pending` on them (`None` for nothing pending): `(streams, output,
    /// logits)`, the streams the routed block read, its output, `[tokens, H]`, and its combine
    /// logits, `[tokens, C]`, pending on them, as `HyperConnection::forward` leaves a block's.
    ///
    /// `columns` are the step's per-token columns and `inv_freq` the rotary inverse frequencies
    /// of a head's turned channels, a text token turned by its position on each of `axes` axes.
    /// The layer writes its keys, values and index keys into layer `layer` of `kv` and reads and
    /// advances its ring, layer `layer` of `ring`.
    ///
    /// # Errors
    ///
    /// The operator's refusal of a step it does not serve (more than 256 tokens, a request of
    /// more than four, a cache or ring it does not read, or an axis without symmetric buffers).
    #[expect(
        clippy::too_many_arguments,
        reason = "the tensors a decoder layer reads and the contexts it writes"
    )]
    pub fn forward(
        &self,
        streams: &Tensor,
        pending: Option<(Tensor, Tensor)>,
        columns: &Columns,
        (inv_freq, axes): (&Tensor, usize),
        kv: &mut Context,
        ring: &mut Context,
        layer: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let unbound = Tensor::unbound();
        let (block_output, logits) = match &pending {
            Some((output, logits)) => (output, logits),
            None => (&unbound, &unbound),
        };

        let (mut streams_out, mut output_out, mut logits_out) =
            (Tensor::unbound(), Tensor::unbound(), Tensor::unbound());
        let (_, ring) = ring.split();
        let (kv_past, kv_present) = kv.split();
        call::<SparseLayer>(SparseLayerArgs {
            hidden: streams,
            block_output,
            logits,
            attention_norm: &self.block.attention.norm,
            attention_down: &self.block.attention.down,
            attention_up: &self.block.attention.up,
            attention_up_tiles: &self.block.attention.up_tiles,
            projection: &self.block.projection,
            projection_tiles: &self.block.projection_tiles,
            q_norm: &self.block.q_norm,
            k_norm: &self.block.k_norm,
            index_q_norm: &self.block.index_q_norm,
            index_k_norm: &self.block.index_k_norm,
            o_proj: &self.block.o_proj,
            o_proj_tiles: &self.block.o_proj_tiles,
            moe_norm: &self.block.moe.norm,
            moe_down: &self.block.moe.down,
            moe_up: &self.block.moe.up,
            moe_up_tiles: &self.block.moe.up_tiles,
            gate: &self.gate,
            gate_tiles: &self.gate_tiles,
            shared_down: &self.shared_down,
            first_tiles: &self.first_tiles,
            first_stream: &self.first_stream,
            second_tiles: &self.second_tiles,
            first_scales: &self.first_scales,
            second_scales: &self.second_scales,
            entry: &columns.entry,
            position: &columns.position,
            state_entry: &columns.state_entry,
            live: &columns.live,
            leading: &columns.leading,
            trailing: &columns.trailing,
            inv_freq,
            axes,
            kv_past,
            kv_present,
            ring,
            capacity: self.block.capacity,
            layer,
            axis: Axis::Tensor.code() as usize,
            hidden_out: &mut streams_out,
            block_out: &mut output_out,
            logits_out: &mut logits_out,
        })?;
        Ok((streams_out, output_out, logits_out))
    }
}

/// `weight`'s four-row tiles, packed by the module of the layer's shape at `ranks` ranks.
fn pack_dense_tiles(weight: &Tensor, ranks: usize) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    call::<PackDenseTiles>(PackDenseTilesArgs {
        weight,
        ranks,
        out: &mut out,
    })?;
    Ok(out)
}

/// `rows` of a model-lifetime tensor: `weight`'s rows, then zero rows to `rows`, which the
/// operator's products read as rows of their tiles.
fn padded(weight: &Tensor, rows: usize) -> Result<Tensor> {
    let (held, width) = (weight.len(), weight.width());
    if held > rows {
        return Err(Error::new(format!(
            "{held} rows of a weight padded to {rows}"
        )));
    }
    let mut out = Tensor::new(&[rows, width], weight.dtype());
    call::<Fill>(FillArgs {
        destination: &mut out,
        bits: 0,
    })?;
    call::<CopyStrided>(CopyStridedArgs {
        source: weight,
        destination: &mut out.narrow(0, 0, held)?,
    })?;
    Ok(out)
}
