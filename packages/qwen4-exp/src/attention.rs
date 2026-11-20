//! Gated attention over the tokens an indexer selects (vLLM's Qwen sparse attention and its
//! indexer).
//!
//! ```text
//! projections   [q | gate] per head, k, v;   q, k = rope(gemma(·))        over a head's channels
//! cache         k, v of every token are written to the layer's pages
//! indexer       [q_idx (heads) | k_raw] = index_qk_proj(x)
//!               q_idx = rope(gemma(q_idx; q_layernorm))
//!               key[b] = rope(gemma(mean(k_raw of the group's tokens); k_layernorm))
//!                        at the rotary coordinates of the group's first token, when a token
//!                        completes group b of `ratio` tokens
//!               s[n]  = Σ_h relu(q_idx[h] · key[n])          for the groups complete before
//!                                                            the token is counted in
//!               sel   = the tokens of the best `budget / ratio` groups, then the tokens of
//!                       the token's own unfinished group
//! attention     o = Σ_{n ∈ sel} softmax(q · k_n · head_dim^-½) · v_n
//! output        o_proj(o ⊙ sigmoid(gate))
//! ```
//!
//! Beside the keys and values a layer keeps the compressed index keys, one per group, on the
//! appended context's pages, and a ring of the request's most recent raw index keys with their
//! rotary coordinates in an overwritten context, from which a group whose first tokens an
//! earlier step saw is pooled. The ring holds `capacity` rows at `position mod capacity`.
//!
//! A token's selection is `budget + ratio − 1` positions: the tokens of its groups in rank
//! order, then its unfinished group's, with `−1` where it has fewer.
//!
//! Over a tensor split a rank holds its share of the query heads with their gates and of
//! `o_proj`'s columns, whose partial products the group sums, and the key/value heads its query
//! heads read: its share of them, or, when the split exceeds them, the one head its consecutive
//! ranks share (`Split::over`). The indexer is replicated: every rank selects the same tokens.

use layers::nn::{Linear, Rotary};
use layers::ops::{
    ActAndMul, ActAndMulArgs, ApplyRotaryEmb, ApplyRotaryEmbArgs, IndexKeys, IndexKeysArgs,
    IndexPut, IndexPutArgs, IndexScores, IndexScoresArgs, IndexedAttention, IndexedAttentionArgs,
    KvWrite, KvWriteArgs, QkNormRope, QkNormRopeArgs, Ring, RingArgs, RmsNorm as RmsNormOp,
    RmsNormArgs, TopK, TopKArgs, activation, binary,
};
use layers::prelude::*;

use crate::config::TextConfig;
use crate::step::{Columns, int};

/// An attention layer with its indexer, its modules named as the checkpoint names them.
pub struct Attention {
    /// `q_proj`: each head's query rows, then its gate's.
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    /// `[head_dim]` each: the zero-centred gains of the query and key norms.
    q_norm: Tensor,
    k_norm: Tensor,
    /// `indexer.index_qk_proj`: the index queries of every index head, then the raw index key.
    index_qk_proj: Linear,
    /// `[index head_dim]` each: the zero-centred gains of the index query and key norms.
    q_layernorm: Tensor,
    k_layernorm: Tensor,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    /// Index heads, and the width of an index head and of an index key.
    index_heads: usize,
    index_dim: usize,
    /// Tokens one compressed key stands for, the groups a token selects, the positions it may
    /// attend, and the rows of a ring.
    ratio: usize,
    block_topk: usize,
    selection: usize,
    capacity: usize,
    eps: f32,
    /// The scale of the attention scores.
    scale: f32,
}

impl Attention {
    /// The attention at `weights` (`<layer>.self_attn`), at the rank `mesh` places.
    ///
    /// # Errors
    ///
    /// A tensor split that does not divide the query heads, or neither divides nor replicates
    /// the key/value heads evenly.
    pub fn new(config: &TextConfig, weights: Weights<'_>, mesh: &DeviceMesh) -> Result<Self> {
        let index = weights.at("indexer");
        let gain = |weights: Weights<'_>, width: usize| {
            weights.at("weight").tensor(&[width], Parallel::None)
        };

        let tensor = mesh.tensor;
        let parts = tensor.parts as usize;
        if !config.num_attention_heads.is_multiple_of(parts) {
            return Err(Error::new(format!(
                "a tensor split of {parts} does not divide {} query heads",
                config.num_attention_heads
            )));
        }
        let kv = tensor.over(config.num_key_value_heads)?;
        let column = |split: Split| match split.parts {
            1 => Parallel::None,
            _ => Parallel::Column(split),
        };
        let row = match parts {
            1 => Parallel::None,
            _ => Parallel::Row(tensor),
        };
        let hidden = config.hidden_size;
        let full_q = config.num_attention_heads * config.head_dim;
        let full_kv = config.num_key_value_heads * config.head_dim;
        let index_qk_out = (config.indexer_n_heads + 1) * config.indexer_head_dim;

        Ok(Self {
            // A head's query rows and its gate's are adjacent, so a rank's rows are its heads'.
            q_proj: Linear::new(weights.at("q_proj"), hidden, 2 * full_q, column(tensor))?,
            k_proj: Linear::new(weights.at("k_proj"), hidden, full_kv, column(kv))?,
            v_proj: Linear::new(weights.at("v_proj"), hidden, full_kv, column(kv))?,
            o_proj: Linear::new(weights.at("o_proj"), full_q, hidden, row)?,
            q_norm: gain(weights.at("q_norm"), config.head_dim)?,
            k_norm: gain(weights.at("k_norm"), config.head_dim)?,
            index_qk_proj: Linear::new(
                index.at("index_qk_proj"),
                hidden,
                index_qk_out,
                Parallel::None,
            )?,
            q_layernorm: gain(index.at("q_layernorm"), config.indexer_head_dim)?,
            k_layernorm: gain(index.at("k_layernorm"), config.indexer_head_dim)?,
            heads: config.num_attention_heads / parts,
            kv_heads: config.num_key_value_heads / kv.parts as usize,
            head_dim: config.head_dim,
            index_heads: config.indexer_n_heads,
            index_dim: config.indexer_head_dim,
            ratio: config.indexer_compress_ratio,
            block_topk: config.block_topk(),
            selection: config.selection(),
            capacity: config.ring_capacity(),
            eps: config.rms_norm_eps,
            scale: (config.head_dim as f32).powf(-0.5),
        })
    }

    /// `hidden`, `[tokens, hidden]`, attended: `[tokens, hidden]` in its element type, summed
    /// over the tensor group.
    ///
    /// `rope` is the step's `(cos, sin)` factors of `coordinates`, `[axes, tokens]`, under
    /// `rotary`, which also turns a group's first token. The layer writes its keys, values and
    /// index keys into layer `layer` of `kv` and reads and advances its ring, layer `layer` of
    /// `ring`, in place.
    #[expect(
        clippy::too_many_arguments,
        reason = "the tensors an attention layer reads and the contexts it writes"
    )]
    pub fn forward(
        &self,
        hidden: &Tensor,
        rope: (&Tensor, &Tensor),
        rotary: &Rotary,
        coordinates: &Tensor,
        columns: &Columns,
        kv: &mut Context,
        ring: &mut Context,
        layer: usize,
    ) -> Result<Tensor> {
        let tokens = hidden.len();
        let (heads, kv_heads, head_dim) = (self.heads, self.kv_heads, self.head_dim);

        // 1. The projections, as heads; a head's query and gate sit side by side in its row.
        let projected = self.q_proj.forward(hidden)?;
        let pairs = projected.reshape(&[tokens * heads, 2 * head_dim])?;
        let mut query = pairs
            .narrow(1, 0, head_dim)?
            .contiguous()?
            .reshape(&[tokens, heads, head_dim])?;
        let gate = pairs.narrow(1, head_dim, head_dim)?;
        let mut key = self
            .k_proj
            .forward(hidden)?
            .reshape(&[tokens, kv_heads, head_dim])?;
        let value = self
            .v_proj
            .forward(hidden)?
            .reshape(&[tokens, kv_heads, head_dim])?;

        // 2. Each head normalized and turned, and the keys and values of every token stored.
        call::<QkNormRope>(QkNormRopeArgs {
            query: &mut query,
            key: &mut key,
            query_weight: &self.q_norm,
            key_weight: &self.k_norm,
            cos: rope.0,
            sin: rope.1,
            eps: self.eps,
            centred: true,
        })?;
        let (past, present) = kv.split();
        call::<KvWrite>(KvWriteArgs {
            key: &key,
            value: &value,
            past,
            present,
            layer,
        })?;
        drop((key, value));

        // 3. The tokens each token attends, and the attention over them.
        let selection = self.select(hidden, rope, rotary, coordinates, columns, kv, ring, layer)?;
        let (past, present) = kv.split();
        let mut attended = Tensor::unbound();
        call::<IndexedAttention>(IndexedAttentionArgs {
            query: &query,
            past,
            present,
            layer,
            entry: &columns.entry,
            selection: &selection,
            scale: self.scale,
            out: &mut attended,
        })?;
        drop((query, selection));

        // 4. Each attended head scaled by the sigmoid of its own gate, and projected out.
        let mut gated = Tensor::unbound();
        call::<ActAndMul>(ActAndMulArgs {
            gate: &gate,
            value: &attended.reshape(&[tokens * heads, head_dim])?,
            activation: activation::SIGMOID,
            stepwise: 0,
            out: &mut gated,
        })?;
        drop((attended, gate, pairs, projected));

        self.o_proj
            .forward(&gated.reshape(&[tokens, heads * head_dim])?)
    }

    /// The indexer: stores the compressed key of every group this step's tokens complete,
    /// advances the ring, and selects the positions each token attends: `[tokens, budget +
    /// ratio − 1]` I32, `−1` where a token names none.
    #[expect(
        clippy::too_many_arguments,
        reason = "the tensors the indexer reads and the contexts it writes"
    )]
    fn select(
        &self,
        hidden: &Tensor,
        rope: (&Tensor, &Tensor),
        rotary: &Rotary,
        coordinates: &Tensor,
        columns: &Columns,
        kv: &mut Context,
        ring: &mut Context,
        layer: usize,
    ) -> Result<Tensor> {
        use binary::{ADD, DIV, EQ, GE, LT, MAXIMUM, MINIMUM, MUL, REMAINDER, SUB};

        let tokens = hidden.len();
        let dtype = hidden.dtype();
        let (index_heads, width, ratio) = (self.index_heads, self.index_dim, self.ratio);
        let axes = coordinates.shape()[0];

        // The layer's index keys and ring.
        let (past, present) = kv.split();
        let (mut plane, mut tables, mut slots) =
            (Tensor::unbound(), Tensor::unbound(), Tensor::unbound());
        call::<IndexKeys>(IndexKeysArgs {
            past,
            present,
            layer,
            width,
            ratio,
            keys: &mut plane,
            tables: &mut tables,
            slots: &mut slots,
        })?;
        let (pages, groups) = (plane.shape()[0], plane.shape()[1]);
        let (table_entries, max_pages) = (tables.shape()[0], tables.shape()[1]);

        let (past, present) = ring.split();
        let (mut ring_keys, mut ring_positions) = (Tensor::unbound(), Tensor::unbound());
        call::<Ring>(RingArgs {
            past,
            present,
            layer,
            capacity: self.capacity,
            group: ratio,
            width,
            dtype: uniserve::abi::dtype_code(dtype) as usize,
            axes,
            keys: &mut ring_keys,
            positions: &mut ring_positions,
        })?;
        // The rings lie over the base's frames, `[frames, rows a frame holds, row]`: a request's
        // ring starts at row `block · rows a frame holds` of the flattened rows, and a coordinate
        // row holds the axes padded to the lanes the base keeps. Each field's view has frames
        // of its own: it runs from the field's first cell to the pool's end.
        let capacity = self.capacity;
        let (key_frames, key_rows) = (ring_keys.shape()[0], ring_keys.shape()[1]);
        let (coordinate_frames, coordinate_rows, lanes) = (
            ring_positions.shape()[0],
            ring_positions.shape()[1],
            ring_positions.shape()[2],
        );
        let mut ring_keys = ring_keys.reshape(&[key_frames * key_rows, width])?;
        let mut ring_positions =
            ring_positions.reshape(&[coordinate_frames * coordinate_rows, lanes])?;

        // Integer columns of the step, I32: the token's index in the batch, its position, its
        // request's state block (negative for none) and its place in its request's entry.
        let (position, block) = (&columns.position, &columns.block);
        let token = position.constant(&(0..tokens as i32).collect::<Vec<_>>(), &[tokens])?;
        let constant = |value: usize| int(value as i64, position);
        let safe_block = block.scalar(MAXIMUM, 0.0)?;

        // The index queries of every head and the token's raw index key.
        let projected = self.index_qk_proj.forward(hidden)?;
        let raw_key = projected
            .narrow(1, index_heads * width, width)?
            .contiguous()?;
        let index_query = norm(
            &projected
                .narrow(1, 0, index_heads * width)?
                .contiguous()?
                .reshape(&[tokens * index_heads, width])?,
            &self.q_layernorm,
            self.eps,
        )?;
        let index_query = turn(
            &index_query.reshape(&[tokens, index_heads, width])?,
            rope.0,
            rope.1,
        )?;

        // The row of the token `back` tokens before each token: this step's row of `step` when
        // the request's entry reaches that far back, else the ring's row of `ring` (a request's
        // ring starts at row `block · rows` of the pool's frames). Each source is gathered by
        // its own rows, so no copy of the ring's view of the pool is made.
        let ring_capacity = constant(capacity)?;
        let member = |step: &Tensor, ring: &Tensor, back: usize, rows: usize| -> Result<Tensor> {
            let back = constant(back)?;
            let earlier = position.binary(&back, SUB)?.scalar(MAXIMUM, 0.0)?;
            let in_ring = safe_block
                .binary(&constant(rows)?, MUL)?
                .binary(&earlier.binary(&ring_capacity, REMAINDER)?, ADD)?
                .to_dtype(DType::U32)?;
            let in_step = token
                .binary(&back, SUB)?
                .scalar(MAXIMUM, 0.0)?
                .to_dtype(DType::U32)?;
            let (from_step, from_ring) = (step.take(&in_step, 0)?, ring.take(&in_ring, 0)?);
            let width = from_step.shape()[1];

            columns
                .leading
                .binary(&back, GE)?
                .reshape(&[tokens, 1])?
                .broadcast_as(&[tokens, width])?
                .where_cond(&from_step, &from_ring)
        };

        // The mean of each group's raw keys, in FP32, for every token; only a token that
        // completes a group stores it.
        let mut pooled = member(&raw_key, &ring_keys, 0, key_rows)?.to_dtype(DType::F32)?;
        for back in 1..ratio {
            let earlier = member(&raw_key, &ring_keys, back, key_rows)?.to_dtype(DType::F32)?;
            pooled = pooled.binary(&earlier, ADD)?;
        }
        let pooled = pooled.affine(1.0 / ratio as f32, 0.0)?.to_dtype(dtype)?;

        // The compressed key turns by the rotary coordinates of its group's first token.
        let own = coordinates.transpose(0, 1)?.contiguous()?;
        let own = match lanes > axes {
            true => concat(
                &[&own, &int(0, &own)?.broadcast_as(&[tokens, lanes - axes])?],
                1,
            )?,
            false => own,
        };
        let first = member(&own, &ring_positions, ratio - 1, coordinate_rows)?
            .narrow(1, 0, axes)?
            .transpose(0, 1)?
            .contiguous()?;
        let (cos, sin) = rotary.forward(&first)?;
        let compressed = turn(
            &norm(&pooled, &self.k_layernorm, self.eps)?.reshape(&[tokens, 1, width])?,
            &cos,
            &sin,
        )?
        .reshape(&[tokens, width])?;
        drop((cos, sin, first, pooled));

        // A token whose position ends a group stores the group's key on the token's page; a
        // padding token stores nothing.
        let ratio_i = constant(ratio)?;
        let next = position.binary(&constant(1)?, ADD)?;
        let visible = next.binary(&ratio_i, DIV)?;
        let partial = next.binary(&ratio_i, REMAINDER)?;
        let group = position.binary(&ratio_i, DIV)?;
        let groups_i = constant(groups)?;

        let entry = columns
            .entry
            .to_dtype(DType::I32)?
            .binary(&constant(max_pages)?, MUL)?
            .binary(
                &group
                    .binary(&groups_i, DIV)?
                    .binary(&constant(max_pages - 1)?, MINIMUM)?,
                ADD,
            )?
            .binary(&constant(table_entries * max_pages - 1)?, MINIMUM)?
            .to_dtype(DType::U32)?;
        let page = tables
            .reshape(&[table_entries * max_pages])?
            .take(&entry, 0)?
            .to_dtype(DType::I32)?;
        let stored_at = page
            .binary(&groups_i, MUL)?
            .binary(&group.binary(&groups_i, REMAINDER)?, ADD)?;
        let written = slots.view_as(DType::I32)?.scalar(GE, 0.0)?;
        let none = int(-1, position)?.broadcast_as(&[tokens])?;
        let stored_at = partial
            .scalar(EQ, 0.0)?
            .binary(&written, MUL)?
            .where_cond(&stored_at, &none)?;
        call::<IndexPut>(IndexPutArgs {
            into: &mut plane.reshape(&[pages * groups, width])?,
            at: &stored_at,
            source: &compressed,
        })?;
        drop((stored_at, page, entry, compressed));

        // The ring takes the request's last `capacity` tokens of this step, after the
        // compression has read it.
        let ring_slot = position.binary(&ring_capacity, REMAINDER)?;
        let ring_row = safe_block
            .binary(&constant(key_rows)?, MUL)?
            .binary(&ring_slot, ADD)?;
        let coordinate_row = safe_block
            .binary(&constant(coordinate_rows)?, MUL)?
            .binary(&ring_slot, ADD)?;
        let kept = block
            .scalar(GE, 0.0)?
            .binary(&columns.trailing.binary(&ring_capacity, LT)?, MUL)?;
        let ring_row = kept.where_cond(&ring_row, &none)?;
        let coordinate_row = kept.where_cond(&coordinate_row, &none)?;
        call::<IndexPut>(IndexPutArgs {
            into: &mut ring_keys,
            at: &ring_row,
            source: &raw_key,
        })?;
        call::<IndexPut>(IndexPutArgs {
            into: &mut ring_positions,
            at: &coordinate_row,
            source: &own,
        })?;

        // The scores of the groups complete before each token, and the best of them.
        let visible_groups = visible.to_dtype(DType::U32)?;
        let (past, present) = kv.split();
        let mut scores = Tensor::unbound();
        call::<IndexScores>(IndexScoresArgs {
            query: &index_query,
            past,
            present,
            layer,
            entry: &columns.entry,
            visible: &visible_groups,
            out: &mut scores,
        })?;
        let kept_groups = self.block_topk.min(scores.shape()[1]);
        let (mut values, mut best) = (Tensor::unbound(), Tensor::unbound());
        call::<TopK>(TopKArgs {
            scores: &scores,
            k: kept_groups,
            values: &mut values,
            ids: &mut best,
        })?;
        drop((values, scores));
        // The ids are below `i32::MAX`, so their U32 bits read as the I32 the columns below are.
        let best = best.view_as(DType::I32)?;

        // The tokens of the selected groups, in rank order; a token that sees fewer groups than
        // it may keep names none past them.
        let rank = position.constant(
            &(0..kept_groups as i32).collect::<Vec<_>>(),
            &[1, kept_groups, 1],
        )?;
        let member_of =
            position.constant(&(0..ratio as i32).collect::<Vec<_>>(), &[1, 1, ratio])?;
        let selected = visible
            .scalar(MINIMUM, kept_groups as f32)?
            .reshape(&[tokens, 1, 1])?;
        let named = rank
            .binary(&selected, LT)?
            .broadcast_as(&[tokens, kept_groups, ratio])?;
        let group_tokens = best
            .reshape(&[tokens, kept_groups, 1])?
            .binary(&ratio_i.reshape(&[1, 1, 1])?, MUL)?
            .binary(&member_of, ADD)?;
        let nothing = none.reshape(&[tokens, 1, 1])?;
        let group_tokens = named
            .where_cond(
                &group_tokens,
                &nothing.broadcast_as(&[tokens, kept_groups, ratio])?,
            )?
            .reshape(&[tokens, kept_groups * ratio])?;

        // The token's own unfinished group: the positions from its first token to the token's.
        let tail = position
            .constant(
                &(0..ratio as i32 - 1).collect::<Vec<_>>(),
                &[1, ratio - 1, 1],
            )?
            .reshape(&[1, ratio - 1])?;
        let tail_tokens = visible
            .binary(&ratio_i, MUL)?
            .reshape(&[tokens, 1])?
            .binary(&tail, ADD)?;
        let tail_tokens = tail
            .binary(&partial.reshape(&[tokens, 1])?, LT)?
            .where_cond(
                &tail_tokens,
                &int(-1, position)?.broadcast_as(&[tokens, ratio - 1])?,
            )?;

        // A cache of fewer groups than a token may keep leaves the columns past them empty.
        let unfilled = (self.block_topk - kept_groups) * ratio;
        let empty;
        let mut parts = vec![&group_tokens];
        if unfilled > 0 {
            empty = int(-1, position)?.broadcast_as(&[tokens, unfilled])?;
            parts.push(&empty);
        }
        parts.push(&tail_tokens);

        // The tokens side by side, as selections of the selection's width whatever their count:
        // the attention addresses a token's selection from the tensor's first element.
        concat(&parts, 1)?
            .contiguous()?
            .reshape(&[tokens, self.selection])
    }
}

/// `x`, `[n, width]`, normalized by the zero-centred `gain`, in its element type.
pub(crate) fn norm(x: &Tensor, gain: &Tensor, eps: f32) -> Result<Tensor> {
    let mut out = x.like();
    call::<RmsNormOp>(RmsNormArgs {
        x,
        weight: gain,
        eps,
        centred: true,
        out: &mut out,
    })?;
    Ok(out)
}

/// `x`, `[tokens, heads, width]`, turned by the factors `(cos, sin)` over its leading channels.
pub(crate) fn turn(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    call::<ApplyRotaryEmb>(ApplyRotaryEmbArgs {
        x,
        cos,
        sin,
        out: &mut out,
    })?;
    Ok(out)
}
