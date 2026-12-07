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
//!               sel   = the tokens of the best `budget / ratio` groups (the lower group of
//!                       equal scores) in ascending group order, then the tokens of the
//!                       token's own unfinished group
//! attention     o = Σ_{n ∈ sel} softmax(q · k_n · head_dim^-½) · v_n
//! output        o_proj(o ⊙ sigmoid(gate))
//! ```
//!
//! Beside the keys and values a layer keeps the compressed index keys, one per group, on the
//! appended context's pages, and a ring of the request's most recent raw index keys with their
//! rotary coordinates in an overwritten context, from which a group whose first tokens an
//! earlier step saw is pooled. The ring holds `capacity` rows at `position mod capacity`.
//!
//! A token's selection is `budget + ratio − 1` positions: the tokens of its kept groups in
//! ascending group order, then its unfinished group's, then `−1` where it has fewer, the layout
//! the fused layer's selectors write.
//!
//! Over a tensor split a rank holds its share of the query heads with their gates and of
//! `o_proj`'s columns, whose partial products the group sums, and the key/value heads its query
//! heads read: its share of them, or, when the split exceeds them, the one head its consecutive
//! ranks share (`layers::nn::kv_split`). The indexer is replicated: every rank selects the same
//! tokens.

use hlse::context::{self, CopyPages, CopyPagesArgs};
use layers::nn::{
    Columns, Linear, Partial, Rotary, RowLinear, centred_rms_norm as norm, int, kv_split,
};
use layers::ops::{
    ActAndMul, ActAndMulArgs, ApplyRotaryEmb, ApplyRotaryEmbArgs, INDEX_KEYS, IndexPut,
    IndexPutArgs, IndexScores, IndexScoresArgs, IndexedAttention, IndexedAttentionArgs, KvWrite,
    KvWriteArgs, QkNormRope, QkNormRopeArgs, RING_KEYS, RING_POSITIONS, TopK, TopKArgs, activation,
};
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::config::TextConfig;

/// Where an attention pass writes and reads beside the step's own columns. The decoder stack's
/// layers take the step's ([`Placement::step`]); a drafter's chained pass, one token a row past
/// what the step commits, states its own (`layers::nn::Pass`).
#[derive(Clone, Copy)]
pub struct Placement<'a> {
    /// `[rows]` U32: the positions each row holds once its tokens are written, or unbound.
    pub lengths: &'a Tensor,
    /// `[rows + 1]` U32: where each row's tokens begin, or unbound.
    pub offsets: &'a Tensor,
    /// `[rows]` U32: the tokens each row writes, or unbound.
    pub queries: &'a Tensor,
    /// `[tokens]` I64: the cache slot each token writes, `-1` for none, or unbound.
    pub slots: &'a Tensor,
    /// `[tokens]` U32, or unbound: in a step that keeps a state after each token (a
    /// verification), the step's token whose ring page each token reads and advances in place
    /// (the page after it, which the commit makes the request's live page). Unbound, a token reads
    /// its request's live ring (the state before the step) and the step keeps the ring after each
    /// of its tokens on that token's page.
    pub ring: &'a Tensor,
}

impl<'a> Placement<'a> {
    /// The step's own columns, every override `unbound`.
    pub fn step(unbound: &'a Tensor) -> Self {
        Self {
            lengths: unbound,
            offsets: unbound,
            queries: unbound,
            slots: unbound,
            ring: unbound,
        }
    }
}

/// An attention layer with its indexer, its modules named as the checkpoint names them.
pub struct Attention {
    /// `q_proj`: each head's query rows, then its gate's.
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: RowLinear,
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
    /// The attention at `weights` (`<layer>.self_attn`), at the rank `mesh` places, its ring of
    /// `capacity` rows.
    ///
    /// # Errors
    ///
    /// A tensor split that does not divide the query heads, or neither divides nor replicates
    /// the key/value heads evenly.
    pub fn new(
        config: &TextConfig,
        weights: Weights<'_>,
        quantization: &Quantization,
        mesh: &DeviceMesh,
        capacity: usize,
    ) -> Result<Self> {
        let index = weights.at("indexer");
        let gain = |weights: Weights<'_>, width: usize| {
            weights.at("weight").tensor(&[width], Parallel::None)
        };

        let tensor = mesh.tensor;
        let parts = tensor.parts as usize;
        // Each rank projects its block of the query heads and the key/value heads they read: a
        // block of them, or the one head it shares with consecutive ranks when the split
        // outnumbers them.
        let kv = kv_split(
            tensor,
            config.num_attention_heads,
            config.num_key_value_heads,
        )?;
        let column = |split: Split| match split.parts {
            1 => Parallel::None,
            _ => Parallel::Column(split),
        };
        let hidden = config.hidden_size;
        let full_q = config.num_attention_heads * config.head_dim;
        let full_kv = config.num_key_value_heads * config.head_dim;
        let index_qk_out = (config.indexer_n_heads + 1) * config.indexer_head_dim;

        Ok(Self {
            // A head's query rows and its gate's are adjacent, so a rank's rows are its heads'.
            q_proj: Linear::new(
                weights.at("q_proj"),
                quantization,
                hidden,
                2 * full_q,
                column(tensor),
            )?,
            k_proj: Linear::new(
                weights.at("k_proj"),
                quantization,
                hidden,
                full_kv,
                column(kv),
            )?,
            v_proj: Linear::new(
                weights.at("v_proj"),
                quantization,
                hidden,
                full_kv,
                column(kv),
            )?,
            o_proj: RowLinear::new(weights.at("o_proj"), quantization, full_q, hidden, tensor)?,
            q_norm: gain(weights.at("q_norm"), config.head_dim)?,
            k_norm: gain(weights.at("k_norm"), config.head_dim)?,
            index_qk_proj: Linear::new(
                index.at("index_qk_proj"),
                quantization,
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
            capacity,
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
    /// `ring`, in place, at the step's columns or those `placement` states.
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
        placement: Placement<'_>,
    ) -> Result<Partial> {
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
            query: Some(&mut query),
            key: &mut key,
            query_weight: &self.q_norm,
            key_weight: &self.k_norm,
            cos: rope.0,
            sin: rope.1,
            eps: self.eps,
            centred: true,
            interleaved: false,
        })?;
        let (past, present) = kv.split();
        call::<KvWrite>(KvWriteArgs {
            key: &key,
            value: &value,
            past,
            present,
            layer,
            lengths: placement.lengths,
            offsets: placement.offsets,
            queries: placement.queries,
            slots: placement.slots,
        })?;
        drop((key, value));

        // 3. The tokens each token attends, and the attention over them.
        let selection = self.select(
            hidden,
            (rope, rotary, coordinates),
            columns,
            (kv, ring, layer),
            placement,
        )?;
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
    fn select(
        &self,
        hidden: &Tensor,
        (rope, rotary, coordinates): ((&Tensor, &Tensor), &Rotary, &Tensor),
        columns: &Columns,
        (kv, ring, layer): (&mut Context, &mut Context, usize),
        placement: Placement<'_>,
    ) -> Result<Tensor> {
        use hlse::primitives::Binary::{
            Add, Div, Eq, Ge, Gt, Lt, Maximum, Minimum, Mul, Remainder, Sub,
        };

        let tokens = hidden.len();
        let dtype = hidden.dtype();
        let (index_heads, width, ratio) = (self.index_heads, self.index_dim, self.ratio);
        let axes = coordinates.shape()[0];

        // The layer's index keys, `[blocks, page / ratio, width]`, with the blocks each row holds
        // and the slot each token writes. The keys are a view of the device arena: a block's
        // groups are contiguous and the blocks lie at the stride of their alignment, so a group
        // is named by its block and its place in it, never by one flat row of the view.
        let (_, present) = kv.split();
        let lent = context::pages(present, layer, INDEX_KEYS)?;
        let (mut plane, tables, slots) = (lent.blocks, lent.tables, lent.slots);
        let groups = plane.shape()[1];
        let (table_entries, max_pages) = (tables.shape()[0], tables.shape()[1]);

        // The rings lie in the requests' pages of the device arena (`context::Field`): each
        // field's view of the arena is viewed here as `[rows, row]`, a coordinate row holding the
        // axes padded to the lanes the base keeps, and a request's ring is the `capacity` rows
        // from row `pages[r] / (element_size · row)`. Every page is `PAGE_ALIGN`-byte aligned, so
        // a page starts on a row when a row's bytes divide that alignment.
        //
        // A token reads the ring of its request's live page (the state before the step), or, in a
        // verification's pass that states it (`placement.ring`), the page after the step's token
        // it names, which it advances in place. A verification's own tokens keep the ring after
        // each token on that token's page (`Field::token_pages`), which the commit makes the live
        // page of the last one that stands.
        let (_, present) = ring.split();
        let key_field = context::field(present, layer, RING_KEYS)?;
        let coordinate_field = context::field(present, layer, RING_POSITIONS)?;
        let per_token = key_field.token_pages.is_bound();
        let chained = per_token && placement.ring.is_bound();
        let ring_of = |field: &context::Field, row: usize| -> Result<(Tensor, Tensor)> {
            let row_bytes = row * field.arena.dtype().size();
            let rows = field.arena.len() / row;
            if !context::PAGE_ALIGN.is_multiple_of(row_bytes) || i64::try_from(rows).is_err() {
                return Err(Error::new(format!(
                    "a ring of {row_bytes}-byte rows over an arena of {rows} rows: a row's bytes \
                     divide {} and 64-bit indices address every row",
                    context::PAGE_ALIGN
                )));
            }

            // The first ring row each token reads, I64, −1 for a token of no page (a padding
            // request, or a token past the last request). `named` is the U8 mask of the tokens
            // whose page is named: both comparisons are U8 masks, so their product is their
            // conjunction, and a U8 mask is what `where_cond` selects by.
            // A chained pass's row of no query is padding, whose stated token is some other
            // row's: it reads and keeps no ring.
            let (page, live) = match chained {
                true => (
                    field.token_pages.take(placement.ring, 0)?,
                    placement
                        .queries
                        .take(&columns.state_entry, 0)?
                        .scalar(Gt, 0.0)?
                        .binary(&columns.live, Mul)?,
                ),
                false => (
                    field.pages.take(&columns.state_entry, 0)?,
                    columns.live.reshape(&[tokens])?,
                ),
            };
            let first = page.binary(&int(row_bytes as i64, &page)?, Div)?;
            let named = page.scalar(Ge, 0.0)?.binary(&live, Mul)?;
            let none = int(-1, &first)?.broadcast_as(&[tokens])?;
            let view = field
                .arena
                .narrow(0, 0, rows * row)?
                .reshape(&[rows, row])?;
            Ok((view, named.where_cond(&first, &none)?))
        };
        let lanes = axes.max(1).next_power_of_two();
        let (mut ring_keys, key_first) = ring_of(&key_field, width)?;
        let (mut ring_positions, coordinate_first) = ring_of(&coordinate_field, lanes)?;
        let capacity = self.capacity;

        // Integer columns of the step, I32: the token's index in the batch and its position, and
        // the first row of its request's rings clamped to a row of the arena, which a token of no
        // page reads and never keeps.
        let position = &columns.position;
        let token = position.arange(tokens, DType::I32)?;
        let constant = |value: usize| int(value as i64, position);
        let key_start = key_first.scalar(Maximum, 0.0)?;
        let coordinate_start = coordinate_first.scalar(Maximum, 0.0)?;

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
        // the request's entry reaches that far back, else the ring's row of `ring`, whose
        // request's ring starts at row `start` of the arena's rows. Each source is gathered by
        // its own rows, so no copy of the ring's view of the arena is made.
        let ring_capacity = constant(capacity)?;
        let member =
            |step: &Tensor, ring: &Tensor, back: usize, start: &Tensor| -> Result<Tensor> {
                let back = constant(back)?;
                let earlier = position.binary(&back, Sub)?.scalar(Maximum, 0.0)?;
                let in_ring = start.binary(
                    &earlier
                        .binary(&ring_capacity, Remainder)?
                        .to_dtype(DType::I64)?,
                    Add,
                )?;
                let in_step = token
                    .binary(&back, Sub)?
                    .scalar(Maximum, 0.0)?
                    .to_dtype(DType::U32)?;
                let (from_step, from_ring) = (step.take(&in_step, 0)?, ring.take(&in_ring, 0)?);
                let width = from_step.shape()[1];

                columns
                    .leading
                    .binary(&back, Ge)?
                    .reshape(&[tokens, 1])?
                    .broadcast_as(&[tokens, width])?
                    .where_cond(&from_step, &from_ring)
            };

        // The mean of each group's raw keys, in FP32, for every token; only a token that
        // completes a group stores it.
        let mut pooled = member(&raw_key, &ring_keys, 0, &key_start)?.to_dtype(DType::F32)?;
        for back in 1..ratio {
            let earlier = member(&raw_key, &ring_keys, back, &key_start)?.to_dtype(DType::F32)?;
            pooled = pooled.binary(&earlier, Add)?;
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
        let first = member(&own, &ring_positions, ratio - 1, &coordinate_start)?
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
        let next = position.binary(&constant(1)?, Add)?;
        let visible = next.binary(&ratio_i, Div)?;
        let partial = next.binary(&ratio_i, Remainder)?;
        let group = position.binary(&ratio_i, Div)?;
        let groups_i = constant(groups)?;

        let entry = columns
            .entry
            .to_dtype(DType::I32)?
            .binary(&constant(max_pages)?, Mul)?
            .binary(
                &group
                    .binary(&groups_i, Div)?
                    .binary(&constant(max_pages - 1)?, Minimum)?,
                Add,
            )?
            .binary(&constant(table_entries * max_pages - 1)?, Minimum)?
            .to_dtype(DType::U32)?;
        let page = tables
            .reshape(&[table_entries * max_pages])?
            .take(&entry, 0)?
            .to_dtype(DType::I64)?;
        let groups_i64 = int(groups as i64, &page)?;
        let stored_at = page.binary(&groups_i64, Mul)?.binary(
            &group.binary(&groups_i, Remainder)?.to_dtype(DType::I64)?,
            Add,
        )?;
        let slots = match placement.slots.is_bound() {
            true => placement.slots,
            false => &slots,
        };
        let written = slots.scalar(Ge, 0.0)?;
        let none = int(-1, &page)?.broadcast_as(&[tokens])?;
        let stored_at = partial
            .scalar(Eq, 0.0)?
            .binary(&written, Mul)?
            .where_cond(&stored_at, &none)?;
        call::<IndexPut>(IndexPutArgs {
            into: &mut plane,
            at: &stored_at,
            source: &compressed,
        })?;
        drop((stored_at, page, entry, compressed));

        // The ring takes the request's last `capacity` tokens of this step, after the
        // compression has read it: on the page each token read, or, for a verification's own
        // tokens, the ring after each token on that token's page.
        // A token of no page keeps nothing.
        let ring_slot = position
            .binary(&ring_capacity, Remainder)?
            .to_dtype(DType::I64)?;
        if per_token && !chained {
            self.keep_after_tokens(
                (&key_field, &coordinate_field),
                (&mut ring_keys, &mut ring_positions),
                (&raw_key, &own),
                columns,
            )?;
        } else {
            let last = columns.trailing.binary(&ring_capacity, Lt)?;
            let kept_row = |first: &Tensor, start: &Tensor| -> Result<Tensor> {
                first
                    .scalar(Ge, 0.0)?
                    .binary(&last, Mul)?
                    .where_cond(&start.binary(&ring_slot, Add)?, &none)
            };
            let ring_row = kept_row(&key_first, &key_start)?;
            let coordinate_row = kept_row(&coordinate_first, &coordinate_start)?;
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
        }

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
            lengths: &visible_groups,
            k: kept_groups,
            values: &mut values,
            ids: &mut best,
        })?;
        drop((values, scores));
        // The ids are below `i32::MAX`, so their U32 bits read as the I32 the columns below are.
        let best = best.view_as(DType::I32)?;

        // The selection, `[tokens, selection]`: the tokens of the kept groups in ascending group
        // order, then the token's own unfinished group from its first token to the token, then
        // none, as the fused layer's selectors lay it out. Column `c` below `ratio · kept` is
        // member `c mod ratio` of the `c / ratio`-th kept group; the tail follows at once.
        let span = self.selection;
        let column = position.arange(span, DType::I32)?.reshape(&[1, span])?;
        let selected = visible
            .scalar(Minimum, kept_groups as f32)?
            .reshape(&[tokens, 1])?;
        let expanded = selected.binary(&ratio_i, Mul)?;

        // Each column's kept group, read from the row's `best` (a column past the kept groups
        // reads the last one, which the masks below never take).
        let rank = column
            .binary(&ratio_i, Div)?
            .scalar(Minimum, (kept_groups - 1) as f32)?;
        let flat = token
            .reshape(&[tokens, 1])?
            .binary(&constant(kept_groups)?, Mul)?
            .binary(&rank, Add)?
            .reshape(&[tokens * span])?
            .to_dtype(DType::U32)?;
        let grouped = best
            .reshape(&[tokens * kept_groups])?
            .take(&flat, 0)?
            .reshape(&[tokens, span])?
            .binary(&ratio_i, Mul)?
            .binary(&column.binary(&ratio_i, Remainder)?, Add)?;

        // The unfinished group's tokens: `ratio · visible + (c − ratio · kept)` while that offset
        // is below the group's `partial` tokens.
        let offset = column.binary(&expanded, Sub)?;
        let tail = visible
            .binary(&ratio_i, Mul)?
            .reshape(&[tokens, 1])?
            .binary(&offset, Add)?;
        let in_tail = offset
            .scalar(Ge, 0.0)?
            .binary(&offset.binary(&partial.reshape(&[tokens, 1])?, Lt)?, Mul)?;
        let none = int(-1, position)?.broadcast_as(&[tokens, span])?;
        let tail = in_tail.where_cond(&tail, &none)?;

        column
            .binary(&expanded, Lt)?
            .where_cond(&grouped, &tail)?
            .contiguous()?
            .reshape(&[tokens, span])
    }
}

impl Attention {
    /// Keeps the ring after each token of a verification on that token's page
    /// (`Field::token_pages` of both ring fields, `fields`): the request's live ring (the state
    /// before the step) copied onto the page, then the raw keys `raw`, `[tokens, width]`, and
    /// rotary coordinates of the token and of the request's tokens of the step before it, each at
    /// its row `position mod capacity` of the page's `rings`. A token whose page is none keeps
    /// nothing.
    fn keep_after_tokens(
        &self,
        (keys, coordinates): (&context::Field, &context::Field),
        (ring_keys, ring_positions): (&mut Tensor, &mut Tensor),
        (raw, own): (&Tensor, &Tensor),
        columns: &Columns,
    ) -> Result<()> {
        use hlse::primitives::Binary::{Add, Div, Ge, Maximum, Mul, Remainder, Sub};

        let tokens = raw.len();
        if tokens == 0 {
            return Ok(());
        }
        let position = &columns.position;
        let constant = |value: i64| int(value, position);
        let none = constant(-1)?.broadcast_as(&[tokens])?;

        // 1. The live ring onto every token's page: both fields in one launch, each token's copy
        //    from its request's live page (`pick`, −1 for a token past the last request).
        let requests = keys.pages.len();
        let into = concat(
            &[
                &keys.token_pages.reshape(&[1, tokens])?,
                &coordinates.token_pages.reshape(&[1, tokens])?,
            ],
            0,
        )?;
        let from = concat(
            &[
                &keys.pages.reshape(&[1, requests])?,
                &coordinates.pages.reshape(&[1, requests])?,
            ],
            0,
        )?;
        // A field's page is one request's ring of one layer: `capacity` rows.
        let page_bytes =
            |view: &Tensor| (self.capacity * view.width() * view.dtype().size()) as i64;
        let (key_page, position_page) = (page_bytes(ring_keys), page_bytes(ring_positions));
        let bytes = concat(
            &[
                &into.full(&[1], DType::I64, key_page)?,
                &into.full(&[1], DType::I64, position_page)?,
            ],
            0,
        )?;
        let pick = columns
            .live
            .where_cond(&columns.state_entry.to_dtype(DType::I32)?, &none)?;
        let mut arena = keys.arena.view_as(DType::U8)?;
        call::<CopyPages>(CopyPagesArgs {
            arena: &mut arena,
            into: &into,
            from: &from,
            pick: &pick,
            bytes: &bytes,
            page: key_page.max(position_page) as u64,
        })?;
        drop(arena);

        // 2. Each token's own row and those of its request's tokens before it in the step, newest
        //    `capacity` at most, on the token's page.
        let span = keys.span.max(1).min(self.capacity);
        let token = position.arange(tokens, DType::I32)?;
        let none_i64 = int(-1, &keys.token_pages)?.broadcast_as(&[tokens])?;
        let first_row = |field: &context::Field, view: &Tensor| -> Result<Tensor> {
            let row_bytes = (view.width() * view.dtype().size()) as i64;
            let page = &field.token_pages;
            let first = page.binary(&int(row_bytes, page)?, Div)?;
            let named = page.scalar(Ge, 0.0)?.binary(&columns.live, Mul)?;
            named.where_cond(&first, &none_i64)
        };
        let key_first = first_row(keys, ring_keys)?;
        let coordinate_first = first_row(coordinates, ring_positions)?;
        let capacity = constant(self.capacity as i64)?;
        for back in 0..span {
            let back_i = constant(back as i64)?;
            let earlier = token.binary(&back_i, Sub)?.scalar(Maximum, 0.0)?;
            let earlier_u = earlier.to_dtype(DType::U32)?;
            let reaches = columns.leading.binary(&back_i, Ge)?;
            let slot = position
                .binary(&back_i, Sub)?
                .binary(&capacity, Remainder)?
                .to_dtype(DType::I64)?;
            let row_of = |first: &Tensor| -> Result<Tensor> {
                first
                    .scalar(Ge, 0.0)?
                    .binary(&reaches, Mul)?
                    .where_cond(&first.binary(&slot, Add)?, &none_i64)
            };
            call::<IndexPut>(IndexPutArgs {
                into: ring_keys,
                at: &row_of(&key_first)?,
                source: &raw.take(&earlier_u, 0)?,
            })?;
            call::<IndexPut>(IndexPutArgs {
                into: ring_positions,
                at: &row_of(&coordinate_first)?,
                source: &own.take(&earlier_u, 0)?,
            })?;
        }
        Ok(())
    }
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
