//! Sparse attention and routed-expert execution stages for [`SparseLayer`] and
//! [`SparseLayerAttention`].

use hlse::compute::{Module, collective};
use hlse::context::{self, Field as RingField, Pages};
use hlse::kernel::{Kernel, call};
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};
use layers::ops::{INDEX_KEYS, KEYS, KvWrite, KvWriteArgs, RING_KEYS, RING_POSITIONS, VALUES};

use crate::fused::ops::{
    SPARSE_HIDDEN, SPARSE_STREAMS, SparseLayer, SparseLayerArgs, SparseLayerAttention,
    SparseLayerAttentionArgs, SparseShape,
};

use super::super::{expect_contiguous, require_sm10x};

use super::{
    BUFFER, COMPRESS, EXPERTS, Extents, FOUR, Field, HEAD, HISTOGRAM_COLUMNS, Hyper, HyperWeights,
    INDEX_HEAD, Launch, MAX_ROWS, RADIX_COLUMNS, RADIX_WIDE_COLUMNS, SELECT_HISTOGRAM,
    SELECT_PARTITION, SELECT_RADIX, SELECTION, STATE_BYTES, Stage, TOP, block_stride,
    expert_segments, lamport_bytes, module_of, product, radix_parts, rows_of, run_hyper, shape_of,
    splits_of,
};

/// Incoming hyper-connected residual streams and optional pending block output + combine logits
/// from the previous block.
struct StreamState<'a> {
    hidden: &'a Tensor,
    block_output: &'a Tensor,
    logits: &'a Tensor,
}

impl<'a> StreamState<'a> {
    /// Validates the incoming streams and optional pending block output, returning `(tokens,
    /// pending)`.
    fn validate(&self, operator: &str) -> Result<(usize, Option<(&'a Tensor, &'a Tensor)>)> {
        let tokens = self.hidden.len();
        if tokens == 0 || tokens > MAX_ROWS {
            return Err(Error::new(format!(
                "{operator}: a step of {tokens} tokens; 1 to {MAX_ROWS} expected"
            )));
        }
        let width = SPARSE_STREAMS * SPARSE_HIDDEN;
        expect_contiguous(
            operator,
            "streams",
            self.hidden,
            &[tokens, width],
            DType::Bf16,
        )?;
        let has_pending = self.block_output.is_bound();
        if has_pending != self.logits.is_bound() {
            return Err(Error::new(format!(
                "{operator}: block output bound ({has_pending}) and combine logits bound ({}) must \
                 match",
                self.logits.is_bound()
            )));
        }
        if !has_pending {
            return Ok((tokens, None));
        }
        expect_contiguous(
            operator,
            "block output",
            self.block_output,
            &[tokens, SPARSE_HIDDEN],
            DType::Bf16,
        )?;
        if self.logits.len() != tokens
            || self.logits.width() < SPARSE_STREAMS
            || self.logits.dtype() != DType::Bf16
            || self.logits.strides().last() != Some(&1)
        {
            return Err(Error::new(format!(
                "{operator}: the combine logits are {:?} {:?} at strides {:?}, [{tokens}, ≥ 4] \
                 BF16 rows expected",
                self.logits.shape(),
                self.logits.dtype(),
                self.logits.strides()
            )));
        }
        Ok((tokens, Some((self.block_output, self.logits))))
    }
}

/// Immutable weights of the sparse attention sub-block: QKV projection, per-head norms, and
/// output projection (both dense weights for multi-row GEMMs and four-row packed tiles).
struct AttentionWeights<'a> {
    projection: &'a Tensor,
    projection_tiles: &'a Tensor,
    q_norm: &'a Tensor,
    k_norm: &'a Tensor,
    index_q_norm: &'a Tensor,
    index_k_norm: &'a Tensor,
    o_proj: &'a Tensor,
    o_proj_tiles: &'a Tensor,
}

impl AttentionWeights<'_> {
    fn validate(&self, operator: &str, shape: SparseShape) -> Result<()> {
        if self.projection.len() != shape.projection_rows()
            || self.o_proj.width() != shape.heads * HEAD
        {
            return Err(Error::new(format!(
                "{operator}: a projection of {} rows and an output projection of {} columns, {} \
                 and {} expected at {} ranks",
                self.projection.len(),
                self.o_proj.width(),
                shape.projection_rows(),
                shape.heads * HEAD,
                shape.ranks
            )));
        }
        Ok(())
    }
}

/// Per-token routing/position columns and RoPE inverse frequencies for one step.
struct StepTokens<'a> {
    entry: &'a Tensor,
    position: &'a Tensor,
    state_entry: &'a Tensor,
    live: &'a Tensor,
    leading: &'a Tensor,
    trailing: &'a Tensor,
    inv_freq: &'a Tensor,
}

impl StepTokens<'_> {
    fn validate(&self, operator: &str, tokens: usize) -> Result<()> {
        for (col_name, column, dtype) in [
            ("entries", self.entry, DType::U32),
            ("positions", self.position, DType::I32),
            ("state entries", self.state_entry, DType::U32),
            ("live tokens", self.live, DType::U8),
            ("leading tokens", self.leading, DType::I32),
            ("trailing tokens", self.trailing, DType::I32),
        ] {
            expect_contiguous(operator, col_name, column, &[tokens], dtype)?;
        }
        expect_contiguous(
            operator,
            "inverse frequencies",
            self.inv_freq,
            &[32],
            DType::F32,
        )
    }
}

/// Optional caller-stated KV write and chained-ring coordinates supplied by
/// [`SparseLayerAttention`] (absent on [`SparseLayer`]).
struct StepOverrides<'a> {
    lengths: &'a Tensor,
    offsets: &'a Tensor,
    queries: &'a Tensor,
    slots: &'a Tensor,
    ring_override: &'a Tensor,
}

impl StepOverrides<'_> {
    fn validate(&self, operator: &str, tokens: usize) -> Result<()> {
        if self.slots.is_bound() {
            expect_contiguous(operator, "slots", self.slots, &[tokens], DType::I64)?;
        }
        if self.ring_override.is_bound() {
            expect_contiguous(
                operator,
                "ring override",
                self.ring_override,
                &[tokens],
                DType::U32,
            )?;
        }
        Ok(())
    }
}

/// Layer KV cache and sliding-ring context handles, ring geometry, and optional per-step
/// coordinate overrides.
struct CacheContext<'a> {
    layer: usize,
    kv_past: &'a Tensor,
    kv_present: &'a mut Tensor,
    ring: &'a mut Tensor,
    capacity: usize,
    axes: usize,
    overrides: Option<StepOverrides<'a>>,
}

/// Immutable weights of the routed and shared experts in [`SparseLayer`].
struct ExpertWeights<'a> {
    gate: &'a Tensor,
    gate_tiles: &'a Tensor,
    first_tiles: &'a Tensor,
    first_stream: &'a Tensor,
    second_tiles: &'a Tensor,
    first_scales: &'a Tensor,
    second_scales: &'a Tensor,
    shared_down: &'a Tensor,
}

/// Resolved execution resources for one sparse layer step on a tensor-parallel axis.
struct LayerRuntime {
    at: Extents,
    axis: Axis,
    shape: SparseShape,
    module: Module,
    buffer: collective::Symmetric,
}

/// Validated KV, index-key, and sliding-ring cache layout extracted from the layer's context.
#[derive(Clone, Copy)]
struct CacheLayout {
    page: usize,
    kv_stride: usize,
    kv_width: usize,
    encoded: bool,
    groups_per_block: usize,
    index_stride: usize,
    index_width: usize,
}

impl CacheLayout {
    /// Total compressed index columns across the block table.
    const fn columns(self) -> usize {
        self.index_width * self.groups_per_block
    }

    /// Cache element type code as `sparse_layer.cu` reads it (`HLSE_DTYPE_*`).
    const fn kv_code(self) -> usize {
        match self.encoded {
            true => 6,
            false => 4,
        }
    }
}

/// Opened mutable KV, index-key, and sliding-ring page views for `Stage::Prepare`.
struct OpenedCache {
    keys: Pages,
    values: Pages,
    index: Pages,
    ring_keys: RingField,
    ring_positions: RingField,
    layout: CacheLayout,
}

/// Validates SM10x device properties, TP axis, symmetric Lamport buffer, and attention weights,
/// returning the resolved runtime resources without yet opening the step's module.
fn reserve_axis_runtime(
    operator: &str,
    axis_id: usize,
    weights: &AttentionWeights<'_>,
) -> Result<(usize, Axis, SparseShape, collective::Symmetric)> {
    let properties = require_sm10x(operator)?;
    let axis = Axis::of(axis_id as u32)
        .ok_or_else(|| Error::new(format!("{operator}: unknown axis {axis_id}")))?;
    let no_buffers = || {
        Error::new(format!(
            "{operator}: the axis has no symmetric buffers (multicast memory of one host's ranks)"
        ))
    };
    // The axis's ranks name the layer's shape, and with it the buffer's size and the module.
    let ranks = collective::symmetric_ranks(axis)?.ok_or_else(no_buffers)?;
    let shape = shape_of(operator, ranks as usize)?;
    // Reserved on every call, whatever the step's shape, so the profile run makes it before any
    // capture.
    let buffer = collective::symmetric(
        axis,
        BUFFER,
        lamport_bytes(shape.ranks),
        STATE_BYTES,
        collective::Fill::Bits32(0x8000_0000),
    )?
    .ok_or_else(no_buffers)?;
    if buffer.ranks != ranks {
        return Err(Error::new(format!(
            "{operator}: the axis's symmetric buffers span {} ranks, not the {ranks} it states",
            buffer.ranks
        )));
    }
    weights.validate(operator, shape)?;
    Ok((properties.multiprocessors as usize, axis, shape, buffer))
}

/// Opens and validates the layer's KV pages, index-key pages, and sliding-ring fields.
fn open_cache(operator: &str, cache: &mut CacheContext<'_>) -> Result<OpenedCache> {
    let keys = context::pages(cache.kv_present, cache.layer, KEYS)?;
    let values = context::pages(cache.kv_present, cache.layer, VALUES)?;
    let index = context::pages(cache.kv_present, cache.layer, INDEX_KEYS)?;
    let ring_keys = context::field(cache.ring, cache.layer, RING_KEYS)?;
    let ring_positions = context::field(cache.ring, cache.layer, RING_POSITIONS)?;

    let page = keys.page;
    let kv_dtype = keys.blocks.dtype();
    if !matches!(kv_dtype, DType::Bf16 | DType::Fp8)
        || values.blocks.dtype() != kv_dtype
        || keys.blocks.shape().get(1..) != Some(&[page, 1, HEAD][..])
        || values.blocks.shape().get(1..) != keys.blocks.shape().get(1..)
        || !page.is_multiple_of(COMPRESS)
    {
        return Err(Error::new(format!(
            "{operator}: keys {:?} {:?} and values {:?} {:?}: one BF16 or E4M3 head of {HEAD} a \
             position, in blocks of a multiple of {COMPRESS} positions",
            keys.blocks.shape(),
            kv_dtype,
            values.blocks.shape(),
            values.blocks.dtype()
        )));
    }
    let kv_stride = block_stride("keys", &keys.blocks, HEAD)?;
    if block_stride("values", &values.blocks, HEAD)? != kv_stride {
        return Err(Error::new(format!(
            "{operator}: keys and values at block strides {:?} and {:?}",
            keys.blocks.strides(),
            values.blocks.strides()
        )));
    }
    let encoded = kv_dtype == DType::Fp8;
    if encoded != keys.scales.is_bound() || encoded != values.scales.is_bound() {
        return Err(Error::new(format!(
            "{operator}: {kv_dtype:?} keys and values lent scales {} and {}: an E4M3 cache reads \
             one scale a block",
            keys.scales.is_bound(),
            values.scales.is_bound()
        )));
    }
    let groups_per_block = page / COMPRESS;
    if index.blocks.dtype() != DType::Bf16
        || index.blocks.shape().get(1..) != Some(&[groups_per_block, INDEX_HEAD][..])
    {
        return Err(Error::new(format!(
            "{operator}: index keys {:?} {:?}, BF16 [blocks, {groups_per_block}, {INDEX_HEAD}] \
             expected",
            index.blocks.shape(),
            index.blocks.dtype()
        )));
    }
    let index_stride = block_stride("index keys", &index.blocks, INDEX_HEAD)?;
    let [_, index_width] = index.tables.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the index key tables are {:?}",
            index.tables.shape()
        )));
    };
    let [_, kv_width] = keys.tables.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the key tables are {:?}",
            keys.tables.shape()
        )));
    };
    if ring_keys.arena.dtype() != DType::Bf16 || ring_positions.arena.dtype() != DType::I32 {
        return Err(Error::new(format!(
            "{operator}: a ring of {:?} keys and {:?} coordinates, BF16 and I32 expected",
            ring_keys.arena.dtype(),
            ring_positions.arena.dtype()
        )));
    }

    Ok(OpenedCache {
        keys,
        values,
        index,
        ring_keys,
        ring_positions,
        layout: CacheLayout {
            page,
            kv_stride,
            kv_width,
            encoded,
            groups_per_block,
            index_stride,
            index_width,
        },
    })
}

/// Runs the dense QKV projection, `Stage::Prepare` (norms, RoPE, ring update, index-key write,
/// and BF16 cache write), and when the cache is E4M3 invokes the runtime's [`KvWrite`].
///
/// Drops the mutable `keys`/`values` page views before [`KvWrite`] and returns `(projected,
/// query, index_query)` along with the open `index` and ring handles needed by `Stage::Attend`.
fn project_and_prepare(
    rt: &LayerRuntime,
    mixed: &Tensor,
    weights: &AttentionWeights<'_>,
    tokens: &StepTokens<'_>,
    cache: &mut CacheContext<'_>,
    opened: OpenedCache,
    lanes: usize,
) -> Result<(Tensor, Tensor, Tensor, Pages)> {
    let OpenedCache {
        mut keys,
        mut values,
        mut index,
        mut ring_keys,
        mut ring_positions,
        layout,
    } = opened;
    let at = rt.at;
    let projected = match at.rows {
        FOUR => {
            let mut projected =
                Tensor::temporary(&[at.rows, rt.shape.projection_rows()], DType::Bf16);
            Launch::new(Stage::Project)
                .step(at.rows, at.tokens, at.multiprocessors)
                .read(Field::BlockInput, mixed)
                .read(Field::QkvTiles, weights.projection_tiles)
                .write(Field::Projected, &mut projected)
                .run(&rt.module)?;
            projected
        }
        _ => product(mixed, weights.projection, DType::Bf16)?,
    };

    let mut query = Tensor::temporary(&[at.rows, rt.shape.heads, HEAD], DType::Bf16);
    let mut index_query = Tensor::temporary(&[at.rows, 4, INDEX_HEAD], DType::Bf16);
    let mut key = Tensor::temporary(&[at.rows, 1, HEAD], DType::Bf16);
    let mut value = Tensor::temporary(&[at.rows, 1, HEAD], DType::Bf16);
    // In a verification's chained drafter pass (`token_pages` bound and `ring_override` stated),
    // each row reads and advances the snapshot page named by `ring_override[t]` in place. Outside
    // verification (`token_pages` unbound), chained passes update the request's live ring page.
    let ring_override = cache
        .overrides
        .as_ref()
        .map(|ov| ov.ring_override)
        .filter(|tensor| tensor.is_bound());
    let slots = cache
        .overrides
        .as_ref()
        .map(|ov| ov.slots)
        .filter(|tensor| tensor.is_bound())
        .unwrap_or(&keys.slots);

    let mut prepare = Launch::new(Stage::Prepare)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::Projected, &projected)
        .read(Field::QNorm, weights.q_norm)
        .read(Field::KNorm, weights.k_norm)
        .read(Field::IndexQNorm, weights.index_q_norm)
        .read(Field::IndexKNorm, weights.index_k_norm)
        .read(Field::InvFreq, tokens.inv_freq)
        .read(Field::Position, tokens.position)
        .read(Field::Entry, tokens.entry)
        .read(Field::StateEntry, tokens.state_entry)
        .read(Field::Live, tokens.live)
        .read(Field::Leading, tokens.leading)
        .read(Field::Trailing, tokens.trailing)
        .write(Field::Query, &mut query)
        .write(Field::IndexQuery, &mut index_query)
        .write(Field::Key, &mut key)
        .write(Field::Value, &mut value)
        .write(Field::IndexKeys, &mut index.blocks)
        .integer(Field::IndexStride, layout.index_stride)
        .integer(Field::GroupsPerBlock, layout.groups_per_block)
        .read(Field::IndexTables, &index.tables)
        .integer(Field::IndexWidth, layout.index_width)
        .bound_mut(Field::IndexWritten, &mut index.written)
        .read(Field::Slots, slots)
        .write(Field::RingKeys, &mut ring_keys.arena)
        .write(Field::RingPositions, &mut ring_positions.arena)
        .read(Field::RingKeyPages, &ring_keys.pages)
        .read(Field::RingPositionPages, &ring_positions.pages)
        .bound(Field::TokenKeyPages, &ring_keys.token_pages)
        .bound(Field::TokenPositionPages, &ring_positions.token_pages)
        .integer(Field::Capacity, cache.capacity)
        .integer(Field::Lanes, lanes)
        .integer(Field::Axes, cache.axes)
        // A BF16 cache takes the step's rows from this stage, at the lent slots; an E4M3 cache
        // from the runtime's write below, which keeps its block scales.
        .integer(Field::KvDtype, layout.kv_code())
        .write(Field::KvKeys, &mut keys.blocks)
        .write(Field::KvValues, &mut values.blocks)
        .integer(Field::KvStride, layout.kv_stride)
        .integer(Field::Page, layout.page)
        .bound_mut(Field::KeyWritten, &mut keys.written)
        .bound_mut(Field::ValueWritten, &mut values.written);
    if ring_keys.token_pages.is_bound()
        && let Some(override_col) = ring_override
    {
        prepare = prepare.read(Field::RingOverride, override_col);
    }
    prepare.run(&rt.module)?;
    drop((keys, values, ring_keys, ring_positions));

    if layout.encoded {
        let unbound = Tensor::unbound();
        let (lengths, offsets, queries, write_slots) = match &cache.overrides {
            Some(ov) => (ov.lengths, ov.offsets, ov.queries, ov.slots),
            None => (&unbound, &unbound, &unbound, &unbound),
        };
        call::<KvWrite>(KvWriteArgs {
            key: &key.narrow(0, 0, at.tokens)?,
            value: &value.narrow(0, 0, at.tokens)?,
            past: cache.kv_past,
            present: cache.kv_present,
            layer: cache.layer,
            lengths,
            offsets,
            queries,
            slots: write_slots,
        })?;
    }
    Ok((projected, query, index_query, index))
}

/// Runs `Stage::Attend`: index scoring, top-k selection (histogram, radix, or partition), sparse
/// attention over the KV pages, and head gating.
fn launch_attend(
    rt: &mut LayerRuntime,
    (projected, query, index_query): (&Tensor, &Tensor, &Tensor),
    tokens: &StepTokens<'_>,
    cache: &mut CacheContext<'_>,
    index: &Pages,
    layout: CacheLayout,
) -> Result<Tensor> {
    let at = rt.at;
    let keys = context::pages(cache.kv_present, cache.layer, KEYS)?;
    let values = context::pages(cache.kv_present, cache.layer, VALUES)?;
    let columns = layout.columns();
    let mut scores = Tensor::temporary(&[at.rows, columns], DType::F32);

    // Plan sharding, selection mode, radix parts, and attention splits once here and pass them
    // explicitly to CUDA (`sparse_layer.cu` validates and dispatches without recomputing rules).
    let ranks = rt.shape.ranks;
    let shard_attend = ((at.rows >= 8 * ranks && at.rows.is_multiple_of(4 * ranks))
        || (at.rows >= 2 * ranks && at.rows.is_multiple_of(ranks) && columns > HISTOGRAM_COLUMNS))
        && columns <= RADIX_WIDE_COLUMNS
        && at.multiprocessors >= at.rows / ranks;
    let select_chunk = if shard_attend {
        at.rows / ranks
    } else {
        at.rows
    };
    let select_mode = if columns <= HISTOGRAM_COLUMNS {
        SELECT_HISTOGRAM
    } else if (columns <= RADIX_WIDE_COLUMNS && (shard_attend || at.rows <= 64))
        || (at.rows <= FOUR && columns <= RADIX_COLUMNS)
    {
        SELECT_RADIX
    } else {
        SELECT_PARTITION
    };
    let top_width = columns.div_ceil(4096) * 512;
    let (mut top_scores, mut top_indices) = match select_mode == SELECT_PARTITION {
        true => (
            Tensor::temporary(&[2, at.rows, top_width], DType::F32),
            Tensor::temporary(&[2, at.rows, top_width], DType::I32),
        ),
        false => (Tensor::unbound(), Tensor::unbound()),
    };
    // The radix selector's exchange (`radix::row_words` in `select.cuh`): for each of a token's
    // `parts` blocks, two 4096-bin histograms (its passes alternate between them) and two counts.
    let parts = match select_mode == SELECT_RADIX {
        true => radix_parts(columns, select_chunk, at.multiprocessors),
        false => 0,
    };
    let mut select_scratch = match select_mode == SELECT_RADIX {
        true => Tensor::temporary(&[select_chunk * parts * (2 * 4096 + 2)], DType::U32),
        false => Tensor::unbound(),
    };
    let mut chosen = Tensor::temporary(&[at.rows, SELECTION], DType::I32);
    let splits = splits_of(at.rows, at.multiprocessors);
    let mut partial = Tensor::temporary(&[at.rows, rt.shape.heads, splits, HEAD], DType::F32);
    let mut lse = Tensor::temporary(&[at.rows, rt.shape.heads, splits], DType::F32);
    let mut attended = Tensor::temporary(&[at.rows, rt.shape.heads * HEAD], DType::Bf16);

    let attend_launch = Launch::new(Stage::Attend)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::Projected, projected)
        .read(Field::Position, tokens.position)
        .read(Field::Entry, tokens.entry)
        .read(Field::Live, tokens.live)
        .read(Field::Leading, tokens.leading)
        .read(Field::Trailing, tokens.trailing)
        .read(Field::IndexQuery, index_query)
        .read(Field::IndexKeys, &index.blocks)
        .integer(Field::IndexStride, layout.index_stride)
        .integer(Field::GroupsPerBlock, layout.groups_per_block)
        .read(Field::IndexTables, &index.tables)
        .integer(Field::IndexWidth, layout.index_width)
        .read(Field::Query, query)
        .write(Field::Scores, &mut scores)
        .integer(Field::Columns, columns)
        .bound_mut(Field::TopScores, &mut top_scores)
        .bound_mut(Field::TopIndices, &mut top_indices)
        .integer(Field::TopWidth, top_width)
        .write(Field::Chosen, &mut chosen)
        .bound_mut(Field::SelectScratch, &mut select_scratch)
        .integer(Field::SelectMode, select_mode)
        .integer(Field::ShardAttend, usize::from(shard_attend))
        .integer(Field::RadixParts, parts)
        .integer(Field::AttentionSplits, splits)
        .read(Field::KvKeys, &keys.blocks)
        .read(Field::KvValues, &values.blocks)
        .bound(Field::KeyScales, &keys.scales)
        .bound(Field::ValueScales, &values.scales)
        .integer(Field::KvStride, layout.kv_stride)
        .integer(Field::Page, layout.page)
        .read(Field::KvTables, &keys.tables)
        .integer(Field::KvWidth, layout.kv_width)
        .integer(Field::KvDtype, layout.kv_code())
        // The blocks both tensor maps cover: each field's view runs from its own offset to the
        // arena's end, so the values' view holds fewer whole blocks than the keys'.
        .integer(
            Field::KvBlocks,
            keys.blocks.shape()[0].min(values.blocks.shape()[0]),
        )
        .write(Field::Partial, &mut partial)
        .write(Field::Lse, &mut lse)
        .write(Field::Attended, &mut attended);
    if shard_attend {
        attend_launch
            .symmetric(&mut rt.buffer)
            .run_along(rt.axis, &rt.module)?;
    } else {
        attend_launch.run(&rt.module)?;
    }
    Ok(attended)
}

/// Runs `Stage::Output`: output projection and Lamport all-reduce across the tensor-parallel axis.
fn launch_output(
    operator: &str,
    rt: &mut LayerRuntime,
    attended: &Tensor,
    weights: &AttentionWeights<'_>,
) -> Result<Tensor> {
    let at = rt.at;
    let mut output = Tensor::temporary(&[at.rows, SPARSE_HIDDEN], DType::Bf16);
    let weight_field = match at.rows {
        FOUR => (Field::OTiles, weights.o_proj_tiles),
        5..=MAX_ROWS => (Field::ReduceInput, weights.o_proj),
        _ => {
            return Err(Error::new(format!(
                "{operator}: unexpected row count {} (expected 4..={MAX_ROWS})",
                at.rows
            )));
        }
    };
    Launch::new(Stage::Output)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::Attended, attended)
        .read(weight_field.0, weight_field.1)
        .write(Field::ReduceOutput, &mut output)
        .symmetric(&mut rt.buffer)
        .run_along(rt.axis, &rt.module)?;
    Ok(output)
}

/// Runs the attention hyper-connection, QKV projection + preparation, indexed sparse attention,
/// and output projection + all-reduce shared by [`NativeSparseLayer`] and
/// [`NativeSparseLayerAttention`].
fn run_attention(
    operator: &'static str,
    axis_id: usize,
    streams: StreamState<'_>,
    attention_hyper: HyperWeights<'_>,
    weights: AttentionWeights<'_>,
    tokens: StepTokens<'_>,
    mut cache: CacheContext<'_>,
) -> Result<(Hyper, Tensor, LayerRuntime)> {
    let (multiprocessors, axis, shape, buffer) = reserve_axis_runtime(operator, axis_id, &weights)?;
    let (token_count, pending) = streams.validate(operator)?;
    tokens.validate(operator, token_count)?;
    if let Some(overrides) = &cache.overrides {
        overrides.validate(operator, token_count)?;
    }
    let lanes = cache.axes.max(1).next_power_of_two();
    if cache.capacity == 0 || cache.capacity > 8 || cache.capacity * lanes > 32 || cache.axes == 0 {
        return Err(Error::new(format!(
            "{operator}: a ring of {} rows of {} coordinate axes",
            cache.capacity, cache.axes
        )));
    }
    let mut rt = LayerRuntime {
        at: Extents {
            rows: rows_of(token_count),
            tokens: token_count,
            multiprocessors,
        },
        axis,
        shape,
        module: module_of(shape)?,
        buffer,
    };
    let opened = open_cache(operator, &mut cache)?;
    let layout = opened.layout;

    // The attention block's hyper-connection: `combine_norm_vector_kernel` handles `row >= tokens`
    // by zeroing the padded output rows without reading past `tokens`, so `hidden`, `block_output`,
    // and `logits` need no upfront zero-padding copies.
    let attention = run_hyper(&rt.module, rt.at, streams.hidden, pending, attention_hyper)?;

    let (projected, query, index_query, index) = project_and_prepare(
        &rt,
        &attention.mixed,
        &weights,
        &tokens,
        &mut cache,
        opened,
        lanes,
    )?;
    let attended = launch_attend(
        &mut rt,
        (&projected, &query, &index_query),
        &tokens,
        &mut cache,
        &index,
        layout,
    )?;
    drop((query, index_query, index));

    let output = launch_output(operator, &mut rt, &attended, &weights)?;
    drop((attended, projected));

    Ok((attention, output, rt))
}

/// Runs the routed NVFP4 experts (`Stage::Experts`) and fused shared-expert down projection +
/// Lamport all-reduce (`Stage::Combine`).
fn run_experts_and_combine(
    rt: &mut LayerRuntime,
    moe_input: &Tensor,
    experts: &ExpertWeights<'_>,
) -> Result<Tensor> {
    if experts.shared_down.shape() != [SPARSE_HIDDEN, rt.shape.columns] {
        return Err(Error::new(format!(
            "sparse_layer: the shared expert's down projection is {:?}, [{SPARSE_HIDDEN}, {}] \
             expected at {} ranks",
            experts.shared_down.shape(),
            rt.shape.columns,
            rt.shape.ranks
        )));
    }
    let at = rt.at;
    let routes = at.rows * TOP;
    let groups = routes.min(EXPERTS);
    let fuse_router = matches!(at.rows, FOUR | 32);
    let mut router = match fuse_router {
        true => Tensor::temporary(&[at.rows, rt.shape.gate_rows()], DType::F32),
        false => product(moe_input, experts.gate, DType::F32)?,
    };
    let mut counts = Tensor::temporary(&[EXPERTS + 1], DType::I32);
    let mut active = Tensor::temporary(&[EXPERTS], DType::I32);
    let mut route_rows = Tensor::temporary(&[EXPERTS * at.rows], DType::I32);
    let mut route_slots = Tensor::temporary(&[EXPERTS * at.rows], DType::I32);
    let mut slot_experts = Tensor::temporary(&[routes], DType::I32);
    let mut slot_indices = Tensor::temporary(&[routes], DType::I32);
    let mut route_weights = Tensor::temporary(&[routes], DType::F32);
    let mut route_scales = Tensor::temporary(&[routes], DType::F32);
    let mut shared_mid = Tensor::temporary(&[at.rows, rt.shape.columns], DType::Bf16);
    let mut quantized = Tensor::temporary(&[at.rows, SPARSE_HIDDEN / 2], DType::U8);
    let mut quantized_scales = Tensor::temporary(&[at.rows, SPARSE_HIDDEN / 16], DType::U8);
    // The four-row first product's two K halves of an expert's segment rows (`fp4.h`).
    let expert_rows = 128 * expert_segments(rt.shape);
    let mut expert_partials = match at.rows {
        FOUR => Tensor::temporary(&[groups * 2 * at.rows * expert_rows], DType::F32),
        _ => Tensor::unbound(),
    };
    let mut routed = Tensor::temporary(&[routes, SPARSE_HIDDEN], DType::F32);
    Launch::new(Stage::Experts)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::BlockInput, moe_input)
        .read(Field::GateTiles, experts.gate_tiles)
        .integer(Field::FuseRouter, usize::from(fuse_router))
        .write(Field::Logits, &mut router)
        .write(Field::Counts, &mut counts)
        .write(Field::Active, &mut active)
        .write(Field::RouteRows, &mut route_rows)
        .write(Field::RouteSlots, &mut route_slots)
        .write(Field::SlotExperts, &mut slot_experts)
        .write(Field::SlotIndices, &mut slot_indices)
        .write(Field::RouteWeights, &mut route_weights)
        .write(Field::RouteScales, &mut route_scales)
        .write(Field::SharedMid, &mut shared_mid)
        .write(Field::Quantized, &mut quantized)
        .write(Field::QuantizedScales, &mut quantized_scales)
        .read(Field::FirstTiles, experts.first_tiles)
        .read(Field::FirstStream, experts.first_stream)
        .read(Field::SecondTiles, experts.second_tiles)
        .read(Field::FirstScales, experts.first_scales)
        .read(Field::SecondScales, experts.second_scales)
        .bound_mut(Field::ExpertPartials, &mut expert_partials)
        .write(Field::Routed, &mut routed)
        .run(&rt.module)?;
    drop((quantized, quantized_scales, expert_partials));
    drop((counts, active, route_rows, route_slots, slot_indices));

    // Fuse `shared_down` directly into `Stage::Combine` for all step sizes (`rows <= 256`),
    // avoiding the separate non-PDL `shared_down` GEMM and `[rows, 2560]` F32 buffer.
    let mut combined = Tensor::temporary(&[at.rows, SPARSE_HIDDEN], DType::Bf16);
    Launch::new(Stage::Combine)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::SharedMid, &shared_mid)
        .read(Field::SharedDown, experts.shared_down)
        .read(Field::Routed, &routed)
        .read(Field::RouteWeights, &route_weights)
        .read(Field::RouteScales, &route_scales)
        .read(Field::Logits, &router)
        .read(Field::SlotExperts, &slot_experts)
        .read(Field::SecondScales, experts.second_scales)
        .write(Field::Combined, &mut combined)
        .symmetric(&mut rt.buffer)
        .run_along(rt.axis, &rt.module)?;
    Ok(combined)
}

/// The sparse layer's kernel.
pub(super) struct NativeSparseLayer;

impl Kernel<SparseLayer> for NativeSparseLayer {
    fn launch(&self, a: SparseLayerArgs<'_>) -> Result<()> {
        let (attention, output, mut rt) = run_attention(
            "sparse_layer",
            a.axis,
            StreamState {
                hidden: a.hidden,
                block_output: a.block_output,
                logits: a.logits,
            },
            HyperWeights {
                norm: a.attention_norm,
                down: a.attention_down,
                up_tiles: a.attention_up_tiles,
            },
            AttentionWeights {
                projection: a.projection,
                projection_tiles: a.projection_tiles,
                q_norm: a.q_norm,
                k_norm: a.k_norm,
                index_q_norm: a.index_q_norm,
                index_k_norm: a.index_k_norm,
                o_proj: a.o_proj,
                o_proj_tiles: a.o_proj_tiles,
            },
            StepTokens {
                entry: a.entry,
                position: a.position,
                state_entry: a.state_entry,
                live: a.live,
                leading: a.leading,
                trailing: a.trailing,
                inv_freq: a.inv_freq,
            },
            CacheContext {
                layer: a.layer,
                kv_past: a.kv_past,
                kv_present: a.kv_present,
                ring: a.ring,
                capacity: a.capacity,
                axes: a.axes,
                overrides: None,
            },
        )?;
        let moe = run_hyper(
            &rt.module,
            rt.at,
            &attention.next,
            Some((&output, &attention.injection)),
            HyperWeights {
                norm: a.moe_norm,
                down: a.moe_down,
                up_tiles: a.moe_up_tiles,
            },
        )?;
        drop((attention, output));

        let combined = run_experts_and_combine(
            &mut rt,
            &moe.mixed,
            &ExpertWeights {
                gate: a.gate,
                gate_tiles: a.gate_tiles,
                first_tiles: a.first_tiles,
                first_stream: a.first_stream,
                second_tiles: a.second_tiles,
                first_scales: a.first_scales,
                second_scales: a.second_scales,
                shared_down: a.shared_down,
            },
        )?;
        let tokens = rt.at.tokens;
        *a.hidden_out = moe.next.narrow(0, 0, tokens)?;
        *a.block_out = combined.narrow(0, 0, tokens)?;
        *a.logits_out = moe.injection.narrow(0, 0, tokens)?;
        Ok(())
    }
}

/// The attention and hyper-connection stages of [`SparseLayer`] without its NVFP4 routed experts.
pub(super) struct NativeSparseLayerAttention;

impl Kernel<SparseLayerAttention> for NativeSparseLayerAttention {
    fn launch(&self, a: SparseLayerAttentionArgs<'_>) -> Result<()> {
        let (attention, output, rt) = run_attention(
            "sparse_layer_attention",
            a.axis,
            StreamState {
                hidden: a.hidden,
                block_output: a.block_output,
                logits: a.logits,
            },
            HyperWeights {
                norm: a.attention_norm,
                down: a.attention_down,
                up_tiles: a.attention_up_tiles,
            },
            AttentionWeights {
                projection: a.projection,
                projection_tiles: a.projection_tiles,
                q_norm: a.q_norm,
                k_norm: a.k_norm,
                index_q_norm: a.index_q_norm,
                index_k_norm: a.index_k_norm,
                o_proj: a.o_proj,
                o_proj_tiles: a.o_proj_tiles,
            },
            StepTokens {
                entry: a.entry,
                position: a.position,
                state_entry: a.state_entry,
                live: a.live,
                leading: a.leading,
                trailing: a.trailing,
                inv_freq: a.inv_freq,
            },
            CacheContext {
                layer: a.layer,
                kv_past: a.kv_past,
                kv_present: a.kv_present,
                ring: a.ring,
                capacity: a.capacity,
                axes: a.axes,
                overrides: Some(StepOverrides {
                    lengths: a.lengths,
                    offsets: a.offsets,
                    queries: a.queries,
                    slots: a.slots,
                    ring_override: a.ring_override,
                }),
            },
        )?;
        let moe = run_hyper(
            &rt.module,
            rt.at,
            &attention.next,
            Some((&output, &attention.injection)),
            HyperWeights {
                norm: a.moe_norm,
                down: a.moe_down,
                up_tiles: a.moe_up_tiles,
            },
        )?;
        let tokens = rt.at.tokens;
        *a.hidden_out = moe.next.narrow(0, 0, tokens)?;
        *a.moe_input = moe.mixed.narrow(0, 0, tokens)?;
        *a.logits_out = moe.injection.narrow(0, 0, tokens)?;
        Ok(())
    }
}
