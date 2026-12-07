//! Indexed attention, KV write, token history, top-k, and scatter operators.
//!
//! An attention layer keeps its keys and values in fields of an appended context, which the
//! model declares by the names here ([`KEYS`], [`VALUES`], [`INDEX_KEYS`]) and the kernels lend
//! by them (`hlse::context::pages`).

use hlse::kernel::{Arg, Op, listed};
use hlse::tensor::Tensor;

/// The field of an attention layer's appended context that keeps each position's keys,
/// `[kv_heads, head_dim]`.
pub const KEYS: &str = "key";

/// The field of an attention layer's appended context that keeps each position's values,
/// `[kv_heads, head_dim]`.
pub const VALUES: &str = "value";

/// The field of an indexed attention layer's appended context that keeps one index key,
/// `[width]`, for every group of positions an indexer compresses.
pub const INDEX_KEYS: &str = "index_keys";

/// Writes a step's `key` and `value` into the [`KEYS`] and [`VALUES`] of layer `layer` of the
/// appended context whose present half is `present`, at the slots the step's tokens write.
///
/// A caller that writes other positions than the step's own (a drafter's chained pass, one token
/// a row past what the step commits) states each token's `slots` with the coordinates that place
/// it (`lengths`, `offsets`, `queries`, as [`PagedAttentionArgs`](crate::ops::PagedAttentionArgs)
/// takes them); the base writes a stated slot only where it is the token's own position in a block
/// the step may write. Unbound, each is the step's own.
pub struct KvWrite;

pub struct KvWriteArgs<'a> {
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    /// `[rows]` U32: the positions each row holds once the token is written, or unbound.
    pub lengths: &'a Tensor,
    /// `[rows + 1]` U32: where each row's tokens begin, or unbound.
    pub offsets: &'a Tensor,
    /// `[rows]` U32: the tokens each row writes, or unbound.
    pub queries: &'a Tensor,
    /// `[tokens]` I64: the slot each token writes, `-1` for none, or unbound.
    pub slots: &'a Tensor,
}

impl Op for KvWrite {
    const NAME: &'static str = "kv_write";
    type Args<'a> = KvWriteArgs<'a>;

    fn arguments<'a>(arguments: &'a mut KvWriteArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.key),
            Arg::Read(arguments.value),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::read_bound(arguments.lengths),
            Arg::read_bound(arguments.offsets),
            Arg::read_bound(arguments.queries),
            Arg::read_bound(arguments.slots),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<KvWriteArgs<'a>> {
        let [
            key,
            value,
            past,
            present,
            layer,
            lengths,
            offsets,
            queries,
            slots,
        ] = listed(Self::NAME, arguments)?;
        Ok(KvWriteArgs {
            key: key.read()?,
            value: value.read()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            lengths: lengths.bound()?,
            offsets: offsets.bound()?,
            queries: queries.bound()?,
            slots: slots.bound()?,
        })
    }
}

/// Index key scores of each token over the groups of its row it sees, read from the layer's
/// [`INDEX_KEYS`].
pub struct IndexScores;

pub struct IndexScoresArgs<'a> {
    pub query: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub entry: &'a Tensor,
    pub visible: &'a Tensor,
    pub out: &'a mut Tensor,
}

impl Op for IndexScores {
    const NAME: &'static str = "index_scores";
    type Args<'a> = IndexScoresArgs<'a>;

    fn arguments<'a>(arguments: &'a mut IndexScoresArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.query),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::Read(arguments.entry),
            Arg::Read(arguments.visible),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<IndexScoresArgs<'a>> {
        let [query, past, present, layer, entry, visible, out] = listed(Self::NAME, arguments)?;
        Ok(IndexScoresArgs {
            query: query.read()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            entry: entry.read()?,
            visible: visible.read()?,
            out: out.output()?,
        })
    }
}

/// Attention of each query token over the positions it selects, read from the layer's [`KEYS`]
/// and [`VALUES`].
pub struct IndexedAttention;

pub struct IndexedAttentionArgs<'a> {
    pub query: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub entry: &'a Tensor,
    pub selection: &'a Tensor,
    pub scale: f32,
    pub out: &'a mut Tensor,
}

impl Op for IndexedAttention {
    const NAME: &'static str = "indexed_attention";
    type Args<'a> = IndexedAttentionArgs<'a>;

    fn arguments<'a>(arguments: &'a mut IndexedAttentionArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.query),
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::from(arguments.layer),
            Arg::Read(arguments.entry),
            Arg::Read(arguments.selection),
            Arg::from(arguments.scale),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<IndexedAttentionArgs<'a>> {
        let [query, past, present, layer, entry, selection, scale, out] =
            listed(Self::NAME, arguments)?;
        Ok(IndexedAttentionArgs {
            query: query.read()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            entry: entry.read()?,
            selection: selection.read()?,
            scale: scale.float()?,
            out: out.output()?,
        })
    }
}

/// The field of a layer's overwritten context that keeps a ring of a request's most recent raw
/// index keys, `[capacity, width]`, the key of position `p` at row `p mod capacity`.
pub const RING_KEYS: &str = "index_ring";

/// The field of a layer's overwritten context that keeps the ring's rotary coordinates,
/// `[capacity, lanes]` I32, a coordinate row of the rotary axes padded to a power of two of
/// lanes.
pub const RING_POSITIONS: &str = "index_ring_positions";

/// Each row's `k` largest values and their column indices, in ascending column order; among
/// values equal to the `k`-th largest, the lower columns are kept. `values` is `[rows, k]` F32
/// and `ids` `[rows, k]` I32.
///
/// A row's columns from its `lengths` entry on read as `−inf` and are not read at all, so a row
/// costs its length rather than the width of `scores`; a row of no more than `k` candidates keeps
/// its first `k` columns.
pub struct TopK;

pub struct TopKArgs<'a> {
    pub scores: &'a Tensor,
    /// `[rows]` U32: the candidate columns of each row, or unbound for every column.
    pub lengths: &'a Tensor,
    pub k: usize,
    pub values: &'a mut Tensor,
    pub ids: &'a mut Tensor,
}

impl Op for TopK {
    const NAME: &'static str = "top_k";
    type Args<'a> = TopKArgs<'a>;

    fn arguments<'a>(arguments: &'a mut TopKArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.scores),
            Arg::Read(arguments.lengths),
            Arg::from(arguments.k),
            Arg::Output(arguments.values),
            Arg::Output(arguments.ids),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<TopKArgs<'a>> {
        let [scores, lengths, k, values, ids] = listed(Self::NAME, arguments)?;
        Ok(TopKArgs {
            scores: scores.read()?,
            lengths: lengths.read()?,
            k: k.integer()?,
            values: values.output()?,
            ids: ids.output()?,
        })
    }
}

/// Writes `source[i]` into row `at[i]` (`I64`) of `into` for non-negative `at[i]`, in place.
///
/// `source` is `[count, columns]`, `at` is `[count]` I64. `into` is `[rows, columns]` or `[outer, inner, columns]`, its
/// last axis contiguous and its leading axes at any strides: row `r` of a three-axis `into` is
/// `into[r / inner, r % inner]`. A field of an appended context is such a view of the device
/// arena (`hlse::context::Pages::blocks`): its blocks lie at the stride of their alignment
/// beside the layer's other fields, so its rows flatten to no single stride.
pub struct IndexPut;

pub struct IndexPutArgs<'a> {
    pub into: &'a mut Tensor,
    pub at: &'a Tensor,
    pub source: &'a Tensor,
}

impl Op for IndexPut {
    const NAME: &'static str = "index_put";
    type Args<'a> = IndexPutArgs<'a>;

    fn arguments<'a>(arguments: &'a mut IndexPutArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Write(arguments.into),
            Arg::Read(arguments.at),
            Arg::Read(arguments.source),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> hlse::Result<IndexPutArgs<'a>> {
        let [into, at, source] = listed(Self::NAME, arguments)?;
        Ok(IndexPutArgs {
            into: into.write()?,
            at: at.read()?,
            source: source.read()?,
        })
    }
}
