//! The operators of attention over the tokens an indexer selects: the keys and values written
//! to an appended context apart from the attention that reads them, the index keys a layer
//! keeps beside them on the same pages, the ring of recent raw index keys an overwritten context
//! keeps, the scores of the index keys and the attention over the selected tokens, and the
//! token ids before each of a step's entries that an n-gram embedding reads.
//!
//! ```text
//! kv_write(key, value)                 the step's keys and values at their positions
//! keys, tables, slots = index_keys()   the layer's index keys, `[pages, groups, width]`
//! keys, positions = ring()             the layer's ring, `[slots, capacity, ·]`
//! scores = index_scores(q, entry, visible)          Σ_h relu(q_h · key) per visible group
//! out = indexed_attention(q, entry, selection)      softmax attention over the selection
//! ```
//!
//! The base lays out what these calls state: an appended context whose attention layers write
//! index keys holds `width` elements per `ratio` positions of every layer beside the keys and
//! values; an overwritten context a ring is a state of `capacity` rows of a request's most
//! recent raw keys and their rotary coordinates, written at `position mod capacity`, whose
//! snapshots keep whole groups of `group` rows.

use super::core::Op;
use crate::ops::device::Arg;
use crate::tensor::Tensor;

/// Writes a step's `key` and `value`, `[tokens, kv_heads, head_dim]`, into layer `layer` of the
/// appended context at the step's positions.
pub struct KvWrite;

pub struct KvWriteArgs<'a> {
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    /// The context's halves: what earlier steps wrote and what this step writes.
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    /// Which of the context's layers these keys and values are.
    pub layer: usize,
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
            Arg::Integer(arguments.layer),
        ]
    }
}

/// The index keys of layer `layer` of the appended context, one key of `width` elements for
/// every `ratio` positions of a page, with what addresses them in a step: `keys`, `[pages,
/// page_tokens / ratio, width]` in the activations' type, written in place; `tables`, `[entries,
/// pages_per_entry]` U32, each attention entry's pages in order; `slots`, `[tokens]` I32, the
/// cache position each token's key and value are written at, negative for a token that writes
/// none.
pub struct IndexKeys;

pub struct IndexKeysArgs<'a> {
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    /// Elements of one index key.
    pub width: usize,
    /// Positions one index key stands for.
    pub ratio: usize,
    pub keys: &'a mut Tensor,
    pub tables: &'a mut Tensor,
    pub slots: &'a mut Tensor,
}

impl Op for IndexKeys {
    const NAME: &'static str = "index_keys";
    type Args<'a> = IndexKeysArgs<'a>;

    fn arguments<'a>(arguments: &'a mut IndexKeysArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::Integer(arguments.layer),
            Arg::Integer(arguments.width),
            Arg::Integer(arguments.ratio),
            Arg::Output(arguments.keys),
            Arg::Output(arguments.tables),
            Arg::Output(arguments.slots),
        ]
    }
}

/// For each query token, the scores of the index keys of the groups its entry completed before
/// it: `out[t, g] = Σ_h relu(query[t, h] · keys[entry[t], g])` for the `visible[t]` first groups,
/// `−∞` past them, `[tokens, groups]` FP32 over the widest entry's groups.
pub struct IndexScores;

pub struct IndexScoresArgs<'a> {
    /// `[tokens, heads, width]`.
    pub query: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    /// `[tokens]` U32: the attention entry each token is of.
    pub entry: &'a Tensor,
    /// `[tokens]` U32: the groups complete before each token.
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
            Arg::Integer(arguments.layer),
            Arg::Read(arguments.entry),
            Arg::Read(arguments.visible),
            Arg::Output(arguments.out),
        ]
    }
}

/// Attention of each query token over the positions `selection` names of its entry's keys and
/// values in layer `layer`: `out = Σ_{n ∈ sel} softmax(q · k_n · scale) · v_n`, `−1` entries of
/// the selection naming none, `[tokens, heads, head_dim]` in the query's type.
pub struct IndexedAttention;

pub struct IndexedAttentionArgs<'a> {
    /// `[tokens, heads, head_dim]`.
    pub query: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    /// `[tokens]` U32: the attention entry each token is of.
    pub entry: &'a Tensor,
    /// `[tokens, width]` I32: the positions each token attends.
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
            Arg::Integer(arguments.layer),
            Arg::Read(arguments.entry),
            Arg::Read(arguments.selection),
            Arg::Float(arguments.scale),
            Arg::Output(arguments.out),
        ]
    }
}

/// The ring of layer `layer` of an overwritten context: `keys`, the most recent raw index keys of
/// each request at `position mod capacity`, in the element type `dtype`, and `positions`, the
/// rotary coordinates of each as I32 rows of the axes padded to a power of two. Both are lent over
/// the base's frames, `[frames, rows a frame holds, row]`: the ring of a request whose block is
/// `b`, the context's past half, starts at row `b · rows a frame holds` of the flattened rows.
/// Both are written in place.
pub struct Ring;

pub struct RingArgs<'a> {
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    /// Rows a request's ring keeps.
    pub capacity: usize,
    /// Rows of one group of the ring.
    pub group: usize,
    /// Elements of one raw key.
    pub width: usize,
    /// The keys' element type's boundary code ([`crate::abi::dtype_code`]).
    pub dtype: usize,
    /// Rotary coordinates of a position.
    pub axes: usize,
    pub keys: &'a mut Tensor,
    pub positions: &'a mut Tensor,
}

impl Op for Ring {
    const NAME: &'static str = "ring";
    type Args<'a> = RingArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RingArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.past),
            Arg::Write(arguments.present),
            Arg::Integer(arguments.layer),
            Arg::Integer(arguments.capacity),
            Arg::Integer(arguments.group),
            Arg::Integer(arguments.width),
            Arg::Integer(arguments.dtype),
            Arg::Integer(arguments.axes),
            Arg::Output(arguments.keys),
            Arg::Output(arguments.positions),
        ]
    }
}

/// The `width` token ids before each attention entry's first token, oldest first, `[entries,
/// width]` U32: the request's own ids, and `fill` before its first token. A model that calls it
/// is lent its requests' ids at every step.
pub struct TokenHistory;

pub struct TokenHistoryArgs<'a> {
    pub width: usize,
    pub fill: usize,
    pub out: &'a mut Tensor,
}

impl Op for TokenHistory {
    const NAME: &'static str = "token_history";
    type Args<'a> = TokenHistoryArgs<'a>;

    fn arguments<'a>(arguments: &'a mut TokenHistoryArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Integer(arguments.width),
            Arg::Integer(arguments.fill),
            Arg::Output(arguments.out),
        ]
    }
}

/// Each row's `k` largest values and their columns, largest first: `values`, `[rows, k]` in the
/// scores' type, and `ids`, `[rows, k]` U32.
pub struct TopK;

pub struct TopKArgs<'a> {
    /// `[rows, columns]`.
    pub scores: &'a Tensor,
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
            Arg::Integer(arguments.k),
            Arg::Output(arguments.values),
            Arg::Output(arguments.ids),
        ]
    }
}

/// Writes entry `i` of `source` over entry `at[i]` of `into` along the first axis, in place, for
/// every `at[i]` that is not negative (PyTorch's `index_put_`): `into` `[n, columns]`, `at`
/// `[count]` I32, `source` `[count, columns]`.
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
}
