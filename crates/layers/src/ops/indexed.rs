//! Indexed attention, ring cache, token history, top-k, and scatter operators.

use uniserve::kernel::{Arg, Op, listed};
use uniserve::tensor::Tensor;

/// Writes a step's `key` and `value` into layer `layer` of the appended context.
pub struct KvWrite;

pub struct KvWriteArgs<'a> {
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<KvWriteArgs<'a>> {
        let [key, value, past, present, layer] = listed(Self::NAME, arguments)?;
        Ok(KvWriteArgs {
            key: key.read()?,
            value: value.read()?,
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
        })
    }
}

/// Index keys of layer `layer` of the appended context.
pub struct IndexKeys;

pub struct IndexKeysArgs<'a> {
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub width: usize,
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<IndexKeysArgs<'a>> {
        let [past, present, layer, width, ratio, keys, tables, slots] =
            listed(Self::NAME, arguments)?;
        Ok(IndexKeysArgs {
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            width: width.integer()?,
            ratio: ratio.integer()?,
            keys: keys.output()?,
            tables: tables.output()?,
            slots: slots.output()?,
        })
    }
}

/// Index key scores over visible groups.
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
            Arg::Integer(arguments.layer),
            Arg::Read(arguments.entry),
            Arg::Read(arguments.visible),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<IndexScoresArgs<'a>> {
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

/// Attention of each query token over the selected positions.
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
            Arg::Integer(arguments.layer),
            Arg::Read(arguments.entry),
            Arg::Read(arguments.selection),
            Arg::Float(arguments.scale),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<IndexedAttentionArgs<'a>> {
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

/// Ring buffer of recent raw index keys and positions for layer `layer`.
pub struct Ring;

pub struct RingArgs<'a> {
    pub past: &'a Tensor,
    pub present: &'a mut Tensor,
    pub layer: usize,
    pub capacity: usize,
    pub group: usize,
    pub width: usize,
    pub dtype: usize,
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<RingArgs<'a>> {
        let [
            past,
            present,
            layer,
            capacity,
            group,
            width,
            dtype,
            axes,
            keys,
            positions,
        ] = listed(Self::NAME, arguments)?;
        Ok(RingArgs {
            past: past.read()?,
            present: present.write()?,
            layer: layer.integer()?,
            capacity: capacity.integer()?,
            group: group.integer()?,
            width: width.integer()?,
            dtype: dtype.integer()?,
            axes: axes.integer()?,
            keys: keys.output()?,
            positions: positions.output()?,
        })
    }
}

/// `width` token ids before each attention entry's first token, `[entries, width]` U32.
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<TokenHistoryArgs<'a>> {
        let [width, fill, out] = listed(Self::NAME, arguments)?;
        Ok(TokenHistoryArgs {
            width: width.integer()?,
            fill: fill.integer()?,
            out: out.output()?,
        })
    }
}

/// Each row's `k` largest values and column indices.
pub struct TopK;

pub struct TopKArgs<'a> {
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<TopKArgs<'a>> {
        let [scores, k, values, ids] = listed(Self::NAME, arguments)?;
        Ok(TopKArgs {
            scores: scores.read()?,
            k: k.integer()?,
            values: values.output()?,
            ids: ids.output()?,
        })
    }
}

/// Writes `source[i]` into `into[at[i]]` for non-negative `at[i]` in place.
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<IndexPutArgs<'a>> {
        let [into, at, source] = listed(Self::NAME, arguments)?;
        Ok(IndexPutArgs {
            into: into.write()?,
            at: at.read()?,
            source: source.read()?,
        })
    }
}
