//! Attention over the tokens an indexer selects: the index scores and the attention itself.
//!
//! A sparse attention layer keeps, beside each page of keys and values, one compressed **index
//! key** per `ratio` consecutive tokens. A query row scores the index keys of its request with a
//! few index heads, keeps the best groups, and attends only the tokens of those groups and of its
//! own unfinished group:
//!
//! ```text
//! index_scores        s[t, g] = Σ_h relu(q[t, h] · key[g])        g < visible[t], −inf otherwise
//! indexed_attention   o[t, i] = Σ_n softmax_n(q[t, i] · k[n, i / group] · scale) · v[n, i / group]
//!                                                                  n ∈ selection[t], n ≥ 0
//! ```
//!
//! Both read a request's pages through the page table the paged attention reads
//! ([`super`]): `rows[t]` names the table row of token `t`, group `g` of a request is row
//! `g mod groups` of index-key page `table[rows[t], g / groups]`, and token `n` is row
//! `n mod page` of key and value page `table[rows[t], n / page]`. Neither checks a table entry:
//! the invariant is the table's producer's, as it is for paged attention.
//!
//! The index keys are selected between, so the scores are ranked and never rounded: FP32. The
//! attention computes its scores, its softmax and its sum in FP32; with caches of a 16-bit type
//! each probability is rounded into that type before it multiplies its value, as the reference
//! casts them (`qsa.py:141-253`), and the output rounds once.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `index_scores`.
#[derive(Clone, crate::Args)]
pub struct IndexScoresArgs {
    /// `[tokens, heads, width]`, contiguous: the index queries.
    pub query: Operand,
    /// `[pages, groups, width]`, contiguous: the index keys of one layer.
    pub keys: Operand,
    /// `[rows, max_pages]` u32: each row's pages.
    pub page_table: Operand,
    /// `[tokens]` u32: each token's row of the page table.
    pub rows: Operand,
    /// `[tokens]` u32: the groups each token scores, the leading ones of its request.
    pub visible: Operand,
    /// `[tokens, max_pages · groups]` FP32, contiguous: receives the scores, `−inf` from a
    /// token's visible count on.
    #[written]
    pub out: Operand,
}

/// The scores of the index keys a query row may select among: the products and the sum over the
/// heads are FP32.
pub struct IndexScores;

impl Operator for IndexScores {
    const NAME: &'static str = proto::module::operator::INDEX_SCORES;

    type Args<'a> = IndexScoresArgs;
}

/// The arguments of `indexed_attention`.
#[derive(Clone, crate::Args)]
pub struct IndexedAttentionArgs {
    /// `[tokens, heads, head_dim]`, contiguous: the queries.
    pub query: Operand,
    /// `[pages, page, kv_heads, head_dim]`, contiguous: the cached keys of one layer; each
    /// key/value head serves `heads / kv_heads` consecutive query heads.
    pub key: Operand,
    /// `[pages, page, kv_heads, head_dim]`, contiguous: the cached values of the layer.
    pub value: Operand,
    /// `[rows, max_pages]` u32: each row's pages.
    pub page_table: Operand,
    /// `[tokens]` u32: each token's row of the page table.
    pub rows: Operand,
    /// `[tokens, columns]` i32, contiguous: the positions each token attends, in its request's
    /// token order; a negative entry names no token.
    pub selection: Operand,
    /// `[tokens, heads, head_dim]`, contiguous: receives the attended values.
    #[written]
    pub out: Operand,
    /// The scale the scores are multiplied by.
    pub scale: f32,
}

/// Paged attention over the tokens each query row's selection names.
///
/// A query whose selection names no token receives zeros.
pub struct IndexedAttention;

impl Operator for IndexedAttention {
    const NAME: &'static str = proto::module::operator::INDEXED_ATTENTION;

    type Args<'a> = IndexedAttentionArgs;
}
