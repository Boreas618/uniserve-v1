//! Video Sparse Attention: complete block-sparse attention over selected key blocks.
//!
//! A video transformer need not attend densely: every query tile keeps a small set of `tile`-row
//! key blocks, chosen per head and per query tile by a score the caller computes. This operator
//! evaluates exactly the selected blocks and nothing else, so its cost follows the selection rather
//! than the sequence length.
//!
//! ```text
//! query   [query_rows, heads, head_dim]          rows are whole tiles
//! key     [key_rows, heads, head_dim]            rows are whole blocks
//! value   [key_rows, heads, head_dim]
//! out     [query_rows, heads, head_dim]
//! indices [heads, query_tiles, selected] u32     global key-block ids
//! counts  [heads, query_tiles] u32               how many of each row are read
//! valid   [key_blocks] u32                       valid rows of each block, 0..=tile
//! lse     [heads, query_rows] f32                when the call asks for it
//! ```
//!
//! For query row `t` of head `h` inside query tile `q`, with `s_j = scale · q_t,h · k_{j,h}` over the
//! keys `j` of the blocks `indices[h, q, 0..counts[h, q]]` that are visible (a key row past its
//! block's `valid` entry is not):
//!
//! ```text
//! p_j     = exp(s_j − max_j s_j)
//! out_t,h = Σ_j p_j v_{j,h} / Σ_j p_j
//! lse_t,h = ln Σ_j exp(s_j)        (FP32, natural logarithm)
//! ```
//!
//! accumulated in FP32 and rounded once to the output dtype. A query tile that selects no visible
//! key writes zeros (and a negative-infinite `lse`), which is what a layout's unused capacity looks
//! like; the kernel reads the selection from the device, so one captured call serves any selection
//! of the same shape.
//!
//! `key` and `value` may use independent strides: a kernel addresses rows and heads through the
//! strides it is given, so a fused K/V projection that writes both into one allocation needs no
//! copy.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one block-sparse attention call.
#[derive(Clone, crate::Args)]
pub struct SparseArgs {
    /// `[query_rows, heads, head_dim]` queries; rows are whole tiles.
    pub query: Operand,
    /// `[key_rows, heads, head_dim]` keys; rows are whole blocks.
    pub key: Operand,
    /// `[key_rows, heads, head_dim]` values.
    pub value: Operand,
    /// `[heads, query_tiles, selected]` u32: the key blocks each query tile reads first.
    pub indices: Operand,
    /// `[heads, query_tiles]` u32: how many of each row's indices are read.
    pub counts: Operand,
    /// `[key_blocks]` u32: valid rows of each key block.
    pub valid: Operand,
    /// `[heads, query_rows]` f32: the softmax normalizer, when the call writes it.
    #[written]
    pub lse: Option<Operand>,
    /// `[query_rows, heads, head_dim]` output.
    #[written]
    pub out: Operand,
    /// Rows of one query tile and of one key block.
    pub block: u32,
    /// Softmax scale applied to `q · k` before the exponential.
    pub scale: f32,
}

/// Block-sparse attention over selected key blocks.
pub struct SparseAttention;

impl Operator for SparseAttention {
    const NAME: &'static str = proto::module::operator::SPARSE_ATTENTION;

    type Args<'a> = SparseArgs;
}
