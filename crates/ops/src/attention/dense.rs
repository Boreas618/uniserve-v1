//! Dense attention over packed sequences: no cache, no page table.
//!
//! The attention of everything that runs without a prefix cache: an encoder over packed rows, a
//! transformer's cross-attention onto encoded conditions, and attention in FP32. Each batch's rows
//! are a contiguous run of the packed tensors, named by the offsets the scheduler writes:
//!
//! ```text
//! query       [q_tokens, q_heads, head_dim]
//! key         [kv_tokens, kv_heads, head_dim]
//! value       [kv_tokens, kv_heads, head_dim]
//! out         [q_tokens, q_heads, head_dim]
//! cu_seq_lens_q [batch + 1] u32        row offsets of the queries of each sequence
//!
//! cu_seq_lens_k [batch + 1] u32        row offsets of the keys of each sequence
//! ```
//!
//! ## One sequence without offsets
//!
//! A call carries both offset tables or neither. Without offsets the call is one sequence: the
//! kernel attends `[0, q_tokens)` against `[0, kv_tokens)` without reading a table, a program
//! compiled for that form, so no program branches on a missing table.
//!
//! For query row `i` of sequence `b`, head `h`, with `s_j = scale · q_i,h · k_{j,h}` over the keys
//! `j` of `b` that are visible to it:
//!
//! ```text
//! p_j     = exp(s_j − max_j s_j)
//! out_i,h = Σ_j p_j v_{j,h} / Σ_j p_j
//! ```
//!
//! accumulated in FP32 and rounded once to the output dtype. Visibility is the causal mask — key
//! `j` is visible to the query at row `i` of the sequence when `j − start_k ≤ i − start_q` — plus,
//! when a history window is launched, `j − start_k ≥ i − start_q − window_left`, or the dense mask
//! when the call is not causal.
//!
//! The call's key is the element type of its queries ([`DenseAttention::key`]): an FP32 call is
//! computed by one kernel, a 16-bit one by another.

use crate::operand::Operand;
use crate::{Operator, abi};

/// The arguments of one dense attention call.
#[derive(Clone, crate::Args)]
pub struct DenseArgs {
    /// `[q_tokens, q_heads, head_dim]` queries, packed by sequence.
    pub query: Operand,
    /// `[kv_tokens, kv_heads, head_dim]` keys, packed by sequence.
    pub key: Operand,
    /// `[kv_tokens, kv_heads, head_dim]` values.
    pub value: Operand,
    /// `[batch + 1]` u32: the first query row of each sequence, then `q_tokens`.
    ///
    /// Both offsets are `None` exactly when the call is one sequence. One absent and one given is
    /// refused: they describe one sequence layout together.
    pub cu_seq_lens_q: Option<Operand>,
    /// `[batch + 1]` u32: the first key row of each sequence, then `kv_tokens`.
    pub cu_seq_lens_k: Option<Operand>,
    /// `[q_tokens, q_heads, head_dim]` output.
    #[written]
    pub out: Operand,
    /// Softmax scale applied to `q · k` before the exponential.
    pub scale: f32,
    /// Inclusive history window in keys; `-1` for none.
    pub window_left: i32,
    /// Whether the causal mask applies; a dense call attends every key of its sequence.
    pub causal: bool,
    /// The longest query sequence, when the caller knows it from the offsets it wrote.
    ///
    /// A kernel sizes its schedule by this, so a launch of many equal sequences that left it to
    /// the packed token count would ask for that many times the programs and retire the surplus
    /// empty. `None` is the bound the offsets alone give: every token in one sequence.
    pub longest: Option<u64>,
}

/// Dense attention over packed sequences.
pub struct DenseAttention;

impl Operator for DenseAttention {
    const NAME: &'static str = proto::module::operator::DENSE_ATTENTION;

    type Args<'a> = DenseArgs;

    /// The element type of the queries, such as `bf16` or `f32`.
    fn key(arguments: &DenseArgs) -> String {
        abi::name(arguments.query.dtype).to_owned()
    }
}
