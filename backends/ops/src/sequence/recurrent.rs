//! The operators of a linear-attention layer that keeps a recurrent state in a block of the cache's
//! pool per request: the short causal convolution and the gated delta rule.
//!
//! A gated delta network (Yang et al., "Gated Delta Networks", 2024) mixes
//! tokens through a depthwise causal convolution of a few taps and a matrix-valued state updated by
//! the delta rule under a scalar decay per value head:
//!
//! ```text
//! causal_conv1d      x'[t, c] = silu(Σ_j w[c, j] · x[t − (K − 1) + j, c])        j < K
//! gated_delta_rule   g = −exp(A_log) · softplus(a + dt_bias),  β = sigmoid(b)
//!                    q̂ = l2norm(q) / √d_k,  k̂ = l2norm(k)
//!                    S ← exp(g) · S;  S ← S + k̂ ⊗ β (v − k̂ᵀS);  o = q̂ᵀS
//! ```
//!
//! ## Rows, blocks and checkpoints
//!
//! Both operators read a batch the way paged attention does: `query_offsets [rows + 1]` packs each
//! row's new tokens and `seq_lens [rows]` counts every token the row has seen, so a row's new tokens
//! sit at absolute positions `seq_lens[r] − (offsets[r + 1] − offsets[r]) ..  seq_lens[r]`.
//!
//! A row's state is a **block** of the cache's pool: the operators read and write a field through
//! `state`, `[frames, frame_elements]`, a view of the pool's memory from the field's first frame,
//! in which block `b`'s field starts at element `b · frame_elements` (the **block stride**) and
//! runs over as many elements as one state of the field holds. A block id is the block's first
//! frame, so the blocks of one view never overlap. A row that starts at position zero begins from
//! a zero state; any other row continues from the state its block `blocks[r]` holds, and leaves
//! there the state after its last token. A row whose block is `u32::MAX` is padding: it reads and
//! writes no state and writes zeros into its output rows, so a captured bucket wider than its batch
//! carries finite values.
//!
//! A row also names `checkpoints[r]`, an absolute token count at which its state is kept for the
//! prefix cache: when `start < checkpoints[r] ≤ end`, the state after the token at
//! `checkpoints[r] − 1` is written into block `checkpoint_blocks[r]` of the same view, and zero
//! names no checkpoint. Which blocks a row names is the infrastructure's; neither operator knows
//! the pool's tables.
//!
//! ## Verifications
//!
//! A batch whose rows' tokens may not all stand - a speculative verification, which learns how
//! many of a row's drafted tokens it accepts only after the forward - names `token_blocks [tokens]`: the
//! block that receives the state after each token, `u32::MAX` for a token whose state is not kept.
//! The infrastructure then makes the state after the last accepted token the row's. Only the
//! recurrent form of the delta rule keeps the state after each token; the chunked form solves a
//! chunk at once and holds no state between its tokens.
//!
//! ## The two forms of the delta rule
//!
//! [`Form::Recurrent`] traverses a row's tokens one at a time, which is the decode step's shape.
//! [`Form::Chunked`] processes a row in chunks of [`DELTA_RULE_CHUNK`] tokens aligned to absolute
//! positions (the first chunk ends at the next multiple of the chunk), solving each chunk's delta
//! rule in its WY representation; a checkpoint must therefore fall on a chunk boundary. Both forms
//! keep the state and every intermediate in FP32 and round once into the output type. A call's key
//! is its form's phase, `decode` for the recurrent form and `prefill` for the chunked one, so a
//! package replaces either kernel at `gated_delta_rule/decode` or `gated_delta_rule/prefill`.

use crate::Op;
use crate::operand::Operand;

/// The batch columns a recurrent operator reads, as paged attention reads them.
#[derive(Clone)]
pub struct RowColumns {
    /// `[rows + 1]` u32: packed offsets of each row's new tokens.
    pub query_offsets: Operand,
    /// `[rows]` u32: tokens each row has seen, its new ones included.
    pub seq_lens: Operand,
    /// `[rows]` u32: each row's block, read for a row that continues and written with the state
    /// after its last token; `u32::MAX` for a padding row.
    pub blocks: Operand,
    /// `[rows]` u32: the absolute token count each row keeps a checkpoint at, zero for none.
    pub checkpoints: Operand,
    /// `[rows]` u32: the block each row's checkpoint is written into.
    pub checkpoint_blocks: Operand,
}

/// The arguments of `causal_conv1d`.
///
/// Tap `j` reads the input `(K − 1 − j) · dilation` tokens back, so a token's history, the state
/// a block holds of the convolution, is `(K − 1) · dilation` inputs of every channel, oldest first.
#[derive(Clone, ops::Args)]
pub struct CausalConv1dArgs {
    /// `[tokens, channels]`, unit-strided per channel, rows any stride apart: the projected inputs.
    pub x: Operand,
    /// `[channels, width]`, contiguous: each channel's taps, the oldest input's first.
    pub weight: Operand,
    /// `[tokens, channels]`, contiguous: receives the convolution.
    #[written]
    pub out: Operand,
    /// The batch's rows.
    pub rows: RowColumns,
    /// `[frames, frame_elements]` in `x`'s type, contiguous: the field's view of the pool (module
    /// documentation), block `b`'s history `[(K − 1) · dilation, channels]` from element
    /// `b · frame_elements`.
    #[written]
    pub state: Operand,
    /// `[tokens]` u32: the block receiving each token's history, up to and including it, in a
    /// verification; `u32::MAX` for none.
    pub token_blocks: Option<Operand>,
    /// Inputs between consecutive taps.
    pub dilation: u32,
    /// Whether the FP32 sum passes through its SiLU before it rounds; without it the sum rounds
    /// once into the output type.
    pub activation: bool,
}

/// The depthwise causal convolution of a linear-attention layer over a batch of rows that
/// continue from their blocks' last inputs. The taps and the sum are FP32 and the output rounds
/// once. A block's state is written after every read of it.
pub struct CausalConv1d;

impl Op for CausalConv1d {
    const NAME: &'static str = "causal_conv1d";

    type Args<'a> = CausalConv1dArgs;
}

/// How [`GatedDeltaRule`] traverses a row's tokens.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Form {
    /// One token at a time: the decode step's form.
    Recurrent,
    /// Chunks of [`DELTA_RULE_CHUNK`] tokens at absolute positions, each solved in its WY
    /// representation: the prompt's form.
    Chunked,
}

/// The order of the two matrix axes of a stored state.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StateAxes {
    /// `[value_heads, key_dim, value_dim]`: a key's row holds what it recalls.
    KeyValue,
    /// `[value_heads, value_dim, key_dim]`: a value's row holds its weights over the keys, the
    /// transpose of `KeyValue`.
    ValueKey,
}

/// Tokens of one chunk of [`Form::Chunked`]: the chunked form solves this many tokens at once,
/// and a state's checkpoints land on chunk ends.
pub const DELTA_RULE_CHUNK: u32 = 64;

/// The arguments of `gated_delta_rule`.
#[derive(Clone, ops::Args)]
pub struct GatedDeltaRuleArgs {
    /// `[tokens, key_heads, key_dim]`: the convolved queries, heads contiguous, rows any stride
    /// apart.
    pub query: Operand,
    /// `[tokens, key_heads, key_dim]`: the convolved keys, rows as the queries'.
    pub key: Operand,
    /// `[tokens, value_heads, value_dim]`: the convolved values, rows as the queries'.
    pub value: Operand,
    /// `[tokens, value_heads]`, unit-strided per head: the decay's input projection.
    pub a: Operand,
    /// `[tokens, value_heads]`, unit-strided per head, rows as `a`'s: the step size's projection.
    pub b: Operand,
    /// `[value_heads]`: the log of each head's decay rate.
    pub a_log: Operand,
    /// `[value_heads]`: the bias of each head's time step.
    pub dt_bias: Operand,
    /// The batch's rows.
    pub rows: RowColumns,
    /// `[frames, frame_elements]` FP32, contiguous: the field's view of the pool (module
    /// documentation), block `b`'s state `[value_heads, key_dim, value_dim]` (the matrix axes in
    /// `axes`' order) from element `b · frame_elements`.
    #[written]
    pub state: Operand,
    /// `[tokens]` u32: the block receiving the state after each token, in a verification;
    /// `u32::MAX` for none. Only [`Form::Recurrent`] keeps them.
    pub token_blocks: Option<Operand>,
    /// Optional FP32 `[tokens, value_heads, key_dim]` scratch for 2-stage parallel chunked prefill.
    #[written]
    pub chunk_w: Option<Operand>,
    /// Optional FP32 `[tokens, value_heads, value_dim]` scratch for 2-stage parallel chunked prefill.
    #[written]
    pub chunk_u: Option<Operand>,
    /// Optional FP32 `[tokens, value_heads]` cumulative decay scratch for 2/3-stage parallel chunked prefill.
    #[written]
    pub chunk_gamma: Option<Operand>,
    /// Optional `[chunk_slots, value_heads, key_dim, value_dim]` per-chunk initial state scratch for
    /// 3-stage FLA parallel chunked prefill (Stage 2 writes `S_before`, Stage 3 computes `O` in parallel).
    #[written]
    pub chunk_states: Option<Operand>,
    /// `[tokens, value_heads, value_dim]`, contiguous: receives `q̂ᵀS` after each token.
    #[written]
    pub out: Operand,
    /// How the rows' tokens are traversed.
    pub form: Form,
    /// The order of a stored state's matrix axes.
    pub axes: StateAxes,
}

/// The gated delta rule over a batch of rows that continue from their blocks' states; see the module
/// documentation for the recurrence, the rows and the two forms.
///
/// The decay and the step size are computed from `a`, `b`, `A_log` and `dt_bias` in FP32 (softplus
/// with PyTorch's linear threshold of 20), and the queries and keys are normalized in FP32 with an
/// epsilon of `1e-6` under the square root; the query is scaled by `1 / √key_dim`.
pub struct GatedDeltaRule;

impl Op for GatedDeltaRule {
    const NAME: &'static str = "gated_delta_rule";

    type Args<'a> = GatedDeltaRuleArgs;

    /// The phase whose form the call traverses: `decode` for the recurrent form, `prefill` for the
    /// chunked form.
    fn key(arguments: &GatedDeltaRuleArgs) -> String {
        match arguments.form {
            Form::Recurrent => "decode",
            Form::Chunked => "prefill",
        }
        .to_owned()
    }
}
