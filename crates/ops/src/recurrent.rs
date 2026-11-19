//! The operators of a linear-attention layer that keeps a recurrent state per request slot: the
//! short causal convolution and the gated delta rule.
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
//! ## Rows, slots and checkpoints
//!
//! Both operators read a batch the way paged attention does: `query_offsets [rows + 1]` packs each
//! row's new tokens and `seq_lens [rows]` counts every token the row has seen, so a row's new tokens
//! sit at absolute positions `seq_lens[r] − (offsets[r + 1] − offsets[r]) ..  seq_lens[r]`. A row
//! that starts at position zero begins from a zero state; any other row continues from the state its
//! request slot holds, `slots[r]` naming the slot of the `[slots, …]` buffers. A row whose slot is
//! `u32::MAX` is padding: it reads and writes no state and writes zeros into its output rows, so a
//! captured bucket wider than its batch carries finite values.
//!
//! A row also names `checkpoints[r]`, an absolute token count at which its state is kept for the
//! prefix cache: when `start < checkpoints[r] ≤ end`, the state after the token at
//! `checkpoints[r] − 1` is written into the row's slot of the checkpoint buffers, and zero names no
//! checkpoint. The live buffers always end at the row's last token. The infrastructure that owns the
//! buffers moves a checkpoint into the cache pool afterwards (`cache_block_snapshot`,
//! `cache_block_scatter`); neither operator knows the pool.
//!
//! ## Trails
//!
//! A batch whose rows' tokens may not all stand - a speculative verification, which learns how
//! many of a row's drafted tokens it accepts only after the forward - asks either operator for a
//! trail: the state after **every** token, row `t` of a `[tokens, …]` buffer for the batch's token
//! `t`. The infrastructure then installs the state after the last accepted token into the
//! slot. Only the recurrent form of the delta rule keeps one; the chunked form solves a chunk at
//! once and holds no state between its tokens.
//!
//! ## Request slots
//!
//! A deployment whose verifications copy no state gives each request `Q` slots and a window of
//! `Q − 1` more rows than a layer's history ([`RequestSlots`]; vLLM's `state_indices` and
//! `num_accepted`). A row then reads the state its previous step left for the tokens that stand:
//! the convolution from window row `num_accepted[r] − 1` of its first slot, the delta rule from slot
//! `state_indices[r, num_accepted[r] − 1]`. What it leaves depends on the form: one that keeps
//! every token ([`CausalConv1dArgs::stepwise`], [`Form::Recurrent`]) leaves the window
//! holding the inputs after the first one read and the state after token `t` in slot
//! `state_indices[r, t]`, every source read before any slot is written; any other leaves the
//! state after the row's last token at window row zero and in the row's first slot. Such a batch
//! keeps no trail.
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
    /// `[rows]` u32: each row's slot in the state buffers; `u32::MAX` for a padding row.
    pub slots: Operand,
    /// `[rows]` u32: the absolute token count each row keeps a checkpoint at, zero for none.
    pub checkpoints: Operand,
}

/// The slots of a batch whose requests own several (the module's Request slots).
#[derive(Clone)]
pub struct RequestSlots {
    /// `[rows, Q]` u32, contiguous: each row's slots, the first its entry of
    /// [`RowColumns::slots`].
    pub state_indices: Operand,
    /// `[rows]` u32, in `1..=Q`: the tokens of each row's previous step that stand.
    pub num_accepted: Operand,
}

/// The arguments of `causal_conv1d`.
///
/// Tap `j` reads the input `(K − 1 − j) · dilation` tokens back, so a token's history is
/// `(K − 1) · dilation` inputs, and a slot's window is the history and one row more per slot a
/// request owns beyond its first.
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
    /// `[slots, window, channels]`, contiguous: each slot's last inputs, oldest first; read for a
    /// row that continues and overwritten with the row's last inputs.
    #[written]
    pub state: Operand,
    /// `[slots, window, channels]`, contiguous: receives a row's inputs before its checkpoint,
    /// from window row zero.
    #[written]
    pub checkpoint: Operand,
    /// `[tokens, (width − 1) · dilation, channels]`: receives, for each token, the history up to
    /// and including it, when the batch keeps a trail.
    #[written]
    pub trail: Option<Operand>,
    /// The requests' slots, when a request owns several: the window row a row's history begins
    /// at follows from `num_accepted`.
    pub slots: Option<RequestSlots>,
    /// Inputs between consecutive taps.
    pub dilation: u32,
    /// Whether the FP32 sum passes through its SiLU before it rounds; without it the sum rounds
    /// once into the output type.
    pub activation: bool,
    /// Whether the window is left for a step that chooses how many of the row's tokens stand
    /// (the module's Request slots), which a decode-phase batch of such a deployment asks.
    pub stepwise: bool,
}

/// The depthwise causal convolution of a linear-attention layer over a batch of rows that
/// continue from their slots' last inputs. The taps and the sum are FP32 and the output rounds
/// once. The state is written after every read of it, so a row's own state view may be its
/// buffer's.
pub struct CausalConv1d;

impl Op for CausalConv1d {
    const NAME: &'static str = proto::module::operator::CAUSAL_CONV1D;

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
    /// `[slots, value_heads, key_dim, value_dim]` FP32 (the matrix axes in `axes`' order),
    /// contiguous: each slot's state, read for a row that continues and overwritten with the state
    /// after the row's last token.
    #[written]
    pub state: Operand,
    /// Of `state`'s slot extents, FP32, contiguous: receives a row's checkpoint in its first slot,
    /// of which it holds one per request when a request owns several.
    #[written]
    pub checkpoint: Operand,
    /// `[tokens, …]` of `state`'s slot extents, FP32: receives the state after each token, when
    /// the batch keeps a trail; only [`Form::Recurrent`] keeps one.
    #[written]
    pub trail: Option<Operand>,
    /// `[tokens, value_heads, value_dim]`, contiguous: receives `q̂ᵀS` after each token.
    #[written]
    pub out: Operand,
    /// The requests' slots, when a request owns several.
    pub slots: Option<RequestSlots>,
    /// How the rows' tokens are traversed.
    pub form: Form,
    /// The order of a stored state's matrix axes.
    pub axes: StateAxes,
}

/// The gated delta rule over a batch of rows that continue from their slots' states; see the module
/// documentation for the recurrence, the rows and the two forms.
///
/// The decay and the step size are computed from `a`, `b`, `A_log` and `dt_bias` in FP32 (softplus
/// with PyTorch's linear threshold of 20), and the queries and keys are normalized in FP32 with an
/// epsilon of `1e-6` under the square root; the query is scaled by `1 / √key_dim`.
pub struct GatedDeltaRule;

impl Op for GatedDeltaRule {
    const NAME: &'static str = proto::module::operator::GATED_DELTA_RULE;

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
