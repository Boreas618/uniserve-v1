//! The recurrent operators of a gated delta network: the short causal convolution and the gated
//! delta rule, each advancing a state the batch's blocks keep.
//!
//! A gated delta network (Yang et al., "Gated Delta Networks", 2024; Qwen3-Next and Qwen3.5)
//! mixes tokens through a depthwise causal convolution of a few taps and a matrix-valued state
//! updated by the delta rule under a scalar decay per value head:
//!
//! ```text
//! causal_conv1d      out[t, c] = silu(Σ_j w[c, j] · x[t − (K − 1) + j, c])           j < K
//! gated_delta_rule   g = −exp(A_log) · softplus(a + dt_bias),   β = sigmoid(b)
//!                    q̂ = q · rsqrt(Σ q² + 1e-6) / √d_k,         k̂ = k · rsqrt(Σ k² + 1e-6)
//!                    S ← exp(g) · S;   S ← S + k̂ ⊗ β (v − k̂ᵀ S);   out = q̂ᵀ S
//! ```
//!
//! Every sum, the state and every intermediate are FP32, and each output rounds once into its
//! input's element type.
//!
//! ## Rows, blocks and checkpoints
//!
//! Both read the batch's state rows ([`TokenBatch::state_offsets`] and the columns beside it):
//! `state_offsets` packs each row's new tokens and `state_lens` counts every token the row has
//! seen, so a row's new tokens sit at the absolute positions `state_lens[r] − count[r] ..
//! state_lens[r]`. A row that starts at position zero begins from a zero state; every other row
//! continues from the state its block (`state_blocks`) holds, and leaves there the state after
//! its last token. A row whose block is [`NO_SLOT`] is padding: it reads and writes no state and
//! its output rows are zeros, so a bucket wider than its batch holds finite values.
//!
//! A row whose `checkpoints` entry lies within its new tokens (`start < checkpoint ≤ end`)
//! also leaves the state after the token at `checkpoint − 1` in its block of
//! `checkpoint_blocks`, for the prefix cache. A verification names the block that receives the
//! state after **every** token ([`TokenBatch::token_blocks`]), from which the base takes the state
//! after the last token it accepts.
//!
//! The field's memory is an overwritten context's, which the base lends a
//! forward as a view of its pool, `[frames, frame_elements]` (`ops::recurrent`): block `b`'s state
//! of the field starts at element `b · frame_elements`, and the function writes it in place.

use std::ops::Range;

pub use ops::recurrent::StateAxes;
use ops::recurrent::{
    CausalConv1d, CausalConv1dArgs, DELTA_RULE_CHUNK, Form, GatedDeltaRule, GatedDeltaRuleArgs,
    RowColumns,
};
use tensor::{D, DType, Device, Tensor};

use crate::capability::{NO_SLOT, TokenBatch};
use crate::error::{Error, Result};
use crate::functional::common::{ACCUMULATE, Fused, compute, vector};

/// The floor under the square root of a query's or a key's normalization.
const L2_EPS: f64 = 1e-6;

/// The input above which the softplus is its argument, as PyTorch evaluates it.
const SOFTPLUS_LINEAR: f64 = 20.0;

/// Checks that `state`, a field's view of the pool, is `[frames, frame_elements]` of `dtype`
/// that holds one state of `elements` elements, and returns its block stride.
fn check_view(owner: &'static str, state: &Tensor, dtype: DType, elements: usize) -> Result<usize> {
    match state.dims() {
        &[frames, stride]
            if state.dtype() == dtype && stride > 0 && frames * stride >= elements =>
        {
            Ok(stride)
        }
        dims => Err(Error::shape(
            owner,
            format!(
                "the state view is {} {dims:?}, {} [frames, frame_elements] of a state of \
                 {elements} elements expected",
                ops::abi::name(state.dtype()),
                ops::abi::name(dtype)
            ),
        )),
    }
}

/// The state rows' columns of `batch`: their packed offsets, the tokens each has seen, their
/// blocks, their checkpoints and their checkpoints' blocks.
///
/// # Errors
///
/// [`Error::Shape`] for a batch that states no state rows: a batch of a model that keeps no
/// overwritten context.
fn state_rows<'b>(owner: &'static str, batch: &'b TokenBatch) -> Result<[&'b Tensor; 5]> {
    match (
        &batch.state_offsets,
        &batch.state_lens,
        &batch.state_blocks,
        &batch.checkpoints,
        &batch.checkpoint_blocks,
    ) {
        (Some(offsets), Some(lens), Some(blocks), Some(checkpoints), Some(kept)) => {
            Ok([offsets, lens, blocks, checkpoints, kept])
        }
        _ => Err(Error::shape(
            owner,
            "the batch states no state rows: its model keeps no overwritten context".to_owned(),
        )),
    }
}

/// The row columns a recurrent kernel reads: the batch's state rows.
fn row_columns(owner: &'static str, batch: &TokenBatch) -> Result<RowColumns> {
    let [offsets, lens, blocks, checkpoints, kept] = state_rows(owner, batch)?;

    Ok(RowColumns {
        query_offsets: ops::operand(offsets)?,
        seq_lens: ops::operand(lens)?,
        blocks: ops::operand(blocks)?,
        checkpoints: ops::operand(checkpoints)?,
        checkpoint_blocks: ops::operand(kept)?,
    })
}

/// The token blocks argument of a launch.
fn token_blocks_operand(batch: &TokenBatch) -> Result<Option<ops::Operand>> {
    Ok(batch.token_blocks.as_ref().map(ops::operand).transpose()?)
}

/// The values of `column`, a U32 index column of a CPU state.
fn column(column: &Tensor) -> Result<Vec<u32>> {
    Ok(column.flatten_all()?.to_vec1::<u32>()?)
}

/// Block `block`'s state of `elements` elements in `state`, a CPU field view of block stride
/// `stride`, as a 1-D copy.
fn read_block(state: &Tensor, (block, stride): (usize, usize), elements: usize) -> Result<Tensor> {
    Ok(state
        .flatten_all()?
        .narrow(0, block * stride, elements)?
        .copy()?)
}

/// Writes `value` over block `block`'s state in `state`, a CPU field view of block stride
/// `stride`, in place.
fn write_block(state: &Tensor, (block, stride): (usize, usize), value: &Tensor) -> Result<()> {
    let value = value.flatten_all()?.contiguous()?;
    state.flatten_all()?.slice_set(&value, 0, block * stride)?;
    Ok(())
}

/// One state row of a CPU batch, as [`for_each_row`] hands it to its function.
struct StateRow {
    /// The row's packed tokens.
    tokens: Range<usize>,
    /// The absolute position of the first of them.
    start: usize,
    /// The row's block.
    block: usize,
    /// The absolute token count the row keeps its state at, zero for none, and the block it
    /// keeps it in.
    keep: (usize, usize),
}

/// Runs `advance` over each state row of a CPU `batch` that names a block, in row order.
fn for_each_row(
    owner: &'static str,
    batch: &TokenBatch,
    mut advance: impl FnMut(StateRow) -> Result<()>,
) -> Result<()> {
    let [offsets, seq_lens, blocks, checkpoints, kept] = state_rows(owner, batch)?;
    let offsets = column(offsets)?;
    let seq_lens = column(seq_lens)?;
    let blocks = column(blocks)?;
    let checkpoints = column(checkpoints)?;
    let kept = column(kept)?;

    let rows = seq_lens.len();
    if offsets.len() != rows + 1
        || blocks.len() != rows
        || checkpoints.len() != rows
        || kept.len() != rows
    {
        return Err(Error::shape(
            owner,
            format!(
                "{} offsets, {} blocks, {} checkpoints and {} checkpoint blocks for {rows} state \
                 rows",
                offsets.len(),
                blocks.len(),
                checkpoints.len(),
                kept.len()
            ),
        ));
    }

    for row in 0..rows {
        let tokens = offsets[row] as usize..offsets[row + 1] as usize;
        if blocks[row] == NO_SLOT || tokens.is_empty() {
            continue;
        }

        let start = (seq_lens[row] as usize).checked_sub(tokens.len());
        let start = start.ok_or_else(|| {
            Error::shape(
                owner,
                format!(
                    "state row {row} has seen {} tokens and brings {}",
                    seq_lens[row],
                    tokens.len()
                ),
            )
        })?;
        advance(StateRow {
            tokens,
            start,
            block: blocks[row] as usize,
            keep: (checkpoints[row] as usize, kept[row] as usize),
        })?;
    }
    Ok(())
}

/// The depthwise causal convolution of `x`, `[tokens, channels]`, continuing each state row
/// from its block's last inputs: `[tokens, channels]` in `x`'s element type.
///
/// `weight` is `[channels, width]`, each channel's taps with the oldest input's first; tap `j`
/// reads the input `(width − 1 − j) · dilation` tokens back, so a token's history is
/// `(width − 1) · dilation` inputs. With `activation` the FP32 sum passes through its SiLU
/// before it rounds; without, the sum rounds once.
///
/// `state` is the context's field of this layer, a view of the pool in `x`'s element type
/// (module documentation) whose block holds the history, `[history, channels]`, oldest first. A
/// row's block is read for a row that continues and written in place with the row's last inputs;
/// its checkpoint block receives the inputs before its checkpoint, and a verification's token
/// blocks the inputs up to and including each token.
///
/// # Errors
///
/// Taps that are not a matrix over `x`'s channels, a batch that states no state rows, a view of
/// another element type or too few elements, or the operator's refusal.
pub fn causal_conv1d(
    x: &Tensor,
    weight: &Tensor,
    (dilation, activation): (u32, bool),
    batch: &TokenBatch,
    state: &Tensor,
) -> Result<Tensor> {
    const OWNER: &str = CausalConv1dCall::OWNER;

    let (&[_, channels], &[tap_channels, width]) = (x.dims(), weight.dims()) else {
        return Err(Error::shape(
            OWNER,
            format!(
                "inputs of {:?} and taps of {:?}: [tokens, channels] and [channels, width] \
                 expected",
                x.dims(),
                weight.dims()
            ),
        ));
    };
    if tap_channels != channels || width < 2 || channels == 0 || dilation == 0 {
        return Err(Error::shape(
            OWNER,
            format!(
                "taps of {:?} {dilation} inputs apart over {channels} channels: one row of at \
                 least two taps per channel expected",
                weight.dims()
            ),
        ));
    }
    state_rows(OWNER, batch)?;
    let history = (width - 1) * dilation as usize;
    check_view(OWNER, state, x.dtype(), history * channels)?;

    compute(CausalConv1dCall {
        x,
        weight,
        form: (dilation, activation),
        batch,
        state,
    })
}

/// A checked call of [`causal_conv1d`]: `form` is the taps' dilation and whether the sum is
/// activated, and `state` the field's view.
struct CausalConv1dCall<'t> {
    x: &'t Tensor,
    weight: &'t Tensor,
    form: (u32, bool),
    batch: &'t TokenBatch,
    state: &'t Tensor,
}

impl CausalConv1dCall<'_> {
    const OWNER: &'static str = "causal_conv1d";
}

impl Fused for CausalConv1dCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.x.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let (dilation, activation) = self.form;

        conv_formula(
            self.x,
            self.weight,
            (dilation as usize, activation),
            self.batch,
            self.state,
        )
    }

    fn launch(self) -> Result<Tensor> {
        let Self {
            x,
            weight,
            form: (dilation, activation),
            batch,
            state,
        } = self;
        let (tokens, channels) = x.dims2()?;

        let out = ops::empty((tokens, channels), x.dtype())?;
        ops::call::<CausalConv1d>(CausalConv1dArgs {
            x: ops::operand(x)?,
            weight: ops::operand(weight)?,
            out: ops::operand(&out)?,
            rows: row_columns(Self::OWNER, batch)?,
            state: ops::operand(state)?,
            token_blocks: token_blocks_operand(batch)?,
            dilation,
            activation,
        })?;
        Ok(out)
    }
}

/// [`causal_conv1d`] on CPU tensors: `form` is the taps' dilation and whether the sum is
/// activated, and `state` the field's view.
fn conv_formula(
    x: &Tensor,
    weight: &Tensor,
    (dilation, activation): (usize, bool),
    batch: &TokenBatch,
    state: &Tensor,
) -> Result<Tensor> {
    const OWNER: &str = CausalConv1dCall::OWNER;

    let (tokens, channels) = x.dims2()?;
    let width = weight.dims()[1];
    let history = (width - 1) * dilation;
    let elements = history * channels;
    let stride = check_view(OWNER, state, x.dtype(), elements)?;
    let taps = weight.to_dtype(ACCUMULATE)?;
    let out = Tensor::zeros((tokens, channels), x.dtype(), &Device::Cpu)?;
    let token_blocks = batch.token_blocks.as_ref().map(column).transpose()?;

    for_each_row(OWNER, batch, |row| {
        let StateRow {
            tokens,
            start,
            block,
            keep: (keep, kept_block),
        } = row;
        let count = tokens.len();

        // The inputs the row's taps read: the block's last inputs, or zeros for a row that
        // starts its sequence, then the row's own.
        let before = if start == 0 {
            Tensor::zeros((history, channels), x.dtype(), &Device::Cpu)?
        } else {
            read_block(state, (block, stride), elements)?.reshape((history, channels))?
        };
        let inputs = Tensor::cat(&[before, x.narrow(0, tokens.start, count)?], 0)?;
        let wide = inputs.to_dtype(ACCUMULATE)?;

        let mut sum = Tensor::zeros((count, channels), ACCUMULATE, &Device::Cpu)?;
        for tap in 0..width {
            let weights = taps.narrow(1, tap, 1)?.t()?;
            sum = (sum
                + wide
                    .narrow(0, tap * dilation, count)?
                    .broadcast_mul(&weights)?)?;
        }
        let sum = if activation { sum.silu()? } else { sum };
        out.slice_set(&sum.to_dtype(x.dtype())?, 0, tokens.start)?;

        // The history after the row's input `last − 1`: the `history` inputs ending there.
        let after = |last: usize| inputs.narrow(0, last, history);
        if let Some(token_blocks) = &token_blocks {
            for token in 0..count {
                let kept = token_blocks[tokens.start + token];
                if kept != NO_SLOT {
                    write_block(state, (kept as usize, stride), &after(token + 1)?)?;
                }
            }
        }
        if keep > start && keep <= start + count {
            write_block(state, (kept_block, stride), &after(keep - start)?)?;
        }
        write_block(state, (block, stride), &after(count)?)?;
        Ok(())
    })?;
    Ok(out)
}

/// `x`, FP32 `[..., width]`, scaled to unit length along its last axis: `x · rsqrt(Σ x² +
/// 1e-6)`.
fn l2_normalized(x: &Tensor) -> Result<Tensor> {
    let length = (x.sqr()?.sum_keepdim(D::Minus1)? + L2_EPS)?.sqrt()?;

    Ok(x.broadcast_div(&length)?)
}

/// `heads`, FP32 `[tokens, key_heads, width]`, with each key head repeated for the `group`
/// consecutive value heads it serves: `[tokens, key_heads · group, width]`.
fn per_value_head(heads: &Tensor, group: usize) -> Result<Tensor> {
    let (tokens, key_heads, width) = heads.dims3()?;

    Ok(heads
        .unsqueeze(2)?
        .broadcast_as((tokens, key_heads, group, width))?
        .reshape((tokens, key_heads * group, width))?)
}

/// The gated delta rule over `query` and `key`, `[tokens, key_heads, key_dim]`, and `value`,
/// `[tokens, value_heads, value_dim]`, each state row continuing from its block's state:
/// `[tokens, value_heads, value_dim]` in the query's element type.
///
/// `a` and `b`, `[tokens, value_heads]`, are the inputs of the decay and of the step size, and
/// `a_log` and `dt_bias`, `[value_heads]`, each head's log decay rate and time-step bias. A key
/// head serves `value_heads / key_heads` consecutive value heads. `state` is the context's field
/// of this layer, an FP32 view of the pool whose block holds `[value_heads, key_dim,
/// value_dim]`, or `[value_heads, value_dim, key_dim]` under [`StateAxes::ValueKey`], read and
/// written in place (module documentation).
///
/// A decode-phase batch (a decode, or a verification) advances its rows one token at a time
/// and keeps the states after each token a verification names; any other advances them in
/// chunks of [`DELTA_RULE_CHUNK`] tokens at absolute positions, each solved at once, which keeps
/// none and puts its checkpoints at chunk ends.
///
/// # Errors
///
/// Heads of other token counts or widths, value heads the key heads do not group, gate inputs
/// or parameters that are not one per value head, a batch that states no state rows, a view of
/// another element type or too few elements, token blocks of a batch that advances in chunks, a
/// page that is not whole chunks, or the operator's refusal.
#[expect(
    clippy::too_many_arguments,
    reason = "the operands of the rule, as the reference's kernel takes them"
)]
pub fn gated_delta_rule(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    axes: StateAxes,
    batch: &TokenBatch,
    state: &Tensor,
) -> Result<Tensor> {
    const OWNER: &str = GatedDeltaRuleCall::OWNER;

    let (&[tokens, key_heads, key_dim], &[value_tokens, value_heads, value_dim]) =
        (query.dims(), value.dims())
    else {
        return Err(Error::shape(
            OWNER,
            format!(
                "queries of {:?} and values of {:?}: [tokens, heads, dim] expected of both",
                query.dims(),
                value.dims()
            ),
        ));
    };
    if key.dims() != query.dims()
        || value_tokens != tokens
        || key_heads == 0
        || !value_heads.is_multiple_of(key_heads)
        || key_dim == 0
        || value_dim == 0
    {
        return Err(Error::shape(
            OWNER,
            format!(
                "queries of {:?}, keys of {:?} and values of {:?}: one token count, and value \
                 heads the key heads group",
                query.dims(),
                key.dims(),
                value.dims()
            ),
        ));
    }
    for (name, gate) in [("a", a), ("b", b)] {
        if gate.dims() != [tokens, value_heads] {
            return Err(Error::shape(
                OWNER,
                format!(
                    "{name} is {:?}, [{tokens}, {value_heads}] expected: one input per token \
                     and value head",
                    gate.dims()
                ),
            ));
        }
    }
    vector(OWNER, "A_log", a_log, value_heads as u32)?;
    vector(OWNER, "dt_bias", dt_bias, value_heads as u32)?;

    state_rows(OWNER, batch)?;
    check_view(OWNER, state, DType::F32, value_heads * key_dim * value_dim)?;

    // A page holds whole chunks of the chunked form, so a checkpoint at a page boundary lands on
    // a chunk end.
    let form = if batch.decode {
        Form::Recurrent
    } else {
        Form::Chunked
    };
    if form == Form::Chunked {
        if !batch.page_size.is_multiple_of(DELTA_RULE_CHUNK) {
            return Err(Error::shape(
                OWNER,
                format!(
                    "a page of {} tokens is no whole number of {DELTA_RULE_CHUNK}-token chunks, \
                     so its checkpoints fall inside a chunk",
                    batch.page_size
                ),
            ));
        }
        if batch.token_blocks.is_some() {
            return Err(Error::shape(
                OWNER,
                "a batch that advances in chunks holds no state between its tokens, so it keeps \
                 none after each"
                    .to_owned(),
            ));
        }
    }

    compute(GatedDeltaRuleCall {
        heads: (query, key, value),
        gates: (a, b),
        parameters: (a_log, dt_bias),
        form: (axes, form),
        batch,
        state,
    })
}

/// A checked call of [`gated_delta_rule`]: `heads` are the queries, keys and values, `gates` the
/// inputs `a` and `b`, `parameters` `A_log` and `dt_bias`, `form` the stored state's axis order
/// and how the batch's tokens are traversed, and `state` the field's view.
struct GatedDeltaRuleCall<'t> {
    heads: (&'t Tensor, &'t Tensor, &'t Tensor),
    gates: (&'t Tensor, &'t Tensor),
    parameters: (&'t Tensor, &'t Tensor),
    form: (StateAxes, Form),
    batch: &'t TokenBatch,
    state: &'t Tensor,
}

impl GatedDeltaRuleCall<'_> {
    const OWNER: &'static str = "gated_delta_rule";
}

impl Fused for GatedDeltaRuleCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.heads.0.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let (axes, _) = self.form;

        rule_formula(
            self.heads,
            self.gates,
            self.parameters,
            axes,
            self.batch,
            self.state,
        )
    }

    fn launch(self) -> Result<Tensor> {
        let Self {
            heads: (query, key, value),
            gates: (a, b),
            parameters: (a_log, dt_bias),
            form: (axes, form),
            batch,
            state,
        } = self;
        let (tokens, _, key_dim) = query.dims3()?;
        let (_, value_heads, value_dim) = value.dims3()?;

        let out = ops::empty((tokens, value_heads, value_dim), query.dtype())?;
        // Allocate transient chunk-preparation buffers for chunked prefill so Stage 1 computes
        // triangular inversions and WY factors in parallel across all chunks and SMs. When the
        // packed per-chunk state table fits within 512 slots, also allocate `chunk_states` to run
        // the 3-stage FLA split (2-matmul state scan + fully chunk-parallel output).
        let (chunk_w, chunk_u, chunk_gamma, chunk_states) = if form == Form::Chunked {
            let rows = batch.state_lens.as_ref().map_or(1, |t| t.dims()[0]);
            let chunk_slots = (tokens / DELTA_RULE_CHUNK as usize) + 2 * rows;
            // Cap transient `chunk_states` by total head-slots (~512 MiB max at 128x128 BF16) so
            // both TP4 wide prefill buckets and TP1 16K prefill buckets stay on the 3-stage path.
            let states = if chunk_slots.saturating_mul(value_heads) <= 16_384 {
                Some(ops::empty(
                    (chunk_slots, value_heads, key_dim, value_dim),
                    query.dtype(),
                )?)
            } else {
                None
            };
            (
                Some(ops::empty((tokens, value_heads, key_dim), query.dtype())?),
                Some(ops::empty((tokens, value_heads, value_dim), query.dtype())?),
                Some(ops::empty((tokens, value_heads), DType::F32)?),
                states,
            )
        } else {
            (None, None, None, None)
        };
        let args = GatedDeltaRuleArgs {
            query: ops::operand(query)?,
            key: ops::operand(key)?,
            value: ops::operand(value)?,
            a: ops::operand(a)?,
            b: ops::operand(b)?,
            a_log: ops::operand(a_log)?,
            dt_bias: ops::operand(dt_bias)?,
            rows: row_columns(Self::OWNER, batch)?,
            state: ops::operand(state)?,
            token_blocks: token_blocks_operand(batch)?,
            chunk_w: chunk_w.as_ref().map(ops::operand).transpose()?,
            chunk_u: chunk_u.as_ref().map(ops::operand).transpose()?,
            chunk_gamma: chunk_gamma.as_ref().map(ops::operand).transpose()?,
            chunk_states: chunk_states.as_ref().map(ops::operand).transpose()?,
            out: ops::operand(&out)?,
            form,
            axes,
        };
        ops::call::<GatedDeltaRule>(args)?;
        Ok(out)
    }
}

/// [`gated_delta_rule`] on CPU tensors, as the recurrence of the module documentation:
/// `heads` are the queries, keys and values, `gates` the inputs `a` and `b`, `parameters`
/// `A_log` and `dt_bias`, `axes` the stored state's axis order, and `state` the field's view.
///
/// The recurrence is computed on states of key rows, `[value_heads, key_dim, value_dim]`; a
/// state stored in the other order is transposed as it is read and as it is written.
fn rule_formula(
    (query, key, value): (&Tensor, &Tensor, &Tensor),
    (a, b): (&Tensor, &Tensor),
    (a_log, dt_bias): (&Tensor, &Tensor),
    axes: StateAxes,
    batch: &TokenBatch,
    state: &Tensor,
) -> Result<Tensor> {
    const OWNER: &str = GatedDeltaRuleCall::OWNER;
    let (tokens, key_heads, key_dim) = query.dims3()?;
    let (_, value_heads, value_dim) = value.dims3()?;
    let group = value_heads / key_heads;
    let wide = |x: &Tensor| x.to_dtype(ACCUMULATE);

    // Every token's operands of the recurrence, per value head.
    let scale = f64::from((f64::from(key_dim as u32).sqrt().recip()) as f32);
    let queries = per_value_head(&l2_normalized(&wide(query)?)?.affine(scale, 0.0)?, group)?;
    let keys = per_value_head(&l2_normalized(&wide(key)?)?, group)?;
    let values = wide(value)?;

    let rate = wide(a)?.broadcast_add(&wide(dt_bias)?)?;
    let softplus = rate
        .gt(SOFTPLUS_LINEAR)?
        .where_cond(&rate, &(rate.exp()? + 1.0)?.log()?)?;
    let decay = softplus.broadcast_mul(&wide(a_log)?.exp()?)?.neg()?.exp()?;
    let step = (wide(b)?.neg()?.exp()? + 1.0)?.recip()?;

    let out = Tensor::zeros(
        (tokens, value_heads, value_dim),
        query.dtype(),
        &Device::Cpu,
    )?;
    let per_head = (value_heads, 1, 1);
    let elements = value_heads * key_dim * value_dim;
    let stride = check_view(OWNER, state, DType::F32, elements)?;
    let token_blocks = batch.token_blocks.as_ref().map(column).transpose()?;

    // A state as it is stored, and a stored state as the recurrence reads it.
    let stored = |memory: &Tensor| -> Result<Tensor> {
        Ok(match axes {
            StateAxes::KeyValue => memory.contiguous()?,
            StateAxes::ValueKey => memory.transpose(1, 2)?.contiguous()?,
        })
    };
    let read = |block: usize| -> Result<Tensor> {
        let held = read_block(state, (block, stride), elements)?;
        Ok(match axes {
            StateAxes::KeyValue => held.reshape((value_heads, key_dim, value_dim))?,
            StateAxes::ValueKey => held
                .reshape((value_heads, value_dim, key_dim))?
                .transpose(1, 2)?
                .contiguous()?,
        })
    };

    for_each_row(OWNER, batch, |row| {
        let StateRow {
            tokens,
            start,
            block,
            keep: (keep, kept_block),
        } = row;
        let mut memory = if start == 0 {
            Tensor::zeros((value_heads, key_dim, value_dim), ACCUMULATE, &Device::Cpu)?
        } else {
            read(block)?
        };

        for (seen, token) in tokens.clone().enumerate() {
            let key = keys.get(token)?;

            // Decay, then the delta-rule step toward the token's value along its key.
            memory = memory.broadcast_mul(&decay.get(token)?.reshape(per_head)?)?;
            let recalled = key.unsqueeze(1)?.matmul(&memory)?;
            let error = (values.get(token)?.unsqueeze(1)? - recalled)?
                .broadcast_mul(&step.get(token)?.reshape(per_head)?)?;
            memory = (memory + key.unsqueeze(2)?.matmul(&error)?)?;

            let read = queries.get(token)?.unsqueeze(1)?.matmul(&memory)?;
            out.slice_set(
                &read
                    .reshape((1, value_heads, value_dim))?
                    .to_dtype(query.dtype())?,
                0,
                token,
            )?;

            if let Some(kept) = token_blocks.as_ref().map(|blocks| blocks[token])
                && kept != NO_SLOT
            {
                write_block(state, (kept as usize, stride), &stored(&memory)?)?;
            }
            if start + seen + 1 == keep {
                write_block(state, (kept_block, stride), &stored(&memory)?)?;
            }
        }
        write_block(state, (block, stride), &stored(&memory)?)?;
        Ok(())
    })?;
    Ok(out)
}
