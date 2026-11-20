//! The index columns a causal language model's forward is lent.
//!
//! The blocks of the contexts a forward is lent are the base's, laid out from the contexts the
//! model declares; the values here are the batch of one forward, assembled from the columns a
//! test states.

use nn::{Tensor, TokenBatch};

/// Tokens of one cache page: the page a deployment's cache holds when its
/// `kv_cache_config.block_size` states none, the largest the attention packages read. It holds
/// whole chunks of the gated delta rule and whole groups of an indexer.
pub const PAGE_TOKENS: u32 = 64;

/// The most (row, query head) pairs a test's batch attends: a decode bucket of 4096 rows over
/// 64 query heads.
const ATTENDED_PAIRS: u64 = 4096 * 64;

/// Bytes of the attention workspace a test lends a forward (`nn::functional::paged_attention`).
///
/// Execution reserves the workspace the loaded kernel needs; what a forward itself touches is
/// the decode's arrival counters at its head, which it clears once per forward. A workspace of
/// this size holds the counters of every batch a test attends
/// ([`ops::attention::counter_bytes`] of [`ATTENDED_PAIRS`]), the meta device stating no
/// multiprocessors of its own, so a profile run clears them as a deployment does.
pub const WORKSPACE_BYTES: usize = ops::attention::counter_bytes(ATTENDED_PAIRS) as usize;

/// The batch of one forward (`decode` = true for decode, false for prefill) over pages of
/// `page_size` tokens whose rows read at most `max_kv_len` keys: `columns` holds its `positions`,
/// `slot_mapping`, `seq_lens`, `query_offsets` and `logits_rows`, in that order, and `ngram` the
/// tokens' ids and the ids before each row (`TokenBatch::token_history`) for a model that reads
/// them.
pub fn batch(
    decode: bool,
    columns: [Tensor; 5],
    ngram: Option<(Tensor, Tensor)>,
    page_size: u32,
    max_kv_len: u32,
) -> TokenBatch {
    let [
        positions,
        slot_mapping,
        seq_lens,
        query_offsets,
        logits_rows,
    ] = columns;
    let num_tokens = positions.elem_count() as u32;
    let (token_ids, token_history) = ngram.unzip();

    TokenBatch {
        positions,
        slot_mapping,
        seq_lens,
        query_offsets,
        logits_rows,
        decode,
        page_size,
        num_tokens,
        max_kv_len,
        draft_lens: None,
        rope_positions: None,
        image_rows: None,
        live_tokens: None,
        token_ids,
        token_history,
        state_offsets: None,
        state_lens: None,
        state_blocks: None,
        checkpoints: None,
        checkpoint_blocks: None,
        token_blocks: None,
    }
}

/// `batch` with the state rows of a model that declares an overwritten context: `columns` holds
/// the state rows' `state_offsets`, `state_lens`, `state_blocks`, `checkpoints` and
/// `checkpoint_blocks`, in that order, and `token_blocks` the block each token of a verification
/// keeps the state after it in.
pub fn with_state(
    batch: TokenBatch,
    columns: [Tensor; 5],
    token_blocks: Option<Tensor>,
) -> TokenBatch {
    let [
        state_offsets,
        state_lens,
        state_blocks,
        checkpoints,
        checkpoint_blocks,
    ] = columns;

    TokenBatch {
        state_offsets: Some(state_offsets),
        state_lens: Some(state_lens),
        state_blocks: Some(state_blocks),
        checkpoints: Some(checkpoints),
        checkpoint_blocks: Some(checkpoint_blocks),
        token_blocks,
        ..batch
    }
}
