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

/// Bytes of the kernel workspace a test lends a forward's appended context
/// (`evoserve::context::Pages::workspace`): what a profile run's attention kernels carve their
/// scratch from, as the rank's cache reserves it for a deployment.
pub const WORKSPACE_BYTES: usize = 1 << 20;

/// The batch of one forward (`decode` = true for decode, false for prefill) over pages of
/// `page_size` tokens whose rows read at most `max_kv_len` keys: `columns` holds its `positions`,
/// `seq_lens`, `query_offsets` and `logits_rows`, in that order, and `ngram` the
/// tokens' ids and the ids before each row (`TokenBatch::token_history`) for a model that reads
/// them.
#[expect(
    clippy::expect_used,
    reason = "a test's offsets state at least one row, whose spans they hold"
)]
pub fn batch(
    decode: bool,
    columns: [Tensor; 4],
    ngram: Option<(Tensor, Tensor)>,
    page_size: u32,
    max_kv_len: u32,
) -> TokenBatch {
    let [positions, seq_lens, query_offsets, logits_rows] = columns;
    let num_tokens = positions.elem_count() as u32;
    let (token_ids, token_history) = ngram.unzip();

    TokenBatch {
        positions,
        seq_lens,
        queries: nn::spans(&query_offsets).expect("the rows' spans of their offsets"),
        query_offsets,
        logits_rows,
        decode,
        page_size,
        num_tokens,
        max_kv_len,
        content: None,
        live_tokens: None,
        token_ids,
        token_history,
        state_offsets: None,
        state_lens: None,
        state_pages: None,
        checkpoints: None,
        checkpoint_pages: None,
        token_pages: None,
        parents: None,
        draws: None,
        following: None,
        draft: None,
        draft_rows: None,
    }
}

/// `batch` with the state rows of a model that declares an overwritten context: `columns` holds
/// the state rows' `state_offsets`, `state_lens`, `state_pages`, `checkpoints` and
/// `checkpoint_pages`, in that order, and `token_pages` the page of each layer field each token
/// of a verification keeps the state after it in (`nn::TokenBatch` states each column).
pub fn with_state(
    batch: TokenBatch,
    columns: [Tensor; 5],
    token_pages: Option<Tensor>,
) -> TokenBatch {
    let [
        state_offsets,
        state_lens,
        state_pages,
        checkpoints,
        checkpoint_pages,
    ] = columns;

    TokenBatch {
        state_offsets: Some(state_offsets),
        state_lens: Some(state_lens),
        state_pages: Some(state_pages),
        checkpoints: Some(checkpoints),
        checkpoint_pages: Some(checkpoint_pages),
        token_pages,
        ..batch
    }
}
