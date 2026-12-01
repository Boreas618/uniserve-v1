//! The operators of a DSpark drafter (`crate::nn::dspark`): the block it drafts after each row of
//! a step ([`DraftBlock`]) and the cache slots of that block ([`BlockSlots`]), and the steps of its
//! Markov chain over one rank's vocabulary shard: the greedy step ([`MarkovArgmax`]), the
//! corrected logits of one depth ([`MarkovCorrect`]), one draw of each row from them
//! ([`MarkovSample`]), and one draw of each row on the rank's shard alone ([`MarkovShardDraw`]),
//! which the ranks reduce as the greedy step's pairs.
//!
//! The chain corrects the base logits of each depth `d`, the target's head over the block's
//! hidden state at `d`, with the Markov head's bias for the token drafted at the depth before
//! (the anchor at depth 0), a product of rank `r`:
//!
//! ```text
//! bias(prev)   = head · embed[prev]        head: the shard's [columns, r] rows; embed: [vocabulary, r]
//! corrected    = step(step(base) + step(bias))
//! ```
//!
//! `step` rounds to the chain's step type: none for an FP32 chain (DeepSeek-V4.1's), BF16 for a
//! chain whose reference adds a BF16 base and a BF16 bias in BF16 (SGLang's vanilla Markov head
//! over a BF16 head, Ergo's). Base logits are `[rows · depths, stride]` F32, row `r`'s depth `d`
//! at row `r · depths + d`, `stride` the shard's padded width.

operator! {
    /// The greedy step of a Markov chain, fused: each row's largest corrected logit on the rank's
    /// shard, `best` `[rows, 2]` I32 holding its value's bits and its global token id (the lowest
    /// among equals), which the ranks reduce (`ReduceArgmax`).
    ///
    /// `embed` `[vocabulary, r]` and `head` `[columns, r]` are BF16, `prev` `[rows]` U32 the
    /// tokens drafted at the depth before, `base` the base logits; `columns` is the shard's held
    /// columns, `first` its first token id, `depth` the depth and `depths` the depths of `base`.
    /// `rounded` is 1 for a BF16 step (`bf16(bf16(base) + bf16(bias))`) and 0 for an FP32 step.
    MarkovArgmax, MarkovArgmaxArgs = "markov_argmax" {
        embed: read,
        prev: read,
        head: read,
        base: read,
        best: write,
        columns: integer,
        first: integer,
        depth: integer,
        depths: integer,
        rounded: integer,
    }
}

operator! {
    /// The whole greedy Markov chain over `depths` depths, reduced over the ranks of `axis`:
    /// `drafts` `[rows, depths]` U32, row `r`'s draft at depth `d` the largest corrected logit
    /// over every rank's shard (the lowest token among equals) with depth `d − 1`'s draft (the
    /// row's anchor in `anchors` `[rows]` U32 at depth 0) as the previous token, as `depths`
    /// [`MarkovArgmax`] steps each followed by a reduction of their pairs over `axis` compute it.
    /// `ranks` is the ranks of `axis` the vocabulary is split over; the other operands are
    /// [`MarkovArgmax`]'s.
    MarkovChain, MarkovChainArgs = "markov_chain" {
        axis: integer,
        embed: read,
        anchors: read,
        head: read,
        base: read,
        drafts: write,
        columns: integer,
        first: integer,
        depths: integer,
        ranks: integer,
        rounded: integer,
    }
}

operator! {
    /// One depth's corrected logits on the rank's shard, `out` `[rows, stride]` F32: the shard's
    /// `columns` held columns, then `-inf` up to `stride`. `rounded` is 1 for a BF16 step and 0
    /// for an FP32 one; the other operands are [`MarkovArgmax`]'s.
    MarkovCorrect, MarkovCorrectArgs = "markov_correct" {
        embed: read,
        prev: read,
        head: read,
        base: read,
        out: write,
        columns: integer,
        depth: integer,
        depths: integer,
        rounded: integer,
    }
}

operator! {
    /// One draft of each row from its whole corrected logits, `logits` `[rows, vocabulary]` F32,
    /// into `tokens` `[rows]` U32: at a temperature of zero (`temperatures` `[rows]` F32) the
    /// largest logit, the lowest token among equals; otherwise the first token whose running
    /// mass in token order exceeds `uniforms[r] · Σ q` under `q = softmax(logits / T)` in FP32,
    /// a draw from `q` by the row's uniform in `[0, 1)`.
    ///
    /// With `keeps` set, row `r`'s distribution (`q`, or one-hot at a temperature of zero) is
    /// written to row `r` of `distributions` (rows `[rows, ≥ vocabulary]` F32, unit-strided, a
    /// view of a proposal's distributions at one depth), and the draw reads the values written:
    /// a draft follows its written distribution to the FP32 rounding of the running sum. Without
    /// it nothing is written and `distributions` is not read.
    MarkovSample, MarkovSampleArgs = "markov_sample" {
        logits: read,
        temperatures: read,
        uniforms: read,
        distributions: write,
        tokens: write,
        keeps: integer,
    }
}

operator! {
    /// One draw of each row on this rank's vocabulary shard of one depth's corrected logits,
    /// `logits` `[rows, stride]` F32 (held `columns`, the first `first`'s token id), by the
    /// Gumbel-max rule: `best` `[rows, 2]` I32 holds the shard's largest key's bits and its global
    /// token id, the lowest among equals, which the ranks reduce (`ReduceArgmax`) to the row's
    /// draft. A token's key is its logit at a temperature of zero (`temperatures` `[rows]` F32),
    /// so the draft is the largest logit as [`MarkovSample`]'s, and otherwise its logit over the
    /// temperature plus a standard Gumbel variate of the Philox stream the row's uniform
    /// (`uniforms` `[rows]` F32) seeds, at the token's id: the draft is a draw from
    /// `softmax(logits / T)`, the law [`MarkovSample`] draws from, a function of the row's
    /// uniform alone, and no rank holds the whole logits. It states no distribution.
    MarkovShardDraw, MarkovShardDrawArgs = "markov_shard_draw" {
        logits: read,
        temperatures: read,
        uniforms: read,
        best: write,
        columns: integer,
        first: integer,
    }
}

operator! {
    /// The block a DSpark drafter drafts after each row of a step, `width` tokens a row: the
    /// anchor, the token the step commits after the row's last standing token (in a
    /// verification, `commit` bound, the last whose flag is set, its anchor `chosen` there, the
    /// committed tokens `[tokens]`; in a forward the row's last token, its anchor the prompt
    /// token after it in `following` where one is stated and otherwise `chosen` at the token's
    /// logits row, `[logits]`), then `mask` tokens, at the positions after the last standing
    /// one.
    ///
    /// Writes each row's `anchors` `[rows]` U32, the block's `ids` and `positions` `[rows,
    /// width]`, the coordinates a layer attends the block at as `width` strided queries a row
    /// (`lengths` `[rows]`, the keys through the block's last; `offsets` `[rows + 1]`;
    /// `queries` `[rows]`), the row's `temperatures` `[rows]` F32 (zero for a row that takes its
    /// largest logit: temperature zero, top-k width one, a step that lends no `parameters`),
    /// its draft `uniforms` `[draws, rows]` F32 (draws `2 + d` of its last standing token, `[2 +
    /// draws, tokens]` in `draws`; as many as both hold), and the drafts' chain `parents` `[rows,
    /// width]` I32. A row of no tokens holds no queries and no keys.
    DraftBlock, DraftBlockArgs = "draft_block" {
        positions: read,
        offsets: read,
        logits: read,
        chosen: read,
        commit: read,
        following: read,
        parameters: read,
        draws: read,
        anchors: write,
        ids: write,
        block_positions: write,
        lengths: write,
        block_offsets: write,
        queries: write,
        temperatures: write,
        uniforms: write,
        parents: write,
        mask: integer,
        vocabulary: integer,
    }
}

operator! {
    /// The cache slot of each token of each row's block (`positions` `[rows, width]` I32) in one
    /// layer of an appended context, through that layer's lent page `tables` and `writable`
    /// bits (`[rows, pages]` U32, `evoserve::context::pages`) of blocks of `page` positions:
    /// `slots` `[rows, width]` U32, `u32::MAX` where the table holds no page the step may write
    /// and for a row of no `queries`.
    BlockSlots, BlockSlotsArgs = "block_slots" {
        tables: read,
        writable: read,
        positions: read,
        queries: read,
        slots: write,
        page: integer,
    }
}
