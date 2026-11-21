//! A request's progress on the device, and the operator that prepares a step's inputs from it.
//!
//! What a request has computed and what it continues from lives on the device, one row of each
//! table a request slot: its **length** (the cache positions it computed) and its **future**,
//! the tokens its next step holds: the token it continues from, then the tokens a function
//! **proposed** after it, each with its **parent** among them, and the first one's rotary
//! position. Every step reads the progress and the
//! base advances it with what the step's function states ([`Outputs::commit`],
//! [`Outputs::propose`]). The host learns a step's results after the step (`Request::computed`,
//! `Request::in_flight`), so no step waits for the one before it.
//!
//! Every step begins with [`PrepareInputs`]: from the progress of the slot each row continues and
//! from what the host stages for the step (each row's slot and token count, a prompt row's prompt
//! tokens and their rotary positions, each row's random stream), it computes the step's token
//! ids, their parents, rotary positions, cache slots and random draws. Each is a function of a
//! position: a cache slot is a lookup of the slot's page table, a draw is Philox4x32-10 at the
//! request's key and the position of the token it chooses (the base's `philox` addressing), so
//! the host enumerates nothing. A row continues either from its staged prompt tokens or from its
//! progress on the device, whichever its staged ids name:
//!
//! ```text
//! staged row    ids[t]       = staged[t]
//!               parents[t]   = t − 1 within the row (−1 for its first)
//!               positions[t] = staged_positions[t]
//!               slots[t]     = staged_slots[t]
//!               drawn[t]     = draw + t
//! device row    ids[t]       = future[slot, t]                    0 past the slot's proposals
//!               parents[t]   = future_parents[slot, t]           −1 for t = 0; a chain, or a tree
//!               positions[t] = logical + depth(t)                 depth(first) = 0
//!               drawn[t]     = sampling + depth(t)
//!               cache[t]     = length + t
//!               slots[t]     = tables[row, cache[t] / page] · page + cache[t] % page
//!                              where writable[row, cache[t] / page] ≠ 0, NO_SLOT elsewhere
//!                              (past the table, no page, or a page no batch may write)
//!               refused[r]   = 1 when a token of the row takes NO_SLOT so, 0 otherwise
//! every row     seq_lens[r]  = start + count                      start: staged, or the slot's length
//!               draws[s, t]  = Philox(key, drawn[t], stage s)     s = 0 sampling, 1 acceptance
//! ```
//!
//! [`Outputs::commit`]: crate::model::Outputs::commit
//! [`Outputs::propose`]: crate::model::Outputs::propose

use crate::Result;
use crate::compute::Arg;
use crate::kernel::{Op, listed};
use crate::tensor::Tensor;

/// The operator the base calls at every step's start: a step's inputs from the requests'
/// progress (module documentation). Its built-in kernel is a package's like any other, so a
/// change to how inputs are laid out is a kernel update.
pub struct PrepareInputs;

/// The arguments of [`PrepareInputs`]. `slots` counts the request slots and the padding row a
/// row on no slot reads, `rows` the step's rows, `tokens` its tokens, `width` the most tokens a
/// slot's next step holds: its future token and the proposals after it.
pub struct PrepareArgs<'a> {
    /// `[slots]` I32: each slot's length, the cache position its next token takes.
    pub lengths: &'a Tensor,
    /// `[slots, width]` U32: the tokens each slot's next step holds, in tree order: column 0
    /// the token the slot continues from, the others the tokens proposed after it.
    pub future: &'a Tensor,
    /// `[slots, width]` I32: each future token's parent among the slot's future tokens, −1 for
    /// column 0; read for the columns a row computes.
    pub future_parents: &'a Tensor,
    /// `[slots]` I32: the rotary position of each slot's first future token.
    pub logical: &'a Tensor,
    /// `[slots]` I32: the draw position of each slot's first future token, the position of the
    /// token its choice is.
    pub sampling: &'a Tensor,
    /// `[rows, 8]` U32: each row's slot (its row of the slot tables), its first token among the
    /// step's, its token count, the tokens it takes in the step's layout (its padding included),
    /// for a staged row the draw and cache positions of its first token (`u32::MAX` for the cache
    /// position of a row that continues at its slot's length), its recurrent-state checkpoint
    /// flags (`bit 0 = keep every block boundary`, `bit 1 = keep exact end`), and its checkpoint
    /// interval in tokens (`0` keeps every block boundary). A row on the device takes cache
    /// positions for all of its count, its future tokens' ids for the first `width`.
    pub rows: &'a Tensor,
    /// `[tokens]` U32: the token ids the host stages, a prompt row's prompt tokens; `u32::MAX`
    /// for a token of a row that continues from its progress on the device.
    pub staged: &'a Tensor,
    /// `[tokens]` I32: the rotary positions of the staged tokens, which a prompt's images give
    /// positions of their own; read for staged tokens only.
    pub staged_positions: &'a Tensor,
    /// `[tokens]` U32: the cache slots of the staged tokens, `u32::MAX` for one that writes none;
    /// read for staged tokens only.
    pub staged_slots: &'a Tensor,
    /// `[rows, pages]` U32: each row's page table, the call's own, the unit of each page of its
    /// keys and values (unit 0 for a page it holds none of).
    pub tables: &'a Tensor,
    /// `[rows, pages]` U32: each entry's writable bit, nonzero where a batch may write the
    /// page's block. A token of a row on the device writes only an entry whose bit is set.
    pub writable: &'a Tensor,
    /// `[rows, 2]` U32: each row's random stream, the low and high words of its key.
    pub seeds: &'a Tensor,
    /// `[rows, state_pages]` U32: each row's writable recurrent-state checkpoint block table
    /// (`u32::MAX` where a block is unmapped or read-only); unread when `state_page == 0`.
    pub state_tables: &'a Tensor,
    /// `[tokens]` U32: receives each token's id.
    pub ids: &'a mut Tensor,
    /// `[tokens]` I32: receives each token's parent among its row's tokens, −1 for the first.
    pub parents: &'a mut Tensor,
    /// `[tokens]` I32: receives each token's rotary position.
    pub positions: &'a mut Tensor,
    /// `[tokens]` U32: receives the cache slot each token's keys and values are written at;
    /// `u32::MAX` past its row's tokens and where the table holds no page.
    pub slots: &'a mut Tensor,
    /// `[2, tokens]` F32: receives each token's sampling and acceptance draws, at the position
    /// of the token its choice is.
    pub draws: &'a mut Tensor,
    /// `[rows]` U32: receives the keys each row's last token sees, its length and its tokens.
    pub seq_lens: &'a mut Tensor,
    /// `[rows]` U32: receives the token position each row checkpoints its recurrent state at
    /// (`0` for no checkpoint).
    pub checkpoints: &'a mut Tensor,
    /// `[rows]` U32: receives the physical block each row writes its recurrent-state checkpoint
    /// into (`u32::MAX` for no block).
    pub checkpoint_blocks: &'a mut Tensor,
    /// `[rows]` U32: receives 1 for a row a token of which, placed on the device, names an entry
    /// it may not write (past the table, without a page, or whose writable bit is clear) and so
    /// writes nothing; 0 for every other row. The base fails the row's call on it.
    pub refused: &'a mut Tensor,
    /// The tokens of a page of `tables`.
    pub page: usize,
    /// The tokens per recurrent-state checkpoint block of `state_tables`; `0` disables device
    /// checkpoint calculation and writes `0` / `u32::MAX`.
    pub state_page: usize,
}

impl Op for PrepareInputs {
    const NAME: &'static str = "prepare_inputs";
    type Args<'a> = PrepareArgs<'a>;

    fn arguments<'a>(arguments: &'a mut PrepareArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.lengths),
            Arg::Read(arguments.future),
            Arg::Read(arguments.future_parents),
            Arg::Read(arguments.logical),
            Arg::Read(arguments.sampling),
            Arg::Read(arguments.rows),
            Arg::Read(arguments.staged),
            Arg::Read(arguments.staged_positions),
            Arg::Read(arguments.staged_slots),
            Arg::Read(arguments.tables),
            Arg::Read(arguments.writable),
            Arg::Read(arguments.seeds),
            Arg::Read(arguments.state_tables),
            Arg::Write(arguments.ids),
            Arg::Write(arguments.parents),
            Arg::Write(arguments.positions),
            Arg::Write(arguments.slots),
            Arg::Write(arguments.draws),
            Arg::Write(arguments.seq_lens),
            Arg::Write(arguments.checkpoints),
            Arg::Write(arguments.checkpoint_blocks),
            Arg::Write(arguments.refused),
            Arg::from(arguments.page),
            Arg::from(arguments.state_page),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<PrepareArgs<'a>> {
        let [
            lengths,
            future,
            future_parents,
            logical,
            sampling,
            rows,
            staged,
            staged_positions,
            staged_slots,
            tables,
            writable,
            seeds,
            state_tables,
            ids,
            parents,
            positions,
            slots,
            draws,
            seq_lens,
            checkpoints,
            checkpoint_blocks,
            refused,
            page,
            state_page,
        ] = listed(Self::NAME, arguments)?;
        Ok(PrepareArgs {
            lengths: lengths.read()?,
            future: future.read()?,
            future_parents: future_parents.read()?,
            logical: logical.read()?,
            sampling: sampling.read()?,
            rows: rows.read()?,
            staged: staged.read()?,
            staged_positions: staged_positions.read()?,
            staged_slots: staged_slots.read()?,
            tables: tables.read()?,
            writable: writable.read()?,
            seeds: seeds.read()?,
            state_tables: state_tables.read()?,
            ids: ids.write()?,
            parents: parents.write()?,
            positions: positions.write()?,
            slots: slots.write()?,
            draws: draws.write()?,
            seq_lens: seq_lens.write()?,
            checkpoints: checkpoints.write()?,
            checkpoint_blocks: checkpoint_blocks.write()?,
            refused: refused.write()?,
            page: page.integer()?,
            state_page: state_page.integer()?,
        })
    }
}

/// Judges which proposed tokens of a verification step stand, for chains and trees under either
/// exact-equality (`rates[0] < 0`) or synthetic (`rates[0] >= 0`) acceptance.
pub struct Accept;

/// The arguments of [`Accept`].
pub struct AcceptArgs<'a> {
    /// `[tokens]` U32: the target's chosen token at each position of the step.
    pub chosen: &'a Tensor,
    /// `[tokens]` U32: the step's input token ids (`Batch::ids`).
    pub ids: &'a Tensor,
    /// `[tokens]` I32: each token's parent among its row's tokens (`Batch::parents`), `-1` for
    /// the root and for columns carrying no proposal.
    pub parents: &'a Tensor,
    /// `[rows + 1]` U32: where each row's tokens begin in `ids`/`chosen`/`parents`, with the
    /// total after the last (`Batch::offsets`).
    pub offsets: &'a Tensor,
    /// `[drafts]` F32: conditional acceptance rates per draft depth (`0..drafts`); `rates[0] < 0`
    /// selects standard exact-equality acceptance, `rates[0] >= 0` selects synthetic acceptance.
    pub rates: &'a Tensor,
    /// `[2, tokens]` F32: the step's Philox uniform draws (`Batch::draws`), row 1 used for
    /// synthetic acceptance.
    pub draws: &'a Tensor,
    /// `[tokens]` U32: receives `1` for every standing (committed) position and `0` for every
    /// rejected or padding position.
    pub commit: &'a mut Tensor,
    /// `[tokens]` U32: receives each position's committed token (`ids[start + c]` when position
    /// `k` has standing child `c`, else `chosen[start + k]`).
    pub committed: &'a mut Tensor,
}

impl Op for Accept {
    const NAME: &'static str = "accept";
    type Args<'a> = AcceptArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AcceptArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.chosen),
            Arg::Read(arguments.ids),
            Arg::Read(arguments.parents),
            Arg::Read(arguments.offsets),
            Arg::Read(arguments.rates),
            Arg::Read(arguments.draws),
            Arg::Write(arguments.commit),
            Arg::Write(arguments.committed),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AcceptArgs<'a>> {
        let [chosen, ids, parents, offsets, rates, draws, commit, committed] =
            listed(Self::NAME, arguments)?;
        Ok(AcceptArgs {
            chosen: chosen.read()?,
            ids: ids.read()?,
            parents: parents.read()?,
            offsets: offsets.read()?,
            rates: rates.read()?,
            draws: draws.read()?,
            commit: commit.write()?,
            committed: committed.write()?,
        })
    }
}
