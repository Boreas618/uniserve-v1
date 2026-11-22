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
//! tokens, their rotary positions and the prompt token after them, each row's random stream), it
//! computes the step's token ids, their parents, rotary positions, cache slots, draw positions,
//! random draws and following tokens. Each is a function of a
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
//!               following[t] = staged[t + 1]                      staged_following[row] for its last
//! device row    ids[t]       = future[slot, t]                    0 past the slot's proposals
//!               parents[t]   = future_parents[slot, t]           −1 for t = 0; a chain, or a tree
//!               positions[t] = logical + depth(t)                 depth(first) = 0
//!               drawn[t]     = sampling + depth(t)
//!               cache[t]     = length + t
//!               slots[t]     = tables[row, cache[t] / page] · page + cache[t] % page
//!                              where writable[row, cache[t] / page] ≠ 0, NO_SLOT elsewhere
//!                              (past the table, no page, or a page no batch may write)
//!               refused[r]   = 1 when a token of the row takes NO_SLOT so, 0 otherwise
//!               following[t] = u32::MAX                           the step chooses it
//! every row     seq_lens[r]  = start + count                      start: staged, or the slot's length
//!               draws[s, t]  = Philox(key, drawn[t], stage s)     s = 0 sampling, 1 acceptance
//! ```
//!
//! `following` is the input a context declared [`after`](crate::context::Context::after) its
//! positions embeds: the prompt's token after each staged token is known on the host, and a
//! token whose successor the step itself chooses (a device row's, a prompt's last) has none yet.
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
    /// `[rows]` U32: for a staged row, the prompt token after its last staged token; `u32::MAX`
    /// for a row that ends the prompt or continues from the device.
    pub staged_following: &'a Tensor,
    /// `[tokens]` U32: receives the token after each token: for a staged token the next staged
    /// one, or `staged_following[row]` after the row's last; `u32::MAX` for a token whose
    /// following token this step chooses (a device row's, a prompt's last).
    pub following: &'a mut Tensor,
    /// `[tokens]` I32: receives each token's draw position, the position of the token its choice
    /// is (`drawn[t]` of the module documentation), which the step's commit reads.
    pub drawn: &'a mut Tensor,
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
            Arg::Read(arguments.staged_following),
            Arg::Write(arguments.following),
            Arg::Write(arguments.drawn),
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
            staged_following,
            following,
            drawn,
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
            staged_following: staged_following.read()?,
            following: following.write()?,
            drawn: drawn.write()?,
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::mem::ManuallyDrop;

    use super::*;

    /// `N` tensors of handles `1..=N`, never released: they name storage no base holds.
    fn tensors<const N: usize>() -> [ManuallyDrop<Tensor>; N] {
        std::array::from_fn(|index| ManuallyDrop::new(Tensor::from_handle(index as u32 + 1)))
    }

    /// Each argument of a list as its access and its handle, or as its integer.
    fn described(arguments: &[Arg<'_>]) -> Vec<(&'static str, i128)> {
        arguments
            .iter()
            .map(|argument| match argument {
                Arg::Read(tensor) => ("read", i128::from(tensor.handle())),
                Arg::Write(tensor) => ("write", i128::from(tensor.handle())),
                Arg::Integer(value) => ("integer", *value),
                other => panic!("an operator's list holds no {other:?}"),
            })
            .collect()
    }

    /// A run of an expected argument list: tensors of the next handles, counted from 1 over the
    /// whole list, or one integer.
    enum Run {
        Read(u32),
        Write(u32),
        Integer(i128),
    }

    /// The argument list `runs` describe, as [`described`] states it.
    fn expected(runs: &[Run]) -> Vec<(&'static str, i128)> {
        let mut handle = 0;
        let mut next = |count: u32, access: &'static str| {
            (0..count)
                .map(|_| {
                    handle += 1;
                    (access, i128::from(handle))
                })
                .collect::<Vec<_>>()
        };

        runs.iter()
            .flat_map(|run| match *run {
                Run::Read(count) => next(count, "read"),
                Run::Write(count) => next(count, "write"),
                Run::Integer(value) => vec![("integer", value)],
            })
            .collect()
    }

    #[test]
    fn prepare_inputs_lists_its_arguments_in_order_and_reads_each_back_into_its_field() {
        let mut held = tensors::<25>();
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
            staged_following,
            following,
            drawn,
        ] = &mut held;
        let mut arguments = PrepareArgs {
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
            page: 16,
            state_page: 64,
            staged_following,
            following,
            drawn,
        };

        // The 13 tensors read, the 9 written and the two page sizes, then the following
        // token's tensor read and the two written.
        let list = PrepareInputs::arguments(&mut arguments);
        let runs = [
            Run::Read(13),
            Run::Write(9),
            Run::Integer(16),
            Run::Integer(64),
            Run::Read(1),
            Run::Write(2),
        ];
        assert_eq!(described(&list), expected(&runs));

        let read = PrepareInputs::from_arguments(list).unwrap();
        let fields = [
            read.lengths.handle(),
            read.future.handle(),
            read.future_parents.handle(),
            read.logical.handle(),
            read.sampling.handle(),
            read.rows.handle(),
            read.staged.handle(),
            read.staged_positions.handle(),
            read.staged_slots.handle(),
            read.tables.handle(),
            read.writable.handle(),
            read.seeds.handle(),
            read.state_tables.handle(),
            read.ids.handle(),
            read.parents.handle(),
            read.positions.handle(),
            read.slots.handle(),
            read.draws.handle(),
            read.seq_lens.handle(),
            read.checkpoints.handle(),
            read.checkpoint_blocks.handle(),
            read.refused.handle(),
            read.staged_following.handle(),
            read.following.handle(),
            read.drawn.handle(),
        ];
        assert_eq!(fields, std::array::from_fn(|index| index as u32 + 1));
        assert_eq!((read.page, read.state_page), (16, 64));
    }
}
