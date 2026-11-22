//! The requests' progress on the device (`evoserve::progress`): the operator a step begins with,
//! which prepares the step's inputs from the progress, and the two the base calls after the step's
//! forward, which advance the progress by what the step's function stated.
//!
//! What a request has computed and what it continues from lives on the device, one row of each
//! table a request slot: its length, and the tokens its next step holds (the token it continues
//! from, then the tokens a function proposed after it) with each one's parent and the first one's
//! rotary position. Every step begins with `prepare_inputs`, which computes from that progress and
//! from what the host stages (each row's slot, tokens and extent, a prompt row's tokens and
//! positions, each row's random stream) the step's token ids, parents, rotary positions, cache
//! slots, draws and lengths. After the forward, `commit` applies the step's commit flags and
//! proposal to the progress, and `compact_entries` moves the cache entries of a tree's standing
//! path that `commit` compacted to a prefix of its row. The progress is the worker's: `ops` names
//! it, allocates nothing and keeps nothing.

use crate::Op;
use crate::kernel::{Argument, Listed};
use crate::operand::Operand;

/// A tensor a call reads when the caller lends one: it crosses as the tensor, or as the integer 0
/// that names no handle, which the package's declaration of the operator reads back as an unbound
/// tensor (`evoserve::kernel::Arg::read_bound`).
#[derive(Clone, Debug, Default)]
pub struct Lent(pub Option<Operand>);

impl Listed for Lent {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        into.push(match &self.0 {
            Some(operand) => Argument::Read(operand),
            None => Argument::Integer(0),
        });
    }
}

/// The arguments of `prepare_inputs`, in the order of `evoserve::progress::PrepareArgs`.
#[derive(Clone, ops::Args)]
#[listed]
pub struct PrepareArgs {
    /// `[slots]` i32: each slot's length.
    pub lengths: Operand,
    /// `[slots, width]` u32: the tokens each slot's next step holds, in tree order.
    pub future: Operand,
    /// `[slots, width]` i32: each future token's parent among the slot's, −1 for column 0.
    pub future_parents: Operand,
    /// `[slots]` i32: the rotary position of each slot's first future token.
    pub logical: Operand,
    /// `[slots]` i32: the draw position of each slot's first future token.
    pub sampling: Operand,
    /// `[rows, 8]` u32: each row's slot, first token, tokens, extent in the step's layout, a
    /// staged row's first draw and cache positions (`u32::MAX` to continue at the slot's length),
    /// state checkpoint flags (`bit 0 = keep every block`, `bit 1 = keep exact end`), and
    /// checkpoint interval in tokens.
    pub rows: Operand,
    /// `[tokens]` u32: the ids the host stages, `u32::MAX` for a token the device supplies.
    pub staged: Operand,
    /// `[tokens]` i32: the rotary positions of the staged tokens.
    pub staged_positions: Operand,
    /// `[tokens]` u32: the cache slots of the staged tokens.
    pub staged_slots: Operand,
    /// `[rows, pages]` u32: each row's page table, the call's own.
    pub tables: Operand,
    /// `[rows, pages]` u32: each entry's writable bit, nonzero where a batch may write it.
    pub writable: Operand,
    /// `[rows, 2]` u32: each row's random stream, the low and high words of its key.
    pub seeds: Operand,
    /// `[rows, state_pages]` u32: each row's writable state checkpoint block table (`u32::MAX`
    /// where unmapped or read-only); unread when `state_page == 0`.
    pub state_tables: Operand,
    /// `[tokens]` u32: receives each token's id.
    #[written]
    pub ids: Operand,
    /// `[tokens]` i32: receives each token's parent among its row's tokens.
    #[written]
    pub parents: Operand,
    /// `[tokens]` i32: receives each token's rotary position.
    #[written]
    pub positions: Operand,
    /// `[tokens]` u32: receives each token's cache slot.
    #[written]
    pub slots: Operand,
    /// `[2, tokens]` f32: receives each token's sampling and acceptance draws.
    #[written]
    pub draws: Operand,
    /// `[sequences]` u32: receives the keys each of the first `sequences` rows' last token sees.
    #[written]
    pub seq_lens: Operand,
    /// `[rows]` u32: receives the token position each row checkpoints its recurrent state at.
    #[written]
    pub checkpoints: Operand,
    /// `[rows]` u32: receives the physical block each row writes its state checkpoint into.
    #[written]
    pub checkpoint_blocks: Operand,
    /// `[rows]` u32: receives 1 for a row whose device-placed tokens name an entry it may not
    /// write, 0 otherwise.
    #[written]
    pub refused: Operand,
    /// The tokens of a page of `tables`.
    pub page: u64,
    /// The tokens per state checkpoint block of `state_tables`; `0` disables checkpoints.
    pub state_page: u64,
    /// `[rows]` u32: for a staged row, the prompt token after its last staged token; `u32::MAX`
    /// when the row ends the prompt or continues from the device.
    pub staged_following: Operand,
    /// `[tokens]` u32: receives the token after each token: the next staged token, for a staged
    /// row's last its `staged_following`; `u32::MAX` for a token whose following token the step
    /// chooses.
    #[written]
    pub following: Operand,
    /// `[tokens]` i32: receives each token's draw position.
    #[written]
    pub drawn: Operand,
}

/// Prepare a step's inputs from the requests' progress.
pub struct PrepareInputs;

impl Op for PrepareInputs {
    const NAME: &'static str = "prepare_inputs";

    type Args<'a> = PrepareArgs;
}

/// The arguments of `commit`, in the order of `evoserve::progress::CommitArgs`.
///
/// `rows` and `slots + 1` count as in [`PrepareArgs`]; `logits` counts the step's logits rows and
/// `width` the tokens a slot's future holds.
#[derive(Clone, ops::Args)]
#[listed]
pub struct CommitArgs {
    /// `[rows, 8]` u32: the step's [`PrepareArgs::rows`]; read for slot (field 0, `u32::MAX` for a
    /// padding row), first token (1), count (2) and staged start (5, `u32::MAX` for a row that
    /// continues from the device).
    pub rows: Operand,
    /// `[rows, 3]` u32: each row's first logits row, its number of logits rows, and its flags
    /// (bit 0: its committed tokens count toward its penalties).
    pub sampled: Operand,
    /// `[logits]` u32: the token the step chose after each logits row's position.
    pub tokens: Operand,
    /// `[logits]` u32: whether each logits row's position stands; unlent, every one stands.
    pub commit: Lent,
    /// `[rows, width - 1]` u32: each row's proposal for its next step; unlent, none.
    pub proposal: Lent,
    /// `[rows, width - 1]` i32: each proposed token's parent among the proposal, −1 for one that
    /// follows the next token; lent with `proposal`.
    pub proposal_parents: Lent,
    /// `[tokens]` i32: each token's rotary position ([`PrepareArgs::positions`]).
    pub positions: Operand,
    /// `[tokens]` i32: each token's draw position ([`PrepareArgs::drawn`]).
    pub drawn: Operand,
    /// `[tokens]` i32: each token's parent among its row's ([`PrepareArgs::parents`]).
    pub parents: Operand,
    /// `[tokens]` u32: each token's cache slot ([`PrepareArgs::slots`]).
    pub slots: Operand,
    /// `[rows]` u32: each row's live state block; unlent for a model without an overwritten
    /// context.
    pub live_blocks: Lent,
    /// `[tokens]` u32: the block holding the state after each token of a row of stride > 1;
    /// unlent with `live_blocks`, and for a step of stride 1.
    pub token_blocks: Lent,
    /// `[slots + 1]` i32: each slot's length.
    #[written]
    pub lengths: Operand,
    /// `[slots + 1, width]` u32: each slot's future tokens.
    #[written]
    pub future: Operand,
    /// `[slots + 1, width]` i32: each future token's parent.
    #[written]
    pub future_parents: Operand,
    /// `[slots + 1]` i32: the rotary position of each slot's first future token.
    #[written]
    pub logical: Operand,
    /// `[slots + 1]` i32: the draw position of each slot's first future token.
    #[written]
    pub sampling: Operand,
    /// `[slots, vocabulary]` i32: each slot's penalty counts.
    #[written]
    pub penalties: Operand,
    /// `[rows]` u32: receives the positions each row committed, `u32::MAX` for a row error.
    #[written]
    pub committed: Operand,
    /// `[rows]` i32: receives the state block each row's live state is copied from, −1 for none.
    #[written]
    pub state_from: Operand,
    /// `[rows]` i32: receives the live block that copy writes, −1 for none.
    #[written]
    pub state_into: Operand,
    /// `[tokens]` i32: receives the step token index each compacted entry moves from, −1 for none.
    #[written]
    pub cache_from: Operand,
    /// `[tokens]` i32: receives the step token index each compacted entry moves into, −1 for none.
    #[written]
    pub cache_into: Operand,
    /// The tokens of a row of `penalties`.
    pub vocabulary: u64,
}

/// Apply a step's commit flags and proposal to the requests' progress.
pub struct Commit;

impl Op for Commit {
    const NAME: &'static str = "commit";

    type Args<'a> = CommitArgs;
}

/// The arguments of `compact_entries`, in the order of `evoserve::progress::CompactEntriesArgs`.
#[derive(Clone, ops::Args)]
#[listed]
pub struct CompactEntriesArgs {
    /// One appended context's fields of every layer, each a `[units, page, entry]` view whose entry
    /// of cache slot `unit · page + offset` is unit-strided: moved in place.
    #[written]
    pub views: Vec<Operand>,
    /// `[rows, 8]` u32: the step's [`PrepareArgs::rows`] (slot, first token, count).
    pub rows: Operand,
    /// `[tokens]` u32: the context's cache slot of each token of the step, under its own table.
    pub slots: Operand,
    /// `[tokens]` i32: the step token index each move writes ([`CommitArgs::cache_into`]).
    pub into: Operand,
    /// `[tokens]` i32: the step token index each move reads ([`CommitArgs::cache_from`]).
    pub from: Operand,
}

/// Move one appended context's cache entries of the paths `commit` compacted, each row's moves in
/// order.
pub struct CompactEntries;

impl Op for CompactEntries {
    const NAME: &'static str = "compact_entries";

    type Args<'a> = CompactEntriesArgs;
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;
    use tensor::DType;

    use super::*;

    #[test]
    fn a_tensor_the_caller_lends_none_of_crosses_as_no_handle() {
        // A package's declaration reads the integer 0 back as an unbound tensor and a read as
        // the tensor (`evoserve::kernel::Arg::bound`).
        let (unlent, lent) = (
            Lent(None),
            Lent(Some(Operand::new(
                DevicePtr::from_address(0x1000),
                DType::U32,
                &[4],
            ))),
        );
        let mut listed = Vec::new();
        unlent.list(false, &mut listed);
        lent.list(true, &mut listed);

        let [Argument::Integer(0), Argument::Read(read)] = listed[..] else {
            panic!("an unlent tensor and a lent one crossed as {listed:?}");
        };
        assert_eq!(read.ptr.address(), 0x1000);
    }
}
