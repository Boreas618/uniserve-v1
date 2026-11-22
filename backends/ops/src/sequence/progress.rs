//! A step's inputs from the requests' progress on the device (`evoserve::progress`).
//!
//! What a request has computed and what it continues from lives on the device, one row of each
//! table a request slot: its length, and the tokens its next step holds (the token it continues
//! from, then the tokens a function proposed after it) with each one's parent and the first one's
//! rotary position. Every
//! step begins with this operator, which computes from that progress and from what the host stages
//! (each row's slot, tokens and extent, a prompt row's tokens and positions, each row's random
//! stream) the step's token ids, parents, rotary positions, cache slots, draws and lengths. The
//! progress is the worker's: `ops` names it, allocates nothing and keeps nothing.

use crate::Op;
use crate::operand::Operand;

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
