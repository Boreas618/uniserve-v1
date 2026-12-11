//! Cache block sizing helpers for overwritten contexts.

/// The blocks of an overwritten context a running request holds beside its checkpoints, in a
/// deployment whose function proposes `proposed` tokens after a row's next one, so that a row
/// continued from the device takes a stride of `proposed + 1` tokens: its live block, and for a
/// stride above one a block per token beside it, which keeps the state after that token
/// (`runner::step::stage`, state blocks).
pub const fn state_blocks(proposed: u32) -> u32 {
    if proposed > 0 { 1 + proposed + 1 } else { 1 }
}
