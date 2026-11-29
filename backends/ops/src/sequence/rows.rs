//! `copy_pages`: the copies of an overwritten context's pages inside the device arena, every
//! layer field in one call (`evoserve::context::CopyPages`, whose kernel a package registers).
//!
//! ```text
//! arena[into[f, r] ..][.. bytes[f]] = arena[from[f, pick[r]] ..][.. bytes[f]]
//!     pick[r] ≥ 0, both offsets name a page (non-negative as I64) and differ
//! ```
//!
//! The page columns are I64 byte offsets into the arena, `u64::MAX` for no page.

use crate::Op;
use crate::Operand;

/// The arguments of `copy_pages`, in the order of `evoserve::context::CopyPagesArgs`.
#[derive(Clone, crate::Args)]
#[listed]
pub struct PagesArgs {
    /// `[arena bytes]` u8: the device arena, written in place.
    #[written]
    pub arena: Operand,
    /// `[fields, rows]` i64: each row's page of each field that receives a copy.
    pub into: Operand,
    /// `[fields, sources]` i64: the pages a row's copy may come from.
    pub from: Operand,
    /// `[rows]` i32: the column of `from` each row's copy comes from, −1 for none.
    pub pick: Operand,
    /// `[fields]` i64: the bytes of one page of each field.
    pub bytes: Operand,
}

/// Copies an overwritten context's pages inside the device arena.
pub struct CopyPages;

impl Op for CopyPages {
    const NAME: &'static str = "copy_pages";

    type Args<'a> = PagesArgs;
}
