//! The ledger: the authoritative record of every resource and of every fragment lent out of it
//! (`specs/ownership.md` §4.2 and Part II §II.4).

pub mod algebra;

pub use algebra::{Element, WHOLE};
