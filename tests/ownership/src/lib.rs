//! Ownership defects expressed as the smallest code that attempts each violation against
//! HLSE's public interfaces, and how `hlse_core`'s ownership rules stop it.
//!
//! Each covered invariant is checked in one of two ways:
//!
//! - **compile error**: the type system makes the violation unwritable. The defect is a
//!   `compile_fail` doctest with the compiler error code, paired with a passing doctest of the
//!   valid code without the violation so the failure is caused by the rule and not the scaffold
//!   ([`audit`], [`kvguard`]).
//! - **ledger refusal**: the code compiles, submits an invalid act to a core state machine, and
//!   the machine refuses it without changing state (`tests/audit.rs`, `tests/kvguard.rs`).
//!
//! The crate depends on `hlse_core` without the `verification` feature, just as production
//! backends do, so trace-replay constructors are unavailable and every permit must be obtained
//! from the machine itself.

pub mod audit;
pub mod kvguard;
