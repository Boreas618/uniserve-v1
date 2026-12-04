//! Ownership defects, each written as the smallest code that commits it against HLSE's
//! interfaces, and how the core's ownership rules (`hlse_core::ledger`) stop it.
//!
//! The defects are the 17 of the HLSE core audit and the 29 historical KV-cache defects
//! of vLLM and SGLang that KVGuard collected (arXiv:2611.06138). Each one is rewritten as the
//! plugin or base code that would commit it in HLSE, and has one of four outcomes:
//!
//! - **compile error**: the rules make the code unwritable. The defect is a `compile_fail`
//!   doctest of this crate with the error code the compiler gives, beside a doctest of the same
//!   code without the defect, which compiles and runs, so the error is the rule's and not the
//!   scaffold's ([`audit`], [`kvguard`]).
//! - **ledger refusal**: the code compiles, its act reaches a ledger of the core as an input,
//!   and the ledger refuses it and changes nothing. The defect is a test in `tests/`.
//! - **trusted base**: the act happens inside a part the rules trust (a GPU kernel body, a
//!   backend performing an output, a toolchain); the item names the part. Where an
//!   interface of the core types part of the act (a result made only by consuming its effect),
//!   a doctest shows that part, which does not compile, and the act itself, which does.
//! - **pending**: the interface that would stop it is not built yet; the item names what it
//!   waits for, and a test shows the core part already built where there is one.
//!
//! The crate takes the core as a backend takes it, without the `verification` feature, so the
//! trace constructors of `connections::recorded` do not exist here and a permit can only be
//! obtained from the machine.

pub mod audit;
pub mod kvguard;
