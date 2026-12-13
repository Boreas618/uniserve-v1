//! The permission ledger specification: the authoritative resource algebra ([`algebra`]), the
//! flat permission model and its transitions ([`model`]), and the five safety theorems
//! ([`theorems`]) that concrete core tables refine at verification time with zero runtime ledger
//! overhead.
//!
//! # The model
//!
//! The numbered definitions and rules this module and its submodules cite; the theorems are stated
//! and proved in [`theorems`] directly over [`model::View`].
//!
//! **Definition 1 (Resource).** A resource is anything two parties cannot freely act on at the same
//! time without error. The ledger's kinds (`hlse_core::ledger::ResourceKind`) are: a page (a byte
//! range of device or host memory that a kernel reads from one starting address), the next
//! positions of a request, one step of a group of GPUs, the unread or unsent bytes of a connection,
//! an in-flight copy or device batch, and the decision right at a mount point of the plugin
//! registry. Resources are drawn from and returned to quotas.
//!
//! **Definition 2 (Ledger and fragments).** Following Iris (Jung et al., JFP 2018), ownership is a
//! resource algebra: a partial commutative monoid whose elements combine, with a validity predicate
//! on the combinations ([`algebra`]). It has three kinds of element. `Excl(v)` is the whole of a
//! resource with value `v`; two exclusive elements never combine validly. `Frac(q, v)` with `0 < q
//! ≤ 1` is a fractional share (Boyland, SAS 2003; Bornat et al., POPL 2005) of agreed content `v`;
//! shares combine by adding `q`, validly only while the total stays within the whole. `Ag(v)` is
//! agreed, immutable content; two combine validly exactly when their values are equal. For every
//! resource the core holds an authoritative element `●a`, and every other party holds fragments
//! `◯b`; validity requires that the combination of all fragments of a resource is included in `a`.
//! The model follows the flat permission layout of Atmosphere (Chen et al., SOSP 2025): one map
//! from resource to its authoritative record and one map of fragments, each named by the generation
//! of the loan that lent it.
//!
//! **Definition 3 (Action).** An action of a party is a frame-preserving update of the fragment it
//! holds: `b ⇝ b'` such that for every frame `f`, if `b · f` is valid then `b' · f` is valid. A
//! holder of `Excl` may rewrite the value; a holder of a share may not. Replacing `Excl(v)` by
//! shares of `Ag(v)` is frame-preserving and is how content is published; recovering `Excl(v)`
//! requires collecting every share.
//!
//! **Definition 4 (Decision point).** The core's specification is a nondeterministic transition
//! system `S`. A decision point is a state in which more than one successor satisfies the
//! invariants. At a decision point the core lends the right to rearrange the resources involved to
//! the plugin mounted there; the plugin returns a rearrangement, which is a frame-preserving update
//! of the lent resources, and the core applies it. Every other step is determined by the core's
//! state and input.
//!
//! **Definition 5 (Loan).** Following the lifetime logic of RustBelt (Jung et al., POPL 2018),
//! lending a resource yields an inheritance: when the lifetime of the loan ends, the lender
//! recovers the resource. A loan's term (`hlse_core::ledger::Lifetime`) is a plugin call (`Call`), a
//! backend's completion event (`Completion`), a mount (`Mount`) or a cross-host operation
//! (`CrossHost`). A loan ends in exactly two ways: the borrower returns its fragment (a call
//! returns, a completion is reported), or the lender obtains evidence that the borrower has ended,
//! which only the lender's side can construct.
//!
//! - **Rule 1 (Conservation).** The fragments of every resource combine to at most one whole, and
//!   resources are created and destroyed only on the ledger, by drawing from and returning to a
//!   quota.
//!
//! - **Rule 2 (Shares).** Writing, freeing and reusing require the whole; reading requires a share;
//!   shared content is never written, and its name is computed from what determines its content.
//!
//! - **Rule 3 (Terms).** Every loan has a term, and a term ends only by return or by evidence of
//!   the borrower's end. A timeout signals that a borrower is faulty; it does not end the loan.

pub mod algebra;
pub mod model;
pub mod theorems;

pub use algebra::{Carrier, WHOLE};
pub use model::{
    Generation, Holder, Lifetime, Permission, PermissionMode, Quota, QuotaId, ResourceEntry,
    ResourceId, ResourceKind, Value,
};
