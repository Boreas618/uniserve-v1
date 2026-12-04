//! The ledger: the authoritative record of every resource and of every fragment lent out of it.
//!
//! The core holds, for every resource, an authoritative element of the resource algebra
//! ([`algebra`]): `Excl(c)` while the resource is whole, `Frac(WHOLE, Named(n))` while it is
//! published as shares of agreed content. Every other party holds fragments: a share (reading),
//! the whole (writing, freeing, reusing) or the right to rearrange its assignment (a decision),
//! each with its holder, its term and the generation of the loan that lent it ([`Fragment`]).
//! The ledger's invariant ([`model::inv`]) is validity: the fragments of every resource combine to
//! something included in its authoritative element, at most one decision holds the right to
//! rearrange it, and the resources drawn from every quota stay within it (Rule 1).
//!
//! Every interaction is a loan ([`Input::Lend`]): what (share, whole, right to rearrange), to whom
//! ([`Holder`]), until when ([`Term`]). A loan ends only in two ways (Rule 3): its borrower's
//! return ([`Loan::returned`], or [`Loan::rearranged`] for a decision's answer), or evidence that
//! the borrower has ended, which only the lender's side constructs ([`Reaper::exited`] from a local
//! process's exit status, [`Revocation::revoked`] from a completed revocation, [`Reaper::expired`]
//! for a plugin call that ended without an answer). A timeout ([`Reaper::suspected`]) is a report:
//! it ends nothing and asks for the borrower to be fenced ([`Revocation`]).
//!
//! Two transitions follow from a borrower's end without return. A loan of the whole that ends this
//! way leaves the content undefined, from which it can only be rewritten or recomputed (lent whole
//! again) or freed: it can be neither committed nor published. A decision whose term expires makes
//! its mount point fall back to the implementation it covered, as soon as no decision holds a share
//! of it.
//!
//! The core's own actions on what it holds whole are draw and free (Rule 1), commit (written
//! content becomes readable), publish (the whole becomes shares of agreed content), reclaim (every
//! share back to the whole), and mounting and unmounting an implementation at a mount point, which
//! needs the whole of it: every decision in progress holds a share of its mount point.
//!
//! Every transition is proved in place with Verus to keep the invariant and to perform exactly the
//! step of [`machine::step`], whose closed forms are in [`model`]; each single-fragment step is a
//! frame-preserving update (Definition 3). [`theorems`] proves its five theorems over
//! that specification: plugin independence (generically over any specification with decision
//! points, and for the ledger, whose decisions are answered with
//! [`Pick`](crate::decision::Pick)s of the [`Candidates`](crate::decision::Candidates) a decision
//! loan lends, [`Loan::rearrange`]), isolation, composition in space and in time, and
//! reclamation.
//!
//! # The model
//!
//! The numbered definitions and rules this module and its submodules cite; the theorems are stated
//! and proved in [`theorems`].
//!
//! **Definition 1 (Resource).** A resource is anything two parties cannot freely act on at the same
//! time without error. The ledger's kinds (`hlse_core::ledger::ObjectType`) are: a page (a byte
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
//! The tables follow the flat permission layout of Atmosphere (Chen et al., SOSP 2025): one map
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
//! recovers the resource. A loan's term (`hlse_core::ledger::Term`) is a plugin call (`Call`), a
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
//!
//! # Only the ledger permits a loan's effects
//!
//! A [`Loan`], a [`Reaper`] and a [`Revocation`] are values only the ledger constructs (their
//! fields are private and they have no public constructor) and are not `Clone`. A borrower acts
//! only under a loan it was handed ([`Loan::authorize`]) and answers it only by consuming it, and
//! the lender's side reports a borrower's end only by consuming the watch or fence of that loan, so
//! nobody can end a loan they were not handed, nor end one twice. The ledger still checks every
//! answer against its tables (a replayed trace may present one out of order, or after the loan
//! ended) and refuses what answers nothing ([`Error`]).
//!
//! A backend that forges a loan does not compile:
//!
//! ```compile_fail,E0451
//! use hlse_core::ledger::{Holder, Loan, Term};
//! let forged = Loan { generation: 0, holder: Holder::Backend(0), term: Term::Completion, items: Vec::new() };
//! ```
//!
//! Nor does one that reports the return of a loan it was not handed:
//!
//! ```compile_fail,E0451
//! use hlse_core::ledger::{Input, Return};
//! let reported = Input::Return(Return { generation: 0 });
//! ```
//!
//! Nor one that makes up evidence of a borrower's end, for instance from a timeout:
//!
//! ```compile_fail,E0451
//! use hlse_core::ledger::{Evidence, Input};
//! let ended = Input::End(Evidence { generation: 0, status: Some(0) });
//! ```
//!
//! Nor one that returns a loan twice:
//!
//! ```compile_fail,E0382
//! use hlse_core::Machine;
//! use hlse_core::ledger::{Access, Holder, Input, ObjectType, Ledger, Output, Term};
//!
//! let mut ledger = Ledger::new(vec![(0, 1)]);
//! ledger.take(Input::Draw { quota: 0, resource: 1, kind: ObjectType::Page, amount: 1 });
//! ledger.take(Input::Lend {
//!     holder: Holder::Backend(0),
//!     term: Term::Completion,
//!     share: 1,
//!     items: vec![(1, Access::Whole)],
//! });
//! while let Some(output) = ledger.next() {
//!     if let Output::Lent(loan) = output {
//!         ledger.take(loan.returned());
//!         ledger.take(loan.returned());
//!     }
//! }
//! ```
//!
//! What the types allow, through the one loop that joins a machine and its backend
//! ([`crate::machine::run`]): a device backend is lent the pages of a batch to write, has each
//! write checked against the fragment it goes through, and reports the batch's completion by
//! returning the loan; the pages come back written, ready to be committed.
//!
//! ```
//! use std::collections::VecDeque;
//! use hlse_core::ledger::{
//!     Access, Value, Carrier, Holder, Input, ObjectType, Ledger, Output, Term,
//! };
//! use hlse_core::machine::{Backend, run};
//!
//! struct Device {
//!     events: VecDeque<Input>,
//!     wrote: Vec<u64>,
//! }
//!
//! impl Backend<Ledger> for Device {
//!     fn perform(&mut self, output: Output) {
//!         match output {
//!             Output::Lent(loan) => {
//!                 for &(page, _) in loan.items() {
//!                     self.events.push_back(loan.authorize(page, Access::Whole));
//!                 }
//!                 // The batch completed: its loan returns.
//!                 self.events.push_back(loan.returned());
//!             }
//!             Output::Allowed(action) => self.wrote.push(action.resource()),
//!             Output::Refused(why) => panic!("{why:?}"),
//!             _ => {}
//!         }
//!     }
//!
//!     fn wait(&mut self) -> Option<Input> {
//!         self.events.pop_front()
//!     }
//! }
//!
//! let mut ledger = Ledger::new(vec![(0, 8)]);
//! let mut device = Device {
//!     events: VecDeque::from([
//!         Input::Draw { quota: 0, resource: 1, kind: ObjectType::Page, amount: 1 },
//!         Input::Draw { quota: 0, resource: 2, kind: ObjectType::Page, amount: 1 },
//!         Input::Lend {
//!             holder: Holder::Backend(0),
//!             term: Term::Completion,
//!             share: 1,
//!             items: vec![(1, Access::Whole), (2, Access::Whole)],
//!         },
//!     ]),
//!     wrote: Vec::new(),
//! };
//! run(&mut ledger, &mut device);
//!
//! assert_eq!(device.wrote, [1, 2]);
//! assert_eq!(ledger.record(1).map(|r| r.content), Some(Carrier::Excl(Value::Written)));
//! assert_eq!(ledger.refusals(), 0);
//! ```

pub mod algebra;
pub mod machine;
pub mod model;
pub mod theorems;

#[cfg(test)]
mod tests;

pub use algebra::{Carrier, WHOLE};
pub use machine::{
    Action, Error, Evidence, Expiry, Input, Ledger, Loan, Output, Reaper, Rearrangement, Return,
    Revocation, Timeout,
};
pub use model::{
    Access, Auth, Fragment, Generation, Holder, ObjectId, ObjectType, Quota, QuotaId, Term, Value,
};
