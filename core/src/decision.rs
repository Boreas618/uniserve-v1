//! Decisions: the right to rearrange resources, lent as candidates and returned as picks.
//!
//! A decision point is a state of the core in which more than one successor keeps its
//! invariants: which requests compute on which group in a step, which requests and shared blocks
//! give way in a shortage, which waiting requests end without running. The core does not choose
//! among the successors itself; it lends the choice to the package mounted at the decision point.
//! What it lends are the [`Candidates`] of the decision, and what the package returns is made of
//! [`Pick`]s of them.
//!
//! # One decision, one brand
//!
//! Every decision has a brand: an invariant lifetime `'s` that exists only inside the scope
//! [`Brand::new`] opens for it, as GhostCell brands its cells (Yanovski, Dang, Jung and Dreyer,
//! "GhostCell: Separating Permissions from Data in Rust", ICFP 2021). Candidates and picks carry
//! the brand of their decision, so
//!
//! - a pick of one decision is not a value of another decision's type, and does not type-check
//!   where the other's picks are taken;
//! - a pick does not outlive its decision: the scope's result type is chosen outside the scope,
//!   so it cannot name `'s`;
//! - a pick is obtained only by splitting the candidates it belongs to ([`Candidates::split`]),
//!   it is neither `Copy` nor `Clone`, and splitting consumes the candidates, so one candidate
//!   yields one pick and an answer names it at most once;
//! - code generic over the brand ("parametric" in the sense of Reynolds and of Wadler's "Theorems
//!   for Free!") can neither observe nor construct a value of a brand it was not lent: whatever it
//!   returns is composed of the candidates it was given.
//!
//! The [`Brand`] value itself is the right to lend in its decision. The scope hands it to the
//! code that opened the decision and to no one else: it is neither `Copy` nor `Clone`, and no
//! candidate or pick gives it out. Only that code makes [`Candidates`] of the decision
//! ([`Brand::lend`]) and reads back which candidate a pick names ([`Brand::index`]). The core
//! opens the decisions about its own state and keeps their brands; a package's instance opens a
//! decision of its own for the views a decision lent it across the module boundary, so that the
//! implementation it calls is given candidates and returns picks of the same types.
//!
//! What the brand does not decide is anything a number states: how many tokens a request
//! computes, whether the step stays within its budget, where an extent lies in an arena. Those
//! answers are plain values, and the ledger checks them.
//!
//! # What Verus proves here, and what the compiler proves
//!
//! The module is verified with Verus. Verus treats lifetimes as erased, so the brand's two facts
//! (a pick is of this decision; no candidate yields two picks) are the Rust compiler's, and Verus
//! proves the rest: lending numbers the candidates from zero in the order they are lent, a split
//! gives each candidate's pick its candidate's index and view in order, partitioning divides the
//! candidates between its two parts without adding or dropping one, and reading a pick back gives
//! its candidate's index. The brand is GhostCell's invariant lifetime written as
//! `PhantomData<&'s mut &'s ()>`, which Verus expresses; GhostCell's `fn(&'s ()) -> &'s ()` is a
//! function pointer type, which Verus does not.
//!
//! # What does not compile
//!
//! A pick used after its decision ended (the scope's result would name `'s`):
//!
//! ```compile_fail,E0521
//! use evoserve_core::decision::Brand;
//!
//! let mut kept = Vec::new();
//! Brand::new(|brand| {
//!     let candidates = brand.lend(vec!["a", "b"]);
//!     kept.extend(candidates.split());
//! });
//! ```
//!
//! A pick of one decision given back to another:
//!
//! ```compile_fail,E0521
//! use evoserve_core::decision::Brand;
//!
//! Brand::new(|outer| {
//!     let (pick, _) = outer.lend(vec![7_u64]).split().remove(0);
//!     Brand::new(|inner| {
//!         let _ = inner.lend(vec![7_u64]);
//!         inner.index(pick)
//!     })
//! });
//! ```
//!
//! Candidates made outside the core, without a brand:
//!
//! ```compile_fail,E0451
//! use evoserve_core::decision::Candidates;
//!
//! let made = Candidates { views: vec![(0, 7_u64)], brand: todo!() };
//! ```
//!
//! A pick made outside the core, without splitting candidates:
//!
//! ```compile_fail,E0451
//! use std::marker::PhantomData;
//! use evoserve_core::decision::Pick;
//!
//! let made: Pick<'static, u64> = Pick { index: 0, brand: todo!(), of: PhantomData };
//! ```
//!
//! A pick copied:
//!
//! ```compile_fail,E0599
//! use evoserve_core::decision::Brand;
//!
//! Brand::new(|brand| {
//!     let (pick, _) = brand.lend(vec![7_u64]).split().remove(0);
//!     let copy = pick.clone();
//! });
//! ```
//!
//! One candidate picked twice in one answer:
//!
//! ```compile_fail,E0382
//! use evoserve_core::decision::Brand;
//!
//! Brand::new(|brand| {
//!     let (pick, _) = brand.lend(vec![7_u64]).split().remove(0);
//!     let answer = vec![(pick, 1_u32), (pick, 2_u32)];
//! });
//! ```
//!
//! A pick obtained twice from the same candidates (splitting consumes them):
//!
//! ```compile_fail,E0382
//! use evoserve_core::decision::Brand;
//!
//! Brand::new(|brand| {
//!     let candidates = brand.lend(vec![7_u64]);
//!     let first = candidates.split();
//!     let second = candidates.split();
//! });
//! ```
//!
//! A count that may not be zero, given zero (an answer's token count is a `NonZeroU32`):
//!
//! ```compile_fail,E0308
//! use std::num::NonZeroU32;
//!
//! let tokens: NonZeroU32 = 0;
//! ```
//!
//! # What does
//!
//! A decision over two kinds of candidates, answered by a parametric chooser that keeps the
//! first half of the requests on the first group, and read back by the code that opened it:
//!
//! ```
//! use std::num::NonZeroU32;
//! use evoserve_core::decision::{Brand, Candidates, Pick};
//!
//! /// Chooses as a package does: it names `'s` but can make nothing of it.
//! fn choose<'s>(
//!     requests: Candidates<'s, u64>,
//!     groups: Candidates<'s, u32>,
//! ) -> Vec<(Pick<'s, u32>, Vec<(Pick<'s, u64>, NonZeroU32)>)> {
//!     let Some((group, _)) = groups.split().into_iter().next() else {
//!         return Vec::new();
//!     };
//!     let (even, _odd) = requests.partition(|request| request % 2 == 0);
//!     let tokens = NonZeroU32::MIN;
//!     let work = even.split().into_iter().map(|(pick, _)| (pick, tokens)).collect();
//!     vec![(group, work)]
//! }
//!
//! let requests = vec![10_u64, 11, 12];
//! let groups = vec![0_u32, 1];
//! let answer: Vec<(u32, Vec<u64>)> = Brand::new(|brand| {
//!     let answer = choose(brand.lend(requests.clone()), brand.lend(groups.clone()));
//!     answer
//!         .into_iter()
//!         .map(|(group, work)| {
//!             let work = work.into_iter().map(|(pick, _)| requests[brand.index(pick)]);
//!             (groups[brand.index(group)], work.collect())
//!         })
//!         .collect()
//! });
//!
//! assert_eq!(answer, [(0, vec![10, 12])]);
//! ```

use core::fmt;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// The brand of one decision, and the right to lend in it.
///
/// `'s` is invariant (`&'s mut &'s ()` is invariant in `'s`), so no subtyping relates two brands,
/// and it is universally quantified in the scope [`Brand::new`] opens, so no other scope's brand
/// is it. Only that scope's code holds the value.
pub struct Brand<'s> {
    invariant: PhantomData<&'s mut &'s ()>,
}

/// The candidates of one decision, lent by the code that opened it.
///
/// Each candidate is a view (`T`) of a resource the decision may rearrange, with its index in
/// the decision: its position among the candidates lent together ([`Brand::lend`]), which
/// [`Candidates::partition`] keeps.
pub struct Candidates<'s, T> {
    views: Vec<(usize, T)>,
    brand: Brand<'s>,
}

/// One candidate as a package chose it: obtained only by splitting the candidates of its
/// decision, neither `Copy` nor `Clone`, and valid only within its decision.
pub struct Pick<'s, T> {
    index: usize,
    #[allow(dead_code, reason = "it carries the decision's lifetime; nothing reads it")]
    brand: Brand<'s>,
    of: PhantomData<T>,
}

impl Brand<'_> {
    // NAME-PENDING: `Brand::new` (GhostCell's `GhostToken::new`).
    /// Opens a decision and hands its brand to `decide`, whose result is the scope's.
    ///
    /// `decide` is generic over the brand's lifetime, so its result cannot name it: nothing of
    /// the decision (a candidate, a pick) outlives the call.
    #[expect(
        clippy::new_ret_no_self,
        reason = "as GhostCell's `GhostToken::new`, a brand exists only inside the scope it opens"
    )]
    pub fn new<R, F>(decide: F) -> R
        where
            F: for<'s> FnOnce(Brand<'s>) -> R,
        requires
            forall|brand: Brand| decide.requires((brand,)),
    {
        decide(Brand { invariant: PhantomData })
    }
}

impl<'s> Brand<'s> {
    /// The brand of a value of this decision: candidates and picks carry one each.
    fn copy(&self) -> (res: Brand<'s>) {
        Brand { invariant: PhantomData }
    }

    // NAME-PENDING: `Brand::lend` (the operation `lend` of the ownership model).
    /// Lends `views` as candidates of this decision: candidate `i` is `views[i]`, at index `i`.
    ///
    /// A decision lends at most one set of candidates of each view type, so a pick's type names
    /// the set its index counts in.
    pub fn lend<T>(&self, views: Vec<T>) -> (res: Candidates<'s, T>)
        ensures
            res@.len() == views@.len(),
            forall|i: int| 0 <= i < views@.len() ==> {
                &&& (#[trigger] res@[i]).0 as int == i
                &&& res@[i].1 == views@[i]
            },
    {
        // `pop` takes the last view first; the views are first reversed so that they are lent,
        // and numbered, in their order.
        let ghost lent = views@;
        let mut views = views;
        let mut reversed: Vec<T> = Vec::with_capacity(views.len());
        while views.len() > 0
            invariant
                views@.len() + reversed@.len() == lent.len(),
                views@ == lent.subrange(0, views@.len() as int),
                forall|k: int| 0 <= k < reversed@.len() ==>
                    #[trigger] reversed@[k] == lent[lent.len() - 1 - k],
            decreases views@.len(),
        {
            if let Some(view) = views.pop() {
                reversed.push(view);
            }
        }

        let mut lent_views: Vec<(usize, T)> = Vec::with_capacity(reversed.len());
        while reversed.len() > 0
            invariant
                reversed@.len() + lent_views@.len() == lent.len(),
                forall|k: int| 0 <= k < reversed@.len() ==>
                    #[trigger] reversed@[k] == lent[lent.len() - 1 - k],
                forall|i: int| 0 <= i < lent_views@.len() ==> {
                    &&& (#[trigger] lent_views@[i]).0 as int == i
                    &&& lent_views@[i].1 == lent[i]
                },
            decreases reversed@.len(),
        {
            let index = lent_views.len();
            if let Some(view) = reversed.pop() {
                lent_views.push((index, view));
            }
        }

        Candidates { views: lent_views, brand: self.copy() }
    }

    // NAME-PENDING: `Brand::index` (the core-side conversion of a returned pick).
    /// The index of the candidate `pick` names, in the set it was lent in. Only a pick of this
    /// decision is accepted: the brand makes any other a type error.
    pub fn index<T>(&self, pick: Pick<'s, T>) -> (res: usize)
        ensures
            res == pick.spec_index(),
    {
        pick.index
    }
}

impl<'s, T> Candidates<'s, T> {
    /// Each candidate's index in its decision with its view, in the order they were lent.
    pub closed spec fn view(&self) -> Seq<(usize, T)> {
        self.views@
    }

    /// How many candidates there are.
    pub fn len(&self) -> (res: usize)
        ensures
            res == self@.len(),
    {
        self.views.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> (res: bool)
        ensures
            res <==> self@.len() == 0,
    {
        self.views.len() == 0
    }

    /// Each candidate's pick with its view, in the order the candidates were lent. This is the
    /// only way to obtain a pick, and it consumes the candidates.
    pub fn split(self) -> (res: Vec<(Pick<'s, T>, T)>)
        ensures
            res@.len() == self@.len(),
            forall|i: int| 0 <= i < res@.len() ==> {
                &&& (#[trigger] res@[i]).0.spec_index() == self@[i].0
                &&& res@[i].1 == self@[i].1
            },
    {
        let ghost lent = self@;
        let brand = self.brand;
        let mut views = self.views;
        let mut reversed: Vec<(usize, T)> = Vec::with_capacity(views.len());
        while views.len() > 0
            invariant
                views@.len() + reversed@.len() == lent.len(),
                views@ == lent.subrange(0, views@.len() as int),
                forall|k: int| 0 <= k < reversed@.len() ==>
                    #[trigger] reversed@[k] == lent[lent.len() - 1 - k],
            decreases views@.len(),
        {
            if let Some(view) = views.pop() {
                reversed.push(view);
            }
        }

        let mut picks: Vec<(Pick<'s, T>, T)> = Vec::with_capacity(reversed.len());
        while reversed.len() > 0
            invariant
                reversed@.len() + picks@.len() == lent.len(),
                forall|k: int| 0 <= k < reversed@.len() ==>
                    #[trigger] reversed@[k] == lent[lent.len() - 1 - k],
                forall|i: int| 0 <= i < picks@.len() ==> {
                    &&& (#[trigger] picks@[i]).0.spec_index() == lent[i].0
                    &&& picks@[i].1 == lent[i].1
                },
            decreases reversed@.len(),
        {
            if let Some((index, view)) = reversed.pop() {
                picks.push((Pick { index, brand: brand.copy(), of: PhantomData }, view));
            }
        }

        picks
    }

    /// The candidates whose view `by` holds of, and the rest, each in the order they were lent;
    /// both parts keep their candidates' indices and the decision's brand.
    ///
    /// Composition divides a decision this way: each part goes to the package that decides it,
    /// and since every candidate is in exactly one part, two packages never pick the same one.
    pub fn partition<F: FnMut(&T) -> bool>(self, by: F) -> (res: (Self, Self))
        requires
            forall|view: &T| by.requires((view,)),
        ensures
            res.0@.len() + res.1@.len() == self@.len(),
            forall|k: int| 0 <= k < res.0@.len() ==> self@.contains(#[trigger] res.0@[k]),
            forall|k: int| 0 <= k < res.1@.len() ==> self@.contains(#[trigger] res.1@[k]),
    {
        let ghost lent = self@;
        let mut by = by;
        let brand = self.brand;
        let mut views = self.views;

        // Taken from the back, then put back in order.
        let mut held_reversed: Vec<(usize, T)> = Vec::new();
        let mut rest_reversed: Vec<(usize, T)> = Vec::new();
        while views.len() > 0
            invariant
                forall|view: &T| by.requires((view,)),
                views@.len() + held_reversed@.len() + rest_reversed@.len() == lent.len(),
                views@ == lent.subrange(0, views@.len() as int),
                forall|k: int| 0 <= k < held_reversed@.len() ==>
                    lent.contains(#[trigger] held_reversed@[k]),
                forall|k: int| 0 <= k < rest_reversed@.len() ==>
                    lent.contains(#[trigger] rest_reversed@[k]),
            decreases views@.len(),
        {
            let ghost last = views@.len() - 1;
            if let Some((index, view)) = views.pop() {
                proof {
                    assert(lent[last] == (index, view));
                }
                if by(&view) {
                    held_reversed.push((index, view));
                } else {
                    rest_reversed.push((index, view));
                }
            }
        }

        let held = Self::reversed(held_reversed);
        let rest = Self::reversed(rest_reversed);
        (Candidates { views: held, brand: brand.copy() }, Candidates { views: rest, brand })
    }

    /// `views` in reverse order.
    fn reversed(views: Vec<(usize, T)>) -> (res: Vec<(usize, T)>)
        ensures
            res@.len() == views@.len(),
            forall|k: int| 0 <= k < res@.len() ==>
                #[trigger] res@[k] == views@[views@.len() - 1 - k],
    {
        let ghost from = views@;
        let mut views = views;
        let mut res: Vec<(usize, T)> = Vec::with_capacity(views.len());
        while views.len() > 0
            invariant
                views@.len() + res@.len() == from.len(),
                views@ == from.subrange(0, views@.len() as int),
                forall|k: int| 0 <= k < res@.len() ==>
                    #[trigger] res@[k] == from[from.len() - 1 - k],
            decreases views@.len(),
        {
            if let Some(entry) = views.pop() {
                res.push(entry);
            }
        }
        res
    }
}

impl<'s, T> Pick<'s, T> {
    /// The index of the candidate this pick names.
    pub closed spec fn spec_index(&self) -> usize {
        self.index
    }
}

} // verus!

impl<'s, T> Candidates<'s, T> {
    /// The candidates' views, in the order they were lent.
    pub fn iter(&self) -> impl Iterator<Item = &T> + Clone {
        self.views.iter().map(|(_, view)| view)
    }
}

impl fmt::Debug for Brand<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Brand")
    }
}

impl<T: fmt::Debug> fmt::Debug for Candidates<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_list().entries(self.iter()).finish()
    }
}

impl<T> fmt::Debug for Pick<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Pick({})", self.index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_names_each_candidate_once_and_partition_keeps_the_indices() {
        let indices = Brand::new(|brand| {
            let (high, low) = brand.lend(vec![5_u32, 1, 7, 3]).partition(|view| *view > 4);
            assert_eq!(high.iter().copied().collect::<Vec<_>>(), [5, 7]);
            assert_eq!(low.iter().copied().collect::<Vec<_>>(), [1, 3]);

            let mut indices: Vec<usize> = high
                .split()
                .into_iter()
                .chain(low.split())
                .map(|(pick, _)| brand.index(pick))
                .collect();
            indices.sort_unstable();
            indices
        });

        assert_eq!(indices, [0, 1, 2, 3]);
    }
}
