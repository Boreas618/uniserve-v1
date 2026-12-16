//! Shared cache-aware group placement shared across `arrival`, `cache_aware`, and `pd_schedule`.
//!
//! When candidate groups' request counts are out of balance beyond both configured thresholds
//! (`scheduler_config.balance_abs_threshold` and `scheduler_config.balance_rel_threshold`), places
//! the request on the least-loaded candidate; otherwise places it on the candidate holding the
//! longest cached prefix (`group.hit(request)`), breaking ties by least load and caller-supplied
//! deterministic tie order.

use std::cmp::Reverse;

use hlse::request::Request;
use hlse::schedule::{self, Packing};

/// Places a waiting request onto one candidate group in `candidates`, reading the imbalance
/// thresholds from `scheduler_config` (`hlse::schedule::balance_thresholds()`).
///
/// Returns `(group_index, hit_tokens)` for the chosen candidate, or `None` when `candidates` is
/// empty.
pub(crate) fn pick_group<T: Ord>(
    step: &Packing<'_>,
    request: &Request,
    candidates: &[usize],
    tie_order: impl Fn(usize) -> T,
) -> Option<(usize, u32)> {
    let thresholds = schedule::balance_thresholds();
    pick_group_with(step, request, candidates, thresholds, tie_order)
}

/// Core shared placement rule parameterized by explicit `(abs_threshold, rel_threshold)` bounds.
pub(crate) fn pick_group_with<T: Ord>(
    step: &Packing<'_>,
    request: &Request,
    candidates: &[usize],
    (abs_threshold, rel_threshold): (usize, f64),
    tie_order: impl Fn(usize) -> T,
) -> Option<(usize, u32)> {
    let least = *candidates
        .iter()
        .min_by_key(|&&group| (step.load(group), tie_order(group)))?;
    let most = candidates
        .iter()
        .map(|&group| step.load(group))
        .max()
        .unwrap_or(0);
    let least_load = step.load(least);

    let groups = step.groups();
    let imbalanced =
        most - least_load > abs_threshold && (most as f64) > rel_threshold * (least_load as f64);
    if imbalanced {
        return Some((least, groups[least].hit(request)));
    }

    let chosen = *candidates.iter().min_by_key(|&&group| {
        (
            Reverse(groups[group].hit(request)),
            step.load(group),
            tie_order(group),
        )
    })?;
    Some((chosen, groups[chosen].hit(request)))
}
