//! Shared speculative draft survival output contract for schedules.
//!
//! Models that estimate per-draft survival probabilities write them under [`OUTPUT`], where
//! entry `i` is the probability that the first `i + 1` proposed drafts all survive verification.
//! Schedules read this output through [`prefix`] so the output key and threshold-truncation rule
//! stay defined in one place.

use hlse::request::Request;

/// Named request output holding per-draft cumulative survival probabilities (`Vec<f32>`).
pub const OUTPUT: &str = "survival";

/// Returns the leading draft survival probabilities of `request` that are at least `keep`,
/// truncated to at most `available` drafts.
///
/// Returns `None` when the model stated no survival output on the request's last step, allowing
/// each schedule to apply its own fallback policy.
pub(crate) fn prefix(request: &Request, keep: f64, available: u32) -> Option<Vec<f64>> {
    let survival = request.output(OUTPUT);
    if survival.is_empty() {
        return None;
    }

    Some(
        survival
            .iter()
            .take(available as usize)
            .map(|&probability| f64::from(probability))
            .take_while(|&probability| probability >= keep)
            .collect(),
    )
}
