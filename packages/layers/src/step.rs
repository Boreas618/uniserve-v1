//! The step a token model issues a request next, and how its read-out tells a greedy step.
//!
//! A token model serves two functions: `forward` computes prompt positions or decodes one token,
//! and `verify` checks the drafts its drafter proposed after the token a request continues from.

use evoserve::request::{Forward, Request};
use evoserve::tensor::Tensor;

/// The function that computes prompt positions, or decodes the token a request continues from.
pub const FORWARD: &str = "forward";

/// The function that verifies the token a request continues from and the drafts after it.
pub const VERIFY: &str = "verify";

/// The step a token model issues `request` next: the prompt positions no step was issued for, as
/// one `forward` step. Once every prompt position is issued, a model that drafts `drafts` tokens a
/// step (`Some`) verifies the token the request continues from and its drafts (`verify`, `drafts +
/// 1` positions), and one without a drafter (`None`) decodes that token alone (`forward`, one
/// position).
///
/// The choice reads the host's facts only ([`Request::unissued`]), so it waits for no step in
/// flight.
pub fn next_step(request: &Request, drafts: Option<usize>) -> Forward {
    match (request.unissued(), drafts) {
        (0, Some(drafts)) => Forward::new(VERIFY, drafts as u32 + 1),
        (0, None) => Forward::new(FORWARD, 1),
        (unissued, _) => Forward::new(FORWARD, unissued),
    }
}

/// Whether every row of a step chooses its largest logit: the step lends no sampling parameters
/// (`sampling` is `[rows, 0]`), which is a temperature of zero on every row, so a fused argmax of
/// the logits chooses what sampling them would.
pub fn greedy(sampling: &Tensor) -> bool {
    sampling.shape().len() == 2 && sampling.width() == 0
}
