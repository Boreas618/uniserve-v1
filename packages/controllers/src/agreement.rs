//! A judge of an update: how often the code on trial chooses another token than the code it
//! replaces, on the same inputs.
//!
//! While a generation update prepares, the engine's colocated sanitizer replays real traffic
//! steps with both sides on the same inputs, and the span of `Model::forward` of the generation
//! being judged refers to the serving generation's (`span.reference()`). This probe attaches to
//! the model's `forward` and writes three counters: the positions the two sides computed, those
//! where they chose differently, and of those the ones that are no near tie. A choice is a near
//! tie when each side's token is among the other side's five most likely tokens at that position
//! (the rule of vLLM's `check_logprobs_close`): a kernel that is not batch-invariant may move a
//! token there.
//!
//! Register this probe in a deployment's `main` via [`register`].

use hlse::prelude::*;

/// The most likely tokens of the other side a differing choice must be among to be a near tie.
const NEAR: usize = 5;

/// The judge, attached to the model's `forward`: the positions both sides computed, those chosen
/// otherwise, and those past a near tie.
pub struct TokenAgreement;

impl Probe for TokenAgreement {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Model::forward")
    }

    fn on_close(&mut self, span: &Span) {
        // A call that was not compared has no counterpart: nothing to judge.
        let Some(reference) = span.reference() else {
            return;
        };

        let (chosen, expected) = (span.tokens(), reference.tokens());
        let (likely, expected_likely) = (span.candidates(), reference.candidates());
        let among = |candidates: &[Vec<u32>], position: usize, token: u32| {
            candidates
                .get(position)
                .is_some_and(|row| row.iter().take(NEAR).any(|candidate| *candidate == token))
        };

        let (mut differing, mut departed) = (0_u64, 0_u64);
        for (position, (token, other)) in chosen.iter().zip(&expected).enumerate() {
            if token == other {
                continue;
            }
            differing += 1;
            let near =
                among(&likely, position, *other) && among(&expected_likely, position, *token);
            if !near {
                departed += 1;
            }
        }

        counter!("compared_tokens_total").increment(chosen.len().min(expected.len()) as u64);
        counter!("differing_tokens_total").increment(differing);
        counter!("departed_tokens_total").increment(departed);
    }
}

/// Attaches the judge (`agreement`).
pub fn register() {
    register::protocol::probe("agreement", TokenAgreement);
}
