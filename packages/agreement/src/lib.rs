//! A judge of an update: how often the code on trial chooses another token than the code it
//! replaces, on the same inputs.
//!
//! While an update prepares, and while it is on trial, the base computes batches it pairs with
//! both sides on the same inputs, and the span of `Model::forward` of the side being judged
//! refers to the other side's (`span.reference()`): the code that serves while the update
//! prepares, the kept code while it is on trial. This probe attaches to the model's `forward`
//! and writes three counters: the positions the two sides computed, those where they chose
//! differently, and of those the ones that are no near tie. A choice is a near tie when each
//! side's token is among the other side's five most likely tokens at that position (the rule of
//! vLLM's `check_logprobs_close`): a kernel that is not batch-invariant may move a token there.
//!
//! The deployment states the bound the trial rolls back at as a threshold on these metrics
//! (`update_config.rollback.metrics`): `departed_tokens_total = 0` rolls back the update at the
//! first token it departs on beyond a near tie.

use uniserve::prelude::*;

/// The most likely tokens of the other side a differing choice must be among to be a near tie.
const NEAR: usize = 5;

struct Agreement;

impl Probe for Agreement {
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

/// Attaches the judge.
pub fn register() {
    register::probe("agreement", Agreement);
}

#[cfg(test)]
mod tests {
    use registry::{Budget, Closed, Kind, Runtime, Sample, Unread};
    use uniserve::probe::Function;

    fn forward(tokens: Vec<u32>, candidates: Vec<Vec<u32>>) -> Closed {
        let mut closed = Closed::new(Function::new("Model::forward", false), 0, 1, 4);
        closed.tokens = tokens;
        closed.candidates = candidates;
        closed
    }

    fn counter(name: &str, value: f64) -> Sample {
        Sample {
            kind: Kind::Counter,
            name: name.to_owned(),
            labels: Vec::new(),
            value,
        }
    }

    fn judge() -> Runtime {
        Runtime::new(
            &[super::register],
            None,
            &[Function::new("Model::forward", false)],
            || Box::new(Unread),
            Budget::MODEL,
        )
        .expect("the judge attaches")
    }

    #[test]
    fn a_paired_call_counts_its_positions_the_ones_chosen_otherwise_and_those_past_a_near_tie() {
        let mut probes = judge();

        // At position 2 the candidate chose 7 where the reference chose 9, each among the
        // other's most likely tokens: a near tie. At position 3 it chose 8 where the reference
        // chose 4, which is not among the candidate's: it departs.
        let mut candidate = forward(
            vec![5, 6, 7, 8],
            vec![vec![5], vec![6], vec![7, 9], vec![8, 1, 2, 3, 0, 4]],
        );
        candidate.reference = Some(Box::new(forward(
            vec![5, 6, 9, 4],
            vec![vec![5], vec![6], vec![9, 7], vec![4, 8]],
        )));
        probes.close(candidate).expect("closes");
        // A call no other side computed is not judged.
        probes
            .close(forward(vec![1, 2], Vec::new()))
            .expect("closes");

        assert_eq!(
            probes.take(),
            [
                counter("compared_tokens_total", 4.0),
                counter("differing_tokens_total", 2.0),
                counter("departed_tokens_total", 1.0),
            ]
        );
    }

    #[test]
    fn a_differing_choice_of_no_stated_candidates_departs() {
        let mut probes = judge();

        let mut candidate = forward(vec![3], Vec::new());
        candidate.reference = Some(Box::new(forward(vec![4], Vec::new())));
        probes.close(candidate).expect("closes");

        assert_eq!(
            probes.take(),
            [
                counter("compared_tokens_total", 1.0),
                counter("differing_tokens_total", 1.0),
                counter("departed_tokens_total", 1.0),
            ]
        );
    }
}
