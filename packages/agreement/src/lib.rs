//! A judge of an update: how often the code on trial chooses another token than the code that
//! serves, on the same inputs.
//!
//! While an update prepares, the base computes the step of each batch it pairs with both sides
//! on the same inputs, and the candidate's span of `Model::forward` refers to the serving code's
//! (`span.reference()`). This probe attaches to the model's `forward`, counts the positions the
//! two sides computed and the ones where they chose differently, and writes both as metrics,
//! which the update's comparison and any reader of the deployment's time series read.

use uniserve::prelude::*;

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

        let chosen = span.tokens();
        let differing = chosen
            .iter()
            .zip(reference.tokens())
            .filter(|(chosen, expected)| *chosen != expected)
            .count();

        counter!("compared_tokens_total").increment(chosen.len() as u64);
        counter!("differing_tokens_total").increment(differing as u64);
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

    fn forward(tokens: Vec<u32>) -> Closed {
        let mut closed = Closed::new(Function::new("Model::forward", false), 0, 1, 4);
        closed.tokens = tokens;
        closed
    }

    #[test]
    fn a_paired_call_counts_its_positions_and_the_ones_chosen_otherwise() {
        let mut probes = Runtime::new(
            &[super::register],
            None,
            &[Function::new("Model::forward", false)],
            || Box::new(Unread),
            Budget::MODEL,
        )
        .expect("the judge attaches");

        // The candidate chose another token at one of four positions.
        let mut candidate = forward(vec![5, 6, 7, 8]);
        candidate.reference = Some(Box::new(forward(vec![5, 6, 9, 8])));
        probes.close(candidate).expect("closes");
        // A call no other side computed is not judged.
        probes.close(forward(vec![1, 2])).expect("closes");

        let counter = |name: &str, value| Sample {
            kind: Kind::Counter,
            name: name.to_owned(),
            labels: Vec::new(),
            value,
        };
        assert_eq!(
            probes.take(),
            [
                counter("compared_tokens_total", 4.0),
                counter("differing_tokens_total", 1.0),
            ]
        );
    }
}
