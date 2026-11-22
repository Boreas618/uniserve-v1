//! Speculation (SD §8.1): a deployment whose token groups verify proposals (SD §3.3 `Verify`;
//! §3.7 `update_decode`; §7.2 "Speculation"). A verification commits the proposals its own
//! samples confirm and the token after them, and what it rejects is computed again. The
//! proposals stay on the device (`evoserve::progress::Commit`): the host learns only what each
//! call committed.
//!
//! The drafter of these cases ([`drafter`]) proposes the tokens the model samples next, of which
//! the first `right` are right and the others a token the model never samples. The model's token
//! at a logical position is the fake's draw there, so a request generates the same tokens
//! whatever it speculates: speculation changes how many calls it takes, never what it sends.

use std::sync::Arc;

use engine::batch::philox::DrawAddress;
use engine::batch::Batch;
use proto::request::{Event, RequestId};
use testkit::executor::output_of;
use testkit::text::scored;

use crate::harness::{Deployment, Harness, row_span, token};

/// The drafts a verification carries in these cases' deployments.
const DRAFTS: u32 = 2;

/// The token the model samples at logical `position` of the stream `key`.
fn sample(key: u64, position: u64) -> u32 {
    testkit::draw_token(DrawAddress { key, position })
}

/// Responds to every batch as the model and a drafter whose proposals, held on the device, are
/// the tokens the model samples next, of which the first `right` are right and the rest a token
/// the model never samples. A verification's row samples the model's token after each of its
/// tokens, and commits its proposals while they match those samples, `right` of them at most,
/// then the sample after the last it accepts.
fn drafter(harness: &Harness, right: usize) {
    let response = move |batch: &Batch| {
        let mut output = output_of(batch, None);
        if !matches!(batch.function.as_ref(), "prefill" | "decode" | "verify") {
            return Ok(output);
        }
        let columns = &batch.columns;
        let rows = &columns.rows;
        for (index, call) in output.calls.iter_mut().enumerate() {
            let Some(row) = rows.calls.get(index) else {
                continue;
            };
            if call.tokens.is_empty() {
                continue;
            }
            let DrawAddress { key, position } = columns.draws[row.rows.start as usize];

            // The draw of a row lies at the position after its last token.
            if batch.function == "verify" {
                let start = rows.query_offsets[row.rows.start as usize] as usize;
                let end = rows.query_offsets[row.rows.end as usize] as usize;
                let first = position - (end - start) as u64 + 1;
                let accepted = right.min(end - start - 1) as u64;
                let tokens: Vec<u32> = (0..=accepted).map(|at| sample(key, first + at)).collect();
                call.token_logprobs = tokens.iter().map(|token| scored(*token)).collect();
                call.committed = tokens.len() as u32;
                call.tokens = tokens;
            }
        }
        Ok(output)
    };
    let _responses = harness.fake.clone().with_output(Arc::new(response));
}

/// Request `id`'s stream: the key every row of it draws in.
fn stream(harness: &Harness, id: RequestId) -> u64 {
    let first = harness.batches_of(id).remove(0);
    first.columns.draws[0].key
}

/// The tokens the model samples for a request of `prompt_tokens` tokens on `key`, `count` of them.
fn model(key: u64, prompt_tokens: u32, count: usize) -> Vec<u32> {
    let first = u64::from(prompt_tokens);
    (0..count as u64)
        .map(|at| sample(key, first + at))
        .collect()
}

/// Request `id`'s verifications in order: each one's first cache position, which holds its
/// request's last committed token, and the ids its row stages after it (none the host knows:
/// its proposals are the device's).
fn verifications(harness: &Harness, id: RequestId) -> Vec<(i32, Vec<u32>)> {
    let verifications = harness.batches_of_function(id, "verify");
    verifications
        .iter()
        .map(|batch| {
            let span = row_span(batch, id).unwrap();
            let drafts = batch.columns.input_ids[span.start + 1..span.end]
                .iter()
                .map(|draft| *draft as u32)
                .collect();
            (batch.columns.rows.cache_positions[span.start], drafts)
        })
        .collect()
}

/// Checks that every verification of `verifications` but the last is followed by one that starts
/// after the drafts it accepted, `right` of those it carried at most, and the token after them:
/// what it rejected was not computed, and the next call writes those positions again.
fn rolled_back(verifications: &[(i32, Vec<u32>)], right: usize) {
    for pair in verifications.windows(2) {
        let ((start, drafts), (next, _)) = (&pair[0], &pair[1]);
        let accepted = drafts.len().min(right) as i32;
        assert_eq!(*next, start + accepted + 1, "{verifications:?}");
    }
}

/// A verification commits the drafts its own samples confirm and the sample after them, and its
/// request's next call starts after them: a request generates the model's tokens in fewer calls
/// (SD §3.7 `update_decode`; §7.2 "Speculation": committed is the accepted prefix plus one).
#[test]
fn a_verification_commits_the_drafts_its_samples_confirm_and_the_token_after_them() {
    let mut harness = Deployment::tokens().speculative(DRAFTS).build();
    drafter(&harness, 2);
    let id = harness.submit(token(1, 6, 20));
    harness.settle(200);

    let key = stream(&harness, id);
    assert_eq!(harness.tokens(id), model(key, 6, 20));
    let verifications = verifications(&harness, id);
    assert!(
        verifications.iter().any(|(_, drafts)| drafts.len() == 2),
        "{verifications:?}"
    );
    rolled_back(&verifications, 2);
    assert!(verifications.len() < 19, "drafts save calls");
}

/// A deployment whose token groups verify in place of decoding, as a speculating rank states
/// them, serves token requests: the workers serve understanding when they serve a prefill and
/// token progress, and a verification is a speculating deployment's token progress (SD §7.2, the
/// features of the workers). A request is admitted, verifies its way to its length and finishes.
#[test]
fn a_deployment_that_verifies_in_place_of_decoding_serves_token_requests() {
    let mut harness = Deployment::tokens().speculative(DRAFTS).verifying().build();
    drafter(&harness, 2);
    let id = harness.submit(token(1, 6, 20));
    harness.settle(200);

    assert!(
        matches!(harness.terminal(id), Some(Event::Finished { .. })),
        "{:?}",
        harness.events(id)
    );
    let key = stream(&harness, id);
    assert_eq!(harness.tokens(id), model(key, 6, 20));
    assert!(!verifications(&harness, id).is_empty());
}

/// The drafts a verification rejects were not computed: its request's computed tokens roll back
/// to the token after the drafts it accepted, and its next call writes the rejected positions
/// again (SD §3.7 `update_decode`: `num_computed_tokens -= rejected`, vLLM's rule).
#[test]
fn drafts_a_verification_rejects_are_computed_again_by_the_next_call() {
    let mut harness = Deployment::tokens().speculative(DRAFTS).build();
    drafter(&harness, 0);
    let id = harness.submit(token(1, 6, 12));
    harness.settle(200);

    let key = stream(&harness, id);
    assert_eq!(harness.tokens(id), model(key, 6, 12));
    let verifications = verifications(&harness, id);
    assert!(
        verifications.iter().any(|(_, drafts)| drafts.len() == 2),
        "{verifications:?}"
    );
    rolled_back(&verifications, 0);
}
