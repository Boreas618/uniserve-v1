//! Handoffs: a request whose route names a replica for its
//! prompt and another for its tokens continues on the second from the KV the first lent.
//!
//! The cases run one scheduler for both sides of a handoff, its buffer pool
//! lending and importing within one session: a request that transfers ends as migratable with
//! its lend once its first token is sampled, and its continuation, submitted under its id with
//! the tokens it generated and the lend as the daemon submits it, asks the KV program how the
//! lent pages arrive ([`Harness::route`] responds for it) and runs from what arrived.

use engine::batch::cache::ContextPolicy;
use proto::request::{Event, GenerationRequest, Lend, MigrationCause, RequestId};
use storage::runtime::{Completion, Request};
use evoserve::kv::{Path, Medium, Transport};

use crate::harness::{BLOCK, Deployment, Harness, token};

/// The prompt of the cases' requests: two full pages and two tokens of a third.
const PROMPT: u32 = 2 * BLOCK + 2;

/// Request `id` of [`PROMPT`] tokens that may generate `max_tokens` tokens and transfers.
fn transferring(id: u64, max_tokens: usize) -> GenerationRequest {
    GenerationRequest {
        transfer: true,
        ..token(id, PROMPT, max_tokens)
    }
}

/// Runs `request`, which transfers, to its end on the prefill side; returns the lend it ended
/// with and the tokens it generated.
fn prefill(harness: &mut Harness, request: GenerationRequest) -> (Lend, Vec<u32>) {
    let id = harness.submit(request);
    harness.run_until(100, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = harness.terminal(id)
    else {
        panic!("the request ended with {:?}", harness.terminal(id));
    };
    (lend, harness.tokens(id))
}

/// The continuation of `request` after it generated `generated` and lent `lend`, as the daemon
/// submits it to the decode replica.
fn continuation(request: GenerationRequest, generated: Vec<u32>, lend: Lend) -> GenerationRequest {
    GenerationRequest {
        transfer: false,
        lend: Some(lend),
        generated_token_ids: generated,
        ..request
    }
}

/// Submits the continuation of `request` and responds to its handoff with `path`; returns the
/// batches of the request before it.
fn decode(
    harness: &mut Harness,
    request: GenerationRequest,
    (lend, generated): (Lend, Vec<u32>),
    path: Path,
) -> usize {
    let id = request.request_id;
    let before = harness.batches_of(id).len();
    harness.submit(continuation(request, generated, lend));
    harness.run_until(20, |harness| {
        harness.handoffs().iter().any(|(of, _)| *of == id)
    });
    harness.route(id, path);
    harness.settle(200);
    before
}

/// The imports the buffer pool responded, with their responses.
fn imports(harness: &Harness) -> Vec<(Request, Completion)> {
    let responses = harness.responses().into_iter();
    responses
        .filter(|(request, _)| matches!(request, Request::Import { .. }))
        .collect()
}

/// A request that transfers ends as migratable once its prompt is computed and one token
/// sampled, with a lend of the prompt's tokens; its blocks stay held for the lend.
#[test]
fn a_request_that_transfers_ends_with_a_lend_of_its_prompt() {
    let mut harness = Deployment::tokens().build();
    let (lend, generated) = prefill(&mut harness, transferring(1, 4));
    assert_eq!(lend.tokens, PROMPT);
    assert_eq!(generated.len(), 1);
    assert!(
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Lend { .. }))
    );
}

/// A continuation whose lent pages are read (`Read`) or written to it (`Push`) imports every
/// page of the lend into blocks of its own and runs from the lend's tokens: it computes no prompt
/// token, its first call is the decode of the token the prefill sampled, as on the engine that
/// sampled it, and it generates the rest of its tokens.
#[test]
fn a_read_or_a_push_imports_every_lent_page_and_runs_from_the_lend() {
    for (path, push) in [
        (Path::Read(Transport::Nixl), false),
        (Path::Push(Transport::Nixl), true),
    ] {
        let mut harness = Deployment::tokens().build();
        let request = transferring(1, 4);
        let lent = prefill(&mut harness, request.clone());
        let skip = decode(&mut harness, request, lent, path);

        let id = RequestId(1);
        let [
            (
                Request::Import {
                    tables,
                    push: pushed,
                    ..
                },
                Completion::Imported { runs, .. },
            ),
        ] = &imports(&harness)[..]
        else {
            panic!("{path:?} responded {:?}", imports(&harness));
        };
        assert_eq!(tables, &[(0, 0, PROMPT.div_ceil(BLOCK))]);
        assert_eq!(*pushed, push);
        assert_eq!(runs.len() as u32, PROMPT.div_ceil(BLOCK));
        assert_eq!(harness.first_written(id, skip), Some(PROMPT as i32));
        assert_eq!(
            harness
                .batches_of(id)
                .get(skip)
                .map(|batch| batch.function.to_string()),
            Some("decode".to_owned()),
            "{path:?}: the continuation's first call"
        );
        assert_eq!(harness.tokens(id).len(), 4, "{path:?}");
        assert!(harness.finished_with(id, proto::request::FinishReason::MaxTokens));
    }
}

/// A continuation that pulls its pages from a tier reads the full pages the tiers hold as any
/// admission reads a prefix, ends the lend with an import of no page, and computes its prompt
/// from past its hit, the prompt's partial last page among it.
#[test]
fn a_pull_reads_the_full_pages_and_computes_the_tail() {
    let mut harness = Deployment::tokens().build();
    let request = transferring(1, 4);
    let lent = prefill(&mut harness, request.clone());
    let skip = decode(&mut harness, request, lent, Path::Pull(Medium::Host));

    let id = RequestId(1);
    let [(Request::Import { tables, .. }, Completion::Imported { runs, .. })] =
        &imports(&harness)[..]
    else {
        panic!("the pull responded {:?}", imports(&harness));
    };
    assert!(tables.is_empty() && runs.is_empty());
    let hit = (PROMPT / BLOCK * BLOCK) as i32;
    assert_eq!(harness.first_written(id, skip), Some(hit));
    assert_eq!(harness.tokens(id).len(), 4);
}

/// The handoff states what the replica's tiers hold of the lent pages, and the KV program's
/// input counts the full pages and the tail.
#[test]
fn a_handoff_states_the_lent_pages_and_what_the_tiers_hold() {
    let mut harness = Deployment::tokens().build();
    let request = transferring(1, 4);
    let (lend, generated) = prefill(&mut harness, request.clone());
    harness.submit(continuation(request, generated, lend));
    harness.run_until(20, |harness| !harness.handoffs().is_empty());

    let (_, handoff) = harness.handoffs().remove(0);
    assert_eq!(
        (handoff.pages, handoff.tail),
        (PROMPT / BLOCK, PROMPT % BLOCK)
    );
    assert!(handoff.local);
    let device = handoff
        .found
        .iter()
        .find(|found| found.tier == Medium::Device);
    assert_eq!(device.map(|found| found.pages), Some(PROMPT / BLOCK));
}

/// An import that fails leaves the continuation to an admission of its own, which computes
/// what no tier holds: the request still generates all its tokens.
#[test]
fn a_failed_import_falls_back_to_computing_the_prompt() {
    let mut harness = Deployment::tokens().build();
    let request = transferring(1, 4);
    let lent = prefill(&mut harness, request.clone());
    harness.pool.fail_tasks(true);
    decode(&mut harness, request, lent, Path::Read(Transport::Nixl));

    let id = RequestId(1);
    assert!(matches!(
        &imports(&harness)[..],
        [(Request::Import { .. }, Completion::Failed)]
    ));
    assert_eq!(harness.tokens(id).len(), 4);
    assert_eq!(harness.failure(), None);
}

/// A model that keeps a recurrent state hands its snapshot off as it does its pages: the
/// handoff shows no page on a tier a pull reads, the push or the read imports the attention
/// pages and the state's checkpoint at the prompt's end, and the continuation computes none of
/// the prompt and generates the rest of its tokens.
#[test]
fn a_recurrent_state_is_imported_with_the_pages_and_the_prompt_is_not_computed_again() {
    for path in [Path::Read(Transport::Nixl), Path::Push(Transport::Nixl)] {
        let mut harness = Deployment::tokens()
            .cache(&[
                (ContextPolicy::append(), BLOCK),
                (ContextPolicy::overwrite(), BLOCK),
            ])
            .build();
        let request = transferring(1, 4);
        let (lend, generated) = prefill(&mut harness, request.clone());
        let id = request.request_id;
        let before = harness.batches_of(id).len();
        harness.submit(continuation(request, generated, lend));
        harness.run_until(20, |harness| {
            harness.handoffs().iter().any(|(of, _)| *of == id)
        });

        let (_, handoff) = harness.handoffs().remove(0);
        let pulled = handoff
            .found
            .iter()
            .filter(|found| found.tier != Medium::Device)
            .map(|found| found.pages)
            .max();
        assert_eq!(
            pulled,
            Some(0),
            "no tier holds the snapshot a pull would read"
        );

        harness.route(id, path);
        harness.settle(200);
        let [(Request::Import { tables, .. }, Completion::Imported { .. })] =
            &imports(&harness)[..]
        else {
            panic!("{path:?} responded {:?}", imports(&harness));
        };
        // The import brings the state the prompt's last chunk kept at its end, in the block
        // that holds the prompt's last token, and the continuation computes none of the prompt.
        assert_eq!(
            tables,
            &[(0, 0, PROMPT.div_ceil(BLOCK)), (1, (PROMPT - 1) / BLOCK, 1)]
        );
        assert_eq!(
            harness.first_written(id, before),
            Some(PROMPT as i32),
            "{path:?}: the continuation computes from the prompt's end"
        );
        assert_eq!(harness.tokens(id).len(), 4, "{path:?}");
        assert!(harness.finished_with(id, proto::request::FinishReason::MaxTokens));
        assert_eq!(harness.failure(), None);
    }
}

/// A recurrent state imported inside a block holds the state after the lent tokens, not after
/// that block's boundary: a continuation that decodes past the boundary, not to a checkpoint the
/// state interval keeps, and leaves as migratable, commits the attention pages it wrote and never
/// that state under the block's key, so no later request whose prefix ends at the boundary
/// continues from it.
#[test]
fn an_imported_state_inside_a_block_is_never_committed_under_its_key() {
    let mut harness = Deployment::tokens()
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::overwrite(), BLOCK),
        ])
        .build();
    let request = transferring(1, 16);
    let (lend, generated) = prefill(&mut harness, request.clone());
    let id = request.request_id;
    harness.submit(continuation(request, generated, lend));
    harness.run_until(20, |harness| {
        harness.handoffs().iter().any(|(of, _)| *of == id)
    });
    harness.route(id, Path::Push(Transport::Nixl));

    // The import placed the state of the prompt's 10 tokens in block 2, whose boundary is 12.
    let state = (PROMPT - 1) / BLOCK;
    assert!(!PROMPT.is_multiple_of(BLOCK));
    harness.run_until(40, |harness| {
        harness.tokens(id).len() as u32 >= (state + 1) * BLOCK - PROMPT + 2
    });
    let replied = {
        let (reply, replied) = crossbeam_channel::bounded(1);
        harness.apply(engine::scheduler::Message::Drain(
            MigrationCause::Drain,
            Some(std::time::Instant::now()),
            false,
            reply,
        ));
        replied
    };
    harness.run_until(20, |_| replied.try_recv().is_ok());
    harness.settle(50);

    let committed_state: Vec<u32> = harness
        .taken()
        .into_iter()
        .filter_map(|request| match request {
            Request::Commit { class: 1, at, .. } => Some(at),
            _ => None,
        })
        .collect();
    assert!(
        !committed_state.contains(&state),
        "the imported state is committed under block {state}'s key: {committed_state:?}"
    );
    assert_eq!(harness.failure(), None);
}
