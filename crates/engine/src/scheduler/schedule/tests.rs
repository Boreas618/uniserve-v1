use std::time::{Duration, Instant};

use crate::batch::Phase;
use crate::batch::cache::CacheGroupKind;
use proto::config::{KvCacheConfig, WorkerGroupRole};
use proto::request::{GenerationFeatures, GenerationLimits, GenerationRequest, RequestId};
use storage::runtime::{self, Completion, OwnerId, Tier};

use super::super::tests::{A, Bench, KV, OWNER_A, bench, key};
use super::super::{Blocks, Error, Output, Request, RequestStatus};

/// The event window a test's consumer states in its welcome.
const WINDOW: std::num::NonZeroU32 = std::num::NonZeroU32::new(64).unwrap();

/// A token request numbered `id` of `prompt` that may generate `max` tokens.
fn tokens(id: u64, prompt: &[u32], max: usize) -> GenerationRequest {
    GenerationRequest {
        trace: 0,
        request_id: RequestId(id),
        prompt_token_ids: prompt.to_vec(),
        multimodal_inputs: Default::default(),
        sampling: Default::default(),
        max_und_tokens: max,
        stop_strings: Vec::new(),
        stop_token_ids: Vec::new(),
        priority: 0,
        cache: Default::default(),
        include_stop_token: false,
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
    }
}

/// Group `index` of the bench runs `phases` under `role`.
fn serve(bench: &mut Bench, index: usize, role: WorkerGroupRole, phases: &[Phase]) {
    let group = &mut bench.scheduler.groups[index];
    group.config_mut().role = role;
    group.capacity_mut().phases = phases.iter().map(|phase| 1 << phase.index()).sum();
}

/// Request 1 of the bench, attached to group A, running with its prefill placed there.
fn running(bench: &mut Bench) -> RequestId {
    bench.attach(&[(A, OWNER_A, 3)]);
    let id = RequestId(1);
    let request = bench.scheduler.requests.get_mut(&id).unwrap();
    request.set_status_for_test(RequestStatus::Running);
    request.set_queued_for_test(false);
    request.placement_mut_for_test()[Phase::Prefill.index()] = Some(A);
    bench.scheduler.running.push(id);
    id
}

/// A prefill chunk is what the policy asked, cut to the chunk limit, the prompt left and the
/// step's tokens; a decode costs one token and a media call none; every call costs one of the
/// step's calls, and nothing fits once they or the tokens are spent.
#[test]
fn a_call_takes_its_tokens_and_one_call_from_the_step() {
    let mut bench = bench(1024);
    let scheduler = &mut bench.scheduler;
    scheduler.tune(|tuning| tuning.chunked_prefill_size = std::num::NonZeroUsize::new(8));
    let mut request = Request::new(
        tokens(1, &[1; 20], 4).into(),
        1,
        Instant::now(),
        WINDOW,
        0,
        0,
    );

    let mut budget = (100, 3);
    let charge = |request: &Request, phase, asked, budget: &mut (u32, usize)| {
        scheduler.charge(request, phase, asked, budget)
    };
    assert_eq!(charge(&request, Phase::Prefill, 0, &mut budget), Some(8));
    assert_eq!(charge(&request, Phase::Prefill, 5, &mut budget), Some(5));
    assert_eq!(charge(&request, Phase::Prefill, 50, &mut budget), Some(8));
    assert_eq!(budget, (79, 0));
    assert_eq!(
        charge(&request, Phase::Decode, 0, &mut budget),
        None,
        "no call left"
    );

    let mut budget = (6, 4);
    assert_eq!(charge(&request, Phase::Prefill, 0, &mut budget), Some(6));
    request.set_computed_tokens_for_test(17);
    let mut budget = (100, 4);
    assert_eq!(
        charge(&request, Phase::Prefill, 0, &mut budget),
        Some(3),
        "the prompt left"
    );
    assert_eq!(charge(&request, Phase::Decode, 0, &mut budget), Some(1));
    assert_eq!(charge(&request, Phase::Mux, 0, &mut budget), Some(0));
    assert_eq!(budget, (96, 1));

    let mut budget = (0, 4);
    assert_eq!(charge(&request, Phase::Prefill, 0, &mut budget), None);
    assert_eq!(
        charge(&request, Phase::Mux, 0, &mut budget),
        Some(0),
        "a budget of 0"
    );
}

/// A resumed request waits behind the resumed requests and ahead of every new one; the
/// policy is told of each arrival in order. Beyond the policy's queue bound a request is
/// refused and kept nowhere.
#[test]
fn a_resumed_request_waits_ahead_of_new_requests() {
    let mut bench = bench(1024);
    let (output, outputs) = crossbeam_channel::unbounded();
    let scheduler = &mut bench.scheduler;
    scheduler.output = output;
    scheduler.groups[0].capacity_mut().kv_cache = Some(KvCacheConfig::default());
    scheduler.limits = GenerationLimits {
        features: GenerationFeatures::all(),
        ..GenerationLimits::default()
    };

    for (id, resumed) in [(1, false), (2, true), (3, false), (4, true)] {
        let mut input = tokens(id, &[1, 2, 3], 8);
        if resumed {
            input.generated_token_ids = vec![7];
        }
        scheduler.add_request(input.into(), WINDOW);
    }
    let waiting: Vec<u64> = scheduler.waiting.iter().map(|id| id.0).collect();
    assert_eq!(waiting, [2, 4, 1, 3]);

    scheduler.tune(|tuning| tuning.max_queued_requests = std::num::NonZeroUsize::new(4));
    scheduler.add_request(tokens(5, &[1], 8).into(), WINDOW);
    assert_eq!(scheduler.waiting.len(), 4);
    assert!(!scheduler.requests.contains_key(&RequestId(5)));
    let refused = outputs.try_iter().any(|output| {
        matches!(
            output,
            Output::Events(events) if events.iter().any(|event| matches!(
                event,
                (RequestId(5), proto::request::Event::Rejected { message, .. })
                    if message == "scheduler waiting queue is full"
            ))
        )
    });
    assert!(refused);
}

/// A token request is placed for its prefill and its decode on one group of the `Model`
/// role, counted there once; with no `Model` group for one of its phases it is placed
/// nowhere.
#[test]
fn a_token_request_is_placed_by_the_roles_of_the_groups() {
    let mut bench = bench(1024);
    serve(
        &mut bench,
        0,
        WorkerGroupRole::Model,
        &[Phase::Prefill, Phase::Decode],
    );
    let scheduler = &mut bench.scheduler;
    let place = |scheduler: &mut super::Scheduler, id: u64| {
        let request = Request::new(
            tokens(id, &[1, 2], 4).into(),
            1,
            Instant::now(),
            WINDOW,
            0,
            0,
        );
        scheduler.requests.insert(RequestId(id), request);
        let placed = scheduler.place(RequestId(id), None);
        (
            placed,
            *scheduler.requests[&RequestId(id)].placement_for_test(),
        )
    };

    let (placed, placement) = place(scheduler, 1);
    assert!(placed);
    assert_eq!(placement[Phase::Prefill.index()], Some(A));
    assert_eq!(placement[Phase::Decode.index()], Some(A));
    assert_eq!(scheduler.groups[0].num_requests(), 1);

    serve(&mut bench, 0, WorkerGroupRole::Model, &[Phase::Prefill]);
    serve(&mut bench, 1, WorkerGroupRole::Experts, &[Phase::Decode]);
    let scheduler = &mut bench.scheduler;
    let (placed, placement) = place(scheduler, 2);
    assert!(!placed);
    assert_eq!(placement, [None; Phase::COUNT]);
    assert_eq!(scheduler.groups[0].num_requests(), 1);
}

/// Under a shortage, the idle requests with the fewest tokens left give up their whole draft
/// tables first, each by one `Release` the workers of its entries stamp, until the units
/// cover it; a request with a call in flight keeps its table.
#[test]
fn draft_tables_are_given_up_fewest_tokens_left_first() {
    let mut bench = bench(1024);
    bench.scheduler.groups[0].capacity_mut().cache_groups = vec![(CacheGroupKind::Draft, 16)];
    let first = running(&mut bench);
    let scheduler = &mut bench.scheduler;
    let table = |end| Blocks {
        first: 0,
        shared: 0,
        end,
        asked: end,
    };

    // Request 2 has 2 tokens left to generate, request 1 has 4.
    let mut second = scheduler.requests[&first].clone();
    let owner = OwnerId(12);
    second.set_id_for_test(RequestId(2));
    second.set_attachments_for_test(vec![(A, owner, 5, false)]);
    if let proto::request::Request::Generation(input) = second.input_mut_for_test() {
        input.request_id = RequestId(2);
        input.max_und_tokens = 2;
    }
    second.blocks_mut_for_test()[usize::from(KV)] = table(2);
    second.set_draft_tokens_for_test(32);
    scheduler.owners.insert(owner, second.id());
    scheduler.requests.insert(second.id(), second);
    scheduler.running.push(RequestId(2));
    scheduler
        .requests
        .get_mut(&first)
        .unwrap()
        .blocks_mut_for_test()[usize::from(KV)] = table(3);

    assert_eq!(scheduler.give_up_drafts(0, 2), 0);
    let release = |owner, count| runtime::Request::Release {
        owner,
        class: KV,
        at: 0,
        count,
        after: Vec::new(),
    };
    let stamps: Vec<_> = bench
        .stamps()
        .into_iter()
        .filter(|(group, _)| *group == A)
        .collect();
    assert_eq!(stamps, [(A, release(owner, 2))]);
    let scheduler = &mut bench.scheduler;
    assert_eq!(scheduler.requests[&RequestId(2)].num_draft_tokens(), 0);
    assert_eq!(
        scheduler.requests[&RequestId(2)].blocks_for_test()[0],
        Blocks::default()
    );

    // Request 1 has a call in flight: it keeps its table, and the shortage stays.
    scheduler
        .requests
        .get_mut(&first)
        .unwrap()
        .scheduled_mut_for_test()[Phase::Decode.index()] = 1;
    assert_eq!(scheduler.give_up_drafts(0, 2), 2);
    scheduler
        .requests
        .get_mut(&first)
        .unwrap()
        .completed_mut_for_test()[Phase::Decode.index()] = 1;
    assert_eq!(scheduler.give_up_drafts(0, 5), 2);
    let stamps: Vec<_> = bench
        .stamps()
        .into_iter()
        .filter(|(group, _)| *group == A)
        .collect();
    assert_eq!(stamps, [(A, release(OWNER_A, 3))]);
}

/// A kernel generation of no drafts gives up every request's draft table at its boundary
/// and runs the requests' next steps as decodes on the group whose verifications held them;
/// one of drafts runs them as verifications and refills again, on the same group.
#[test]
fn a_generation_of_no_drafts_gives_up_the_draft_tables_and_decodes() {
    let bit = |phase: Phase| 1_u32 << phase.index();
    let verifying = bit(Phase::Prefill) | bit(Phase::Verify) | bit(Phase::Refill);
    let decoding = bit(Phase::Prefill) | bit(Phase::Decode) | bit(Phase::Refill);
    let limits = |draft_tokens, phases| super::super::GraphLimits {
        config: proto::config::SchedulerConfig {
            draft_tokens,
            ..proto::config::SchedulerConfig::default()
        },
        buckets: Vec::new(),
        phases: vec![(A, phases)],
        max_logprobs: 0,
    };

    let mut bench = bench(1024);
    bench.scheduler.groups[0].capacity_mut().cache_groups = vec![(CacheGroupKind::Draft, 16)];
    bench.scheduler.groups[0].capacity_mut().phases = verifying;
    bench.scheduler.config.draft_tokens = 2;
    let id = running(&mut bench);
    let request = bench.scheduler.requests.get_mut(&id).unwrap();
    request.placement_mut_for_test()[Phase::Verify.index()] = Some(A);
    request.placement_mut_for_test()[Phase::Refill.index()] = Some(A);
    request.blocks_mut_for_test()[usize::from(KV)] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };
    request.set_draft_tokens_for_test(32);

    bench.scheduler.set_graphs(&limits(0, decoding));
    let scheduler = &bench.scheduler;
    assert_eq!(scheduler.config.draft_tokens, 0);
    assert!(scheduler.groups[0].serves(Phase::Decode));
    assert!(!scheduler.groups[0].serves(Phase::Verify));
    let request = &scheduler.requests[&id];
    assert_eq!(
        request.blocks_for_test()[usize::from(KV)],
        Blocks::default()
    );
    assert_eq!(request.num_draft_tokens(), 0);
    assert_eq!(request.placement_for_test()[Phase::Decode.index()], Some(A));
    assert_eq!(request.placement_for_test()[Phase::Verify.index()], None);
    let release = runtime::Request::Release {
        owner: OWNER_A,
        class: KV,
        at: 0,
        count: 3,
        after: Vec::new(),
    };
    let stamps: Vec<_> = bench
        .stamps()
        .into_iter()
        .filter(|(group, _)| *group == A)
        .collect();
    assert_eq!(stamps, [(A, release)]);

    // Drafts again: the request verifies and refills on the same group.
    bench.scheduler.set_graphs(&limits(2, verifying));
    let request = &bench.scheduler.requests[&id];
    assert_eq!(request.placement_for_test()[Phase::Verify.index()], Some(A));
    assert_eq!(request.placement_for_test()[Phase::Decode.index()], None);
    assert_eq!(request.placement_for_test()[Phase::Refill.index()], Some(A));
    assert_eq!(bench.scheduler.config.draft_tokens, 2);
}

/// The low watermark and the draft cache take only the units the regions have free, and the
/// units a short request waits for are not: a request visited first that would only grow its
/// headroom leaves them, and the short request asks for the block its next call writes (SD
/// §3.6, §4.4).
#[test]
fn headroom_leaves_the_units_a_short_request_waits_for() {
    let mut bench = bench(1024);
    bench.scheduler.groups[0].capacity_mut().cache_groups = vec![(CacheGroupKind::Full, 4)];
    let first = running(&mut bench);
    let scheduler = &mut bench.scheduler;
    let table = |end| Blocks {
        first: 0,
        shared: 0,
        end,
        asked: end,
    };

    // Request 1 computed its prompt and holds the block its next decode writes: it would ask
    // for its low watermark's block alone.
    let request = scheduler.requests.get_mut(&first).unwrap();
    request.set_computed_tokens_for_test(3);
    request.blocks_mut_for_test()[usize::from(KV)] = table(1);

    // Request 2 generated a token: its next decode writes a block it has not asked for, and
    // it waits for that block's unit, which the region now has.
    let mut second = scheduler.requests[&first].clone();
    let owner = OwnerId(12);
    second.set_id_for_test(RequestId(2));
    second.set_attachments_for_test(vec![(A, owner, 5, false)]);
    if let proto::request::Request::Generation(input) = second.input_mut_for_test() {
        input.request_id = RequestId(2);
    }
    second.token_ids_mut_for_test().push(7);
    second.set_computed_tokens_for_test(4);
    scheduler.owners.insert(owner, second.id());
    scheduler.requests.insert(second.id(), second);
    scheduler.running.push(RequestId(2));
    scheduler.short.insert(RequestId(2), (0, 1, Vec::new()));
    scheduler.kv.available_mut()[0] = 1;

    scheduler.allocate_ahead();
    scheduler.post().unwrap();
    let written: Vec<runtime::Request> = bench
        .take()
        .into_iter()
        .map(|(_, request)| request)
        .collect();
    let asked = runtime::Request::Allocate {
        owner,
        class: KV,
        at: 1,
        count: 1,
        units: 0,
    };
    assert_eq!(written, [asked]);
}

/// A step that forms no batch for a group whose workers hold a copy not yet finished sends
/// it an empty batch of a phase it serves, once its queue has nothing in flight; once the
/// executor returned the copy's `Finish`, it sends none (SD §2.1).
#[test]
fn a_group_with_a_copy_to_run_is_sent_an_empty_batch() {
    let (mut bench, copy) = copying();

    let batches = bench.scheduler.schedule();
    assert_eq!(batches.len(), 1);
    assert_eq!((batches[0].group, batches[0].phase), (A, Phase::Prefill));
    assert!(batches[0].requests.is_empty());

    bench.scheduler.groups[0].set_in_flight_for_test(1);
    assert!(
        bench.scheduler.schedule().is_empty(),
        "a batch is in flight"
    );
    bench.scheduler.groups[0].set_in_flight_for_test(0);

    bench.scheduler.stamped(vec![runtime::Request::Finish {
        copy,
        ok: true,
        after: vec![(A, 1)],
    }]);
    assert!(
        bench.scheduler.schedule().is_empty(),
        "the copy is finished"
    );
}

/// A copy that has not finished `prefetch_wait` of the tokens it moves after its `Copy`
/// arrived is given up through the executor with `Finish { ok: false }`, and its group
/// is sent no more empty batches for it (SD §4.4 "The bound of a copy"). A copy of no tokens
/// is given a second.
#[test]
fn a_copy_past_its_bound_is_given_up_through_its_group() {
    let (mut bench, copy) = copying();
    let arrived = Instant::now();

    bench.scheduler.give_up_late_copies(arrived);
    assert!(bench.stamps().is_empty(), "the copy is within its bound");

    bench
        .scheduler
        .give_up_late_copies(arrived + Duration::from_millis(1001));
    let given_up = runtime::Request::Finish {
        copy,
        ok: false,
        after: Vec::new(),
    };
    assert_eq!(bench.stamps(), [(A, given_up)]);
    assert!(bench.scheduler.schedule().is_empty());
}

/// Request 1's `Load` of one block on group A, responded to with `Copy`, which the scheduler passed to
/// group A's workers; groups A and B serve prefills and decodes under the packaged policy.
/// Returns the number of the `Load`.
fn copying() -> (Bench, runtime::RequestId) {
    let mut bench = bench(4096);
    for index in [0, 1] {
        let phases = [Phase::Prefill, Phase::Decode];
        serve(&mut bench, index, WorkerGroupRole::Model, &phases);
    }
    bench.attach(&[(A, OWNER_A, 3)]);
    bench.scheduler.submit(runtime::Request::Load {
        owner: OWNER_A,
        class: KV,
        at: 0,
        keys: vec![key(1)],
    });
    bench.scheduler.post().unwrap();
    let [(load, _)] = bench.take()[..] else {
        panic!("the `Load` is written");
    };

    // No copy is held before its `Copy` arrives.
    assert!(bench.scheduler.schedule().is_empty());
    let copied = Completion::Copy {
        group: A,
        keys: vec![key(1)],
        from: vec![(5, 1, 1)],
        to: vec![(4, 1, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: Vec::new(),
    };
    bench.complete(load, &copied);
    assert_eq!(bench.responses().len(), 1);
    (bench, load)
}

/// A running request that made no progress within the starvation timeout fails the scheduler
/// when nothing else runs or waits: nothing was formed for anything running.
#[test]
fn a_starved_request_alone_fails_the_scheduler() {
    let mut bench = bench(1024);
    let (output, outputs) = crossbeam_channel::unbounded();
    bench.scheduler.output = output;
    let id = running(&mut bench);
    let scheduler = &mut bench.scheduler;
    let long_ago = Instant::now().checked_sub(Duration::from_secs(31)).unwrap();
    scheduler
        .requests
        .get_mut(&id)
        .unwrap()
        .set_last_progress_for_test(long_ago);

    assert!(scheduler.schedule().is_empty());
    let failed = outputs.try_iter().find_map(|output| match output {
        Output::Failed(Error::Executor(message)) => Some(message),
        _ => None,
    });
    assert_eq!(
        failed.as_deref(),
        Some("no batch formed for 1 running request(s) at step 0")
    );
}

/// A block a step offloads is offered to the host once: offered again while its `Store` is
/// held or outstanding, before `cache` shows it on the host, it is not stored again (SD §4.4
/// "The write policy").
#[test]
fn a_block_offloaded_is_stored_once_until_its_store_is_responded() {
    let mut bench = bench(4096);
    // Group A's blocks of class `KV` have a host copy region; one is on the device in A.
    bench.scheduler.kv.classes_mut()[usize::from(KV)].host = Some((2, 1));
    let block = super::super::kv::Cached {
        key: key(1),
        class: KV,
        tokens: 16,
        tiers: super::super::kv::DEVICE,
        groups: 1 << A.0,
        pins: 1,
        last_used: 1,
        refused: None,
    };
    let page = super::super::kv::Cached::id(&block.key);
    bench.scheduler.kv.insert(block);

    let store = runtime::Request::Store {
        group: A,
        keys: vec![key(1)],
        tier: Tier::Host,
    };
    let written = |bench: &mut Bench| -> Vec<runtime::Request> {
        bench.scheduler.post().unwrap();
        bench
            .take()
            .into_iter()
            .map(|(_, request)| request)
            .collect()
    };
    bench.scheduler.offload(&[page]);
    bench.scheduler.offload(&[page]);
    assert_eq!(written(&mut bench), [store]);

    // Outstanding, it is not offered again either.
    bench.scheduler.offload(&[page]);
    assert!(written(&mut bench).is_empty());
}

/// A block whose `Store` to the host stored nothing is offered again, once a `Store` into its
/// host region has stored a block, and not before (SD §4.4 "The write policy").
#[test]
fn a_block_whose_store_stored_nothing_is_offered_again_once_its_host_region_stores_one() {
    let mut bench = bench(4096);
    // Group A's blocks of class `KV` have a host copy region (index 2); one no request holds
    // is on the device in A.
    bench.scheduler.kv.classes_mut()[usize::from(KV)].host = Some((2, 1));
    let block = super::super::kv::Cached {
        key: key(1),
        class: KV,
        tokens: 16,
        tiers: super::super::kv::DEVICE,
        groups: 1 << A.0,
        pins: 0,
        last_used: 1,
        refused: None,
    };
    let page = super::super::kv::Cached::id(&block.key);
    bench.scheduler.kv.insert(block);
    let store = runtime::Request::Store {
        group: A,
        keys: vec![key(1)],
        tier: Tier::Host,
    };

    // The host region has no room for it.
    bench.scheduler.offload(&[page]);
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    assert_eq!(taken.len(), 1);
    assert_eq!(taken[0].1, store);
    bench.complete(taken[0].0, &Completion::Full { region: 6 });
    assert_eq!(bench.responses().len(), 1);

    let offered = |bench: &mut Bench| -> Vec<runtime::Request> {
        bench.scheduler.offload(&[]);
        bench.scheduler.post().unwrap();
        bench
            .take()
            .into_iter()
            .map(|(_, request)| request)
            .collect()
    };
    assert!(offered(&mut bench).is_empty(), "nothing has moved");

    // A `Store` into the region stored a block.
    bench.scheduler.kv.stores_mut()[2] += 1;
    assert_eq!(offered(&mut bench), [store]);
    assert!(offered(&mut bench).is_empty(), "it is being stored");
}
