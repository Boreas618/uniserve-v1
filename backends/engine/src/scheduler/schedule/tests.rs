use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::batch::cache::ContextPolicy;
use proto::config::{KvCacheConfig, WorkerGroupRole};
use proto::request::{GenerationFeatures, GenerationLimits, GenerationRequest, RequestId};
use storage::runtime::{self, Completion, Medium, OwnerId};

use super::super::tests::{A, Bench, KV, OWNER_A, bench, buckets_for, key, serve_functions};
use super::super::{Blocks, Output, Request, RequestStatus};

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
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
    }
}

/// Group `index` of the bench runs `functions` under `role`.
fn serve(bench: &mut Bench, index: usize, role: WorkerGroupRole, functions: &[&str]) {
    let group = &mut bench.scheduler.groups[index];
    group.config.role = role;
    serve_functions(&mut group.capacity, functions);
}

/// Request 1 of the bench, attached to group A, running with its prefill placed there.
fn running(bench: &mut Bench) -> RequestId {
    bench.attach(&[(A, OWNER_A, 3)]);
    let id = RequestId(1);
    let request = bench.scheduler.requests.get_mut(&id).unwrap();
    request.status = RequestStatus::Running;
    request.queued = false;
    request.groups.insert("prefill".to_owned(), A);
    bench.scheduler.running.push(id);
    id
}

/// A prefill chunk is what the policy asked, cut to the chunk limit, the prompt left and the
/// step's tokens; a decode costs one token and a media call none; every call costs one of the
/// step's calls, and nothing fits once they or the tokens are spent.
#[test]
fn a_call_takes_its_tokens_and_one_call_from_the_step() {
    let mut bench = bench(1024);
    serve(&mut bench, 0, WorkerGroupRole::Model, &["prefill", "decode", "encode_image"]);
    let scheduler = &mut bench.scheduler;
    scheduler.tune(|tuning| tuning.chunked_prefill_size = std::num::NonZeroUsize::new(8));
    let mut request = Request::new(tokens(1, &[1; 20], 4).into(), 1, Instant::now(), WINDOW, 0);

    let mut budget = (100, 3);
    let charge = |request: &Request, function, asked, budget: &mut (u32, usize)| {
        scheduler.charge(request, function, asked, budget)
    };
    assert_eq!(charge(&request, "prefill", 0, &mut budget), Some(8));
    assert_eq!(charge(&request, "prefill", 5, &mut budget), Some(5));
    assert_eq!(charge(&request, "prefill", 50, &mut budget), Some(8));
    assert_eq!(budget, (79, 0));
    assert_eq!(
        charge(&request, "decode", 0, &mut budget),
        None,
        "no call left"
    );

    let mut budget = (6, 4);
    assert_eq!(charge(&request, "prefill", 0, &mut budget), Some(6));
    request.num_computed_tokens = 17;
    let mut budget = (100, 4);
    assert_eq!(
        charge(&request, "prefill", 0, &mut budget),
        Some(3),
        "the prompt left"
    );
    assert_eq!(charge(&request, "decode", 0, &mut budget), Some(1));
    assert_eq!(charge(&request, "encode_image", 0, &mut budget), Some(0));
    assert_eq!(budget, (96, 1));

    let mut budget = (0, 4);
    assert_eq!(charge(&request, "prefill", 0, &mut budget), None);
    assert_eq!(
        charge(&request, "encode_image", 0, &mut budget),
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
    scheduler.groups[0].capacity.kv_cache = Some(KvCacheConfig::default());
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
        &["prefill", "decode"],
    );
    let scheduler = &mut bench.scheduler;
    let place = |scheduler: &mut super::Scheduler, id: u64| {
        let request = Request::new(tokens(id, &[1, 2], 4).into(), 1, Instant::now(), WINDOW, 0);
        scheduler.requests.insert(RequestId(id), request);
        let placed = scheduler.place(RequestId(id), None);
        (placed, scheduler.requests[&RequestId(id)].groups.clone())
    };

    let (placed, groups) = place(scheduler, 1);
    assert!(placed);
    assert_eq!(groups.get("prefill").copied(), Some(A));
    assert_eq!(groups.get("decode").copied(), Some(A));
    assert_eq!(scheduler.groups[0].occupancy.requests(), 1);

    serve(&mut bench, 0, WorkerGroupRole::Model, &["prefill"]);
    serve(&mut bench, 1, WorkerGroupRole::Experts, &["decode"]);
    let scheduler = &mut bench.scheduler;
    let (placed, groups) = place(scheduler, 2);
    assert!(!placed);
    assert!(groups.is_empty());
    assert_eq!(scheduler.groups[0].occupancy.requests(), 1);
}

/// A kernel generation of no drafts runs the requests' next steps as decodes on the group whose
/// verifications held them; one of drafts runs them as verifications again, on the same group.
#[test]
fn a_generation_of_no_drafts_decodes_on_the_same_group() {
    let functions = |names: &[&str]| -> BTreeMap<String, u32> {
        names.iter().map(|name| ((*name).to_owned(), 16)).collect()
    };
    let verifying = ["prefill", "verify"];
    let decoding = ["prefill", "decode"];
    let limits = |draft_tokens, names: &[&str]| super::super::GraphLimits {
        config: proto::config::SchedulerConfig {
            draft_tokens,
            ..proto::config::SchedulerConfig::default()
        },
        buckets: vec![(A, buckets_for(names, 16))],
        functions: vec![(A, functions(names))],
        max_logprobs: 0,
    };

    let mut bench = bench(1024);
    bench.scheduler.groups[0].capacity.cache_groups = vec![(ContextPolicy::append(), 16)];
    serve_functions(&mut bench.scheduler.groups[0].capacity, &verifying);
    bench.scheduler.config.draft_tokens = 2;
    let id = running(&mut bench);
    let request = bench.scheduler.requests.get_mut(&id).unwrap();
    request.groups.insert("verify".to_owned(), A);

    bench.scheduler.set_graphs(&limits(0, &decoding));
    let scheduler = &bench.scheduler;
    assert_eq!(scheduler.config.draft_tokens, 0);
    assert!(scheduler.groups[0].serves("decode"));
    assert!(!scheduler.groups[0].serves("verify"));
    let request = &scheduler.requests[&id];
    assert_eq!(request.groups.get("decode").copied(), Some(A));
    assert_eq!(request.groups.get("verify").copied(), None);

    // Drafts again: the request verifies on the same group.
    bench.scheduler.set_graphs(&limits(2, &verifying));
    let request = &bench.scheduler.requests[&id];
    assert_eq!(request.groups.get("verify").copied(), Some(A));
    assert_eq!(request.groups.get("decode").copied(), None);
    assert_eq!(bench.scheduler.config.draft_tokens, 2);
}

/// The low watermark and the draft cache take only the units the regions have free, and the
/// units a short request waits for are not: a request visited first that would only grow its
/// headroom leaves them, and the short request asks for the block its next call writes (SD
/// §3.6, §4.4).
#[test]
fn headroom_leaves_the_units_a_short_request_waits_for() {
    let mut bench = bench(1024);
    serve(&mut bench, 0, WorkerGroupRole::Model, &["prefill", "decode"]);
    bench.scheduler.groups[0].capacity.cache_groups = vec![(ContextPolicy::append(), 4)];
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
    request.num_computed_tokens = 3;
    request.blocks[usize::from(KV)] = table(1);

    // Request 2 generated a token: its next decode writes a block it has not asked for, and
    // it waits for that block's unit, which the region now has.
    let mut second = scheduler.requests[&first].clone();
    let owner = OwnerId(12);
    second.id = RequestId(2);
    second.attachments = vec![(A, owner, 5, false)];
    if let proto::request::Request::Generation(input) = &mut second.input {
        input.request_id = RequestId(2);
    }
    second.token_ids.push(7);
    second.num_computed_tokens = 4;
    scheduler.owners.insert(owner, second.id);
    scheduler.requests.insert(second.id, second);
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
    assert_eq!(
        (batches[0].group, batches[0].function.as_ref()),
        (A, "prefill")
    );
    assert!(batches[0].requests.is_empty());

    bench.scheduler.groups[0].occupancy.set_in_flight(1);
    assert!(
        bench.scheduler.schedule().is_empty(),
        "a batch is in flight"
    );
    bench.scheduler.groups[0].occupancy.set_in_flight(0);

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
        let functions = ["prefill", "decode"];
        serve(&mut bench, index, WorkerGroupRole::Model, &functions);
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

/// A running request that made no progress within the starvation timeout fires the stall
/// watchdog (`Fault::Stalled`): on the first stall the schedule rolls back / unregisters with
/// zero failed requests; if even the recovered built-in schedule cannot form a batch (no room)
/// and stalls again without progress, the scheduler fails with `Error::Schedule(Fault::Stalled)`.
#[test]
fn a_starved_request_alone_triggers_stall_watchdog_without_failing_requests() {
    let mut bench = bench(1024);
    let (output, outputs) = crossbeam_channel::unbounded();
    bench.scheduler.output = output;
    let id = running(&mut bench);
    let scheduler = &mut bench.scheduler;
    let long_ago = Instant::now().checked_sub(Duration::from_secs(31)).unwrap();
    scheduler.requests.get_mut(&id).unwrap().last_progress = long_ago;

    assert!(scheduler.schedule().is_empty());
    let rolled_back = outputs.try_iter().find_map(|output| match output {
        Output::ScheduleRolledBack(message) => Some(message),
        _ => None,
    });
    assert!(
        rolled_back.is_some(),
        "expected stall watchdog rollback event on first stall"
    );
    assert!(
        scheduler.requests.contains_key(&id),
        "stall watchdog must not fail in-flight requests"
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
        tier: Medium::Host,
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
        tier: Medium::Host,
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

/// Group A of the bench serving prefill and decode, with request 1 running a prefill of 3 prompt
/// tokens and request 2 running a decode there, each holding the KV blocks its call writes.
fn prefill_beside_decode(bench: &mut Bench) -> (RequestId, RequestId) {
    serve(bench, 0, WorkerGroupRole::Model, &["prefill", "decode"]);
    bench.scheduler.groups[0].capacity.cache_groups = vec![(ContextPolicy::append(), 4)];
    let first = running(bench);
    let scheduler = &mut bench.scheduler;
    let table = |end| Blocks {
        first: 0,
        shared: 0,
        end,
        asked: end,
    };
    {
        let request = scheduler.requests.get_mut(&first).unwrap();
        request.blocks[usize::from(KV)] = table(2);
        request.groups.insert("decode".to_owned(), A);
    }
    let mut second = scheduler.requests[&first].clone();
    let owner = OwnerId(12);
    second.id = RequestId(2);
    second.attachments = vec![(A, owner, 5, true)];
    if let proto::request::Request::Generation(input) = &mut second.input {
        input.request_id = RequestId(2);
    }
    second.token_ids.push(7);
    second.num_computed_tokens = 3;
    second.blocks[usize::from(KV)] = table(2);
    scheduler.owners.insert(owner, second.id);
    scheduler.requests.insert(second.id, second);
    scheduler.running.push(RequestId(2));
    (first, RequestId(2))
}

/// Forms the step the schedule's `work` names among running requests, as `schedule` does: each
/// call is judged by the core before it changes anything, the batches are sealed, and the core
/// launches what it accepted. Returns the step's batches and the first refusal.
fn form(
    bench: &mut Bench,
    work: &[(RequestId, u32)],
) -> (Vec<crate::batch::Batch>, Option<String>) {
    let scheduler = &mut bench.scheduler;
    let mut budget = (scheduler.budget.tokens, scheduler.budget.calls);
    let mut batches = Vec::new();
    let mut scheduled = std::collections::HashSet::new();
    let mut pick = scheduler.core.begin_step();
    let mut refused = None;
    for &(id, asked) in work {
        let mut step = super::Step {
            budget: &mut budget,
            batches: &mut batches,
            scheduled: &mut scheduled,
            pick: &mut pick,
            refused: &mut refused,
        };
        scheduler.compute(id, asked, &mut step);
    }
    for batch in &mut batches {
        scheduler.seal(batch).unwrap();
    }
    scheduler
        .core
        .launch(pick, &batches, &scheduler.groups)
        .unwrap();
    (batches, refused.map(|fault| fault.to_string()))
}

/// A request's progress as the scheduler states it: calls scheduled, tokens computed and in
/// flight.
fn progress(bench: &Bench, id: RequestId) -> (BTreeMap<String, u32>, u32, u32) {
    let request = &bench.scheduler.requests[&id];
    let scheduled = request
        .scheduled
        .iter()
        .map(|(function, &count)| (function.clone(), count))
        .collect();
    (
        scheduled,
        request.num_computed_tokens,
        request.num_tokens_in_flight,
    )
}

/// A step that names a running prefill and a running decode of one group, as the chunked-prefill
/// schedule does at every mixed step, launches both calls: the core holds the group's prefill and
/// decode batches of a step as one batch of the group, so it accepts what the scheduler formed,
/// and both requests advance by what their calls compute. Once both batches end, the group takes
/// the next step's calls again.
#[test]
fn a_prefill_and_a_decode_of_one_group_launch_in_one_step() {
    let mut bench = bench(4096);
    let (prefill, decode) = prefill_beside_decode(&mut bench);

    let (batches, refused) = form(&mut bench, &[(decode, 1), (prefill, 3)]);

    assert_eq!(refused, None);
    let functions: Vec<_> = batches
        .iter()
        .map(|batch| batch.function.to_string())
        .collect();
    assert_eq!(functions, ["decode", "prefill"]);
    assert_eq!(
        progress(&bench, prefill).1,
        3,
        "the prefill computed its 3 prompt tokens"
    );
    assert_eq!(
        progress(&bench, decode).2,
        1,
        "the decode's token is in flight"
    );
    assert_eq!(bench.scheduler.stats.schedule_refusals, 0);

    // Both batches end; the core frees the group, and the next step's decode launches.
    for batch in &batches {
        bench.scheduler.core.on_batch_finished(batch.id);
        bench.scheduler.groups[0].occupancy.finish_batch();
    }
    let request = bench.scheduler.requests.get_mut(&decode).unwrap();
    request.num_tokens_in_flight = 0;
    request.completed = request.scheduled.clone();
    let (next, refused) = form(&mut bench, &[(decode, 1)]);
    assert_eq!(refused, None);
    assert_eq!(next.len(), 1);
}

/// A call the core refuses leaves nothing behind: the request's scheduled calls, computed tokens
/// and tokens in flight stay as they were, no batch holds its row, and the refusal is counted.
/// Here the core holds group A's queue as full (two steps it launched there have not ended) while
/// the scheduler's own record of the group says it has room.
#[test]
fn a_call_the_core_refuses_changes_nothing() {
    let mut bench = bench(4096);
    let (prefill, decode) = prefill_beside_decode(&mut bench);
    let before = (progress(&bench, prefill), progress(&bench, decode));

    // Two steps of another request on group A that the core launched and that have not ended.
    for _ in 0..2 {
        let core = &mut bench.scheduler.core;
        let mut pick = core.begin_step();
        core.admits(&pick, 0, RequestId(9), 1, 1).unwrap();
        pick.add(0, RequestId(9), 1);
        core.launch(pick, &[], &bench.scheduler.groups).unwrap();
    }

    let (batches, refused) = form(&mut bench, &[(decode, 1), (prefill, 3)]);

    assert!(
        batches.is_empty(),
        "no batch holds a refused call: {batches:?}"
    );
    assert!(refused.is_some_and(|fault| fault.contains("lends no batch of group 0")));
    assert_eq!(
        (progress(&bench, prefill), progress(&bench, decode)),
        before
    );
    assert_eq!(
        bench.scheduler.stats.schedule_refusals, 2,
        "each refused call is counted"
    );
}

/// A waiting request alone, which the scheduler has room to admit, under a schedule whose every
/// answer naming it the interface refuses (the testkit's deployment `Ranked` asks one token more
/// than a request of priority -2 has pending): each step forms nothing and leaves it out, so its
/// wait counts, and once it has waited past the starvation bound the stall is the schedule's
/// fault, which the scheduler reports as it rolls the schedule back.
#[test]
fn a_waiting_request_whose_every_answer_is_refused_faults_the_schedule_past_the_bound() {
    let mut bench = bench(4096);
    let (output, outputs) = crossbeam_channel::unbounded();
    bench.scheduler.output = output;
    serve(
        &mut bench,
        0,
        WorkerGroupRole::Model,
        &["prefill", "decode"],
    );
    bench.scheduler.groups[0].capacity.kv_cache = Some(KvCacheConfig::default());
    bench.scheduler.limits = GenerationLimits {
        features: GenerationFeatures::all(),
        ..GenerationLimits::default()
    };

    let ranked = proto::config::Package {
        directory: concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/crates/testkit/tests/deployment"
        )
        .to_owned(),
        digest: String::new(),
        kernels: proto::config::Kernels::new(),
    };
    let module = crate::modules::module(&ranked).expect("the testkit's deployment builds");
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    let prepared = bench
        .scheduler
        .schedule
        .preparation()
        .prepare(builtins.clone(), Some(module))
        .expect("the deployment's schedule instantiates");
    let (reply, switched) = crossbeam_channel::bounded(1);
    bench.scheduler.apply(super::super::Message::SetSchedule(
        Box::new(prepared),
        reply,
    ));
    switched.recv().unwrap().expect("the schedule switches");
    bench.scheduler.apply(super::super::Message::CommitSchedule);

    let bound = Duration::from_millis(100);
    bench
        .scheduler
        .tune(|tuning| tuning.starvation_timeout = bound);
    bench.scheduler.apply(super::super::Message::Retune);
    let mut excess = tokens(1, &[1, 2, 3], 4);
    excess.priority = -2;
    bench.scheduler.add_request(excess.into(), WINDOW);

    // Steps 20 ms apart, until the schedule faults or well past the bound.
    let started = Instant::now();
    let mut faults = Vec::new();
    while faults.is_empty() && started.elapsed() < bound * 10 {
        assert!(
            bench.scheduler.schedule().is_empty(),
            "a refused step forms nothing"
        );
        faults.extend(outputs.try_iter().filter_map(|output| match output {
            Output::ScheduleRolledBack(fault) => Some(fault),
            _ => None,
        }));
        std::thread::sleep(Duration::from_millis(20));
    }

    assert!(bench.scheduler.stats.schedule_refusals >= 1);
    assert_eq!(faults.len(), 1, "{faults:?}");
    assert!(faults[0].contains("stalled ready request 1"), "{faults:?}");
    assert!(started.elapsed() > bound);
}
