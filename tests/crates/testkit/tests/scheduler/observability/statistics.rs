//! Statistics and warm-up: the report a scheduler sends once a second and the warm-up requests the
//! engine adds when admission opens.
//!
//! A report's counters count the second it covers (admissions, their queue waits and prefix
//! hits, the batches whose outputs were applied and their tokens), its gauges state the scheduler
//! as it is when the report leaves (requests running and waiting), and its lifetime values carry
//! from report to report (the batches submitted, the longest queue wait, the steps). A warm-up
//! request is the engine's, under an id the scheduler gives it: it is served and counted like any
//! other request, and its events are dropped.

use engine::batch::ScheduleOutput;
use engine::batch::cache::ContextPolicy;
use engine::scheduler::Message;
use proto::report::SchedulerStats;
use proto::request::{
    CachePolicy, CacheResume, Event, FinishReason, GenerationRequest, MigrationCause, RequestId,
    SamplingParams,
};
use storage::runtime::{Completion, Request};

use crate::harness::{A, BLOCK, Deployment, KV_UNIT, row_positions, sharing, token};

/// The calls a report counts in `domain` as launched and as completed.
fn domain(report: &SchedulerStats, domain: &str) -> (u64, u64) {
    let stats = report.domain_stats.iter().find(|of| of.domain == domain);
    stats.map_or((0, 0), |stats| {
        (stats.launched_calls, stats.completed_calls)
    })
}

/// Each report counts the second it covers and states the gauges as they are when it leaves: the
/// first second admits a request and a reader of its prompt (queries of `prompt_len - 1` tokens
/// each, the reader's hit of three blocks) and leaves the reader running and a third request
/// waiting; the next second admits nothing, and keeps the longest queue wait; the last admits the
/// third. Over every report, the batches and their tokens are each counted once, and the batches
/// submitted are a lifetime count.
#[test]
fn each_report_counts_its_second_and_states_the_gauges_as_they_are() {
    let mut harness = Deployment::tokens().slots(1).build();
    // The second before any request.
    let idle = harness.next_report();
    assert_eq!(
        (
            idle.num_admitted_reqs,
            idle.num_running_reqs,
            idle.batch_count
        ),
        (0, 0, 0)
    );
    let domains: Vec<&str> = idle
        .domain_stats
        .iter()
        .map(|stats| stats.domain.as_str())
        .collect();
    assert_eq!(domains, ["prefill", "decode", "flow"]);

    let first = harness.submit(token(1, 13, 4));
    harness.settle(50);
    let reader = harness.submit(sharing(2, 1, 13, 200));
    let waiting = harness.submit(token(3, 9, 2));
    harness.run_until(20, |harness| !harness.tokens(reader).is_empty());
    assert_eq!(harness.tokens(first).len(), 4);

    let busy = harness.next_report();
    assert_eq!(busy.num_admitted_reqs, 2);
    assert!(busy.queue_wait_us_total > 0);
    assert_eq!(busy.avg_queue_wait_us, busy.queue_wait_us_total / 2);
    assert!(busy.max_queue_wait_us >= busy.avg_queue_wait_us);
    assert!(busy.max_queue_wait_us <= busy.queue_wait_us_total);
    let prefix = &busy.prefix_cache_stats;
    assert_eq!((prefix.base.queries, prefix.base.hits), (12 + 12, 12));
    assert_eq!(prefix.host_hits, 0);
    assert_eq!((busy.num_running_reqs, busy.num_waiting_reqs), (1, 1));
    assert_eq!(domain(&busy, "prefill"), (2, 2), "the two prefills");
    assert!(domain(&busy, "decode").0 > 0);
    assert_eq!(domain(&busy, "flow"), (0, 0));
    assert!(busy.steps > idle.steps);

    // A second that admits nothing counts no admission and no query; the lifetime values carry.
    let quiet = harness.next_report();
    assert_eq!(quiet.num_admitted_reqs, 0);
    assert_eq!(
        (
            quiet.prefix_cache_stats.base.queries,
            quiet.queue_wait_us_total
        ),
        (0, 0)
    );
    assert_eq!(quiet.max_queue_wait_us, busy.max_queue_wait_us);
    assert_eq!((quiet.num_running_reqs, quiet.num_waiting_reqs), (1, 1));
    assert_eq!(domain(&quiet, "prefill").0, 0);
    assert!(quiet.batch_count > 0, "the reader's decodes");
    assert!(quiet.step_counter >= busy.step_counter + quiet.batch_count);

    harness.apply(engine::scheduler::Message::Cancel(
        reader,
        FinishReason::Cancelled,
    ));
    harness.settle(100);
    assert_eq!(harness.tokens(waiting).len(), 2);
    let last = harness.next_report();
    assert_eq!(last.num_admitted_reqs, 1);
    assert_eq!(last.prefix_cache_stats.base.queries, 8);
    assert_eq!((last.num_running_reqs, last.num_waiting_reqs), (0, 0));

    // Every batch was responded to before the last report: each is counted in one second.
    let batches = harness.batches();
    let reports = harness.reports();
    let counted: u64 = reports.iter().map(|report| report.batch_count).sum();
    let tokens: u64 = reports.iter().map(|report| report.batch_tokens).sum();
    let computed: u64 = batches
        .iter()
        .filter(|batch| !batch.shape.is_media() && !batch.shape.is_expert_join())
        .map(|batch| batch.columns.tokens() as u64)
        .sum();
    assert_eq!(counted, batches.len() as u64);
    assert_eq!(tokens, computed);
    assert_eq!(last.step_counter, batches.len() as u64);
}

/// The value the reports' counter samples named `name` add up to: what the daemon's counter of
/// that name reads of this scheduler.
fn counted(reports: &[&SchedulerStats], name: &str) -> f64 {
    reports
        .iter()
        .flat_map(|report| &report.samples)
        .filter(|sample| sample.name == name && sample.kind == 0)
        .map(|sample| sample.value)
        .sum()
}

/// vLLM's token counters advance with the steps that commit tokens, not at a request's end: while
/// a request still runs, the reports have counted its prompt once and every token it was sent,
/// and each later report adds the tokens its second committed.
#[test]
fn the_token_counters_advance_while_a_request_runs() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 13, 400));
    harness.run_until(30, |harness| harness.tokens(id).len() >= 3);
    harness.next_report();

    let running = harness.tokens(id).len() as f64;
    assert!(harness.terminal(id).is_none(), "the request still runs");
    let reports = harness.reports();
    assert_eq!(counted(&reports, "prompt_tokens_total"), 13.0);
    assert_eq!(counted(&reports, "generation_tokens_total"), running);

    harness.next_report();
    assert!(harness.terminal(id).is_none(), "the request still runs");
    let reports = harness.reports();
    assert_eq!(counted(&reports, "prompt_tokens_total"), 13.0, "once");
    assert_eq!(
        counted(&reports, "generation_tokens_total"),
        harness.tokens(id).len() as f64
    );
    assert!(
        harness.tokens(id).len() as f64 > running,
        "the next second's decodes"
    );
}

/// A scheduler whose session the buffer pool opened beside another replica's states the pages of
/// its own arenas in its reports, as the same deployment opened alone does: their capacity, none in
/// use while idle, and a running request's blocks in use. The leader reads a replica's free
/// positions from these pages when it routes, so P/D's second replica on one host is offered the
/// prompts its free pages hold.
#[test]
fn a_session_opened_beside_another_replica_reports_its_arenas_pages() {
    let pages = |beside: bool| {
        let deployment = Deployment::tokens();
        let deployment = if beside {
            deployment.beside_another_replica()
        } else {
            deployment
        };
        let mut harness = deployment.build();
        let idle = harness.next_report().device_pages;

        let id = harness.submit(token(1, 40, 400));
        harness.run_until(30, |harness| !harness.tokens(id).is_empty());
        let busy = harness.next_report();
        assert_eq!(busy.num_running_reqs, 1);
        (idle, busy.device_pages)
    };

    let (alone, alone_busy) = pages(false);
    let (beside, beside_busy) = pages(true);
    assert!(alone.capacity > 0);
    assert_eq!(alone.used, 0);
    assert_eq!(beside, alone);
    assert_eq!(beside_busy.capacity, alone.capacity);
    assert!(beside_busy.used > 0, "{beside_busy:?}");
    assert_eq!(beside_busy.used, alone_busy.used);
}

/// The pages of cached blocks no running request holds are reclaimable: a shortage gives them up
/// before any request gives way, so they are room for the next request. The leader routes by the
/// pages a replica's request can take (`Pages::available`): a cache full of blocks no request reads
/// routes the next request there, rather than holding it at the leader for room that only a
/// shortage of an admitted request would free. A request that maps the blocks holds them, and they
/// are no longer room.
#[test]
fn the_pages_of_cached_blocks_no_request_holds_are_available_to_the_next_request() {
    let mut harness = Deployment::tokens().build();
    let computed = harness.submit(token(1, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(computed, FinishReason::MaxTokens));
    let cached = harness.next_report().device_pages;
    assert!(cached.used > 0, "{cached:?}");
    assert_eq!(cached.reclaimable, cached.used);
    assert_eq!(cached.available(), cached.capacity);

    let reader = harness.submit(sharing(2, 1, 13, 400));
    harness.run_until(30, |harness| !harness.tokens(reader).is_empty());
    let read = harness.next_report().device_pages;
    assert_eq!(read.reclaimable, 0, "{read:?}");
    assert!(read.available() < read.capacity, "{read:?}");
}

/// The reclaimable pages of an arena whose parts each hold the pages of several blocks are the
/// parts the unheld blocks' bytes fill, as its used pages are the parts its held bytes fill: never
/// more than the used pages, and all of them once no request holds a block. Counting each block as
/// a whole part would state more reclaimable pages than the arena uses, and the leader, which
/// routes by `Pages::available`, would read a replica whose running requests hold its pages as one
/// with all of its capacity free.
#[test]
fn the_reclaimable_pages_of_blocks_sharing_a_part_are_at_most_the_used_pages() {
    // A part (one KV unit) holds the pages of 8 one-page blocks of BLOCK tokens.
    let mut harness = Deployment::tokens().page_bytes(KV_UNIT / 8).build();
    let computed = harness.submit(token(1, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(computed, FinishReason::MaxTokens));

    let cached = harness.next_report().device_pages;
    assert!(cached.used > 0, "{cached:?}");
    assert_eq!(cached.reclaimable, cached.used, "{cached:?}");
    assert_eq!(cached.available(), cached.capacity);

    // A request that maps the cached blocks holds them: none of them is room any more.
    let reader = harness.submit(sharing(2, 1, 13, 400));
    harness.run_until(30, |harness| !harness.tokens(reader).is_empty());
    let read = harness.next_report().device_pages;
    assert!(read.reclaimable <= read.used, "{read:?}");
    assert!(read.available() < read.capacity, "{read:?}");
}

/// An idle scheduler reports as free positions every position its arenas hold, counted in
/// blocks of its class and their positions: an arena of 256 units whose unit holds the pages of 8
/// blocks of BLOCK tokens holds 256 * 8 * BLOCK positions. Its pages are parts of the arena, so
/// pages times a block's tokens would state an eighth of them, and the leader, which routes by
/// these positions, would hold back requests the scheduler has room for.
#[test]
fn an_idle_scheduler_reports_every_position_its_arena_holds_as_free() {
    let harness = &mut Deployment::tokens().page_bytes(KV_UNIT / 8).build();
    let idle = harness.next_report().device_pages;
    assert_eq!(idle.used, 0, "{idle:?}");
    assert_eq!(
        idle.positions,
        idle.capacity * 8 * u64::from(BLOCK),
        "{idle:?}"
    );
}

/// The free positions a scheduler reports are bounded by every context a request takes, not by
/// the first alone: with two appended contexts whose blocks share one arena of 256 units, a
/// position block takes a unit in each, so the idle arena holds 128 blocks of each context and
/// 128 * BLOCK positions. Counting the first context alone would state twice that, and the leader
/// and the schedule's `pick` would send a request to a group whose arena cannot place it.
#[test]
fn the_free_positions_are_those_every_context_of_a_request_fits() {
    let harness = &mut Deployment::tokens()
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::append(), BLOCK),
        ])
        .build();
    let idle = harness.next_report().device_pages;
    assert_eq!(idle.used, 0, "{idle:?}");
    assert_eq!(
        idle.positions,
        idle.capacity / 2 * u64::from(BLOCK),
        "{idle:?}"
    );
}

/// A windowed context stops taking blocks at its window's blocks and one more, so beside an
/// appended context in one arena of 256 units it bounds the free positions only by those blocks:
/// a window of 8 positions in blocks of BLOCK (4) positions takes at most 3 units, which leaves
/// 253 blocks of the appended context and 253 * BLOCK positions. Counting the windowed context as
/// growing with the request would state half of that.
#[test]
fn a_windowed_context_bounds_the_free_positions_by_its_window_alone() {
    let harness = &mut Deployment::tokens()
        .cache(&[
            (ContextPolicy::append(), BLOCK),
            (ContextPolicy::windowed(8), BLOCK),
        ])
        .build();
    let idle = harness.next_report().device_pages;
    assert_eq!(idle.used, 0, "{idle:?}");
    let window_blocks = 8u64.div_ceil(u64::from(BLOCK)) + 1;
    assert_eq!(
        idle.positions,
        (idle.capacity - window_blocks) * u64::from(BLOCK),
        "{idle:?}"
    );
}

/// The warm-up request the engine hands a scheduler: the prompt `[bos]`, greedy, ignoring the end
/// of text, seed 0, cache read and write off, two tokens.
fn warm_up_request() -> GenerationRequest {
    GenerationRequest {
        prompt_token_ids: vec![1],
        sampling: SamplingParams {
            temperature: 0.0,
            ignore_eos: true,
            seed: Some(0),
            ..SamplingParams::default()
        },
        cache: CachePolicy {
            read: false,
            write: false,
            ..CachePolicy::default()
        },
        ..token(0, 1, 2)
    }
}

/// The id the scheduler gave the warm-up request whose prefill is the first batch it formed.
fn warm_up_id(batches: &[ScheduleOutput]) -> RequestId {
    batches[0].requests[0]
}

/// A warm-up request is served like any request, and gives back what it held, but no event of it
/// reaches the daemon; it is counted as admitted like any request. A request after it is served as
/// usual.
#[test]
fn a_warm_up_request_is_served_with_its_events_dropped() {
    let mut harness = Deployment::tokens().build();
    harness.warm_up(warm_up_request());
    harness.run_until(30, |harness| !harness.batches().is_empty());
    let id = warm_up_id(&harness.batches());
    harness.run_until(30, |harness| {
        let functions: Vec<String> = harness
            .batches_of(id)
            .iter()
            .map(|batch| batch.function.to_string())
            .collect();
        functions.iter().any(|f| f == "prefill") && functions.iter().any(|f| f == "decode")
    });
    harness.run_until(30, |harness| harness.held() == 0);

    let events = harness.sent().filter(|(of, _)| *of == id).count();
    assert_eq!(events, 0, "no event of a warm-up request is sent");
    let batches = harness.batches_of(id).len();
    assert_eq!(
        batches, 2,
        "its prefill samples one token and one decode the other"
    );
    let report = harness.next_report();
    let admitted: u64 = harness
        .reports()
        .iter()
        .map(|report| report.num_admitted_reqs)
        .sum();
    assert_eq!(admitted, 1);
    assert_eq!(report.num_running_reqs, 0);
    assert_eq!(harness.batches_of(id).len(), batches, "it ended");

    // A warm-up request has no terminal event, so the steps end with the request after it.
    let after = harness.submit(token(1, 10, 3));
    harness.run_until(100, |harness| {
        harness.terminal(after).is_some() && harness.held() == 0
    });
    assert_eq!(harness.tokens(after).len(), 3);
}

/// A request of the daemon that takes the id of the warm-up request the scheduler holds is a
/// request of its own: it waits until the warm-up request ended, then is served whole, with every
/// event of its own and none of the warm-up's.
#[test]
fn a_request_of_a_warm_up_request_s_id_waits_for_its_end() {
    let mut harness = Deployment::tokens().build();
    harness.warm_up(warm_up_request());
    harness.run_until(30, |harness| !harness.batches().is_empty());
    let id = warm_up_id(&harness.batches());

    let client = harness.submit(token(id.0, 10, 3));
    harness.run_until(100, |harness| {
        harness.terminal(client).is_some() && harness.held() == 0
    });

    // The warm-up's prefill and decode run before the request's first call, its prefill.
    let functions: Vec<String> = harness
        .batches_of(id)
        .iter()
        .map(|batch| batch.function.to_string())
        .collect();
    assert_eq!(functions[..3], ["prefill", "decode", "prefill"]);
    assert_eq!(harness.tokens(client).len(), 3, "the request's own tokens");
    assert!(harness.finished_with(client, FinishReason::MaxTokens));
}

/// A continuation's record states how far its previous life computed
/// (`CacheResume::num_computed_tokens`): the reports count those positions as resumed, and the
/// part of them its admission's hit did not find, which it computes again, as recomputed. Its
/// previous life's blocks flushed from the device, the continuation finds none and computes them
/// all again; a continuation that finds its prefix cached computes again only what lies past its
/// hit (`hlse_request_resumed_tokens_total`, `hlse_request_recomputed_tokens_total`).
#[test]
fn a_continuation_counts_the_positions_it_resumed_and_those_it_computes_again() {
    for flushed in [true, false] {
        let mut harness = Deployment::tokens().build();
        let id = harness.submit(token(1, 6, 20));
        harness.run_until(100, |harness| harness.tokens(id).len() >= 9);
        let (reply, paused) = crossbeam_channel::bounded(1);
        harness.apply(Message::Pause(reply));
        harness.run_until(10, |_| paused.try_recv().is_ok());
        let (reply, drained) = crossbeam_channel::bounded(1);
        harness.apply(Message::Drain(
            MigrationCause::Drain,
            Some(std::time::Instant::now()),
            false,
            false,
            reply,
        ));
        harness.run_until(50, |_| drained.try_recv().is_ok());
        harness.apply(Message::Resume);
        assert!(matches!(
            harness.terminal(id),
            Some(Event::Migratable { .. })
        ));
        harness.run(5);
        if flushed {
            let (reply, flushed) = crossbeam_channel::bounded(1);
            harness.apply(Message::Flush(reply));
            harness.run_until(10, |_| flushed.try_recv().is_ok());
            harness.settle(20);
        }
        harness.next_report();
        let before = harness.reports().len();

        // The positions the previous life's calls wrote, which its record states.
        let written = harness
            .batches_of(id)
            .iter()
            .flat_map(|batch| row_positions(batch, id))
            .max()
            .unwrap();
        let recorded = u32::try_from(written + 1).unwrap();
        let lives = harness.events(id).len();
        let mut resumed = token(1, 6, 20);
        resumed.generated_token_ids = harness.tokens(id);
        if let Some(resume) = &mut resumed.cache.resume {
            resume.num_computed_tokens = recorded;
        } else {
            resumed.cache.resume = Some(CacheResume {
                epoch: 1,
                request_id: 1,
                num_computed_tokens: recorded,
            });
        }
        harness.submit(resumed);
        harness.run_until(300, |harness| {
            matches!(harness.events(id).last(), Some(Event::Finished { .. }))
        });
        let Some(Event::Scheduled { cached_tokens, .. }) = harness.events(id).get(lives).cloned()
        else {
            panic!("{:?}", harness.events(id));
        };
        if flushed {
            assert_eq!(cached_tokens, 0);
        } else {
            assert!(cached_tokens > 0);
        }

        harness.next_report();
        let reports = harness.reports();
        let counted = reports[before..]
            .iter()
            .fold((0, 0), |(resumed, recomputed), report| {
                (
                    resumed + report.resumed_tokens,
                    recomputed + report.recomputed_tokens,
                )
            });
        let recorded = u64::from(recorded);
        assert_eq!(
            counted,
            (recorded, recorded.saturating_sub(cached_tokens as u64)),
            "flushed: {flushed}"
        );
    }
}

/// A call left out of a step because the buffer pool had not placed its blocks while the step's
/// other rows were placed is counted (`calls_without_blocks`): no call is left out while every
/// placement arrives; then the pool withholds the second request's placements, its row is set
/// aside from the steps and the first request decodes on.
#[test]
fn a_call_left_out_of_a_step_for_its_late_blocks_is_counted() {
    let left_out = |reports: &[&SchedulerStats]| -> u64 {
        reports
            .iter()
            .map(|report| report.calls_without_blocks)
            .sum()
    };
    let mut harness = Deployment::tokens().build();
    let first = harness.submit(token(1, 9, 40));
    let second = harness.submit(token(2, 9, 40));
    harness.run_until(60, |harness| {
        harness.tokens(first).len() >= 2 && harness.tokens(second).len() >= 2
    });
    harness.next_report();
    assert_eq!(left_out(&harness.reports()), 0);

    let owner = harness.owner(second, A);
    harness.pool.withhold(move |request, completion| {
        matches!(request, Request::Grow { .. })
            && matches!(completion, Completion::Place { owner: of, .. } if Some(*of) == owner)
    });
    let decoded = harness.tokens(first).len();
    harness.run_until(200, |harness| {
        harness.pool.withheld() > 0 && harness.tokens(first).len() >= decoded + 5
    });
    harness.next_report();

    assert!(left_out(&harness.reports()) >= 1);
}

/// When every row of an open answer is waiting for placement (zero rows placed), `defer_withheld`
/// waits for the pool without deferring anything, so the scheduler loop must park cleanly instead
/// of busy-spinning `withheld_due()` at wall-clock zero timeout.
#[test]
fn a_sole_withheld_placement_does_not_busy_spin_scheduler_steps() {
    let mut harness = Deployment::tokens().build();
    let only = harness.submit(token(1, 9, 40));
    harness.run_until(60, |harness| harness.tokens(only).len() >= 2);

    let owner = harness.owner(only, A);
    harness.pool.withhold(move |request, completion| {
        matches!(request, Request::Grow { .. })
            && matches!(completion, Completion::Place { owner: of, .. } if Some(*of) == owner)
    });
    harness.run_until(60, |harness| harness.pool.withheld() > 0);
    // Advance the scheduler's logical clock past `withheld_bound()` so the bug condition
    // (`asked + withheld_bound <= now` with 0 placed rows) holds, then sleep 40 ms on wall clock.
    harness.step();
    harness.next_report();
    let before = harness.reports().last().map_or(0, |r| r.steps);
    std::thread::sleep(std::time::Duration::from_millis(40));
    harness.next_report();
    let after = harness.reports().last().map_or(0, |r| r.steps);

    let delta = after.saturating_sub(before);
    assert!(
        delta < 50,
        "scheduler must park when zero rows are placed (observed {delta} steps during 40 ms wait)"
    );
}
