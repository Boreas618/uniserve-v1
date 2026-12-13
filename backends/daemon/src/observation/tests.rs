//! Behavioral tests of the daemon's in-memory observation store (`stats` + `events` backend).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use super::*;

struct Manual(Mutex<SystemTime>);

impl Clock for Manual {
    fn now(&self) -> SystemTime {
        *self.0.lock().unwrap()
    }
}

fn store(retention: Retention) -> (Store, Arc<Manual>) {
    let clock = Arc::new(Manual(Mutex::new(
        SystemTime::UNIX_EPOCH + Duration::from_secs(86_400),
    )));
    let store = Store::new(Arc::clone(&clock) as Arc<dyn Clock>, retention).unwrap();
    (store, clock)
}

/// The rows of `table` admitted by `filter` (every row when empty) a cursor over the store reads
/// now, at most `limit` of them, as a JSON array.
fn rows(store: &Store, table: &str, filter: &[&str], limit: usize) -> serde_json::Value {
    let filter: Vec<String> = filter.iter().map(|name| (*name).to_owned()).collect();
    let mut cursor = futures::executor::block_on(store.cursor(table, &filter)).unwrap();
    serde_json::from_slice(&cursor.fetch(usize::MAX, limit)).unwrap()
}

fn at(clock: &Manual, seconds: f64) {
    *clock.0.lock().unwrap() =
        SystemTime::UNIX_EPOCH + Duration::from_secs(86_400) + Duration::from_secs_f64(seconds);
}

fn labels(pairs: &[(&str, &str)]) -> Labels {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect()
}

fn fields(pairs: &[(&str, serde_json::Value)]) -> Fields {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect()
}

fn short() -> Retention {
    Retention {
        fine: Tier {
            width: Duration::from_secs(1),
            keep: Duration::from_secs(10),
        },
        coarse: Tier {
            width: Duration::from_secs(5),
            keep: Duration::from_secs(30),
        },
        events: Duration::from_secs(20),
        capacity: 4,
    }
}

#[test]
fn snapshots_and_retention_expose_exact_stats_and_events() {
    let (store, clock) = store(short());
    let name = "hlse_requests_total";
    let none = Labels::new();

    for (second, delta) in [(0.2, 1.0), (0.7, 1.0), (1.5, 1.0), (3.2, 2.0)] {
        at(&clock, second);
        store.add(name, &none, 1, delta).unwrap();
    }

    at(&clock, 4.0);
    let snap = rows(&store, "stats", &[name], usize::MAX);
    let total: f64 = snap
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["value"].as_f64().unwrap())
        .sum();
    assert_eq!(total, 5.0);
    assert_eq!(store.fine_width(), 1_000_000_000);
    assert!(
        !store
            .points(86_400 * 1_000_000_000, 86_404 * 1_000_000_000)
            .is_empty()
    );

    // Aging past fine retention yields coarse buckets with exact 5s `end_ns` (not hardcoded 1s).
    at(&clock, 20.0);
    let coarse = rows(&store, "stats", &[name], usize::MAX);
    let coarse_rows = coarse.as_array().unwrap();
    assert_eq!(coarse_rows.len(), 1);
    assert_eq!(
        coarse_rows[0]["end_ns"].as_i64().unwrap() - coarse_rows[0]["time"].as_i64().unwrap(),
        5_000_000_000,
        "coarse bucket must report its 5s tier width, not hardcoded 1s"
    );

    // Aging past coarse retention folds into a single retired summary; forgetting drops it.
    at(&clock, 60.0);
    let aged = rows(&store, "stats", &[], usize::MAX);
    assert_eq!(aged.as_array().unwrap().len(), 1);
    assert_eq!(aged[0]["value"], 5.0);
    assert_eq!(
        aged[0]["end_ns"].as_i64().unwrap() - aged[0]["time"].as_i64().unwrap(),
        5_000_000_000,
    );
    store.forget(1);
    let forgotten = rows(&store, "stats", &[], usize::MAX);
    assert_eq!(forgotten.as_array().unwrap().len(), 0);

    // Events retain at most capacity (4) and drop past retention window (20s).
    for second in 0..6 {
        at(&clock, 100.0 + f64::from(second) * 5.0);
        store.append(Kind::Log, Labels::new(), fields(&[("n", second.into())]), 8);
    }
    let retained = rows(&store, "events", &["log"], 16);
    let retained_rows = retained.as_array().unwrap();
    assert!(
        retained_rows
            .iter()
            .all(|row| row["time"].as_i64().is_some()),
        "event time must serialize as i64 nanoseconds since Unix epoch: {retained}"
    );
    let ids: Vec<i64> = retained_rows
        .iter()
        .map(|row| row["fields"]["n"].as_str().unwrap().parse::<i64>().unwrap())
        .collect();
    assert_eq!(ids, [2, 3, 4, 5]);

    at(&clock, 136.0);
    let newer = store.events_after(0, 16);
    assert_eq!(newer.len(), 2);
}

#[test]
fn windows_read_quantiles_rates_and_latest_values() {
    let (store, clock) = store(Retention::default());
    let tpot = "hlse_tpot_seconds";
    let none = Labels::new();

    at(&clock, 0.0);
    store.observe(tpot, &none, 1, 5.0).unwrap();

    let mut reported = Histogram::new();
    for millis in 1..=100 {
        at(&clock, 20.0 + f64::from(millis % 10));
        if millis % 2 == 0 {
            reported.observe(f64::from(millis) / 1000.0);
        } else {
            store
                .observe(tpot, &none, 1, f64::from(millis) / 1000.0)
                .unwrap();
        }
    }
    store.merge(tpot, &none, 1, &reported).unwrap();

    at(&clock, 30.0);
    let window = store.stats().series(tpot).window(Duration::from_secs(15));
    let p99 = window.p99().unwrap();
    let p50 = window.p50().unwrap();
    assert!((p99 - 0.099).abs() / 0.099 < 0.09, "{p99}");
    assert!((p50 - 0.050).abs() / 0.050 < 0.09, "{p50}");
    assert!((window.mean().unwrap() - 0.0505).abs() < 1e-9);
    assert!((window.rate().unwrap() - 100.0 / 15.0).abs() < 1e-9);

    let tokens = "hlse_generation_tokens_total";
    let pages = "hlse_kv_pages";
    for second in 0..10 {
        at(&clock, 100.0 + f64::from(second));
        for replica in ["0", "1"] {
            let replica = labels(&[("replica", replica)]);
            store.add(tokens, &replica, 2, 50.0).unwrap();
            store.set(pages, &replica, 2, f64::from(second)).unwrap();
        }
    }
    let window = store.stats().series(tokens).window(Duration::from_secs(10));
    assert_eq!(window.sum(), Some(1000.0));
    assert_eq!(window.rate(), Some(100.0));
    assert_eq!(
        store
            .stats()
            .series(pages)
            .label("replica", "0")
            .window(Duration::from_secs(10))
            .last(),
        Some(9.0)
    );
    let formatted = format::series(
        &store.stats(),
        &[tokens.to_owned()],
        Duration::from_secs(10),
        Duration::from_secs(5),
    );
    assert!(!formatted.is_empty());
}

#[test]
fn event_views_select_by_kind_and_writer() {
    let (store, clock) = store(Retention::default());
    at(&clock, 0.0);
    store.append(
        Kind::Revision,
        labels(&[(WRITER, "chunk")]),
        fields(&[("result", "committed".into())]),
        2,
    );
    at(&clock, 5.0);
    store.append(
        Kind::Revision,
        labels(&[(WRITER, "operator")]),
        fields(&[("result", "rolled_back".into())]),
        3,
    );
    store.append(Kind::Log, labels(&[(WRITER, "chunk")]), Fields::new(), 3);

    let revisions = store.events().kind(Kind::Revision);
    assert_eq!(revisions.last().unwrap().fields["result"], "rolled_back");
    assert_eq!(
        revisions.clone().writer("chunk").last().unwrap().revision,
        2
    );
    assert_eq!(
        store.events().writer("chunk").last().unwrap().kind,
        Kind::Log
    );
    assert_eq!(revisions.window(Duration::from_secs(2)).len(), 1);
    assert!(store.events().kind(Kind::Process).last().is_none());

    // A read of one kind counts its bound over that kind alone: the older events of another kind
    // do not crowd out the newer ones it reads.
    let snapshot = rows(&store, "events", &["log"], 1);
    assert_eq!(snapshot.as_array().unwrap().len(), 1);
    assert_eq!(snapshot[0]["kind"], "log");
}

#[test]
fn writes_keep_names_and_instruments_consistent() {
    let (store, _) = store(Retention::default());
    let none = Labels::new();

    assert!(store.add("requests_total", &none, 1, 1.0).is_ok());
    assert!(matches!(
        store.add("hlse:requests_total", &none, 1, 1.0),
        Err(Error::Name(_))
    ));
    assert!(matches!(
        store.add("9_requests_total", &none, 1, 1.0),
        Err(Error::Name(_))
    ));
    assert!(matches!(
        store.add("hlse_requests_total", &none, 1, -1.0),
        Err(Error::Value { .. })
    ));
    assert!(matches!(
        store.set("hlse_queue_requests", &none, 1, f64::NAN),
        Err(Error::Value { .. })
    ));
    store.add("hlse_requests_total", &none, 1, 1.0).unwrap();
    assert!(matches!(
        store.set("hlse_requests_total", &none, 1, 1.0),
        Err(Error::Instrument { .. })
    ));
}

/// A cursor's batch holds no more rows than its fetch asks for, however many fit its bytes, and
/// the batches together hold every row of the table once: the bound a reader's work per batch
/// relies on (`proto::FETCH_MAX_ROWS`).
#[tokio::test]
async fn a_cursor_batch_holds_no_more_rows_than_its_fetch_asks_for() {
    let (store, clock) = store(Retention::default());
    // Five series written in each of four seconds: twenty rows, each in a bucket of its own.
    for second in 0..4 {
        at(&clock, f64::from(second));
        for series in 0..5 {
            let labels = labels(&[("series", &series.to_string())]);
            store.add("hlse_tokens_total", &labels, 1, 1.0).unwrap();
        }
    }

    let mut cursor = store.cursor("stats", &[]).await.unwrap();
    let mut sizes = Vec::new();
    let mut total = 0.0;
    loop {
        let batch = cursor.fetch(usize::MAX, 6);
        let rows: Vec<serde_json::Value> = serde_json::from_slice(&batch).unwrap();
        if rows.is_empty() {
            break;
        }
        sizes.push(rows.len());
        total += rows
            .iter()
            .map(|row| row["value"].as_f64().unwrap())
            .sum::<f64>();
    }

    assert_eq!(sizes, [6, 6, 6, 2]);
    assert_eq!(total, 20.0);
}

/// Periodic per-second probe summaries read completed fine buckets rather than a rolling `[now -
/// 1s, now]` window: samples written after the ticker's offset within each second must still
/// appear on the next tick, while samples written before the ticker's offset must not be
/// double-counted across consecutive ticks.
#[test]
fn completed_probe_lines_are_phase_independent_without_double_counting() {
    let (obs, clock) = store(Retention::default());
    let counter = "generation_tokens_total";
    let latency = "inter_token_latency_seconds";
    let names = vec![counter.to_owned(), latency.to_owned()];
    let none = Labels::new();
    let one_second = Duration::from_secs(1);

    // Phase A: samples arrive late in each second (offset 0.8s) while ticks fire early (offset
    // 0.2s). The rolling `window(1s)` sees only the empty in-progress bucket, whereas
    // `completed(1s)` reads the just-completed bucket on every tick.
    for second in [10.0, 11.0, 12.0] {
        at(&clock, second + 0.8);
        obs.add(counter, &none, 1, 10.0).unwrap();
        obs.observe(latency, &none, 1, 0.005).unwrap();

        at(&clock, second + 1.2);
        let line = format::completed_line(&obs.stats(), &names, one_second)
            .expect("completed bucket must be visible even when writes follow tick phase");
        assert!(line.contains("generation_tokens_total +10"), "{line}");
        assert!(line.contains("inter_token_latency_seconds "), "{line}");
        assert!(line.contains(" n 1"), "{line}");

        let window = obs.stats().series(counter).completed(one_second);
        assert_eq!(window.sum(), Some(10.0));
        assert_eq!(window.rate(), Some(10.0));
    }

    // Phase B: samples arrive both before (0.2s) and after (0.9s) a late tick (0.8s).
    // Each tick must report the exact full previous bucket without double-counting the open
    // current bucket or losing the post-tick tail of the previous bucket.
    at(&clock, 20.2);
    obs.add(counter, &none, 1, 10.0).unwrap();
    at(&clock, 20.9);
    obs.add(counter, &none, 1, 3.0).unwrap();

    at(&clock, 21.2);
    obs.add(counter, &none, 1, 10.0).unwrap();
    at(&clock, 21.8);
    let bucket_20 = obs.stats().series(counter).completed(one_second);
    assert_eq!(bucket_20.sum(), Some(13.0));
    assert_eq!(bucket_20.rate(), Some(13.0));
    let line_20 = format::completed_line(&obs.stats(), &names, one_second).unwrap();
    assert_eq!(line_20, "generation_tokens_total +13");

    at(&clock, 21.9);
    obs.add(counter, &none, 1, 3.0).unwrap();
    at(&clock, 22.2);
    obs.add(counter, &none, 1, 10.0).unwrap();
    at(&clock, 22.8);
    let bucket_21 = obs.stats().series(counter).completed(one_second);
    assert_eq!(bucket_21.sum(), Some(13.0));
    assert_eq!(bucket_21.rate(), Some(13.0));

    // Multi-second completed windows sum exact closed buckets and exclude the open bucket (23s).
    at(&clock, 23.1);
    obs.add(counter, &none, 1, 99.0).unwrap();
    let three_seconds = obs
        .stats()
        .series(counter)
        .completed(Duration::from_secs(3));
    assert_eq!(three_seconds.sum(), Some(36.0));
    assert_eq!(three_seconds.rate(), Some(12.0));
    assert_eq!(
        obs.stats().series(counter).completed(Duration::ZERO).sum(),
        None
    );

    // A span smaller than the fine bucket width rounds up to one complete bucket with a matching
    // effective duration so rate stays exact.
    let (wide_store, wide_clock) = store(Retention {
        fine: Tier {
            width: Duration::from_secs(2),
            keep: Duration::from_secs(20),
        },
        coarse: Tier {
            width: Duration::from_secs(10),
            keep: Duration::from_secs(60),
        },
        events: Duration::from_secs(20),
        capacity: 4,
    });
    at(&wide_clock, 10.5);
    wide_store.add(counter, &none, 1, 20.0).unwrap();
    at(&wide_clock, 12.1);
    let wide = wide_store.stats().series(counter).completed(one_second);
    assert_eq!(wide.sum(), Some(20.0));
    assert_eq!(wide.rate(), Some(10.0));
}

#[test]
fn concurrent_writes_and_wait_free_prometheus_scrapes_are_exact_and_monotonic() {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};

    let store = Store::new(Arc::new(System), Retention::default()).unwrap();
    store
        .register_metric(
            "hlse_expert_tokens_total",
            Instrument::Counter,
            ExportPolicy::HistoryOnly,
        )
        .unwrap();
    let writers = 6_usize;
    let iters = 1_500_usize;
    let done = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(writers + 2));

    let scrape_value = |raw: &[u8], metric: &str, replica: &str| -> Option<f64> {
        let rows: Vec<serde_json::Value> = serde_json::from_slice(raw).unwrap();
        rows.iter()
            .find(|row| row["name"] == metric && row["labels"]["replica"] == replica)
            .and_then(|row| row["value"].as_f64())
    };

    std::thread::scope(|scope| {
        for worker in 0..writers {
            let store = store.clone();
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let shared = labels(&[("replica", "shared")]);
                let own = labels(&[("replica", &worker.to_string())]);
                let batch_labels = labels(&[("layer", "0"), ("expert", &worker.to_string())]);
                barrier.wait();
                for step in 0..iters {
                    store
                        .add("concurrent_tokens_total", &shared, 1, 1.0)
                        .unwrap();
                    store.add("worker_tokens_total", &own, 1, 2.0).unwrap();
                    store
                        .set("worker_inflight", &own, 1, (step % 17) as f64)
                        .unwrap();
                    store
                        .record_counters_batch(
                            "hlse_expert_tokens_total",
                            1,
                            &[(batch_labels.clone(), 3.0)],
                        )
                        .unwrap();
                    if step % 25 == 0 {
                        store
                            .observe("worker_latency_seconds", &own, 1, 0.005)
                            .unwrap();
                    }
                }
            });
        }

        let mut scrapers = Vec::new();
        for _ in 0..2 {
            let store = store.clone();
            let done = Arc::clone(&done);
            let barrier = Arc::clone(&barrier);
            scrapers.push(scope.spawn(move || {
                barrier.wait();
                let mut prev = 0.0_f64;
                let mut scrapes = 0_usize;
                while !done.load(Ordering::Acquire) {
                    let raw = store.prometheus_snapshot_json();
                    if let Some(current) = scrape_value(&raw, "concurrent_tokens_total", "shared") {
                        assert!(
                            current >= prev,
                            "lock-free counter stepped backward: {prev} -> {current}"
                        );
                        prev = current;
                    }
                    scrapes += 1;
                }
                assert!(scrapes > 0);
            }));
        }

        // Wait until writers finish by joining them inside a nested scope? We mark `done` once all
        // writers hit the expected total via wait-free observation, guaranteeing scrapers overlap
        // the full write burst.
        let expected = (writers * iters) as f64;
        loop {
            let raw = store.prometheus_snapshot_json();
            if scrape_value(&raw, "concurrent_tokens_total", "shared") == Some(expected) {
                break;
            }
            std::thread::yield_now();
        }
        done.store(true, Ordering::Release);
        for scraper in scrapers {
            scraper.join().unwrap();
        }
    });

    let expected_shared = (writers * iters) as f64;
    let raw = store.prometheus_snapshot_json();
    assert_eq!(
        scrape_value(&raw, "concurrent_tokens_total", "shared"),
        Some(expected_shared)
    );
    // `hlse_expert_tokens_total` stays omitted from `/metrics` while preserved in SQL `stats`.
    let prom_rows: Vec<serde_json::Value> = serde_json::from_slice(&raw).unwrap();
    assert!(
        !prom_rows
            .iter()
            .any(|row| row["name"] == "hlse_expert_tokens_total")
    );

    let span = Duration::from_secs(60);
    assert_eq!(
        store
            .stats()
            .series("concurrent_tokens_total")
            .label("replica", "shared")
            .window(span)
            .sum(),
        Some(expected_shared)
    );
    assert_eq!(
        store
            .stats()
            .series("worker_tokens_total")
            .window(span)
            .sum(),
        Some(expected_shared * 2.0)
    );
    assert_eq!(
        store
            .stats()
            .series("hlse_expert_tokens_total")
            .window(span)
            .sum(),
        Some(expected_shared * 3.0)
    );
}

#[test]
fn stats_log_concurrent_usage_and_occupancy_retire_cleanly() {
    use proto::report::SchedulerStats;

    let (store, _clock) = store(Retention::default());
    let recorder = record::Recorder::new(store, 1);
    let threads = 4_usize;
    let per_thread = 1_000_u64;
    let targets: Vec<_> = (0..threads).map(|_| recorder.target()).collect();

    std::thread::scope(|scope| {
        for (idx, target) in targets.iter().enumerate() {
            let log = Arc::clone(recorder.log());
            scope.spawn(move || {
                for _ in 0..per_thread {
                    log.usage(10, 3);
                }
                let mut stats = SchedulerStats {
                    revision: 1,
                    num_running_reqs: 4,
                    num_waiting_reqs: 1,
                    prefix_cache_usage: 0.5,
                    ..SchedulerStats::default()
                };
                stats.prefix_cache_stats.queries = 100;
                stats.prefix_cache_stats.hits = 75;
                target.scheduler(
                    record::Scheduler {
                        replica: idx as u32,
                        scheduler: 0,
                        epoch: 1,
                    },
                    &stats,
                );
            });
        }
    });

    let line = recorder.log().take_line(2.0);
    assert_eq!(line.prompt_tokens, threads as u64 * per_thread * 10);
    assert_eq!(line.generation_tokens, threads as u64 * per_thread * 3);
    assert_eq!(line.running, threads as u64 * 4);
    assert_eq!(line.waiting, threads as u64);
    assert!((line.cache_usage - 0.5).abs() < 1e-9);
    assert!((line.prefix_cache_hit_rate - 0.75).abs() < 1e-9);

    // Retiring every active target clears occupancy immediately from the single live store.
    for target in targets {
        target.retire();
    }
    let idle = recorder.log().take_line(2.0);
    assert_eq!(
        (
            idle.prompt_tokens,
            idle.generation_tokens,
            idle.running,
            idle.waiting
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(idle.cache_usage, 0.0);
}

#[test]
fn declarative_active_revision_only_policy_filters_older_revisions_from_metrics() {
    let (store, clock) = store(Retention::default());
    store
        .register_metric(
            "custom_profile_seconds",
            Instrument::Histogram,
            ExportPolicy::ActiveRevisionOnly,
        )
        .unwrap();
    at(&clock, 1.0);
    let rev1 = labels(&[("kernel", "old_kernel")]);
    let rev2 = labels(&[("kernel", "new_kernel")]);
    store
        .observe("custom_profile_seconds", &rev1, 1, 0.002)
        .unwrap();
    store
        .observe("custom_profile_seconds", &rev2, 2, 0.001)
        .unwrap();

    let prom_rows: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    let kernels: Vec<&str> = prom_rows
        .iter()
        .filter(|row| row["name"] == "custom_profile_seconds")
        .filter_map(|row| row["labels"]["kernel"].as_str())
        .collect();
    assert_eq!(kernels, ["new_kernel"]);
}

#[test]
fn dirty_series_since_never_misses_writes_after_multi_entry_batches() {
    let (store, clock) = store(Retention::default());
    at(&clock, 1.0);
    let target_id = 7_u64;

    // 1. Heterogeneous batch of 64 entries advances `table.generation` by 64 while enqueuing 1 op.
    let batch_entries: Vec<(String, Labels, Instrument, stats::Value)> = (0..64)
        .map(|i| {
            (
                "batch_metric".to_owned(),
                labels(&[("idx", &i.to_string())]),
                Instrument::Counter,
                stats::Value::Number(1.0),
            )
        })
        .collect();
    store
        .record_batch_for(
            target_id,
            1,
            batch_entries
                .iter()
                .map(|(n, l, i, v)| (n.as_str(), l.clone(), *i, v.clone())),
        )
        .unwrap();

    // 2. Counter batch of 128 entries (e.g., MoE expert counts) advances `table.generation` by 128.
    let expert_entries: Vec<(Labels, f64)> = (0..128)
        .map(|i| (labels(&[("expert", &i.to_string())]), 2.0))
        .collect();
    store
        .record_counters_batch_for(target_id, "expert_tokens_total", 1, &expert_entries)
        .unwrap();

    let (gen1, first) = store.stats().dirty_since(Duration::from_secs(60), 0);
    assert!(gen1 >= 192, "expected table generation >= 192, got {gen1}");
    assert!(!first.is_empty());

    // Subsequent single writes MUST NOT be hidden by an early-exit comparing op counts to table
    // generation.
    at(&clock, 2.0);
    store
        .add("single_after_batch", &labels(&[("k", "1")]), 1, 5.0)
        .unwrap();
    let (gen2, second) = store.stats().dirty_since(Duration::from_secs(60), gen1);
    assert!(
        gen2 > gen1,
        "generation must advance past {gen1}, got {gen2}"
    );
    assert!(
        second.iter().any(|m| m.name == "single_after_batch"),
        "dirty_series_since went blind after multi-entry batch: {second:?}"
    );

    // Idle call with no new writes returns empty and preserves generation.
    let (gen3, empty) = store.stats().dirty_since(Duration::from_secs(60), gen2);
    assert_eq!(gen3, gen2);
    assert!(empty.is_empty());
}

#[test]
fn retired_target_tombstone_prevents_late_writes_from_resurrecting_metrics() {
    let (store, clock) = store(Retention::default());
    at(&clock, 1.0);
    let target_a = 11_u64;
    let target_b = 12_u64;

    // Target A writes, then retires; late writes must never reappear in `/metrics`.
    store
        .add_for(
            target_a,
            "target_counter_total",
            &labels(&[("epoch", "1")]),
            1,
            3.0,
        )
        .unwrap();
    store.retire_target(target_a);
    // Target B retires BEFORE ever writing; late writes must still be rejected.
    store.retire_target(target_b);

    store
        .add_for(
            target_a,
            "target_counter_total",
            &labels(&[("epoch", "1")]),
            1,
            9.0,
        )
        .unwrap();
    store
        .set_for(
            target_b,
            "target_gauge",
            &labels(&[("epoch", "2")]),
            1,
            42.0,
        )
        .unwrap();

    let prom_rows: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    // Target A's pre-retirement counter (3.0) stays folded as a deployment-owned offset (without
    // the retired `epoch` label), while the late write of 9.0 and Target B's late gauge write
    // are both dropped by the tombstones.
    let counter_rows: Vec<&serde_json::Value> = prom_rows
        .iter()
        .filter(|row| row["name"] == "target_counter_total")
        .collect();
    assert_eq!(counter_rows.len(), 1, "unexpected rows: {prom_rows:?}");
    assert_eq!(counter_rows[0]["value"].as_f64(), Some(3.0));
    assert!(counter_rows[0]["labels"]["epoch"].is_null());
    assert!(
        !prom_rows.iter().any(|row| row["name"] == "target_gauge"),
        "retired target gauge leaked back into /metrics: {prom_rows:?}"
    );
}

#[test]
fn scalar_series_preserves_newest_gauge_and_atomic_counter_expire() {
    let (store, clock) = store(Retention::default());
    at(&clock, 20.0);
    store
        .set("ordered_gauge", &labels(&[("k", "a")]), 1, 200.0)
        .unwrap();
    // An older timestamp reading arriving late must not overwrite the newer gauge value.
    at(&clock, 10.0);
    store
        .set("ordered_gauge", &labels(&[("k", "a")]), 1, 100.0)
        .unwrap();

    let gauge_val = |rows: &[serde_json::Value]| {
        rows.iter()
            .find(|r| r["name"] == "ordered_gauge")
            .and_then(|r| r["value"].as_f64())
    };
    let rows: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    assert_eq!(gauge_val(&rows), Some(200.0));

    // Expire clears both gauge and counter cleanly; subsequent writes start fresh.
    at(&clock, 30.0);
    store
        .add("expiring_counter_total", &labels(&[("k", "a")]), 1, 7.0)
        .unwrap();
    store.expire("expiring_counter_total", |_| true);
    let after_expire: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    assert!(
        !after_expire
            .iter()
            .any(|r| r["name"] == "expiring_counter_total")
    );
    at(&clock, 31.0);
    store
        .add("expiring_counter_total", &labels(&[("k", "a")]), 1, 4.0)
        .unwrap();
    let after_rewrite: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    let val = after_rewrite
        .iter()
        .find(|r| r["name"] == "expiring_counter_total")
        .and_then(|r| r["value"].as_f64());
    assert_eq!(val, Some(4.0));
}

#[test]
fn atomic_scalar_seqlock_stays_consistent_under_concurrent_writes_expires_and_reads() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let (store, clock) = store(Retention::default());
    at(&clock, 100.0);
    let stop = Arc::new(AtomicBool::new(false));
    let lbl = labels(&[("k", "stress")]);

    std::thread::scope(|scope| {
        for worker in 0..2 {
            let store = store.clone();
            let lbl = lbl.clone();
            let stop = Arc::clone(&stop);
            scope.spawn(move || {
                for step in 0..500 {
                    let val = (worker * 1000 + step + 1) as f64;
                    store.add("seqlock_counter_total", &lbl, 1, 1.0).unwrap();
                    store.set("seqlock_gauge", &lbl, 1, val).unwrap();
                    if step % 100 == 50 {
                        store.expire("seqlock_gauge", |_| true);
                    }
                }
                stop.store(true, Ordering::Release);
            });
        }
        let reader_store = store.clone();
        let reader_stop = Arc::clone(&stop);
        let reader = scope.spawn(move || {
            let mut last_counter = 0.0_f64;
            while !reader_stop.load(Ordering::Acquire) {
                let rows: Vec<serde_json::Value> =
                    serde_json::from_slice(&reader_store.prometheus_snapshot_json()).unwrap();
                for row in &rows {
                    let val = row["value"].as_f64().expect("finite numeric metric value");
                    assert!(val.is_finite());
                    if row["name"] == "seqlock_counter_total" {
                        assert!(
                            val >= last_counter,
                            "monotonic counter regressed: {val} < {last_counter}"
                        );
                        last_counter = val;
                    }
                }
            }
        });
        reader.join().unwrap();
    });

    let final_rows: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    let final_counter = final_rows
        .iter()
        .find(|r| r["name"] == "seqlock_counter_total")
        .and_then(|r| r["value"].as_f64());
    assert_eq!(final_counter, Some(1000.0));
}

#[test]
fn epoch_switch_and_topology_shrink_keep_prometheus_counters_strictly_monotonic() {
    use proto::report::{PrefixCacheStats, SchedulerStats, live};
    use service::AtomicPage;
    use std::sync::atomic::{AtomicBool, Ordering};

    let (store, clock) = store(Retention::default());
    at(&clock, 10.0);
    let recorder = record::Recorder::new(store.clone(), 1);

    let sum_metric = |name: &str| -> f64 {
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
        rows.iter()
            .filter(|row| row["name"] == name)
            .filter_map(|row| row["value"].as_f64())
            .sum()
    };
    let count_series = |name: &str| -> usize {
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
        rows.iter().filter(|row| row["name"] == name).count()
    };

    // Epoch 1 serves with both `AtomicPage` live counters and `LiveTable` counters + gauges.
    let e1 = recorder.target();
    let e1_at = record::Scheduler {
        replica: 0,
        scheduler: 0,
        epoch: 1,
    };
    let e1_page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
    e1_page.fetch_add(live::GENERATION_TOKENS, 863_295, Ordering::Release);
    e1_page.fetch_add(live::PROMPT_TOKENS, 1_444_675, Ordering::Release);
    e1_page.fetch_add(
        live::SPEC_VERIFY_COMMITTED_TOKENS,
        863_745,
        Ordering::Release,
    );
    e1_page.fetch_add(
        live::PREFIX_CACHE_QUERIED_TOKENS,
        1_444_430,
        Ordering::Release,
    );
    e1_page.store(live::NUM_RUNNING_REQS, 64, Ordering::Release);
    e1.attach_live_page(
        e1_at,
        Arc::new(AtomicPage::open(&e1_page.descriptor().unwrap(), live::SLOTS).unwrap()),
    );
    e1.scheduler(
        e1_at,
        &SchedulerStats {
            revision: 1,
            num_running_reqs: 64,
            batch_count: 6_987,
            batch_tokens: 2_394_408,
            imports: 12,
            prefix_cache_stats: PrefixCacheStats {
                queries: 1_444_430,
                hits: 0,
                ..PrefixCacheStats::default()
            },
            ..SchedulerStats::default()
        },
    );

    // Epoch 2 starts on the same replica before epoch 1 retires.
    let e2 = recorder.target();
    let e2_at = record::Scheduler {
        replica: 0,
        scheduler: 0,
        epoch: 2,
    };
    let e2_page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
    e2_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 1, Ordering::Release);
    e2_page.fetch_add(
        live::PREFIX_CACHE_QUERIED_TOKENS,
        935_197,
        Ordering::Release,
    );
    e2_page.store(live::NUM_RUNNING_REQS, 24, Ordering::Release);
    e2.attach_live_page(
        e2_at,
        Arc::new(AtomicPage::open(&e2_page.descriptor().unwrap(), live::SLOTS).unwrap()),
    );
    e2.scheduler(
        e2_at,
        &SchedulerStats {
            revision: 2,
            num_running_reqs: 24,
            batch_count: 2,
            batch_tokens: 5,
            imports: 64,
            ..SchedulerStats::default()
        },
    );

    // Concurrent `/metrics` scraper must NEVER observe a torn drop across `e1.retire()`.
    let retired = Arc::new(AtomicBool::new(false));
    std::thread::scope(|scope| {
        let scrape_store = store.clone();
        let scrape_retired = Arc::clone(&retired);
        let scraper = scope.spawn(move || {
            let mut prev = [0.0_f64; 6];
            let names = [
                "hlse_spec_verify_committed_tokens_total",
                "hlse_batches_total",
                "hlse_batch_tokens_total",
                "hlse_prefix_cache_queried_tokens_total",
                "generation_tokens_total",
                "prompt_tokens_total",
            ];
            let mut scrapes = 0_usize;
            while !scrape_retired.load(Ordering::Acquire) || scrapes < 4 {
                let rows: Vec<serde_json::Value> =
                    serde_json::from_slice(&scrape_store.prometheus_snapshot_json()).unwrap();
                for (idx, name) in names.iter().enumerate() {
                    let sum: f64 = rows
                        .iter()
                        .filter(|row| row["name"] == *name)
                        .filter_map(|row| row["value"].as_f64())
                        .sum();
                    assert!(
                        sum >= prev[idx],
                        "{name} regressed during retire: {sum} < {}",
                        prev[idx]
                    );
                    prev[idx] = sum;
                }
                scrapes += 1;
            }
        });
        e1.retire();
        retired.store(true, Ordering::Release);
        scraper.join().unwrap();
    });

    // Every cumulative counter preserves epoch 1 + epoch 2 totals while epoch 1's gauge is gone.
    assert_eq!(
        sum_metric("hlse_spec_verify_committed_tokens_total"),
        863_746.0
    );
    assert_eq!(sum_metric("hlse_batches_total"), 6_989.0);
    let series_after_first_retire = count_series("hlse_batches_total");
    assert_eq!(sum_metric("hlse_batch_tokens_total"), 2_394_413.0);
    assert_eq!(
        sum_metric("hlse_prefix_cache_queried_tokens_total"),
        2_379_627.0
    );
    assert_eq!(sum_metric("generation_tokens_total"), 863_295.0);
    assert_eq!(sum_metric("prompt_tokens_total"), 1_444_675.0);
    assert_eq!(sum_metric("num_requests_running"), 24.0);

    // Additional epoch switches fold into the same epoch-stripped retired series (O(1) cardinality).
    let e3 = recorder.target();
    let e3_at = record::Scheduler {
        replica: 0,
        scheduler: 0,
        epoch: 3,
    };
    e3.scheduler(
        e3_at,
        &SchedulerStats {
            revision: 3,
            num_running_reqs: 10,
            batch_count: 11,
            batch_tokens: 100,
            ..SchedulerStats::default()
        },
    );
    e2.retire();
    assert_eq!(sum_metric("hlse_batches_total"), 7_000.0);
    assert_eq!(sum_metric("hlse_batch_tokens_total"), 2_394_513.0);
    assert_eq!(sum_metric("num_requests_running"), 10.0);
    // Retiring additional epochs must not grow counter series cardinality.
    assert!(
        count_series("hlse_batches_total") <= series_after_first_retire,
        "retiring additional epochs must keep counter series cardinality bounded"
    );

    // Multi-replica topology shrink (`DP2 -> TP`): retiring replica 1 keeps its counters while
    // dropping its gauge immediately.
    let r1 = recorder.target();
    r1.scheduler(
        record::Scheduler {
            replica: 1,
            scheduler: 0,
            epoch: 3,
        },
        &SchedulerStats {
            revision: 3,
            num_running_reqs: 5,
            batch_count: 50,
            ..SchedulerStats::default()
        },
    );
    assert_eq!(sum_metric("hlse_batches_total"), 7_050.0);
    assert_eq!(sum_metric("num_requests_running"), 15.0);
    r1.retire();
    assert_eq!(sum_metric("hlse_batches_total"), 7_050.0);
    assert_eq!(sum_metric("num_requests_running"), 10.0);

    // Once the final engine target retires, its gauges leave `/metrics` immediately while
    // deployment-owned cumulative counter offsets stay intact across the zero-engine gap.
    e3.retire();
    assert_eq!(count_series("num_requests_running"), 0);
    assert_eq!(sum_metric("hlse_batches_total"), 7_050.0);
    assert_eq!(
        sum_metric("hlse_spec_verify_committed_tokens_total"),
        863_746.0
    );
    assert_eq!(sum_metric("generation_tokens_total"), 863_295.0);
    assert_eq!(sum_metric("prompt_tokens_total"), 1_444_675.0);

    // When a fresh engine restarts after a crash or zero-engine gap, new increments add onto the
    // deployment-owned cumulative offsets rather than resetting totals to zero.
    let e4 = recorder.target();
    let e4_at = record::Scheduler {
        replica: 0,
        scheduler: 0,
        epoch: 4,
    };
    let e4_page = AtomicPage::create(live::SLOTS).unwrap();
    e4_page.fetch_add(live::GENERATION_TOKENS, 105, Ordering::Release);
    e4_page.fetch_add(live::PROMPT_TOKENS, 325, Ordering::Release);
    e4_page.store(live::NUM_RUNNING_REQS, 3, Ordering::Release);
    e4.attach_live_page(
        e4_at,
        Arc::new(AtomicPage::open(&e4_page.descriptor().unwrap(), live::SLOTS).unwrap()),
    );
    e4.scheduler(
        e4_at,
        &SchedulerStats {
            revision: 4,
            num_running_reqs: 3,
            batch_count: 10,
            ..SchedulerStats::default()
        },
    );
    assert_eq!(sum_metric("hlse_batches_total"), 7_060.0);
    assert_eq!(sum_metric("generation_tokens_total"), 863_400.0);
    assert_eq!(sum_metric("prompt_tokens_total"), 1_445_000.0);
    assert_eq!(sum_metric("num_requests_running"), 3.0);
}

#[test]
fn dropped_unretired_target_folds_deployment_offsets_and_survives_single_engine_crash_restart() {
    use proto::report::{SchedulerStats, live};
    use service::AtomicPage;
    use std::sync::atomic::Ordering;

    let (store, clock) = store(Retention::default());
    at(&clock, 20.0);
    let recorder = record::Recorder::new(store.clone(), 1);

    let sum_metric = |name: &str| -> f64 {
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
        rows.iter()
            .filter(|row| row["name"] == name)
            .filter_map(|row| row["value"].as_f64())
            .sum()
    };
    let count_series = |name: &str| -> usize {
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
        rows.iter().filter(|row| row["name"] == name).count()
    };

    // Simulate a failed launch / `replica.engine == 0` sink that is allocated and dropped without
    // ever emitting metrics or calling `retire()`.
    let abandoned = recorder.target();
    let e1 = recorder.target();
    let e2 = recorder.target();
    e1.scheduler(
        record::Scheduler {
            replica: 0,
            scheduler: 0,
            epoch: 1,
        },
        &SchedulerStats {
            revision: 1,
            num_running_reqs: 4,
            batch_count: 15,
            ..SchedulerStats::default()
        },
    );
    let e2_at = record::Scheduler {
        replica: 0,
        scheduler: 0,
        epoch: 2,
    };
    let e2_page = AtomicPage::create(live::SLOTS).unwrap();
    e2_page.fetch_add(live::GENERATION_TOKENS, 400, Ordering::Release);
    e2_page.store(live::NUM_RUNNING_REQS, 2, Ordering::Release);
    e2.attach_live_page(
        e2_at,
        Arc::new(AtomicPage::open(&e2_page.descriptor().unwrap(), live::SLOTS).unwrap()),
    );
    e2.scheduler(
        e2_at,
        &SchedulerStats {
            revision: 2,
            num_running_reqs: 2,
            batch_count: 5,
            ..SchedulerStats::default()
        },
    );

    // Dropping `abandoned` without `retire()` leaves no live partition; dropping `e1` without
    // `retire()` folds its counters and drops its gauges.
    drop(abandoned);
    drop(e1);
    assert_eq!(sum_metric("hlse_batches_total"), 20.0);
    assert_eq!(sum_metric("generation_tokens_total"), 400.0);
    assert_eq!(sum_metric("num_requests_running"), 2.0);

    // Explicit `retire()` on the final live target clears gauges immediately while preserving
    // every deployment-owned cumulative counter offset (both `SchedulerStats` and `AtomicPage`).
    e2.retire();
    assert_eq!(count_series("num_requests_running"), 0);
    assert_eq!(sum_metric("hlse_batches_total"), 20.0);
    assert_eq!(sum_metric("generation_tokens_total"), 400.0);

    // Dropping `e2` after explicit `retire()` is an idempotent no-op (zero double counting).
    drop(e2);
    assert_eq!(sum_metric("hlse_batches_total"), 20.0);
    assert_eq!(sum_metric("generation_tokens_total"), 400.0);

    // Restarting a fresh engine after the zero-engine crash gap continues monotonically from 20
    // batches and 400 generation tokens.
    let e3 = recorder.target();
    let e3_at = record::Scheduler {
        replica: 0,
        scheduler: 0,
        epoch: 3,
    };
    let e3_page = AtomicPage::create(live::SLOTS).unwrap();
    e3_page.fetch_add(live::GENERATION_TOKENS, 75, Ordering::Release);
    e3_page.store(live::NUM_RUNNING_REQS, 1, Ordering::Release);
    e3.attach_live_page(
        e3_at,
        Arc::new(AtomicPage::open(&e3_page.descriptor().unwrap(), live::SLOTS).unwrap()),
    );
    e3.scheduler(
        e3_at,
        &SchedulerStats {
            revision: 3,
            num_running_reqs: 1,
            batch_count: 7,
            ..SchedulerStats::default()
        },
    );
    assert_eq!(sum_metric("hlse_batches_total"), 27.0);
    assert_eq!(sum_metric("generation_tokens_total"), 475.0);
    assert_eq!(sum_metric("num_requests_running"), 1.0);

    // Crashing the restarted sole engine via `Drop` (without explicit `retire()`) also folds its
    // counters into the deployment-owned offsets.
    drop(e3);
    assert_eq!(count_series("num_requests_running"), 0);
    assert_eq!(sum_metric("hlse_batches_total"), 27.0);
    assert_eq!(sum_metric("generation_tokens_total"), 475.0);
}

#[test]
fn expire_gauges_clears_only_gauges_in_live_and_history_without_touching_counters_or_histograms() {
    let (store, _clock) = store(short());
    let labels = Labels::default();

    store.set("prefill_groups", &labels, 1, 2.0).unwrap();
    store
        .add("generation_tokens_total", &labels, 1, 42.0)
        .unwrap();
    store
        .observe("inter_token_latency_seconds", &labels, 1, 0.05)
        .unwrap();

    let names = vec![
        "prefill_groups".to_owned(),
        "generation_tokens_total".to_owned(),
        "inter_token_latency_seconds".to_owned(),
        "unregistered_metric".to_owned(),
    ];
    if let Some((gauges, cutoff_ns)) = store.expire_gauges_nonblocking(&names) {
        store.mark_stale_gauges_history(&gauges, cutoff_ns);
    }

    let rows: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    assert!(
        !rows.iter().any(|row| row["name"] == "prefill_groups"),
        "gauge must be expired from live exposition"
    );
    assert!(
        rows.iter()
            .any(|row| row["name"] == "generation_tokens_total"),
        "counter must stay present after expire_gauges"
    );
    assert!(
        rows.iter()
            .any(|row| row["name"] == "inter_token_latency_seconds"),
        "histogram must stay present after expire_gauges"
    );
    // Historical buckets of the expired gauge remain queryable over their window.
    assert_eq!(
        store
            .stats()
            .series("prefill_groups")
            .window(Duration::from_secs(60))
            .last(),
        Some(2.0)
    );
    // A subsequent write immediately restores the gauge in live exposition.
    store.set("prefill_groups", &labels, 2, 1.0).unwrap();
    let rows_after: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    assert!(
        rows_after.iter().any(|row| row["name"] == "prefill_groups"),
        "fresh gauge sample must re-expose the series"
    );
}

#[test]
fn expire_gauges_nonblocking_linearizes_before_post_switch_writes() {
    let (store, _clock) = store(short());
    let labels = Labels::default();

    // Old schedule writes gauge before switch.
    store.set("prefill_groups", &labels, 1, 4.0).unwrap();

    // Non-blocking expiration clears live series and enqueues FIFO history op without locking
    // `stats` (returns `None` on normal fast path).
    let names = vec!["prefill_groups".to_owned()];
    assert!(
        store.expire_gauges_nonblocking(&names).is_none(),
        "normal fast path must enqueue HistoryOp::ExpireGauges without overflow"
    );

    // Immediately after the transition (even on the SAME frozen clock timestamp), the new
    // schedule writes a fresh reading; draining history must apply ExpireGauges strictly BEFORE
    // this new sample, never erasing it.
    store.set("prefill_groups", &labels, 2, 1.0).unwrap();

    let rows: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    let live_value = rows
        .iter()
        .find(|row| row["name"] == "prefill_groups")
        .and_then(|row| row["value"].as_f64());
    assert_eq!(live_value, Some(1.0));
    assert_eq!(
        store
            .stats()
            .series("prefill_groups")
            .window(Duration::from_secs(60))
            .last(),
        Some(1.0)
    );

    // Without a subsequent write, expiring via non-blocking path clears live exposition.
    assert!(store.expire_gauges_nonblocking(&names).is_none());
    let rows_expired: Vec<serde_json::Value> =
        serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
    assert!(
        !rows_expired
            .iter()
            .any(|row| row["name"] == "prefill_groups"),
        "gauge must be expired from live exposition when no new sample arrived"
    );
}

/// The buckets a hand-over carries, by metric name and bucket start.
fn handed(
    metrics: &[proto::request::wire::SeriesMetric],
) -> BTreeMap<(String, i64), proto::request::wire::series_bucket::Value> {
    metrics
        .iter()
        .flat_map(|metric| {
            metric.buckets.iter().map(|bucket| {
                let value = bucket.value.clone().expect("a handed bucket has a value");
                ((metric.name.clone(), bucket.start_ns), value)
            })
        })
        .collect()
}

/// What a read of every series of each of `names` over the last `span` combines in each
/// bucket, by metric name and bucket start: the read visits every row the store holds of them.
fn combined(
    store: &Store,
    names: &[&str],
    span: Duration,
) -> BTreeMap<(String, i64), proto::request::wire::series_bucket::Value> {
    let mut buckets = BTreeMap::new();
    for name in names {
        let window = store.stats().series(name).window(span);
        for (start, value) in window.buckets() {
            buckets.insert(((*name).to_owned(), *start), value.into());
        }
    }
    buckets
}

/// The start of the fine bucket of the time `seconds` after the test clock's origin.
fn bucket_start(seconds: f64) -> i64 {
    (86_400 + seconds.floor() as i64) * 1_000_000_000
}

/// Over a sequence of epochs, each writing its own series for a few seconds and then no more,
/// a hand-over to a receiver carries exactly the buckets written since the receiver's
/// generation, late writes into earlier buckets included, each with the value a read of every
/// series of its metric combines there; a hand-over to a new receiver carries every bucket of
/// the span. The series of the earlier epochs age out of the fine tier by its retention and
/// keep their totals.
#[test]
fn a_hand_over_carries_every_bucket_written_since_and_no_other() {
    let (store, clock) = store(short());
    let span = Duration::from_secs(5);
    let names = ["tokens_total", "running_requests", "latency_seconds"];
    let deployment = Labels::new();

    let mut generation = 0;
    let mut tokens = 0.0;
    for tick in 0..40_u64 {
        let epoch = tick / 4;
        let revision = 1 + epoch / 2;
        let mut written = BTreeSet::new();

        // The epoch's schedulers write at this second and, late, into the bucket two seconds
        // earlier, which lies before the newest bucket of the same series.
        let times = [tick as f64 + 0.3, tick as f64 - 1.4];
        for time in times.into_iter().filter(|time| *time >= 0.0) {
            at(&clock, time);
            for name in names {
                written.insert((name.to_owned(), bucket_start(time)));
            }

            for scheduler in 0..3_u64 {
                let scheduler_labels = labels(&[
                    ("scheduler", &scheduler.to_string()),
                    ("epoch", &epoch.to_string()),
                ]);
                let delta = (tick + scheduler + 1) as f64;
                tokens += delta;
                store
                    .add("tokens_total", &scheduler_labels, revision, delta)
                    .unwrap();
                store
                    .set("running_requests", &scheduler_labels, revision, delta)
                    .unwrap();
                store
                    .observe(
                        "latency_seconds",
                        &scheduler_labels,
                        revision,
                        0.25 * (scheduler + 1) as f64,
                    )
                    .unwrap();
            }

            // One label set written under two revisions in one bucket: a gauge reads the
            // later revision there, a counter adds both.
            for (revision, reading) in [(revision, 100.0), (revision + 1, 7.0)] {
                tokens += reading;
                store
                    .add("tokens_total", &deployment, revision, reading)
                    .unwrap();
                store
                    .set("running_requests", &deployment, revision, reading)
                    .unwrap();
            }
        }

        at(&clock, tick as f64 + 0.9);
        let read = combined(&store, &names, span);

        let (next, metrics) = store.stats().dirty_since(span, generation);
        let carried = handed(&metrics);
        assert_eq!(
            carried.keys().cloned().collect::<BTreeSet<_>>(),
            written,
            "tick {tick}"
        );
        for (bucket, value) in &carried {
            assert_eq!(
                Some(value),
                read.get(bucket),
                "tick {tick} bucket {bucket:?}"
            );
        }
        generation = next;

        let (_, metrics) = store.stats().dirty_since(span, 0);
        assert_eq!(handed(&metrics), read, "tick {tick}");
    }

    // Past the fine retention nothing is written any more: no fine bucket is left to hand
    // over or to export, and the coarse tier still holds every write.
    at(&clock, 60.0);
    let (_, metrics) = store.stats().dirty_since(Duration::from_secs(3600), 0);
    assert!(metrics.is_empty(), "{metrics:?}");
    assert!(store.points(0, i64::MAX).is_empty());
    let total: f64 = rows(&store, "stats", &["tokens_total"], usize::MAX)
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["value"].as_f64().unwrap())
        .sum();
    assert_eq!(total, tokens);
}

/// A hand-over costs what its period wrote. Beside the series of many earlier epochs, which
/// are no longer written and hold some 300 000 fine buckets, a period writes eight series; its
/// hand-over carries exactly their bucket and takes far less time than one read of the
/// metric's rows.
#[test]
fn a_hand_over_costs_its_period_and_not_the_history() {
    const EPOCHS: usize = 40;
    const SERIES: usize = 256;
    const SECONDS: usize = 30;

    let (store, clock) = store(Retention::default());
    let name = "expert_tokens_total";
    let span = Duration::from_secs(5);
    let target = 7;
    let experts = |epoch: usize, count: usize, tokens: f64| -> Vec<(Labels, f64)> {
        (0..count)
            .map(|expert| {
                let labels = labels(&[
                    ("epoch", &epoch.to_string()),
                    ("expert", &expert.to_string()),
                ]);
                (labels, tokens)
            })
            .collect()
    };

    for epoch in 0..EPOCHS {
        let entries = experts(epoch, SERIES, 1.0);
        for second in 0..SECONDS {
            at(&clock, (epoch * SECONDS + second) as f64);
            store
                .record_counters_batch_for(target, name, 1, &entries)
                .unwrap();
        }
    }
    let history = (EPOCHS * SERIES * SECONDS) as f64;
    let (mut generation, _) = store.stats().dirty_since(span, 0);

    // Each measurement is the least of five periods, so a pause of the test's thread during
    // one of them does not decide the comparison.
    let mut hand_over = Duration::MAX;
    let mut read = Duration::MAX;
    let live = experts(EPOCHS, 8, 2.0);
    for period in 0..5 {
        let time = (EPOCHS * SECONDS + period) as f64 + 0.5;
        at(&clock, time);
        store
            .record_counters_batch_for(target, name, 1, &live)
            .unwrap();

        let began = std::time::Instant::now();
        let (next, metrics) = store.stats().dirty_since(span, generation);
        hand_over = hand_over.min(began.elapsed());
        generation = next;
        let carried = handed(&metrics);
        let expected = proto::request::wire::series_bucket::Value::Number(16.0);
        assert_eq!(
            carried.into_iter().collect::<Vec<_>>(),
            [((name.to_owned(), bucket_start(time)), expected)]
        );

        let began = std::time::Instant::now();
        let window = store.stats().series(name).window(Duration::from_secs(3600));
        read = read.min(began.elapsed());
        assert_eq!(window.sum(), Some(history + 16.0 * (period + 1) as f64));
    }

    // The period wrote eight of the roughly 300 000 buckets the read visits. A hand-over that
    // follows the period's writes therefore takes thousands of times less than the read, and
    // one that visited every bucket would take a time of the read's order. A hundredth of the
    // read's time lies between the two with more than an order of magnitude on either side.
    assert!(
        hand_over * 100 < read,
        "a hand-over took {hand_over:?} beside a read of the metric's rows in {read:?}"
    );
}
