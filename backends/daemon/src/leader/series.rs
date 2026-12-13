//! Incremental hand-over of observation time series to every serving engine so engine-hosted
//! packages (`hlse::stats`) read fresh buckets without resending unchanged history.
//!
//! Each connected engine tracks the last table write generation it successfully received. On each
//! fine-bucket tick (derived from [`Stats::fine_width_duration`]), only fine buckets modified
//! strictly after that generation (including late reports that folded into an earlier bucket
//! within [`RESENT_BUCKETS`] fine buckets) are serialized and pushed; idle ticks skip locking the
//! stats table altogether.

use std::collections::HashMap;
use std::sync::Arc;

use proto::request::wire;
use tokio_util::sync::CancellationToken;
use tracing::debug;

use crate::engine::client::EngineOp;
use crate::leader::Leader;
use crate::observation::Stats;

/// Number of fine buckets covered when catching up late-arriving writes and hydrating a newly
/// connected engine.
const RESENT_BUCKETS: u32 = 5;

/// Returns `(current_generation, dirty_metrics)` for fine buckets within `RESENT_BUCKETS` fine
/// bucket widths written strictly after `since_generation`.
pub(crate) fn recent_since(stats: &Stats, since_generation: u64) -> (u64, Vec<wire::SeriesMetric>) {
    let resent = stats.fine_width_duration().saturating_mul(RESENT_BUCKETS);
    stats.dirty_since(resent, since_generation)
}

/// Incrementally hands each engine of `leader`'s replicas only the series buckets dirtied since
/// its last successful delivery until `stop`.
pub(crate) async fn run(leader: Arc<Leader>, stats: Stats, stop: CancellationToken) {
    let period = stats.fine_width_duration();
    let mut ticks = tokio::time::interval(period);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut synced: HashMap<usize, u64> = HashMap::new();

    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            _ = ticks.tick() => {}
        }

        let clients: Vec<_> = leader
            .replicas()
            .into_iter()
            .filter_map(|replica| replica.client())
            .filter(|client| client.interface().is_some())
            .collect();
        if clients.is_empty() {
            synced.clear();
            continue;
        }

        let live_keys: Vec<usize> = clients.iter().map(|c| Arc::as_ptr(c) as usize).collect();
        synced.retain(|key, _| live_keys.contains(key));

        // Cache dirty snapshots per distinct `since_generation` within this tick so all synced
        // engines sharing the same generation encode once.
        let mut by_generation: HashMap<u64, (u64, Vec<wire::SeriesMetric>)> = HashMap::new();
        let mut delivered = Vec::with_capacity(clients.len());

        for (client, key) in clients.into_iter().zip(live_keys) {
            let since = synced.get(&key).copied().unwrap_or(0);
            let (gen_now, metrics) = by_generation
                .entry(since)
                .or_insert_with(|| recent_since(&stats, since));
            if metrics.is_empty() {
                synced.insert(key, *gen_now);
                continue;
            }
            let target_gen = *gen_now;
            let payload = metrics.clone();
            delivered.push((
                key,
                target_gen,
                tokio::spawn(async move {
                    tokio::time::timeout(period, client.operate(EngineOp::Series(payload))).await
                }),
            ));
        }

        for (key, target_gen, task) in delivered {
            match task.await {
                Ok(Ok(Ok(_))) => {
                    synced.insert(key, target_gen);
                }
                Ok(Ok(Err(error))) => debug!(%error, "an engine was not handed the series"),
                Ok(Err(_)) => debug!("an engine did not take the series within a period"),
                Err(_) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::{Duration, SystemTime};

    use crate::observation::{Clock, Labels, Retention, Store};

    use super::*;

    struct Manual(Mutex<SystemTime>);

    impl Clock for Manual {
        fn now(&self) -> SystemTime {
            *service::lock(&self.0)
        }
    }

    #[test]
    fn a_hand_over_carries_the_recent_buckets_and_skips_unchanged_history() {
        let origin = SystemTime::UNIX_EPOCH + Duration::from_secs(86_400);
        let clock = Arc::new(Manual(Mutex::new(origin)));
        let store = Store::new(Arc::clone(&clock) as Arc<dyn Clock>, Retention::default())
            .expect("the default retention is valid");
        let replica = |name: &str| -> Labels { [("replica".to_owned(), name.to_owned())].into() };

        store.add("stale_total", &replica("0"), 1, 1.0).unwrap();
        for second in 0..10 {
            *service::lock(&clock.0) = origin + Duration::from_secs(20 + second);
            for name in ["0", "1"] {
                store.add("tokens_total", &replica(name), 1, 3.0).unwrap();
            }
            store
                .observe("ttft_seconds", &replica("0"), 1, 0.5)
                .unwrap();
        }

        let (gen1, metrics) = recent_since(&store.stats(), 0);
        let names: Vec<&str> = metrics.iter().map(|metric| metric.name.as_str()).collect();
        assert_eq!(names, ["tokens_total", "ttft_seconds"]);

        let tokens = &metrics[0];
        assert_eq!(tokens.instrument(), wire::Instrument::Counter);
        assert_eq!(tokens.buckets.len(), 6);
        let start =
            |second: u64| i64::try_from((Duration::from_secs(86_400 + second)).as_nanos()).unwrap();
        assert_eq!(tokens.buckets[0].start_ns, start(24));
        for bucket in &tokens.buckets {
            assert_eq!(
                bucket.value,
                Some(wire::series_bucket::Value::Number(6.0)),
                "{bucket:?}"
            );
        }
        assert_eq!(metrics[1].instrument(), wire::Instrument::Histogram);
        assert_eq!(metrics[1].buckets.len(), 6);

        // Idle tick after syncing: zero unchanged buckets resent.
        let (gen2, idle) = recent_since(&store.stats(), gen1);
        assert_eq!(gen2, gen1);
        assert!(idle.is_empty());

        // Late write into an earlier bucket within RESENT dirties only that single bucket.
        *service::lock(&clock.0) = origin + Duration::from_secs(26);
        store.add("tokens_total", &replica("0"), 1, 2.0).unwrap();
        *service::lock(&clock.0) = origin + Duration::from_secs(29);
        let (gen3, delta) = recent_since(&store.stats(), gen2);
        assert!(gen3 > gen2);
        assert_eq!(delta.len(), 1);
        assert_eq!(delta[0].name, "tokens_total");
        assert_eq!(delta[0].buckets.len(), 1);
        assert_eq!(delta[0].buckets[0].start_ns, start(26));
        assert_eq!(
            delta[0].buckets[0].value,
            Some(wire::series_bucket::Value::Number(8.0))
        );
    }
}
