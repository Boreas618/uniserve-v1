//! The loop that hands every engine of the deployment its time series: the buckets of each
//! metric the leader's observation store holds, which the engine keeps and lends its packages
//! (`evoserve::stats`: a schedule's, a controller's, a probe's readings).
//!
//! Once a [`PERIOD`] the loop reads each metric's buckets that began within the last [`RESENT`]
//! (every label set and revision combined, as `Series::window` combines them) and sends them to
//! every engine whose connection agreed on `proto::SERIES` or later. A bucket an engine holds is
//! replaced by the one sent of its metric and start, so a bucket still filling, or one a late
//! report added to, reaches the engine whole within [`RESENT`] of its start.

use std::sync::Arc;
use std::time::Duration;

use proto::request::wire;
use tokio_util::sync::CancellationToken;
use tracing::debug;

use crate::engine::client::EngineOp;
use crate::leader::Leader;
use crate::observation::Stats;

/// How often the engines are handed the series: the width of a bucket of the store's fine tier.
const PERIOD: Duration = Duration::from_secs(1);

/// The span of the buckets each hand-over carries: a bucket is sent again for as long as a
/// scheduler's report may still add to it.
const RESENT: Duration = Duration::from_secs(5);

/// The buckets of every metric `stats` holds that began within the last [`RESENT`].
pub(crate) fn recent(stats: &Stats) -> Vec<wire::SeriesMetric> {
    stats
        .names()
        .into_iter()
        .filter_map(|name| {
            let window = stats.series(&name).window(RESENT);
            let instrument = window.instrument()?;
            let buckets: Vec<wire::SeriesBucket> = window
                .buckets()
                .iter()
                .map(|(start, value)| wire::SeriesBucket {
                    start_ns: *start,
                    value: Some(value.into()),
                })
                .collect();
            (!buckets.is_empty()).then(|| wire::SeriesMetric {
                name,
                instrument: wire::Instrument::from(instrument).into(),
                buckets,
            })
        })
        .collect()
}

/// Hands the engines of `leader`'s replicas the series of `stats` once a [`PERIOD`] until `stop`.
/// A hand-over that fails is logged and the next one carries the buckets again.
pub(crate) async fn run(leader: Arc<Leader>, stats: Stats, stop: CancellationToken) {
    let mut ticks = tokio::time::interval(PERIOD);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            _ = ticks.tick() => {}
        }

        let clients: Vec<_> = leader
            .replicas()
            .into_iter()
            .filter_map(|replica| replica.client())
            .filter(|client| {
                client
                    .interface()
                    .is_some_and(|version| version >= proto::SERIES)
            })
            .collect();
        if clients.is_empty() {
            continue;
        }
        let metrics = recent(&stats);
        if metrics.is_empty() {
            continue;
        }

        // Each engine is handed the buckets on its own, so a slow engine delays no other; one
        // that has not answered within a period is handed the next buckets anyway.
        for client in clients {
            let metrics = metrics.clone();
            tokio::spawn(async move {
                let sent = tokio::time::timeout(PERIOD, client.operate(EngineOp::Series(metrics)));
                match sent.await {
                    Ok(Ok(_)) => {}
                    Ok(Err(error)) => debug!(%error, "an engine was not handed the series"),
                    Err(_) => debug!("an engine did not take the series within a period"),
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::SystemTime;

    use crate::observation::{Clock, Labels, Retention, Store};

    use super::*;

    /// A clock the test sets.
    struct Manual(Mutex<SystemTime>);

    impl Clock for Manual {
        fn now(&self) -> SystemTime {
            *service::lock(&self.0)
        }
    }

    /// A hand-over carries each metric's buckets of the last [`RESENT`], every label set of a
    /// bucket combined, under the metric's instrument; a metric with no bucket in that span is
    /// not carried.
    #[test]
    fn a_hand_over_carries_the_recent_buckets_of_each_metric() {
        let origin = SystemTime::UNIX_EPOCH + Duration::from_secs(86_400);
        let clock = Arc::new(Manual(Mutex::new(origin)));
        let store = Store::new(Arc::clone(&clock) as Arc<dyn Clock>, Retention::default())
            .expect("the default retention is valid");
        let replica = |name: &str| -> Labels { [("replica".to_owned(), name.to_owned())].into() };

        // One write a second for ten seconds on each of two replicas, and an older metric.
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

        let metrics = recent(&store.stats());
        let names: Vec<&str> = metrics.iter().map(|metric| metric.name.as_str()).collect();
        assert_eq!(names, ["tokens_total", "ttft_seconds"]);

        let tokens = &metrics[0];
        assert_eq!(tokens.instrument(), wire::Instrument::Counter);
        // At second 29 the last five seconds begin at second 24: the buckets of seconds
        // 24..=29, each the sum of both replicas' writes.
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
    }
}
