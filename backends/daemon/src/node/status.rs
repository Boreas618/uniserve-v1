//! A deployment's status as rows of its observation store: what `/admin/query` reads of what the
//! deployment executes, owns and did.

use std::collections::BTreeMap;
use std::sync::Arc;

use proto::admin::{NodeUsage, ServingState, UpdateReport};
use serde::Serialize;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::leader::Leader;
use crate::observation::record::Recorder;
use crate::observation::{Fields, Kind, Labels};

/// The label of a `log` event's writer.
const SOURCE: &str = "source";

/// The fields `value` serializes to, omitting `null` fields.
fn fields_of(value: &impl Serialize) -> Fields {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::Object(mut fields)) => {
            fields.retain(|_, value| !value.is_null());
            fields
        }
        _ => Fields::new(),
    }
}

/// Appends a `log` event of `source` with `labels` and `fields` beside its `message`.
fn log(
    recorder: &Recorder,
    source: &str,
    mut labels: Labels,
    mut fields: Fields,
    message: impl Into<String>,
) {
    labels.insert(SOURCE.to_owned(), source.to_owned());
    fields.insert("message".to_owned(), message.into().into());
    recorder
        .store()
        .append(Kind::Log, labels, fields, recorder.revision());
}

/// Where a node's deployment is in its life, as its `node` events state it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeState {
    Starting,
    Serving,
    Stopping,
    Idle,
}

impl NodeState {
    fn name(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Serving => "serving",
            Self::Stopping => "stopping",
            Self::Idle => "idle",
        }
    }
}

/// Records that the node's deployment `deployment` entered `state`.
pub(crate) fn node(recorder: &Recorder, state: NodeState, deployment: &str, error: Option<&str>) {
    let mut fields = Fields::new();
    fields.insert("state".to_owned(), state.name().into());
    fields.insert("deployment".to_owned(), deployment.into());
    let message = match (state, error) {
        (NodeState::Starting, _) => format!("{deployment} comes up"),
        (NodeState::Serving, _) => format!("serving {deployment}"),
        (NodeState::Stopping, _) => format!("{deployment} comes down"),
        (NodeState::Idle, None) => format!("{deployment} came down"),
        (NodeState::Idle, Some(error)) => {
            fields.insert("error".to_owned(), error.into());
            format!("{deployment} failed: {error}")
        }
    };
    log(recorder, "node", Labels::new(), fields, message);
}

/// Records that replica `replica`'s engine went from `from` to `to`, for `reason` when stated.
fn engine(
    recorder: &Recorder,
    replica: usize,
    from: ServingState,
    to: ServingState,
    reason: Option<&str>,
) {
    let labels = [("replica".to_owned(), replica.to_string())].into();
    let mut fields = Fields::new();
    fields.insert("from".to_owned(), from.name().into());
    fields.insert("to".to_owned(), to.name().into());
    let suffix = reason
        .map(|reason| format!(": {reason}"))
        .unwrap_or_default();
    if let Some(reason) = reason {
        fields.insert("reason".to_owned(), reason.into());
    }
    let message = format!("replica {replica}'s engine went from {from} to {to}{suffix}");
    log(recorder, "engine", labels, fields, message);
}

/// Records that an update entered the phase its `report` states.
fn update(recorder: &Recorder, report: &UpdateReport) {
    let labels = [("update".to_owned(), report.update.to_string())].into();
    let message = format!("update {}: {}", report.update, report.phase);
    log(recorder, "update", labels, fields_of(report), message);
}

/// Records that a target engine of launch `launch` of the update `report` states was lost on
/// trial and starts again in its place: an `update` event of kind `lost` (`event`), the target
/// side's.
fn lost(recorder: &Recorder, report: &UpdateReport, launch: u64) {
    let labels = [("update".to_owned(), report.update.to_string())].into();
    let mut fields = Fields::new();
    fields.insert("event".to_owned(), "lost".into());
    fields.insert("side".to_owned(), "target".into());
    fields.insert("launch".to_owned(), launch.into());
    let message = format!(
        "update {}: its target engine of launch generation {launch} was lost on trial and starts \
         again in its place",
        report.update
    );
    log(recorder, "update", labels, fields, message);
}

/// Records the transitions of `leader` and samples its gauges into `recorder` until `stop`.
pub(crate) fn watch(leader: &Arc<Leader>, recorder: Recorder, stop: &CancellationToken) {
    if let Some(mut transitions) = leader.update_transitions() {
        let recorder = recorder.clone();
        tokio::spawn(async move {
            while let Some(transition) = transitions.recv().await {
                match transition.lost {
                    Some(launch) => lost(&recorder, &transition.report, launch),
                    None => update(&recorder, &transition.report),
                }
            }
        });
    }

    let mut changes = leader.status_changes();
    let mut previous = states(leader);
    let weak = Arc::downgrade(leader);
    let stopped = stop.clone();
    tokio::spawn(async move {
        // Initial gauge snapshot on startup before entering the event/refresh loop.
        if let Some(leader) = weak.upgrade() {
            sample_deployment(&leader, &recorder);
        }
        let mut ticks = tokio::time::interval(recorder.store().fine_width_duration());
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Consume the immediate first tick so storage sampling runs after startup settles.
        ticks.tick().await;
        let mut storage_task: Option<
            tokio::task::JoinHandle<Option<anyhow::Result<Vec<NodeUsage>>>>,
        > = None;

        loop {
            let storage_done = async {
                match storage_task.as_mut() {
                    Some(handle) => handle.await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                () = stopped.cancelled() => return,
                () = changes.changed() => {
                    let Some(leader) = weak.upgrade() else {
                        return;
                    };
                    let current = states(&leader);
                    for (replica, (state, reason)) in current.iter().enumerate() {
                        let before = previous.get(replica).map(|(state, _)| *state);
                        if before != Some(*state) {
                            let from = before.unwrap_or(ServingState::Starting);
                            engine(&recorder, replica, from, *state, reason.as_deref());
                        }
                    }
                    previous = current;
                    sample_deployment(&leader, &recorder);
                }
                _ = ticks.tick() => {
                    let Some(leader) = weak.upgrade() else {
                        return;
                    };
                    sample_deployment(&leader, &recorder);
                    if storage_task.is_none() {
                        storage_task = Some(tokio::task::spawn_blocking(move || {
                            leader.storage_reports()
                        }));
                    }
                }
                result = storage_done => {
                    storage_task = None;
                    if let Ok(Some(reports)) = result {
                        record_storage_reports(&recorder, reports);
                    }
                }
            }
        }
    });
}

/// Each replica's serving state, and why when it states a reason.
fn states(leader: &Leader) -> Vec<(ServingState, Option<String>)> {
    leader
        .replicas()
        .iter()
        .map(|replica| {
            let status = replica.status();
            (status.engine, status.reason)
        })
        .collect()
}

/// The gauges a sample states of the deployment's replicas and epochs, every time.
const DEPLOYMENT_GAUGES: [&str; 7] = [
    "hlse_requests_held",
    "hlse_requests_in_flight",
    "hlse_replica_epoch",
    "hlse_replica_state",
    "hlse_replica_generation",
    "hlse_replica_standby_generation",
    "hlse_epoch_state",
];

/// The gauges a sample states of the nodes' storage, when the nodes' reports were read.
const STORAGE_GAUGES: [&str; 7] = [
    "hlse_gpu_total_bytes",
    "hlse_gpu_quota_bytes",
    "hlse_gpu_reserved_bytes",
    "hlse_host_available_bytes",
    "hlse_host_reserve_bytes",
    "hlse_host_unallocated_bytes",
    "hlse_host_unnamed_bytes",
];

/// Writes one reading of every gauge of `leader` (deployment + storage) into `recorder`.
#[cfg(test)]
fn sample(leader: &Leader, recorder: &Recorder) {
    sample_deployment(leader, recorder);
    if let Some(reports) = leader.storage_reports() {
        record_storage_reports(recorder, reports);
    }
}

/// Writes one reading of every deployment/replica/epoch gauge of `leader` into `recorder`.
fn sample_deployment(leader: &Leader, recorder: &Recorder) {
    let revision = recorder.revision();
    let store = recorder.store();
    let began = store.now();
    let set = |name: &str, labels: &Labels, value: f64| {
        if let Err(error) = store.set(name, labels, revision, value) {
            warn!(metric = name, "a status gauge was not recorded: {error}");
        }
    };

    set("hlse_requests_held", &Labels::new(), leader.held() as f64);
    for (ordinal, replica) in leader.replicas().iter().enumerate() {
        let status = replica.status();
        let at: Labels = [("replica".to_owned(), ordinal.to_string())].into();
        set("hlse_requests_in_flight", &at, status.in_flight as f64);
        set("hlse_replica_epoch", &at, status.epoch as f64);
        let mut state = at.clone();
        state.insert("state".to_owned(), status.engine.name().to_owned());
        set("hlse_replica_state", &state, 1.0);
        if let Some(launch) = status.launch {
            set("hlse_replica_generation", &at, launch as f64);
        }
        for (member, launch) in status.standby.iter().enumerate() {
            let mut labels = at.clone();
            labels.insert("member".to_owned(), member.to_string());
            set("hlse_replica_standby_generation", &labels, *launch as f64);
        }
    }
    for epoch in leader.epochs().statuses() {
        let labels: Labels = [
            ("epoch".to_owned(), epoch.epoch.to_string()),
            ("state".to_owned(), name_of(&epoch.status)),
        ]
        .into();
        set("hlse_epoch_state", &labels, 1.0);
    }
    for gauge in DEPLOYMENT_GAUGES {
        store.mark_stale(gauge, began, |_| true);
    }
}

fn record_storage_reports(recorder: &Recorder, reports: anyhow::Result<Vec<NodeUsage>>) {
    let revision = recorder.revision();
    let store = recorder.store();
    let began = store.now();
    let set = |name: &str, labels: &Labels, value: f64| {
        if let Err(error) = store.set(name, labels, revision, value) {
            warn!(metric = name, "a status gauge was not recorded: {error}");
        }
    };
    match reports {
        Ok(nodes) => {
            for node in &nodes {
                storage(node, &set);
            }
            for gauge in STORAGE_GAUGES {
                store.mark_stale(gauge, began, |_| true);
            }
        }
        Err(error) => {
            warn!("the nodes' storage was not read: {error:#}");
            for gauge in STORAGE_GAUGES {
                store.mark_stale(gauge, began, |_| true);
            }
        }
    }
}

/// A unit variant's name as it serializes, or its tag for a variant that carries data.
fn name_of(value: &impl Serialize) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(name)) => name,
        Ok(serde_json::Value::Object(map)) => map.keys().next().cloned().unwrap_or_default(),
        _ => String::new(),
    }
}

/// The gauges of one node's storage.
fn storage(node: &NodeUsage, set: &impl Fn(&str, &Labels, f64)) {
    let host: Labels = [("host".to_owned(), node.host.clone())].into();
    for quota in &node.quotas {
        let mut gpu = host.clone();
        gpu.insert(
            "gpu".to_owned(),
            proto::admin::GpuUuid(quota.gpu).to_string(),
        );
        gpu.insert(
            "deployment".to_owned(),
            quota.deployment.clone().unwrap_or_default(),
        );
        set("hlse_gpu_total_bytes", &gpu, quota.total as f64);
        if let Some(limit) = quota.limit {
            set("hlse_gpu_quota_bytes", &gpu, limit as f64);
        }
        let mut reserved: BTreeMap<Labels, u64> = BTreeMap::new();
        for reservation in &quota.reservations {
            let mut labels = gpu.clone();
            labels.insert("item".to_owned(), name_of(&reservation.tag));
            labels.insert(
                "scope".to_owned(),
                reservation
                    .scope
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_default(),
            );
            labels.insert(
                "epochs".to_owned(),
                reservation
                    .epochs
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            );
            *reserved.entry(labels).or_default() += reservation.bytes;
        }
        for (labels, bytes) in &reserved {
            set("hlse_gpu_reserved_bytes", labels, *bytes as f64);
        }
    }
    let host_storage = &node.host_storage;
    for (name, bytes) in [
        ("hlse_host_available_bytes", host_storage.available),
        ("hlse_host_reserve_bytes", host_storage.reserve),
        ("hlse_host_unallocated_bytes", host_storage.unallocated),
        ("hlse_host_unnamed_bytes", host_storage.unnamed),
    ] {
        set(name, &host, bytes as f64);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_nodes_deployment_is_its_node_events() {
        let recorder = crate::test_support::recorder();
        node(&recorder, NodeState::Starting, "model", None);
        node(
            &recorder,
            NodeState::Idle,
            "model",
            Some("it did not come up: no device"),
        );
        let events: Vec<_> = recorder
            .store()
            .events_after(0, 16)
            .into_iter()
            .filter(|e| {
                e.kind == Kind::Log && e.labels.get("source").map(String::as_str) == Some("node")
            })
            .collect();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].fields["state"], "starting");
        assert_eq!(events[0].fields["message"], "model comes up");
        assert!(events[0].fields.get("error").is_none());
        assert_eq!(events[1].fields["state"], "idle");
        assert_eq!(events[1].fields["error"], "it did not come up: no device");
        assert_eq!(
            events[1].fields["message"],
            "model failed: it did not come up: no device"
        );
    }

    #[tokio::test]
    async fn a_sample_states_each_replicas_state_and_the_requests_held() {
        let leader = Arc::new(crate::test_support::scripted_leader());
        sample(&leader, leader.recorder());
        let stats = leader.recorder().store().stats();
        let span = Duration::from_secs(60);
        assert_eq!(
            stats
                .series("hlse_replica_state")
                .label("replica", "0")
                .label("state", "serving")
                .window(span)
                .last(),
            Some(1.0)
        );
        assert_eq!(
            stats.series("hlse_requests_held").window(span).last(),
            Some(0.0)
        );
        assert_eq!(
            stats
                .series("hlse_requests_in_flight")
                .label("replica", "0")
                .window(span)
                .last(),
            Some(0.0)
        );
    }

    /// The states of each replica's `hlse_replica_state` series `/metrics` states now.
    fn exposed_states(recorder: &Recorder) -> Vec<(String, String, f64)> {
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
        let mut states: Vec<(String, String, f64)> = rows
            .iter()
            .filter(|row| row["name"] == "hlse_replica_state")
            .map(|row| {
                let label = |key: &str| row["labels"][key].as_str().unwrap().to_owned();
                (
                    label("replica"),
                    label("state"),
                    row["value"].as_f64().unwrap(),
                )
            })
            .collect();
        states.sort_by(|a, b| a.partial_cmp(b).unwrap());
        states
    }

    /// `hlse_replica_state` is a state set: once a replica's engine left a state, `/metrics`
    /// states only the one it is in, at `1`, and no other replica's state changes. The state it
    /// left stays in the gauge's history.
    #[tokio::test]
    async fn a_replica_that_left_a_state_is_exposed_in_its_new_state_alone() {
        use crate::engine::client::EngineState;

        let script = |_: crate::test_support::Arrival<'_>| Vec::new();
        let (c0, _e0) = crate::test_support::scripted_client(1, script);
        let (c1, _e1) = crate::test_support::scripted_client(1, script);
        let clients = vec![Arc::new(c0), Arc::new(c1)];
        let leader = Arc::new(crate::test_support::leader_over(
            "sim-model".into(),
            clients.clone(),
        ));
        let recorder = leader.recorder();
        sample(&leader, recorder);
        let serving = |replica: &str| (replica.to_owned(), "serving".to_owned(), 1.0);
        assert_eq!(exposed_states(recorder), [serving("0"), serving("1")]);

        let lost = Arc::clone(&clients[1]);
        let mut states = lost.states();
        tokio::task::spawn_blocking(move || lost.shutdown())
            .await
            .unwrap();
        while *states.borrow_and_update() != EngineState::Stopped {
            states.changed().await.expect("the client states its end");
        }
        let left = loop {
            let state = leader.replicas()[1].status().engine;
            if state != ServingState::Serving {
                break state;
            }
            tokio::task::yield_now().await;
        };
        sample(&leader, recorder);
        assert_eq!(
            exposed_states(recorder),
            [serving("0"), ("1".to_owned(), left.name().to_owned(), 1.0)]
        );
        let history = recorder
            .store()
            .stats()
            .series("hlse_replica_state")
            .label("replica", "1")
            .label("state", "serving")
            .window(Duration::from_secs(60))
            .last();
        assert_eq!(history, Some(1.0));
        leader.shutdown().await.expect("shutdown replicas");
    }

    /// `hlse_epoch_state` is a state set: once a retired epoch transitions from `serving` to
    /// `released`, `/metrics` stops exposing `state="serving"` and exposes `state="released"` at
    /// `1`, while the new epoch is exposed as `state="serving"`.
    #[tokio::test]
    async fn a_retired_epoch_is_exposed_as_released_and_no_longer_serving() {
        let leader = Arc::new(crate::test_support::scripted_leader());
        let recorder = leader.recorder();
        let epochs = leader.epochs();
        let engine_config =
            crate::config::engine_config(&crate::test_support::default_config()).unwrap();
        let record = |epoch, status| proto::admin::EpochStatus {
            epoch,
            engine_config: engine_config.clone(),
            previous: None,
            status,
            generation: Some(1),
        };
        let exposed_epochs = |recorder: &Recorder| -> Vec<(String, String, f64)> {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
            let mut states: Vec<(String, String, f64)> = rows
                .iter()
                .filter(|row| row["name"] == "hlse_epoch_state")
                .map(|row| {
                    let label = |key: &str| row["labels"][key].as_str().unwrap().to_owned();
                    (
                        label("epoch"),
                        label("state"),
                        row["value"].as_f64().unwrap(),
                    )
                })
                .collect();
            states.sort_by(|a, b| a.partial_cmp(b).unwrap());
            states
        };

        epochs.record_for_test(4, record(4, hlse_core::updater::EpochRecordState::Serving));
        sample(&leader, recorder);
        assert_eq!(
            exposed_epochs(recorder),
            [("4".to_owned(), "serving".to_owned(), 1.0)]
        );

        epochs.record_for_test(4, record(4, hlse_core::updater::EpochRecordState::Released));
        epochs.record_for_test(5, record(5, hlse_core::updater::EpochRecordState::Serving));
        sample(&leader, recorder);
        assert_eq!(
            exposed_epochs(recorder),
            [
                ("4".to_owned(), "released".to_owned(), 1.0),
                ("5".to_owned(), "serving".to_owned(), 1.0),
            ]
        );
        leader.shutdown().await.expect("shutdown replicas");
    }

    #[test]
    fn a_storage_report_becomes_gauges() {
        use storage::protocol::{HostStorage, Quota, Reservation, StorageTag};

        let reservation = |epochs: Vec<u64>, bytes| Reservation {
            tag: StorageTag::Weights,
            scope: None,
            epochs,
            segment: None,
            bytes,
        };
        let worker = storage::protocol::Scope {
            deployment: "model".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
        };
        let node = NodeUsage {
            host: "host-0".to_owned(),
            quotas: vec![Quota {
                gpu: [0; 16],
                deployment: Some("model".to_owned()),
                total: 100,
                limit: Some(80),
                reservations: vec![
                    reservation(vec![1, 2], 10),
                    reservation(vec![1, 2], 5),
                    reservation(vec![2], 7),
                    Reservation {
                        tag: StorageTag::Process,
                        scope: Some(worker.clone()),
                        epochs: vec![2],
                        segment: None,
                        bytes: 3,
                    },
                ],
                host_link_bytes_per_second: None,
            }],
            host_storage: HostStorage {
                available: 1000,
                reserve: 100,
                unallocated: 50,
                unnamed: 30,
            },
            tasks: Vec::new(),
            devices: Vec::new(),
        };
        let written = std::sync::Mutex::new(Vec::new());
        storage(&node, &|name: &str, labels: &Labels, value: f64| {
            let label = |key: &str| labels.get(key).cloned().unwrap_or_default();
            service::lock(&written).push((
                name.to_owned(),
                label("item"),
                label("scope"),
                label("epochs"),
                value,
            ));
        });
        let mut written = written.into_inner().unwrap();
        written.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let scope = worker.to_string();
        let expected = [
            ("hlse_gpu_total_bytes", "", "", "", 100.0),
            ("hlse_gpu_quota_bytes", "", "", "", 80.0),
            (
                "hlse_gpu_reserved_bytes",
                "process",
                scope.as_str(),
                "2",
                3.0,
            ),
            ("hlse_gpu_reserved_bytes", "weights", "", "1,2", 15.0),
            ("hlse_gpu_reserved_bytes", "weights", "", "2", 7.0),
            ("hlse_host_available_bytes", "", "", "", 1000.0),
            ("hlse_host_reserve_bytes", "", "", "", 100.0),
            ("hlse_host_unallocated_bytes", "", "", "", 50.0),
            ("hlse_host_unnamed_bytes", "", "", "", 30.0),
        ]
        .map(|(name, item, scope, epochs, value)| {
            (
                name.to_owned(),
                item.to_owned(),
                scope.to_owned(),
                epochs.to_owned(),
                value,
            )
        });
        let mut expected = expected.to_vec();
        expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(written, expected);
    }
}
