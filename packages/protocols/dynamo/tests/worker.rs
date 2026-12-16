//! The deployment's Dynamo worker against an etcd JSON gateway: its registration, its lease's
//! renewal and expiry, its retirement when the node comes down, and the planner's decisions.

#![cfg(test)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use dynamo::{Settings, Worker};
use hlse::controller::{Controller, Event, Trial, TrialPhase};
use hlse::handler::http;
use hlse::time::Instant;
use hlse_testing::Base;
use serde_json::{Value, json};

const ETCD: &str = "etcd:2379";
const ADDRESS: &str = "10.0.0.5:8000";

/// An etcd cluster as its JSON gateway answers the calls the worker makes: keys with the lease
/// that holds them, and leases with the seconds they have left.
#[derive(Default)]
struct Cluster {
    keys: BTreeMap<String, (Vec<u8>, Option<i64>)>,
    leases: BTreeMap<i64, i64>,
    granted: i64,
}

impl Cluster {
    /// Expires `lease`, deleting every key it holds, as etcd does at its time to live.
    fn expire(&mut self, lease: i64) {
        self.leases.remove(&lease);
        self.keys.retain(|_, (_, held)| *held != Some(lease));
    }

    /// The value of `key`, decoded as JSON.
    fn record(&self, key: &str) -> Option<Value> {
        self.keys
            .get(key)
            .map(|(value, _)| serde_json::from_slice(value).unwrap())
    }

    /// The keys that start with `prefix`.
    fn under(&self, prefix: &str) -> Vec<String> {
        self.keys
            .keys()
            .filter(|key| key.starts_with(prefix))
            .cloned()
            .collect()
    }

    /// The gateway's answer to `request`.
    fn answer(&mut self, request: &http::Request) -> Value {
        let body: Value = serde_json::from_slice(request.body()).unwrap();
        let text = |name: &str| -> String {
            String::from_utf8(STANDARD.decode(body[name].as_str().unwrap()).unwrap()).unwrap()
        };
        let lease = |value: &Value| value.as_str().unwrap().parse::<i64>().unwrap();
        match request.path() {
            "/v3/lease/grant" => {
                self.granted += 1;
                let id = 0x7000 + self.granted;
                let ttl = lease(&body["TTL"]);
                self.leases.insert(id, ttl);
                json!({"ID": id.to_string(), "TTL": ttl.to_string()})
            }
            "/v3/lease/keepalive" => {
                let id = lease(&body["ID"]);
                match self.leases.get(&id) {
                    Some(ttl) => json!({"result": {"ID": id.to_string(), "TTL": ttl.to_string()}}),
                    None => json!({"result": {"ID": id.to_string()}}),
                }
            }
            "/v3/lease/revoke" => {
                self.expire(lease(&body["ID"]));
                json!({})
            }
            "/v3/kv/txn" => {
                let put = &body["success"][0]["request_put"];
                let key = String::from_utf8(STANDARD.decode(put["key"].as_str().unwrap()).unwrap())
                    .unwrap();
                let absent = !self.keys.contains_key(&key);
                if absent {
                    let value = STANDARD.decode(put["value"].as_str().unwrap()).unwrap();
                    self.keys.insert(key, (value, Some(lease(&put["lease"]))));
                }
                json!({"succeeded": absent})
            }
            "/v3/kv/put" => {
                let value = STANDARD.decode(body["value"].as_str().unwrap()).unwrap();
                let held = body.get("lease").map(lease);
                self.keys.insert(text("key"), (value, held));
                json!({})
            }
            "/v3/kv/deleterange" => {
                self.keys.remove(&text("key"));
                json!({})
            }
            "/v3/kv/range" => {
                let prefix = text("key");
                let kvs: Vec<Value> = self
                    .under(&prefix)
                    .into_iter()
                    .map(|key| {
                        json!({
                            "key": STANDARD.encode(key.as_bytes()),
                            "value": STANDARD.encode(&self.keys[&key].0),
                        })
                    })
                    .collect();
                json!({"kvs": kvs})
            }
            other => panic!("the worker called {other}"),
        }
    }
}

/// A base whose network holds the etcd gateway of `cluster` at [`ETCD`].
fn base(cluster: &Arc<Mutex<Cluster>>) -> Base {
    let mut base = Base::default();
    let gateway = Arc::clone(cluster);
    base.serve(ETCD, move |written| {
        let (_, request) = http::parse_request(written).unwrap()?;
        let answer = gateway.lock().unwrap().answer(&request);
        Some(
            http::Response::new(200)
                .header("content-type", "application/json")
                .body(answer.to_string().into_bytes())
                .to_http1_bytes(),
        )
    });
    base
}

fn worker() -> Worker {
    Worker::new(Settings::new(
        ETCD,
        ADDRESS,
        16,
        hlse::time::Duration::from_secs(30),
        hlse::time::Duration::from_secs(5),
        hlse::time::Duration::from_millis(500),
        (hlse::time::Duration::from_secs(1), 4),
    ))
}

/// The base's refusal of the options the worker proposed, as it lends it.
fn refused() -> Event {
    Event {
        at: Instant::from_nanos(0),
        source: "revision".to_owned(),
        kind: "refused".to_owned(),
        labels: BTreeMap::from([
            (
                "submitter".to_owned(),
                dynamo::worker::CONTROLLER.to_owned(),
            ),
            ("reason".to_owned(), "no device of ordinal 1".to_owned()),
        ]),
    }
}

/// The node's lifecycle event of `state`.
fn node(state: &str) -> Event {
    Event {
        at: Instant::from_nanos(0),
        source: "node".to_owned(),
        kind: state.to_owned(),
        labels: BTreeMap::new(),
    }
}

/// The instance registered in namespace `dynamo`, with its key.
fn instance(cluster: &Cluster) -> (String, Value) {
    let keys = cluster.under("v1/instances/dynamo/backend/generate/");
    assert_eq!(keys.len(), 1, "{keys:?}");
    let record = cluster.record(&keys[0]).unwrap();
    (keys[0].clone(), record)
}

#[test]
fn the_worker_registers_its_card_and_instance_under_one_lease_and_renews_it() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    let options = base.options_mut().clone();

    assert_eq!(base.run(|| worker.tune(&options)), None);
    let (key, record) = instance(&cluster.lock().unwrap());
    let id = record["instance_id"].as_u64().unwrap();
    assert_eq!(key, format!("v1/instances/dynamo/backend/generate/{id:x}"));
    assert_eq!(
        record["transport"]["tcp"],
        format!("{ADDRESS}/{id:x}/dynamo/backend/generate")
    );

    let card = cluster
        .lock()
        .unwrap()
        .record(&format!("v1/mdc/dynamo/backend/generate/{id:x}"))
        .unwrap();
    assert_eq!(card["instance_id"], id);
    assert_eq!(card["card_json"]["kv_cache_block_size"], 16);
    assert_eq!(card["card_json"]["worker_type"], "aggregated");
    assert_eq!(card["card_json"]["display_name"], options.model);

    // Both records are the lease's, and a second call renews it without registering again.
    let leased: Vec<_> = cluster
        .lock()
        .unwrap()
        .keys
        .values()
        .map(|(_, lease)| *lease)
        .collect();
    assert_eq!(leased, vec![Some(id as i64); 2]);
    assert_eq!(base.run(|| worker.tune(&options)), None);
    assert_eq!(cluster.lock().unwrap().granted, 1);
}

#[test]
fn the_card_states_no_bound_for_a_count_the_options_leave_unset() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    // The options read an unset count as 0.
    let options = hlse::options::Options {
        max_num_batched_tokens: 0,
        ..base.options_mut().clone()
    };

    base.run(|| worker.tune(&options));
    let (_, record) = instance(&cluster.lock().unwrap());
    let id = record["instance_id"].as_u64().unwrap();
    let card = cluster
        .lock()
        .unwrap()
        .record(&format!("v1/mdc/dynamo/backend/generate/{id:x}"))
        .unwrap();
    let runtime = &card["card_json"]["runtime_config"];
    assert_eq!(runtime["max_num_batched_tokens"], Value::Null);
    assert_eq!(
        runtime["max_num_seqs"],
        u64::from(options.max_running_requests)
    );
}

#[test]
fn a_lapsed_lease_is_replaced_by_a_new_registration() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    let options = base.options_mut().clone();

    base.run(|| worker.tune(&options));
    let (_, first) = instance(&cluster.lock().unwrap());
    cluster
        .lock()
        .unwrap()
        .expire(first["instance_id"].as_i64().unwrap());

    base.run(|| worker.tune(&options));
    let (_, second) = instance(&cluster.lock().unwrap());
    assert_ne!(second["instance_id"], first["instance_id"]);
}

#[test]
fn a_new_worker_takes_over_the_registration_at_its_address() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let options = base.options_mut().clone();

    base.run(|| worker().tune(&options));
    let (_, registered) = instance(&cluster.lock().unwrap());

    // The next module's worker finds the live lease and registers nothing new.
    base.run(|| worker().tune(&options));
    let (_, kept) = instance(&cluster.lock().unwrap());
    assert_eq!(kept, registered);
    assert_eq!(cluster.lock().unwrap().granted, 1);
}

#[test]
fn the_worker_leaves_discovery_as_the_node_comes_down_and_returns_as_it_serves() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    let options = base.options_mut().clone();
    base.run(|| worker.tune(&options));

    base.set_events(vec![node("stopping")]);
    base.run(|| worker.tune(&options));
    assert!(cluster.lock().unwrap().keys.is_empty());
    assert!(cluster.lock().unwrap().leases.is_empty());

    base.set_events(Vec::new());
    base.run(|| worker.tune(&options));
    assert!(cluster.lock().unwrap().keys.is_empty());

    base.set_events(vec![node("serving")]);
    base.run(|| worker.tune(&options));
    instance(&cluster.lock().unwrap());
}

/// States the planner's decision `id` of `decode` decode workers and, when stated, `prefill`
/// prefill workers, as its virtual connector writes it.
fn decide(cluster: &Arc<Mutex<Cluster>>, id: i64, prefill: Option<i64>, decode: i64) {
    let mut cluster = cluster.lock().unwrap();
    let mut state = |name: &str, value: i64| {
        cluster.keys.insert(
            format!("v1/dynamo/planner/{name}"),
            (value.to_string().into_bytes(), None),
        );
    };
    state("decision_id", id);
    state("num_decode_workers", decode);
    if let Some(prefill) = prefill {
        state("num_prefill_workers", prefill);
    }
}

fn acknowledged(cluster: &Arc<Mutex<Cluster>>) -> Option<String> {
    cluster
        .lock()
        .unwrap()
        .keys
        .get("v1/dynamo/planner/scaled_decision_id")
        .map(|(value, _)| String::from_utf8(value.clone()).unwrap())
}

#[test]
fn the_planners_decode_workers_become_the_replicas_and_are_acknowledged_once_they_serve() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    let options = base.options_mut().clone();
    decide(&cluster, 3, None, 4);

    let proposed = base.run(|| worker.tune(&options)).unwrap();
    assert_eq!(proposed.data_parallel_size, 4);
    assert_eq!(
        proposed,
        hlse::options::Options {
            data_parallel_size: 4,
            ..options.clone()
        }
    );
    assert_eq!(acknowledged(&cluster), None);

    // On the update's trial the worker reads the trial's options, which may still roll back:
    // nothing is acknowledged or proposed yet.
    base.set_trial(Some(Trial {
        kept: options.clone(),
        since: Instant::from_nanos(0),
        phase: TrialPhase::Trial,
        requests_ended: 0,
        requests_failed: 0,
    }));
    assert_eq!(base.run(|| worker.tune(&proposed)), None);
    assert_eq!(acknowledged(&cluster), None);

    // The update committed and serves: the decision is acknowledged and nothing more is proposed.
    base.set_trial(None);
    assert_eq!(base.run(|| worker.tune(&proposed)), None);
    assert_eq!(acknowledged(&cluster).as_deref(), Some("3"));
    assert_eq!(base.run(|| worker.tune(&proposed)), None);
}

#[test]
fn a_decision_the_deployment_does_not_serve_is_proposed_again_once_a_period() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    let options = base.options_mut().clone();
    let period = u64::try_from(worker.period().as_nanos()).unwrap();
    decide(&cluster, 5, None, 2);

    base.at(1_000);
    assert!(base.run(|| worker.tune(&options)).is_some());

    // The deployment refused the update: the events of the refusal call the worker again, still
    // serving one replica, and it proposes nothing within the period.
    base.set_events(vec![node("serving")]);
    base.at(1_000 + period - 1);
    assert_eq!(base.run(|| worker.tune(&options)), None);
    assert_eq!(acknowledged(&cluster), None);

    // A period after its proposal, the decision is proposed again.
    base.set_events(Vec::new());
    base.at(1_000 + period);
    let again = base.run(|| worker.tune(&options)).unwrap();
    assert_eq!(again.data_parallel_size, 2);
    assert_eq!(acknowledged(&cluster), None);
}

#[test]
fn a_decision_the_deployment_refused_is_not_proposed_again_until_the_planner_decides_again() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    let options = base.options_mut().clone();
    let period = u64::try_from(worker.period().as_nanos()).unwrap();
    decide(&cluster, 5, None, 2);

    base.at(1_000);
    assert!(base.run(|| worker.tune(&options)).is_some());

    // The base refused the update and lends the refusal: a period later, nothing is proposed.
    base.set_events(vec![refused()]);
    base.at(1_000 + period);
    assert_eq!(base.run(|| worker.tune(&options)), None);
    base.set_events(Vec::new());
    base.at(1_000 + 3 * period);
    assert_eq!(base.run(|| worker.tune(&options)), None);
    assert_eq!(acknowledged(&cluster), None);

    // The planner decides again: its decision is proposed.
    decide(&cluster, 6, None, 2);
    let proposed = base.run(|| worker.tune(&options)).unwrap();
    assert_eq!(proposed.data_parallel_size, 2);
}

#[test]
fn the_card_states_the_ranks_the_deployment_serves_once_they_change() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    let options = base.options_mut().clone();
    base.run(|| worker.tune(&options));
    let (_, record) = instance(&cluster.lock().unwrap());
    let id = record["instance_id"].as_u64().unwrap();
    let card_key = format!("v1/mdc/dynamo/backend/generate/{id:x}");
    let ranks = |cluster: &Arc<Mutex<Cluster>>| {
        let cluster = cluster.lock().unwrap();
        let card = cluster.record(&card_key).unwrap();
        let lease = cluster.keys[&card_key].1;
        (
            card["card_json"]["runtime_config"]["data_parallel_size"].clone(),
            lease,
        )
    };
    assert_eq!(ranks(&cluster), (json!(1), Some(id as i64)));

    // On an update's trial, whose options may roll back, the card stays.
    let scaled = hlse::options::Options {
        data_parallel_size: 2,
        ..options.clone()
    };
    base.set_trial(Some(Trial {
        kept: options.clone(),
        since: Instant::from_nanos(0),
        phase: TrialPhase::Trial,
        requests_ended: 0,
        requests_failed: 0,
    }));
    base.run(|| worker.tune(&scaled));
    assert_eq!(ranks(&cluster), (json!(1), Some(id as i64)));

    // Once the update committed, the card states two ranks, under the same lease.
    base.set_trial(None);
    base.run(|| worker.tune(&scaled));
    assert_eq!(ranks(&cluster), (json!(2), Some(id as i64)));
    assert_eq!(cluster.lock().unwrap().granted, 1);
}

#[test]
fn a_decision_for_prefill_workers_is_not_applied_by_an_aggregated_worker() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut worker = worker();
    let options = base.options_mut().clone();
    decide(&cluster, 1, Some(2), 2);

    assert_eq!(base.run(|| worker.tune(&options)), None);
    assert_eq!(acknowledged(&cluster), None);
    assert!(
        base.logged()
            .iter()
            .any(|message| message.contains("2 prefill workers")),
        "{:?}",
        base.logged()
    );
}

#[test]
fn card_honestly_reports_kv_event_publishing_enabled_only_when_both_configured() {
    let cluster = Arc::new(Mutex::new(Cluster::default()));
    let mut base = base(&cluster);
    let mut settings = Settings::new(
        ETCD,
        ADDRESS,
        16,
        hlse::time::Duration::from_secs(30),
        hlse::time::Duration::from_secs(5),
        hlse::time::Duration::from_millis(500),
        (hlse::time::Duration::from_secs(1), 4),
    );
    settings.events = Some(5557);
    let mut worker = Worker::new(settings);
    let mut options = base.options_mut().clone();

    // Even with `Settings::events = Some(5557)`, without `kv_events_config.endpoint` the card
    // must explicitly report `kv_event_publishing_enabled: false`.
    base.run(|| worker.tune(&options));
    let (_, record) = instance(&cluster.lock().unwrap());
    let id = record["instance_id"].as_u64().unwrap();
    let card_key = format!("v1/mdc/dynamo/backend/generate/{id:x}");
    let published = |cluster: &Arc<Mutex<Cluster>>| {
        cluster.lock().unwrap().record(&card_key).unwrap()["card_json"]["runtime_config"]
            ["kv_event_publishing_enabled"]
            .clone()
    };
    assert_eq!(published(&cluster), json!(false));

    // Once the deployment enables `kv_events_config.endpoint`, the card updates to `true`.
    options.extra.insert(
        "kv_events_config.endpoint".to_owned(),
        "tcp://0.0.0.0:5557".to_owned(),
    );
    base.run(|| worker.tune(&options));
    assert_eq!(published(&cluster), json!(true));
}
