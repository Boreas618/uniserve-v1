//! The loop that calls the deployment's controllers (`hlse::controller::Controller`) while it
//! serves, and acts on what they answer.
//!
//! The controllers execute in an engine (`TuneControllers`); this loop decides when they are
//! called and with what, and carries out their answers. It calls them:
//!
//! - when the next is due, as the engine states (`ControllerDecision::next_ns`): each
//!   controller every `period`;
//! - at each lifecycle event the observation store records (an update entering a phase, a
//!   replica's engine changing its serving state, an engine process starting or ending, a
//!   revision ending), lending each event to every controller once (`controller::events()`);
//! - while an update is on trial, at each report of the trial's schedulers, once the trial's
//!   readings are published as the deployment's series (`hlse::controller::TRIAL_*`), with
//!   the kept side's options (`controller::trial()`).
//!
//! An answer equal to the kept side's options rolls the update on trial back; any other answer
//! that differs from the options the controller read is a [`Proposal`], which the node submits as
//! the next package with the controller as its submitter. While an update prepares, the
//! controllers are still called at their periods and lifecycle events, with the serving side's
//! options and no trial: an update can prepare for minutes, and a controller that holds
//! something outside the deployment (a lease in a discovery service) must renew it meanwhile.
//! What they answer then is not submitted (the node steers the update in flight with an answer
//! that changes its step options alone). While service switches to the target, which lasts a
//! boundary, no controller is called: the events recorded meanwhile are lent at the next call,
//! on the trial.
//!
//! The loop states the last event the controllers were lent (or that it passed over as no
//! lifecycle event), so a node coming down waits until its controllers were lent its `stopping`
//! event before it stops its engines.

use std::sync::Arc;
use std::time::Duration;

use proto::admin::Stage;
use proto::request::wire;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::clock;
use crate::engine::client::{EngineOp, EngineReply};
use crate::leader::Leader;
use crate::observation::{Event, Kind, Store};
use crate::updates::observe::{controller_options, next_record};

/// The most lifecycle events one call lends; the rest are lent at the next call, made at once.
const EVENTS_PER_CALL: usize = 256;

/// The kinds of the store's events that are lifecycle events; of the `log` events, only those of
/// the sources [`SOURCES`] are.
const KINDS: [&str; 3] = ["log", "process", "revision"];

/// The writers of `log` events whose events are lifecycle events (`node/status.rs`).
const SOURCES: [&str; 3] = ["update", "engine", "node"];

/// The options a controller returned that differ from those it read, which the node submits as
/// the next package with `controller` as the revision's submitter.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Proposal {
    /// The key the controller is registered under.
    pub(crate) controller: String,
    /// The options it was called with.
    pub(crate) read: hlse::options::Options,
    /// The options it returned.
    pub(crate) proposed: hlse::options::Options,
}

/// Why the loop woke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wake {
    /// The next controller is due, or an RPC backoff elapsed.
    Due,
    /// The store appended an event, of whichever kind.
    Appended,
    /// A scheduler of the trial in flight reported.
    Reading,
    /// The updater's phase or serving engine status changed.
    StateChanged,
}

/// Calls the controllers of `leader`'s deployment until `stop`, lending the lifecycle events
/// `store` records after the event `from`, and sends each answer that proposes other options to
/// `proposals`. States in `lent_to` the last event the controllers were lent or the loop passed
/// over. Ends when `stop` is cancelled or the store is gone.
///
/// `from` is the caller's, read before the deployment serves: the loop starts on a task of its
/// own, whose first poll may come after the node recorded its `serving` event, and the
/// controllers are lent that event and every later one whenever the loop starts.
pub(crate) async fn run(
    leader: Arc<Leader>,
    store: Store,
    from: u64,
    proposals: mpsc::UnboundedSender<Proposal>,
    lent_to: tokio::sync::watch::Sender<u64>,
    stop: CancellationToken,
) {
    let mut appended = store.subscribe();
    appended.borrow_and_update();
    let mut phases = leader.updater().watch();
    phases.borrow_and_update();
    let mut status_changes = leader.status_changes();
    // The last event the controllers were lent, or that the loop passed over: the controllers
    // observe what happens from when the deployment serves.
    let mut lent = from;
    lent_to.send_replace(lent);
    // `Some(instant)` schedules a wake at the next controller period or RPC error backoff;
    // `None` parks purely event-driven on `appended`, `phases`, `status_changes`, and `readings`.
    let mut due: Option<Instant> = Some(Instant::now());
    let mut rpc_failures: u32 = 0;
    let mut readings: Option<(u64, Vec<tokio::sync::watch::Receiver<u64>>)> = None;

    loop {
        let records = readings
            .as_mut()
            .map_or(&mut [][..], |(_, records)| records.as_mut_slice());
        let timer = async {
            match due {
                Some(deadline) => tokio::time::sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        };
        let wake = tokio::select! {
            () = stop.cancelled() => return,
            () = timer => Wake::Due,
            changed = appended.changed() => {
                if changed.is_err() {
                    return;
                }
                Wake::Appended
            }
            () = next_record(records) => Wake::Reading,
            changed = phases.changed() => {
                if changed.is_err() {
                    return;
                }
                Wake::StateChanged
            }
            () = status_changes.changed() => Wake::StateChanged,
        };

        // The trial whose readings the loop waits on follows the update in flight.
        let updater = leader.updater();
        let in_flight = updater.in_flight();
        if readings.as_ref().map(|(number, _)| *number) != in_flight.map(|(number, _)| number)
            || readings.is_none()
        {
            readings = updater.trial_readings();
        }

        // The events after the last lent, up to the last appended: an appended event that is
        // no lifecycle event calls no controller.
        let last = *appended.borrow_and_update();
        let (events, read_to) = lifecycle(&store, lent, last);
        if wake == Wake::Appended && events.is_empty() {
            lent = read_to;
            lent_to.send_replace(lent);
            continue;
        }

        let judged = match in_flight {
            None => None,
            Some((number, Stage::Trial)) => {
                match updater.sample_trial(number, leader.recorder().requests().counts()) {
                    Some(sample) => Some((number, sample)),
                    // The trial has not begun yet: `begin_trial` notifies `phases`.
                    None => {
                        due = None;
                        continue;
                    }
                }
            }
            // Preparing: the serving side serves unchanged, and the controllers are called with
            // its options, as when no update is in flight.
            Some((_, Stage::Preparing)) => None,
            // Switching/Committed/etc.: wait event-driven on `phases` until the trial or idle.
            Some(_) => {
                due = None;
                continue;
            }
        };
        if wake == Wake::Reading && judged.is_none() {
            continue;
        }

        let Some(client) = leader.any_client() else {
            // No serving engine yet: wake immediately on `status_changes` when one starts.
            due = None;
            continue;
        };

        let policy_states = leader.policy_states_snapshot();
        let (read, op, kept) = match judged {
            Some((number, sample)) => (
                sample.read,
                EngineOp::TuneControllers {
                    options: sample.options,
                    trial: Some(sample.trial),
                    now_ns: sample.now_ns,
                    events,
                    policy_states,
                    snapshot_only: false,
                },
                Some((number, sample.kept)),
            ),
            None => {
                let config = leader.serving_config();
                let read = controller_options(&config, None);
                let options = match hlse::abi::encode(&read) {
                    Ok(options) => options,
                    Err(error) => {
                        warn!("the controllers' options do not encode: {error}");
                        due = None;
                        continue;
                    }
                };
                let op = EngineOp::TuneControllers {
                    options,
                    trial: None,
                    now_ns: clock::now_unix_nanos(),
                    events,
                    policy_states,
                    snapshot_only: false,
                };
                (read, op, None)
            }
        };

        let (answers, next_ns, updated_policies) = match client.operate(op).await {
            Ok(EngineReply::ControllerDecision {
                answers,
                next_ns,
                policy_states,
            }) => {
                rpc_failures = 0;
                (answers, next_ns, policy_states)
            }
            Ok(other) => {
                warn!(
                    ?other,
                    "the engine answered the controllers' call otherwise"
                );
                due = next_rpc_retry(&leader, &mut rpc_failures);
                continue;
            }
            Err(error) => {
                debug!(%error, "the controllers were not called");
                due = next_rpc_retry(&leader, &mut rpc_failures);
                continue;
            }
        };
        leader.record_policy_states(updated_policies);
        // The events this call lent are not lent again.
        lent = read_to;
        lent_to.send_replace(lent);
        due = next_ns.map(|next_ns| {
            let until = next_ns.saturating_sub(clock::now_unix_nanos());
            Instant::now() + Duration::from_nanos(until)
        });
        if read_to < last {
            // More lifecycle events wait than one call lends.
            due = Some(Instant::now());
        }

        for (controller, proposed) in answers {
            let Some(proposed) = proposed else {
                continue;
            };
            if let Some((number, kept)) = &kept
                && proposed == *kept
            {
                if let Some(failure) = updater.controller_rollback(
                    *number,
                    &controller,
                    "it returned the kept side's options".to_owned(),
                ) {
                    warn!(
                        number,
                        controller,
                        reason = %failure.reason,
                        "a controller rolls the update on trial back"
                    );
                }
                continue;
            }
            match hlse::abi::decode::<hlse::options::Options>(&proposed) {
                Ok(proposed) if proposed != read => {
                    let proposal = Proposal {
                        controller,
                        read: read.clone(),
                        proposed,
                    };
                    if proposals.send(proposal).is_err() {
                        return;
                    }
                }
                Ok(_) => {}
                Err(error) => warn!(controller, "a controller's options do not decode: {error}"),
            }
        }
    }
}

/// Computes the next retry deadline after a transient controller RPC error from the deployment's
/// configured `worker.report_period` and `admin.node_lease`, or returns `None` to park
/// event-driven on `status_changes` when no serving engine remains connected.
fn next_rpc_retry(leader: &Leader, failures: &mut u32) -> Option<Instant> {
    if leader.any_client().is_none() {
        *failures = 0;
        return None;
    }
    let config = leader.serving_config();
    let lease = config
        .service
        .admin
        .node_lease
        .max(Duration::from_millis(1));
    let base = config
        .engine
        .worker
        .report_period
        .unwrap_or(lease / 10)
        .max(Duration::from_millis(1));
    let cap = lease.max(base);
    let shift = (*failures).min(10);
    *failures = failures.saturating_add(1);
    let delay = base.saturating_mul(1_u32 << shift).min(cap);
    Some(Instant::now() + delay)
}

/// The lifecycle events `store` appended after the event `after` and up to `last`, at most
/// [`EVENTS_PER_CALL`] of them, as the controllers are lent them, and the last event they cover:
/// `last` when every one was read, else the last one lent.
fn lifecycle(store: &Store, after: u64, last: u64) -> (Vec<wire::ControllerEvent>, u64) {
    let kinds: Vec<String> = KINDS.iter().map(|kind| (*kind).to_owned()).collect();
    let mut events = Vec::new();
    let mut read_to = after;
    loop {
        let batch = store.events_of(&kinds, read_to, EVENTS_PER_CALL);
        let Some(end) = batch.last().map(|event| event.id) else {
            return (events, last.max(after));
        };
        for event in batch.into_iter().filter(|event| event.id <= last) {
            read_to = event.id;
            if let Some(lent) = lent(&event) {
                events.push(lent);
                if events.len() == EVENTS_PER_CALL {
                    return (events, read_to);
                }
            }
        }
        if end >= last {
            return (events, last.max(after));
        }
    }
}

/// The lifecycle event `event` lends controllers, if it is one: its writer as the source, the
/// phase or state it entered as its kind, and its labels with its plain fields beside them.
fn lent(event: &Event) -> Option<wire::ControllerEvent> {
    let field = |name: &str| event.fields.get(name).and_then(|value| value.as_str());
    let (source, kind) = match event.kind {
        Kind::Log => {
            let source = event.labels.get("source")?.as_str();
            let kind = match source {
                // A phase entered, or what befell the update (`event`: a target `lost`).
                "update" => field("event").or_else(|| field("phase")),
                "engine" => field("to"),
                "node" => field("state"),
                _ => None,
            }?;
            (source, kind)
        }
        Kind::Process => ("process", field("state")?),
        Kind::Revision => ("revision", field("result").unwrap_or("ended")),
        Kind::Request | Kind::Span => return None,
    };
    if event.kind == Kind::Log && !SOURCES.contains(&source) {
        return None;
    }

    let mut labels: std::collections::HashMap<String, String> = event
        .labels
        .iter()
        .filter(|(name, _)| name.as_str() != "source")
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    for (name, value) in &event.fields {
        if name == "message" || labels.contains_key(name) {
            continue;
        }
        let value = match value {
            serde_json::Value::String(value) => value.clone(),
            serde_json::Value::Number(value) => value.to_string(),
            serde_json::Value::Bool(value) => value.to_string(),
            _ => continue,
        };
        labels.insert(name.clone(), value);
    }
    let at_ns = clock::unix_nanos(event.time);
    Some(wire::ControllerEvent {
        at_ns,
        source: source.to_owned(),
        kind: kind.to_owned(),
        labels,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use proto::request::{Event as RequestEvent, FinishReason};

    use super::*;
    use crate::observation::{Fields, Labels};
    use crate::test_support::{
        SCRIPTED_PERIOD, engine_info, leader_over, recorder, scripted_client_with,
    };

    /// A deployment of one scripted engine whose controller loop runs over `store`, with the
    /// receiver of the loop's proposals.
    struct Deployment {
        engine: crate::test_support::ScriptedEngine,
        proposed: mpsc::UnboundedReceiver<Proposal>,
        store: Store,
        stop: CancellationToken,
    }

    impl Deployment {
        /// A deployment whose controllers are due every `period`.
        fn start(period: Duration) -> Self {
            let (client, engine) = scripted_client_with(1, engine_info(), period, |_| {
                vec![RequestEvent::Finished {
                    reason: FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 1,
                }]
            });
            let leader = Arc::new(leader_over(
                crate::test_support::SERVED_MODEL.to_owned(),
                vec![Arc::new(client)],
            ));
            let store = recorder().store().clone();
            let (proposals, proposed) = mpsc::unbounded_channel();
            let stop = CancellationToken::new();
            let (lent_to, _) = tokio::sync::watch::channel(0);
            let from = *store.subscribe().borrow();
            tokio::spawn(run(
                leader,
                store.clone(),
                from,
                proposals,
                lent_to,
                stop.clone(),
            ));
            Self {
                engine,
                proposed,
                store,
                stop,
            }
        }

        /// The next call of the controllers the engine received, within `within`.
        async fn next_call(&self, within: Duration) -> Option<wire::TuneControllers> {
            let deadline = std::time::Instant::now() + within;
            loop {
                if let Ok(call) = self.engine.tuned.try_recv() {
                    return Some(call);
                }
                if std::time::Instant::now() >= deadline {
                    return None;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    }

    impl Drop for Deployment {
        fn drop(&mut self) {
            self.stop.cancel();
        }
    }

    /// The `log` event of source `engine` that replica `replica`'s engine went to `state`.
    fn engine_went(store: &Store, replica: usize, state: &str) {
        let labels: Labels = [
            ("source".to_owned(), "engine".to_owned()),
            ("replica".to_owned(), replica.to_string()),
        ]
        .into();
        let mut fields = Fields::new();
        fields.insert("from".to_owned(), "serving".into());
        fields.insert("to".to_owned(), state.into());
        fields.insert("message".to_owned(), "the engine changed".into());
        store.append(Kind::Log, labels, fields, 1);
    }

    /// The controllers are called once each period the engine states, lending no event while
    /// none was recorded.
    #[tokio::test]
    async fn the_controllers_are_called_each_period() {
        let deployment = Deployment::start(SCRIPTED_PERIOD);

        let first = deployment
            .next_call(Duration::from_secs(5))
            .await
            .expect("the controllers are called as the deployment serves");
        let second = deployment
            .next_call(Duration::from_secs(5))
            .await
            .expect("the controllers are called again once due");
        let period = u64::try_from(SCRIPTED_PERIOD.as_nanos()).unwrap();
        assert!(
            second.now_ns >= first.now_ns + period,
            "{first:?} {second:?}"
        );
        assert!(
            first.trial.is_none() && first.events.is_empty(),
            "{first:?}"
        );
        assert!(second.events.is_empty(), "{second:?}");
    }

    /// A lifecycle event recorded calls the controllers at once, lending it, and it is lent
    /// once; what the controller then proposes reaches the node with the options it read. A
    /// request's event is no lifecycle event and calls no controller.
    ///
    /// The controllers are due once a day, so every call after the first is one an event made:
    /// the period itself, not how soon a call arrives, tells a call made at once from one made
    /// when the controllers were due.
    #[tokio::test]
    async fn a_lifecycle_event_calls_the_controllers_with_it() {
        let mut deployment = Deployment::start(Duration::from_secs(24 * 60 * 60));
        deployment
            .next_call(Duration::from_secs(5))
            .await
            .expect("the first call");

        deployment
            .store
            .append(Kind::Request, Labels::new(), Fields::new(), 1);
        engine_went(&deployment.store, 0, "failed");
        let call = deployment
            .next_call(Duration::from_secs(5))
            .await
            .expect("the event calls the controllers before the period ends");
        assert_eq!(call.events.len(), 1, "{call:?}");
        let event = &call.events[0];
        assert_eq!(
            (event.source.as_str(), event.kind.as_str()),
            ("engine", "failed")
        );
        assert_eq!(event.labels.get("replica").map(String::as_str), Some("0"));
        assert_eq!(
            event.labels.get("from").map(String::as_str),
            Some("serving")
        );
        assert!(!event.labels.contains_key("message"), "{event:?}");

        let proposal = tokio::time::timeout(Duration::from_secs(5), deployment.proposed.recv())
            .await
            .expect("the controller's answer is proposed")
            .expect("the loop runs");
        assert_eq!(proposal.controller, "stepping");
        assert_eq!(
            proposal.proposed.max_running_requests,
            proposal.read.max_running_requests + 1
        );

        // The next event calls the controllers again, lending it alone.
        engine_went(&deployment.store, 0, "stopped");
        let next = deployment
            .next_call(Duration::from_secs(5))
            .await
            .expect("the next event calls the controllers");
        let kinds: Vec<&str> = next
            .events
            .iter()
            .map(|event| event.kind.as_str())
            .collect();
        assert_eq!(kinds, ["stopped"], "an event is lent once: {next:?}");
    }

    /// Daemon persists policy soft state returned by `ControllerDecision` after every call and
    /// delivers it back on subsequent calls and to a newly started replacement engine.
    #[tokio::test]
    async fn controller_policy_state_persists_across_calls_and_engine_replacement() {
        let (client1, engine1) = scripted_client_with(1, engine_info(), SCRIPTED_PERIOD, |_| {
            vec![RequestEvent::Finished {
                reason: FinishReason::Stop,
                stop_reason: None,
                prompt_tokens: 4,
                completion_tokens: 1,
            }]
        });
        let leader = Arc::new(leader_over(
            crate::test_support::SERVED_MODEL.to_owned(),
            vec![Arc::new(client1)],
        ));
        let store = recorder().store().clone();
        let (proposals, _proposed) = mpsc::unbounded_channel();
        let stop = CancellationToken::new();
        let (lent_to, _) = tokio::sync::watch::channel(0);
        let from = *store.subscribe().borrow();
        let handle = tokio::spawn(run(
            Arc::clone(&leader),
            store.clone(),
            from,
            proposals,
            lent_to,
            stop.clone(),
        ));

        async fn next_call(
            rx: std::sync::mpsc::Receiver<wire::TuneControllers>,
        ) -> (
            wire::TuneControllers,
            std::sync::mpsc::Receiver<wire::TuneControllers>,
        ) {
            tokio::task::spawn_blocking(move || {
                let call = rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("timed out waiting for TuneControllers");
                (call, rx)
            })
            .await
            .expect("next_call blocking task did not panic")
        }

        let (first, rx) = next_call(engine1.tuned).await;
        assert!(first.policy_states.is_empty(), "{first:?}");
        let (second, rx) = next_call(rx).await;
        let state_after_first = second
            .policy_states
            .iter()
            .find(|p| p.interface == "Controller" && p.key == "stepping")
            .expect("second call carries state saved from first call");
        assert_eq!(state_after_first.state, 1_u64.to_le_bytes());

        let (third, _rx) = next_call(rx).await;
        let state_after_second = third
            .policy_states
            .iter()
            .find(|p| p.interface == "Controller" && p.key == "stepping")
            .expect("third call carries updated state saved from second call");
        assert_eq!(state_after_second.state, 2_u64.to_le_bytes());

        stop.cancel();
        let _ = handle.await;

        // Snapshot persisted policy states (as carried across daemon restart or epoch launch) and
        // start a brand-new leader + replacement engine: its very first call receives the saved
        // state (>= 3) immediately.
        let saved = leader.policy_states_snapshot();
        assert!(
            saved
                .iter()
                .any(|p| p.interface == "Controller" && p.key == "stepping" && !p.state.is_empty()),
            "{saved:?}"
        );
        let (client2, engine2) = scripted_client_with(2, engine_info(), SCRIPTED_PERIOD, |_| {
            vec![RequestEvent::Finished {
                reason: FinishReason::Stop,
                stop_reason: None,
                prompt_tokens: 4,
                completion_tokens: 1,
            }]
        });
        let replacement = Arc::new(leader_over(
            crate::test_support::SERVED_MODEL.to_owned(),
            vec![Arc::new(client2)],
        ));
        replacement.restore_policy_states(saved.clone());
        let (proposals2, _proposed2) = mpsc::unbounded_channel();
        let stop2 = CancellationToken::new();
        let (lent_to2, _) = tokio::sync::watch::channel(0);
        let handle2 = tokio::spawn(run(
            Arc::clone(&replacement),
            store.clone(),
            from,
            proposals2,
            lent_to2,
            stop2.clone(),
        ));

        let (first_on_new_engine, _rx2) = next_call(engine2.tuned).await;
        let restored = first_on_new_engine
            .policy_states
            .iter()
            .find(|p| p.interface == "Controller" && p.key == "stepping")
            .expect("replacement engine receives saved state before its first call");
        let saved_stepping = saved
            .iter()
            .find(|p| p.interface == "Controller" && p.key == "stepping")
            .unwrap();
        assert_eq!(restored.state, saved_stepping.state);

        stop2.cancel();
        let _ = handle2.await;
    }
}
