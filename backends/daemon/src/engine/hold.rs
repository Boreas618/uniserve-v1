//! Holding requests while no engine serves.
//!
//! The leader submits every request through its [`AdmissionGate`]. While an
//! engine is ready, a submission goes straight to it. While none is, a
//! submission waits until one is, instead of being refused; once the hold
//! closes, because no engine will serve again, held and new submissions fail.
//! While the hold is paused (`paused`), submissions wait
//! as well, and the requests the engine already serves go on. An epoch switch
//! holds nothing: new requests go to its target from the target's first
//! `Serving`, and the serving epoch goes on with what it holds. A hold directed
//! to an engine that does not serve yet lets its waiters through as soon as
//! that engine states `Serving` on its request link.
//! A held submission is bounded only by its HTTP request's own timeout and by
//! its client, whose disconnect drops it.

use std::sync::Arc;

use proto::request::Request;
use tokio::sync::watch;

use crate::engine::client::{EngineClient, EngineState, EventStream, StateSeeds, SubmitError};

/// Whom a hold directs submissions to.
#[derive(Clone)]
pub enum GateTarget {
    /// No engine is ready: submissions wait.
    Waiting,
    /// This engine serves submissions while it is ready.
    Engine(Arc<EngineClient>),
    /// No engine will serve; submissions fail with the reason.
    Closed(String),
}

/// The changes of a hold from the moment they were taken ([`AdmissionGate::changes`]): of the
/// engine that serves, the hold's holding or closing, and its pause.
pub(crate) struct GateChanges {
    serving: watch::Receiver<GateTarget>,
    paused: watch::Receiver<bool>,
}

impl GateChanges {
    /// Resolves at the hold's next change; never once the hold is gone, which changes nothing
    /// more.
    pub(crate) async fn changed(&mut self) {
        tokio::select! {
            Ok(()) = self.serving.changed() => {}
            Ok(()) = self.paused.changed() => {}
            else => std::future::pending().await,
        }
    }
}

/// The leader's submissions and the engine that serves them.
pub struct AdmissionGate {
    serving: watch::Sender<GateTarget>,
    /// Monotonic permanent-shutdown lock: once `close_permanently` records a shutdown reason,
    /// `set_target` becomes a strict no-op so concurrent restarts cannot revert `Closed` back to
    /// `Holding` or `Engine`. Only acquired on rare lifecycle transitions, never on request hot
    /// paths.
    shutdown: std::sync::Mutex<Option<String>>,
    /// Whether submissions wait although an engine serves.
    paused: watch::Sender<bool>,
    /// The state the requests migrating out of an epoch continue with
    /// (`Self::keep`).
    kept: std::sync::Mutex<Option<StateSeeds>>,
}

/// What a hold does with a submission now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateState {
    /// It goes to an engine in this state.
    Engine(EngineState),
    /// It waits for an engine.
    Waiting,
    /// It fails: no engine will serve.
    Closed(String),
}

impl Default for AdmissionGate {
    fn default() -> Self {
        Self::new()
    }
}

impl AdmissionGate {
    /// A hold no engine serves yet: submissions wait.
    pub fn new() -> Self {
        Self {
            serving: watch::Sender::new(GateTarget::Waiting),
            shutdown: std::sync::Mutex::new(None),
            paused: watch::Sender::new(false),
            kept: std::sync::Mutex::new(None),
        }
    }

    /// The state a request migrating out of epoch `epoch` continues with,
    /// if it keeps it.
    pub fn kept(&self, epoch: u64) -> Option<StateSeeds> {
        ::service::lock(&self.kept)
            .clone()
            .filter(|kept| kept.epoch == epoch)
    }

    /// Has the requests that migrate out of `kept.epoch` from now on continue
    /// with the state `kept` states: an epoch change whose requests in
    /// flight keep the state they reached (`in_flight = keep`) states it as
    /// the hold moves to the next epoch's engine.
    pub fn keep(&self, kept: StateSeeds) {
        *::service::lock(&self.kept) = Some(kept);
    }

    /// Pauses (`true`) or resumes (`false`) later submissions without changing the
    /// serving engine; returns whether the hold was paused before this call.
    pub fn set_paused(&self, paused: bool) -> bool {
        self.paused.send_replace(paused)
    }

    /// The hold's changes from now on ([`GateChanges`]).
    pub(crate) fn changes(&self) -> GateChanges {
        GateChanges {
            serving: self.serving.subscribe(),
            paused: self.paused.subscribe(),
        }
    }

    /// Whom the hold directs submissions to, as it changes from now on.
    pub(crate) fn targets(&self) -> watch::Receiver<GateTarget> {
        self.serving.subscribe()
    }

    /// Whether the hold is paused.
    pub fn is_paused(&self) -> bool {
        *self.paused.borrow()
    }

    /// What the hold does with a submission now, paused or not.
    pub fn state(&self) -> GateState {
        match &*self.serving.borrow() {
            GateTarget::Engine(client) => GateState::Engine(client.state()),
            GateTarget::Waiting => GateState::Waiting,
            GateTarget::Closed(reason) => GateState::Closed(reason.clone()),
        }
    }

    /// Directs every held and later submission according to `target`: onto an engine,
    /// back into holding, or closed with a failure reason. Once [`Self::close_permanently`] has
    /// closed this hold for shutdown, later `set_target` calls are ignored so shutdown closure is
    /// monotonically irreversible.
    pub fn set_target(&self, target: GateTarget) {
        let shutdown = ::service::lock(&self.shutdown);
        if shutdown.is_some() {
            return;
        }
        self.serving.send_replace(target);
    }

    /// Permanently closes this hold for daemon shutdown; subsequent [`Self::set_target`] calls
    /// cannot revert it back to [`GateTarget::Waiting`] or [`GateTarget::Engine`].
    pub fn close_permanently(&self, reason: String) {
        let mut shutdown = ::service::lock(&self.shutdown);
        *shutdown = Some(reason.clone());
        self.serving.send_replace(GateTarget::Closed(reason));
    }

    /// The engine that serves submissions, ready or not; `None` while the
    /// hold holds them or after it closed.
    pub fn client(&self) -> Option<Arc<EngineClient>> {
        match &*self.serving.borrow() {
            GateTarget::Engine(client) => Some(Arc::clone(client)),
            GateTarget::Waiting | GateTarget::Closed(_) => None,
        }
    }

    /// Whether a submission now goes straight to a ready engine.
    pub fn is_serving(&self) -> bool {
        !self.is_paused()
            && matches!(
                &*self.serving.borrow(),
                GateTarget::Engine(client) if client.state() == EngineState::Serving
            )
    }

    /// Submits `request` to the engine that serves, once one is ready, naming
    /// its scheduler `scheduler`, and returns what `EngineClient::submit`
    /// returns.
    ///
    /// Waits while no engine is ready: while the hold holds submissions, until
    /// the hold changes, and while its engine is not ready, until that engine
    /// serves or the hold changes.
    ///
    /// # Errors
    ///
    /// Fails when the hold closes, or is dropped, before an engine serves the
    /// request, and as `EngineClient::submit` fails.
    pub async fn submit(
        &self,
        request: Request,
        scheduler: Option<u32>,
    ) -> Result<(EventStream, Option<u32>), SubmitError> {
        self.ready(None).await?.0.submit(request, scheduler).await
    }

    /// Waits for this replica to accept new requests. The deployment router
    /// waits on all replicas when none is ready, without polling.
    pub(crate) async fn ready(
        &self,
        previous_epoch: Option<u64>,
    ) -> Result<(Arc<EngineClient>, Option<StateSeeds>), SubmitError> {
        self.destination(previous_epoch).await
    }

    async fn destination(
        &self,
        previous_epoch: Option<u64>,
    ) -> Result<(Arc<EngineClient>, Option<StateSeeds>), SubmitError> {
        let mut serving = self.serving.subscribe();
        let mut paused = self.paused.subscribe();
        loop {
            let held = *paused.borrow_and_update();
            let current = serving.borrow_and_update().clone();
            // The states of the engine the hold directs to now. An epoch switch directs the hold
            // to its target once the update learns that the target's epoch serves, which may be
            // before the target's own request link states `Serving` (the peers of a group over
            // several hosts report on links of their own); the hold itself then changes no more,
            // so a waiter follows the engine's state too and goes to it once it serves. The
            // receiver is taken before the state is read, so no change between the two is lost.
            let mut states = match &current {
                GateTarget::Engine(client) => Some(client.states()),
                GateTarget::Waiting | GateTarget::Closed(_) => None,
            };
            let engine_state = states
                .as_mut()
                .map(|states| states.borrow_and_update().clone());
            match current {
                GateTarget::Engine(client)
                    if !held && engine_state == Some(EngineState::Serving) =>
                {
                    return Ok((client, previous_epoch.and_then(|epoch| self.kept(epoch))));
                }
                GateTarget::Closed(reason) => return Err(SubmitError::Unavailable(reason)),
                // An engine that is not ready serves nothing until it serves, or until whoever
                // watches it replaces it or closes the hold.
                GateTarget::Engine(_) | GateTarget::Waiting => {}
            }
            let engine_changed = async {
                match states.as_mut() {
                    // The state's sender lives as long as its client, which the hold keeps while
                    // it directs to it: once it closes, the hold moved on and `serving` says so.
                    Some(states) => {
                        if states.changed().await.is_err() {
                            std::future::pending::<()>().await;
                        }
                    }
                    None => std::future::pending::<()>().await,
                }
            };
            let changed = tokio::select! {
                changed = serving.changed() => changed,
                changed = paused.changed() => changed,
                () = engine_changed => Ok(()),
            };
            if changed.is_err() {
                return Err(SubmitError::Unavailable(
                    "the daemon stopped serving requests".to_owned(),
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use proto::request::{Event, GenerationRequest, SamplingParams};

    use super::*;
    use crate::test_support::{
        SCRIPTED_PERIOD, engine_info, parked_client, scripted_client, scripted_client_with,
    };

    /// A text request that generates until the fake's end of text.
    fn request() -> Request {
        GenerationRequest {
            trace: 0,
            request_id: Default::default(),
            prompt_token_ids: vec![1, 2, 3, 4],
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 64,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        }
        .into()
    }

    /// A client of one scripted scheduler that completes a submitted text request.
    fn client() -> Arc<EngineClient> {
        Arc::new(
            scripted_client(1, |_| {
                vec![
                    Event::TextToken {
                        id: u32::from(b'a'),
                        logprob: None,
                    },
                    Event::Finished {
                        reason: proto::request::FinishReason::Stop,
                        stop_reason: None,
                        prompt_tokens: 4,
                        completion_tokens: 1,
                    },
                ]
            })
            .0,
        )
    }

    /// A submission waits while no engine serves, and the engine that comes
    /// to serve accepts it.
    #[tokio::test]
    async fn a_held_request_is_served_once_an_engine_is_ready() {
        let hold = AdmissionGate::new();
        let submission = hold.submit(request(), None);
        tokio::pin!(submission);
        assert!(
            futures::poll!(&mut submission).is_pending(),
            "a held request waits"
        );
        assert!(!hold.is_serving());

        hold.set_target(GateTarget::Engine(client()));
        let (mut events, scheduler) = submission.await.expect("the request is served");
        assert_eq!(scheduler, Some(0));
        let mut finished = false;
        while let Some(event) = events.recv().await {
            finished |= matches!(event, Event::Finished { .. });
        }
        assert!(finished, "the served request finishes");
    }

    /// Closing the hold fails the requests it holds and every later one.
    #[tokio::test]
    async fn closing_the_hold_fails_held_and_later_requests() {
        let hold = AdmissionGate::new();
        let submission = hold.submit(request(), None);
        tokio::pin!(submission);
        assert!(futures::poll!(&mut submission).is_pending());

        hold.set_target(GateTarget::Closed("no engine serves".to_owned()));
        let expected = SubmitError::Unavailable("no engine serves".to_owned());
        assert_eq!(submission.await.err(), Some(expected.clone()));
        assert_eq!(hold.submit(request(), None).await.err(), Some(expected));
    }

    /// A hold directed to an engine that does not serve yet, as an epoch switch directs it to a
    /// target whose `Serving` has not reached its request link, lets its waiters through once
    /// that engine states `Serving`, although the hold itself changes no more.
    #[tokio::test]
    async fn a_waiter_goes_to_the_hold_s_engine_once_it_serves() {
        let (client, mut link) = parked_client(2);
        let client = Arc::new(client);
        let hold = AdmissionGate::new();
        hold.set_target(GateTarget::Engine(Arc::clone(&client)));

        let ready = hold.ready(None);
        tokio::pin!(ready);
        assert!(
            futures::poll!(&mut ready).is_pending(),
            "a parked engine takes nothing"
        );
        assert!(!hold.is_serving());

        let serving = proto::request::wire::State {
            state: proto::request::wire::EngineState::Serving as i32,
            info: None,
            error: String::new(),
            stage: String::new(),
            fault: None,
        };
        link.deliver(&proto::request::wire::FromEngine {
            kind: Some(proto::request::wire::from_engine::Kind::State(serving)),
        })
        .expect("the engine states that it serves");

        let (engine, _) = tokio::time::timeout(std::time::Duration::from_secs(10), ready)
            .await
            .expect("the waiter goes on once the engine serves")
            .expect("the engine serves");
        assert!(Arc::ptr_eq(&engine, &client));
        assert!(hold.is_serving());
    }

    /// Requests submitted while the engine is withdrawn wait for the engine
    /// that serves next.
    #[tokio::test]
    async fn a_withdrawn_engine_receives_no_request() {
        let hold = AdmissionGate::new();
        hold.set_target(GateTarget::Engine(client()));
        assert!(hold.is_serving());

        hold.set_target(GateTarget::Waiting);
        let submission = hold.submit(request(), None);
        tokio::pin!(submission);
        assert!(
            futures::poll!(&mut submission).is_pending(),
            "a withdrawn engine takes nothing"
        );

        hold.set_target(GateTarget::Engine(client()));
        let (_events, scheduler) = submission.await.expect("the next engine serves");
        assert_eq!(scheduler, Some(0));
    }

    /// A paused hold keeps its engine but holds submissions until resumed.
    #[tokio::test]
    async fn a_paused_hold_holds_submissions_until_resumed() {
        let hold = AdmissionGate::new();
        hold.set_target(GateTarget::Engine(client()));
        assert!(!hold.set_paused(true), "the hold was not paused before");
        assert!(hold.set_paused(true), "a second pause finds it paused");
        assert!(!hold.is_serving());
        assert_eq!(hold.state(), GateState::Engine(EngineState::Serving));

        let submission = hold.submit(request(), None);
        tokio::pin!(submission);
        assert!(
            futures::poll!(&mut submission).is_pending(),
            "a paused hold holds requests"
        );

        hold.set_paused(false);
        let (_events, scheduler) = submission.await.expect("the engine serves");
        assert_eq!(scheduler, Some(0));
        assert!(hold.is_serving());
    }

    /// Requests leaving an engine keep the state it computed where the next
    /// engine computes other pages or trajectories, and nothing where both
    /// compute the same; what an epoch keeps reaches only the requests that
    /// leave that epoch.
    #[test]
    fn requests_keep_the_state_of_the_epoch_they_leave_where_the_next_differs() {
        let engine = |epoch, seed: u8| {
            let mut info = engine_info();
            info.prefix_seeds = vec![[seed; 32]];
            scripted_client_with(epoch, info, SCRIPTED_PERIOD, |_| Vec::new()).0
        };
        let first = engine(1, 1);
        assert_eq!(StateSeeds::between(&first, &engine(2, 1)), None);
        let kept = StateSeeds::between(&first, &engine(2, 2)).expect("the pages differ");
        assert_eq!(
            kept,
            StateSeeds {
                epoch: 1,
                prefix_seeds: Some(vec![[1; 32]]),
            }
        );

        let hold = AdmissionGate::new();
        hold.keep(kept.clone());
        assert_eq!(hold.kept(1), Some(kept));
        assert_eq!(hold.kept(2), None);
    }
}
