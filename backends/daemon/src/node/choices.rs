//! The engine streams of one compute response, one per choice of it.
//!
//! A response computes one engine request per choice: one for a chat completion, one per prompt
//! and sample for a completion of several (`ComputeTask::choices`). Its formatting reads them as
//! one sequence of events, each of a choice, as they come: [`Choices::recv`] waits on every
//! stream still open, takes the first event any of them holds (starting after the choice it took
//! from last, so no choice's events wait behind another's), and carries out a migration on the
//! stream it met it on. A stop string, an acknowledgement or a cancellation concerns the choice
//! whose events it formatted; an exec checkpoints each open stream on the replica that serves it
//! at that moment ([`Choices::checkpoint`]). Each
//! choice's engine request is recorded in the observation store once it ends
//! ([`record::Request`]): every event a choice delivers passes through its record.

use std::sync::Arc;
use std::task::{Context, Poll};

use proto::request::Event;
use serde::{Deserialize, Serialize};

use crate::leader::replica::Replica;
use crate::leader::wal::{RequestCheckpoint, RequestEvents, Step};
use crate::observation::record;

/// The engine streams of one response, in choice order.
pub(crate) struct Choices {
    choices: Vec<Choice>,
    /// The choice whose stream is polled first: the one after the choice the last event came
    /// from.
    next: usize,
}

/// One choice's engine stream and the record of its request.
struct Choice {
    /// The stream's events; `None` once its terminal event was received or it ended.
    events: Option<RequestEvents>,
    /// What the observation store records of the choice's request when it ends; `None` for a
    /// choice recorded elsewhere (one that ended before an exec handed the response over).
    request: Option<record::Request>,
}

/// One choice of a response checkpointed across the daemon's exec: where its engine stream goes on,
/// or that it ended (`ended`), whose stream the next image takes over at none.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ChoiceSnapshot {
    /// The position, among the replicas the exec hands over in the order the next image adopts
    /// them, of the replica the choice goes on with: the one whose engine streams it at the
    /// checkpoint, or the one whose hold a pending migration moves from
    /// ([`RequestEvents::placement`]).
    pub(crate) replica: usize,
    pub(crate) engine_request: u64,
    pub(crate) consumed: u64,
    #[serde(default, with = "super::checkpoint::option_bytes")]
    pub(crate) record: Option<Vec<u8>>,
    pub(crate) ended: bool,
    /// What the choice's events carry across the exec beside its stream and record.
    #[serde(default)]
    pub(crate) continuity: RequestCheckpoint,
}

impl ChoiceSnapshot {
    /// A choice whose request no engine admitted when the exec paused its response (one that
    /// waited at an engine's admission gate, or for a replica to serve), of the request interface's
    /// message `record`: it crosses as a drain's continuation, which the next image submits from
    /// the record through the deployment's routing. Its replica only lends the continuation its
    /// migrator, the router choosing where it runs, so the first serving replica takes it.
    pub(crate) fn unadmitted(record: Vec<u8>) -> Self {
        let (drain, _) = Event::Migratable {
            cause: proto::request::MigrationCause::Drain,
            denoised_steps: 0,
            stored_layout: Vec::new(),
            lend: None,
        }
        .to_wire(proto::request::RequestId(0));
        Self {
            replica: 0,
            engine_request: 0,
            consumed: 0,
            record: Some(record),
            ended: false,
            continuity: RequestCheckpoint {
                migratable: Some(prost::Message::encode_to_vec(&drain)),
                scheduled: Some(false),
                ..RequestCheckpoint::default()
            },
        }
    }
}

impl Choices {
    /// The response's `streams`, each with the record of its request, in choice order; a `None`
    /// stream is a choice that ended.
    pub(crate) fn new(streams: Vec<(Option<RequestEvents>, Option<record::Request>)>) -> Self {
        Self {
            choices: streams
                .into_iter()
                .map(|(events, request)| Choice { events, request })
                .collect(),
            next: 0,
        }
    }

    /// The next event of any open choice, with the choice's index; `None` once every choice
    /// ended. A choice whose event is terminal ends with it.
    ///
    /// Waiting is cancel-safe, as `RequestEvents::recv` is: a migration in progress stays pending
    /// and the next call carries it out.
    pub(crate) async fn recv(&mut self) -> Option<(u32, Event)> {
        let (index, step) = std::future::poll_fn(|cx| self.poll_step(cx)).await?;
        let event = match step {
            Step::Event(event) => Some(event),
            Step::Ended => None,
            // The stream carries its migration out and delivers its next event: the request
            // goes on on the engine that serves it now.
            Step::Migrate => match self.choices[index].events.as_mut() {
                Some(events) => events.recv().await,
                None => None,
            },
        };
        let event = event.unwrap_or_else(|| Event::Error {
            // A choice whose stream ended without a terminal event failed: synthesize an
            // explicit terminal `Event::Error` so the response loop never silently truncates a
            // response without reporting an error.
            message: "the request stream ended before its terminal event".to_owned(),
        });
        Some(self.deliver(index, event))
    }

    /// The next event of the step choice `choice`'s last event came with
    /// (`RequestEvents::same_step`), without waiting; `None` once that step was taken whole.
    pub(crate) fn same_step(&mut self, choice: u32) -> Option<Event> {
        let index = usize::try_from(choice).ok()?;
        let event = self.choices.get_mut(index)?.events.as_mut()?.same_step()?;
        Some(self.deliver(index, event).1)
    }

    /// Takes the first open choice that was terminated in [`crate::leader::wal::Wal`] by an
    /// untrusted trial rollback, closing it and returning its terminal `Event::Error`.
    pub(crate) fn take_termination(&mut self) -> Option<(u32, Event)> {
        for index in 0..self.choices.len() {
            let event = self.choices[index]
                .events
                .as_mut()
                .and_then(RequestEvents::take_wal_termination);
            if let Some(event) = event {
                return Some(self.deliver(index, event));
            }
        }
        None
    }

    /// Waits until any open choice is terminated in [`crate::leader::wal::Wal`] by an untrusted
    /// trial rollback. Stays pending forever when no choice remains open.
    pub(crate) async fn terminated(&self) -> (u32, String) {
        std::future::poll_fn(|cx| {
            for (index, choice) in self.choices.iter().enumerate() {
                if let Some(events) = &choice.events
                    && let Poll::Ready(message) = events.poll_terminated(cx)
                {
                    return Poll::Ready((u32::try_from(index).unwrap_or(u32::MAX), message));
                }
            }
            Poll::Pending
        })
        .await
    }

    /// Cancels every open choice, whose request is recorded as aborted: the client is gone.
    pub(crate) fn cancel(&mut self) {
        self.finish("abort");
    }

    /// Cancels every open choice because its response ended first, recording its request as
    /// ended for `reason` (a `finish_reason`): `stop` for a stop condition the response's handler
    /// met, `error` for a response that failed.
    pub(crate) fn finish(&mut self, reason: &'static str) {
        for choice in &mut self.choices {
            if let Some(mut events) = choice.events.take() {
                events.cancel();
                if let Some(request) = &mut choice.request {
                    request.end(reason);
                }
            }
        }
    }

    /// Detaches every open choice's stream for the next image of an exec, each on the replica
    /// of `replicas` (the serving replicas the exec hands over, in the order the next image
    /// adopts them) that serves it now, and returns each choice's snapshot, a choice that ended
    /// as `ended`.
    ///
    /// Every open choice is placed before any is detached, so a refusal leaves the response
    /// whole in this image.
    ///
    /// # Errors
    ///
    /// Fails, detaching nothing, when a choice's replica is not among `replicas`
    /// ([`RequestEvents::placement`]).
    pub(crate) fn checkpoint(
        &mut self,
        replicas: &[Arc<Replica>],
    ) -> Result<Vec<ChoiceSnapshot>, String> {
        let placements = self
            .choices
            .iter()
            .map(|choice| match &choice.events {
                Some(events) => events.placement(replicas),
                None => Ok(None),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let snapshots = self
            .choices
            .iter_mut()
            .zip(placements)
            .map(|(choice, placement)| {
                let saved = placement.and_then(|replica| {
                    choice
                        .events
                        .as_mut()
                        .and_then(|events| events.checkpoint(replica))
                });
                let Some(saved) = saved else {
                    return ChoiceSnapshot {
                        ended: true,
                        ..ChoiceSnapshot::default()
                    };
                };
                if let Some(request) = &mut choice.request {
                    request.checkpoint();
                }
                saved
            })
            .collect();
        Ok(snapshots)
    }

    /// `event` of choice `index` as the response reads it, the choice ended by a terminal one.
    fn deliver(&mut self, index: usize, event: Event) -> (u32, Event) {
        let choice = &mut self.choices[index];
        if let Some(request) = &mut choice.request {
            request.observe(&event);
        }
        if event.is_terminal() {
            choice.events = None;
        }
        (u32::try_from(index).unwrap_or(u32::MAX), event)
    }

    /// Polls every open choice's stream, from the one after the choice the last event came from.
    fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Option<(usize, Step)>> {
        let count = self.choices.len();
        let mut open = false;
        for offset in 0..count {
            let index = (self.next + offset) % count;
            let Some(events) = self.choices[index].events.as_mut() else {
                continue;
            };
            open = true;
            if let Poll::Ready(step) = events.poll_step(cx) {
                self.next = (index + 1) % count;
                return Poll::Ready(Some((index, step)));
            }
        }
        if open {
            Poll::Pending
        } else {
            Poll::Ready(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use proto::request::{FinishReason, GenerationRequest, MigrationCause, Request};

    use super::*;
    use crate::engine::hold::{AdmissionGate, GateTarget};
    use crate::leader::wal::Migrator;
    use crate::test_support::{Arrival, scripted_client};

    /// A request that generates `tokens` tokens.
    fn request(tokens: usize) -> Request {
        Request::Generation(Box::new(GenerationRequest {
            trace: 0,
            request_id: Default::default(),
            prompt_token_ids: vec![1, 2, 3],
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: tokens,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        }))
    }

    /// An engine that generates what each request it is given has left to generate, and
    /// finishes it.
    fn generating() -> Arc<crate::engine::client::EngineClient> {
        Arc::new(
            scripted_client(2, |arrival| match arrival {
                Arrival::Submitted(Request::Generation(request)) => {
                    let already = request.generated_token_ids.len();
                    let mut events = vec![Event::Scheduled {
                        queued_at: 1.0,
                        scheduled_at: 2.0,
                        cached_tokens: 0,
                    }];
                    events.extend((already..request.max_und_tokens).map(|index| {
                        Event::TextToken {
                            id: u32::try_from(index).unwrap(),
                            logprob: None,
                        }
                    }));
                    events.push(Event::Finished {
                        reason: FinishReason::MaxTokens,
                        stop_reason: None,
                        prompt_tokens: 3,
                        completion_tokens: request.max_und_tokens,
                    });
                    events
                }
                _ => Vec::new(),
            })
            .0,
        )
    }

    /// The tokens of each choice, in the order `choices` delivered them, until every choice
    /// ended; and each choice's terminal event.
    async fn read(choices: &mut Choices, count: usize) -> (Vec<Vec<u32>>, Vec<Option<Event>>) {
        let mut tokens = vec![Vec::new(); count];
        let mut ends = vec![None; count];
        while let Some((choice, event)) = choices.recv().await {
            let choice = usize::try_from(choice).unwrap();
            assert!(
                ends[choice].is_none(),
                "choice {choice} delivered after its end"
            );
            match event {
                Event::TextToken { id, .. } => tokens[choice].push(id),
                event if event.is_terminal() => ends[choice] = Some(event),
                _ => {}
            }
        }
        (tokens, ends)
    }

    /// Every choice's events reach the response, each choice's in its order and ending with its
    /// terminal event, and the response's events end once every choice ended.
    #[tokio::test]
    async fn every_choice_delivers_its_events_until_each_ends() {
        let hold = Arc::new(AdmissionGate::new());
        hold.set_target(GateTarget::Engine(generating()));
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);

        let mut streams = Vec::new();
        for tokens in [3, 5, 1] {
            let (events, _) = migrator.submit(request(tokens), None, None).await.unwrap();
            streams.push((Some(events), None));
        }
        let mut choices = Choices::new(streams);

        let (tokens, ends) = read(&mut choices, 3).await;
        assert_eq!(tokens, [vec![0, 1, 2], vec![0, 1, 2, 3, 4], vec![0]]);
        assert!(
            ends.iter()
                .all(|end| matches!(end, Some(Event::Finished { .. }))),
            "{ends:?}"
        );
        assert!(
            choices
                .checkpoint(&[])
                .unwrap()
                .iter()
                .all(|choice| choice.ended),
            "no choice is left to checkpoint"
        );
    }

    /// Each choice's engine request is recorded once when it ends, as `docs/admin.md` states the
    /// `request` event and `hlse_requests_total`: a request that finished under its finish
    /// reason with its usage and timings, and one whose response stopped reading it first (its
    /// client gone) as aborted.
    #[tokio::test]
    async fn each_choice_s_request_is_recorded_once_when_it_ends() {
        use crate::observation::record::Recorder;
        use crate::observation::{Kind, Retention, Store, System};

        let hold = Arc::new(AdmissionGate::new());
        hold.set_target(GateTarget::Engine(generating()));
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
        let recorder = Recorder::new(
            Store::new(Arc::new(System), Retention::default()).unwrap(),
            4,
        );
        let arrived = std::time::SystemTime::now();
        let response = |tokens: Vec<usize>| {
            let migrator = &migrator;
            let recorder = recorder.clone();
            async move {
                let mut streams = Vec::new();
                for (scheduler, tokens) in tokens.into_iter().enumerate() {
                    let (events, _) = migrator.submit(request(tokens), None, None).await.unwrap();
                    let at = (1, Some(u32::try_from(scheduler).unwrap()));
                    let record = record::Request::new(recorder.clone(), at, arrived, 0);
                    streams.push((Some(events), Some(record)));
                }
                Choices::new(streams)
            }
        };

        let mut finished = response(vec![3, 1]).await;
        read(&mut finished, 2).await;
        drop(finished);
        let mut abandoned = response(vec![2]).await;
        abandoned.cancel();
        drop(abandoned);

        let events = recorder
            .store()
            .events()
            .kind(Kind::Request)
            .window(std::time::Duration::from_secs(60));
        let mut ended: Vec<_> = events
            .iter()
            .map(|event| {
                let field = |name: &str| event.fields.get(name).cloned();
                (
                    event.labels.get("scheduler").cloned(),
                    field("finish_reason"),
                    field("prompt_tokens"),
                    field("output_tokens"),
                )
            })
            .collect();
        ended.sort_by_key(|end| format!("{end:?}"));
        let scheduler = |index: &str| Some(index.to_owned());
        let field = |value: serde_json::Value| Some(value);
        assert_eq!(
            ended,
            [
                (scheduler("0"), field("abort".into()), None, None),
                (
                    scheduler("0"),
                    field("length".into()),
                    field(3.into()),
                    field(3.into())
                ),
                (
                    scheduler("1"),
                    field("length".into()),
                    field(3.into()),
                    field(1.into())
                ),
            ]
        );
        for event in &events {
            assert_eq!(event.labels.get("replica").map(String::as_str), Some("1"));
            assert_eq!(event.revision, 4);
            let arrival = event.fields["arrival"].as_f64().unwrap();
            let since = arrived.duration_since(std::time::UNIX_EPOCH).unwrap();
            assert!((arrival - since.as_secs_f64()).abs() < 1e-3, "{arrival}");
            assert!(event.fields["latency"].as_f64().unwrap() >= 0.0);
            if event.fields["finish_reason"] == "length" {
                // The engine's admission stated a second in its queue and no cached prefix.
                assert_eq!(event.fields["queue"].as_f64(), Some(1.0));
                assert_eq!(event.fields["cached_tokens"].as_u64(), Some(0));
                assert!(event.fields["ttft"].as_f64().unwrap() >= 0.0);
            }
        }
        let requests = recorder.store().stats();
        let span = std::time::Duration::from_secs(60);
        let counted = |reason: &str| {
            requests
                .series("hlse_requests_total")
                .label("finish_reason", reason)
                .window(span)
                .sum()
        };
        assert_eq!(counted("length"), Some(2.0));
        assert_eq!(counted("abort"), Some(1.0));
    }

    /// A choice whose engine drains goes on on the engine that serves next while the response's
    /// other choices go on as they were.
    #[tokio::test]
    async fn a_migrating_choice_continues_beside_the_others() {
        let hold = Arc::new(AdmissionGate::new());
        let (draining, _) = scripted_client(1, |arrival| match arrival {
            Arrival::Submitted(Request::Generation(request)) if request.max_und_tokens == 4 => {
                vec![
                    Event::Scheduled {
                        queued_at: 1.0,
                        scheduled_at: 2.0,
                        cached_tokens: 0,
                    },
                    Event::TextToken {
                        id: 0,
                        logprob: None,
                    },
                    Event::Migratable {
                        cause: MigrationCause::Drain,
                        denoised_steps: 0,
                        stored_layout: Vec::new(),
                        lend: None,
                    },
                ]
            }
            Arrival::Submitted(Request::Generation(request)) => (0..request.max_und_tokens)
                .map(|index| Event::TextToken {
                    id: u32::try_from(index).unwrap(),
                    logprob: None,
                })
                .chain([Event::Finished {
                    reason: FinishReason::MaxTokens,
                    stop_reason: None,
                    prompt_tokens: 3,
                    completion_tokens: request.max_und_tokens,
                }])
                .collect(),
            _ => Vec::new(),
        });
        // Held to the test's end, as an epoch update keeps the client of each engine it moves a
        // hold off (`Replicas::follow_epoch`) to the update's end: moving the hold to the
        // next engine never lets go of a link (`EngineClient::detach`) whose answers, such as
        // the drain's migratable ends, are still on their way.
        let draining = Arc::new(draining);
        hold.set_target(GateTarget::Engine(Arc::clone(&draining)));
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
        let (migrating, _) = migrator.submit(request(4), None, None).await.unwrap();
        let (staying, _) = migrator.submit(request(2), None, None).await.unwrap();
        hold.set_target(GateTarget::Engine(generating()));

        let mut choices = Choices::new(vec![(Some(migrating), None), (Some(staying), None)]);
        let (tokens, ends) = read(&mut choices, 2).await;
        assert_eq!(tokens, [vec![0, 1, 2, 3], vec![0, 1]]);
        assert!(ends.iter().all(Option::is_some), "{ends:?}");
    }

    /// Regression test: `Choices::recv()` (which drives `RequestEvents::poll_step`) must wake
    /// immediately with `Event::Error` when `Wal::terminate_untrusted_streams` terminates a live
    /// choice on an idle engine, without waiting for another engine frame or socket EOF.
    #[tokio::test]
    async fn choices_recv_wakes_immediately_on_wal_untrusted_rollback_without_engine_frame() {
        use std::os::unix::net::UnixStream;
        use std::path::Path;
        use std::time::Duration;

        use proto::request::wire::{self, from_engine, to_engine};
        use service::Connection;

        use crate::leader::wal::{TrialScope, Wal};

        let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
        let reader = Connection::new(daemon_sock.try_clone().unwrap()).unwrap();
        let writer = Connection::new(daemon_sock).unwrap();
        let mut engine_end = Connection::new(engine_sock).unwrap();
        let client = Arc::new(
            crate::engine::client::EngineClient::new(
                reader,
                writer,
                29,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: 29,
                    processes: crate::engine::ProcessSocket::new(
                        service::Endpoint::unix(Path::new("/nonexistent/test.sock")),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        let hold = Arc::new(AdmissionGate::new());
        hold.set_target(GateTarget::Engine(Arc::clone(&client)));
        let wal = Arc::new(Wal::new());
        let replay = Arc::new(crate::leader::replay_buffer::ReplayBuffer::default());
        let migrator = Migrator::new(Arc::clone(&hold), 0, None).with_wal_and_replay(
            Arc::clone(&wal),
            replay,
            0,
        );

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let engine_thread = std::thread::spawn(move || {
            let msg: wire::ToEngine = engine_end.recv_next().unwrap();
            let req_id = match msg.kind {
                Some(to_engine::Kind::Submit(sub)) => sub.requests[0].id,
                other => panic!("expected Submit, got {other:?}"),
            };
            engine_end
                .deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                        request: req_id,
                        scheduler: 0,
                        engine_request: req_id,
                        session: None,
                        owner: None,
                        endpoint: None,
                    })),
                })
                .unwrap();
            let (wire_ev, _) = Event::TextToken {
                id: 7,
                logprob: None,
            }
            .to_wire(proto::request::RequestId(req_id));
            engine_end
                .deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Events(wire::Events {
                        events: vec![wire_ev],
                    })),
                })
                .unwrap();
            // Keep the socket open without sending another frame.
            let _ = done_rx.recv();
        });

        let (events, _) = migrator.submit(request(16), None, None).await.unwrap();
        let mut choices = Choices::new(vec![(Some(events), None)]);

        // Consume the single token emitted on target epoch 29.
        let first = tokio::time::timeout(Duration::from_secs(2), choices.recv())
            .await
            .expect("first token arrives");
        assert!(matches!(first, Some((0, Event::TextToken { id: 7, .. }))));

        // Park `choices.recv()` and trigger untrusted epoch rollback from another task.
        let wal_trigger = Arc::clone(&wal);
        let trigger = tokio::spawn(async move {
            tokio::task::yield_now().await;
            wal_trigger.terminate_untrusted_streams(
                33,
                TrialScope::Epoch { epoch: 29 },
                "non-finite logits on epoch 29",
            )
        });

        let next = tokio::time::timeout(Duration::from_secs(2), choices.recv())
            .await
            .expect("Choices::recv must wake immediately on WAL termination without engine frame");
        assert!(
            matches!(
                next,
                Some((0, Event::Error { ref message }))
                    if message.contains("non-finite logits on epoch 29")
            ),
            "expected terminal Event::Error from Choices::recv, got {next:?}"
        );
        assert!(choices.recv().await.is_none());
        assert_eq!(trigger.await.unwrap().len(), 1);

        let _ = done_tx.send(());
        client.detach();
        let _ = engine_thread.join();
    }

    /// Regression test: a choice whose underlying stream ends without emitting a terminal event
    /// (`Step::Ended`) must synthesize an explicit `Event::Error` (and record `"error"`) rather
    /// than silently disappearing into `None`.
    #[tokio::test]
    async fn choices_recv_synthesizes_error_when_stream_ends_without_terminal_event() {
        use crate::leader::wal::RequestCheckpoint;
        use crate::observation::record::Recorder;
        use crate::observation::{Kind, Retention, Store, System};

        let hold = Arc::new(AdmissionGate::new());
        let migrator = Migrator::new(Arc::clone(&hold), 0, None);
        let recorder = Recorder::new(
            Store::new(Arc::new(System), Retention::default()).unwrap(),
            1,
        );
        // Taking over with no live stream and no pending migration yields `Step::Ended` directly.
        let events = migrator
            .take_over(None, 0, None, &RequestCheckpoint::default())
            .unwrap();
        let record = record::Request::new(
            recorder.clone(),
            (0, Some(0)),
            std::time::SystemTime::now(),
            0,
        );
        let mut choices = Choices::new(vec![(Some(events), Some(record))]);

        let (tokens, ends) = read(&mut choices, 1).await;
        assert!(tokens[0].is_empty());
        assert!(
            matches!(
                &ends[0],
                Some(Event::Error { message }) if message.contains("terminal event")
            ),
            "expected synthesized Event::Error on silent EOF, got {ends:?}"
        );
        let recorded = recorder
            .store()
            .events()
            .kind(Kind::Request)
            .window(std::time::Duration::from_secs(60));
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].fields["finish_reason"], "error");
    }
}
