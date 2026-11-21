//! The engine streams of one compute response, one per choice of it.
//!
//! A response computes one engine request per choice: one for a chat completion, one per prompt
//! and sample for a completion of several (`ComputeTask::choices`). Its formatting reads them as
//! one sequence of events, each of a choice, as they come: [`Choices::recv`] waits on every
//! stream still open, takes the first event any of them holds (starting after the choice it took
//! from last, so no choice's events wait behind another's), and carries out a migration on the
//! stream it met it on. A stop string, an acknowledgement or a cancellation concerns the choice
//! whose events it formatted; an exec hands each open stream over ([`Choices::hand_over`]).

use std::task::{Context, Poll};

use proto::request::Event;
use serde::{Deserialize, Serialize};

use super::handoff::AcknowledgementHandoff;
use crate::leader::migration::{RequestEvents, Step};

/// The engine streams of one response, in choice order.
pub(crate) struct Choices {
    choices: Vec<Choice>,
    /// The choice whose stream is polled first: the one after the choice the last event came
    /// from.
    next: usize,
}

/// One choice's engine stream, and the replica it was routed to.
struct Choice {
    /// The stream's events; `None` once its terminal event was received or it ended.
    events: Option<RequestEvents>,
    replica: usize,
}

/// One choice of a response handed across the daemon's exec: where its engine stream goes on,
/// or that it ended (`ended`), whose stream the next image takes over at none.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ChoiceHandoff {
    pub(crate) replica: usize,
    pub(crate) engine_request: u64,
    pub(crate) consumed: u64,
    #[serde(default)]
    pub(crate) acknowledgement: Option<AcknowledgementHandoff>,
    pub(crate) record: Option<Vec<u8>>,
    pub(crate) ended: bool,
}

impl Choices {
    /// The response's `streams`, each with the replica it was routed to, in choice order; a
    /// `None` stream is a choice that ended.
    pub(crate) fn new(streams: Vec<(Option<RequestEvents>, usize)>) -> Self {
        Self {
            choices: streams
                .into_iter()
                .map(|(events, replica)| Choice { events, replica })
                .collect(),
            next: 0,
        }
    }

    /// The next event of any open choice, with the choice's index; `None` once every choice
    /// ended. A choice whose event is terminal ends with it.
    ///
    /// Waiting is cancel-safe but for a migration in progress, as `RequestEvents::recv` is.
    pub(crate) async fn recv(&mut self) -> Option<(u32, Event)> {
        loop {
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
            match event {
                Some(event) => return Some(self.deliver(index, event)),
                None => self.choices[index].events = None,
            }
        }
    }

    /// The next event of choice `choice`'s stream, waiting for it; `None` once it ended.
    pub(crate) async fn recv_from(&mut self, choice: u32) -> Option<Event> {
        let index = usize::try_from(choice).ok()?;
        let event = self.choices.get_mut(index)?.events.as_mut()?.recv().await;
        match event {
            Some(event) => Some(self.deliver(index, event).1),
            None => {
                self.choices[index].events = None;
                None
            }
        }
    }

    /// An event choice `choice`'s stream already holds, without waiting.
    pub(crate) fn try_recv(&mut self, choice: u32) -> Option<Event> {
        let index = usize::try_from(choice).ok()?;
        let event = self.choices.get_mut(index)?.events.as_mut()?.try_recv()?;
        Some(self.deliver(index, event).1)
    }

    /// Acknowledges the tokens choice `choice` consumed as completing no stop string.
    pub(crate) fn acknowledge_consumed_prefix(&mut self, choice: u32) {
        if let Some(events) = self.events_of(choice) {
            events.acknowledge_consumed_prefix();
        }
    }

    /// Stops choice `choice` after the tokens it consumed: a stop string matched.
    pub(crate) fn stop_at_consumed_prefix(&mut self, choice: u32) {
        if let Some(events) = self.events_of(choice) {
            events.stop_at_consumed_prefix();
        }
    }

    /// Cancels every open choice: the client is gone or the response ended.
    pub(crate) fn cancel(&mut self) {
        for choice in &mut self.choices {
            if let Some(mut events) = choice.events.take() {
                events.cancel();
            }
        }
    }

    /// Detaches every open choice's stream for the next image of an exec, and states each
    /// choice's handoff; `None` when no choice is open, the response having nothing to go on
    /// with.
    pub(crate) fn hand_over(&mut self) -> Option<Vec<ChoiceHandoff>> {
        let mut open = false;
        let handoffs = self
            .choices
            .iter_mut()
            .map(|choice| {
                let Some(events) = choice.events.as_mut() else {
                    return ChoiceHandoff {
                        replica: choice.replica,
                        ended: true,
                        ..ChoiceHandoff::default()
                    };
                };
                let Some(engine_request) = events.engine_request_id() else {
                    return ChoiceHandoff {
                        replica: choice.replica,
                        ended: true,
                        ..ChoiceHandoff::default()
                    };
                };
                open = true;
                let (consumed, _) = events.progress();
                let handoff = ChoiceHandoff {
                    replica: choice.replica,
                    engine_request: engine_request.0,
                    consumed,
                    acknowledgement: events.acknowledgement().map(AcknowledgementHandoff::from),
                    record: events.record(),
                    ended: false,
                };
                events.hand_over();
                handoff
            })
            .collect();
        open.then_some(handoffs)
    }

    fn events_of(&mut self, choice: u32) -> Option<&mut RequestEvents> {
        self.choices
            .get_mut(usize::try_from(choice).ok()?)?
            .events
            .as_mut()
    }

    /// `event` of choice `index` as the response reads it, the choice ended by a terminal one.
    fn deliver(&mut self, index: usize, event: Event) -> (u32, Event) {
        if event.is_terminal() {
            self.choices[index].events = None;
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
    use crate::engine::hold::{HoldTarget, RequestHold};
    use crate::leader::migration::Migrator;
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
            include_stop_token: false,
            stop_strings: Vec::new(),
            stop_token_ids: Vec::new(),
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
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
            assert!(ends[choice].is_none(), "choice {choice} delivered after its end");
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
        let hold = Arc::new(RequestHold::new());
        hold.set_target(HoldTarget::Engine(generating()));
        let migrator = Migrator::new(Arc::clone(&hold), 0);

        let mut streams = Vec::new();
        for tokens in [3, 5, 1] {
            let (events, _) = migrator.submit(request(tokens), None, None).await.unwrap();
            streams.push((Some(events), 0));
        }
        let mut choices = Choices::new(streams);

        let (tokens, ends) = read(&mut choices, 3).await;
        assert_eq!(tokens, [vec![0, 1, 2], vec![0, 1, 2, 3, 4], vec![0]]);
        assert!(
            ends.iter()
                .all(|end| matches!(end, Some(Event::Finished { .. }))),
            "{ends:?}"
        );
        assert!(choices.hand_over().is_none(), "no choice is left to hand over");
    }

    /// A choice whose engine drains goes on on the engine that serves next while the response's
    /// other choices go on as they were.
    #[tokio::test]
    async fn a_migrating_choice_continues_beside_the_others() {
        let hold = Arc::new(RequestHold::new());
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
        hold.set_target(HoldTarget::Engine(Arc::new(draining)));
        let migrator = Migrator::new(Arc::clone(&hold), 0);
        let (migrating, _) = migrator.submit(request(4), None, None).await.unwrap();
        let (staying, _) = migrator.submit(request(2), None, None).await.unwrap();
        hold.set_target(HoldTarget::Engine(generating()));

        let mut choices = Choices::new(vec![(Some(migrating), 0), (Some(staying), 0)]);
        let (tokens, ends) = read(&mut choices, 2).await;
        assert_eq!(tokens, [vec![0, 1, 2, 3], vec![0, 1]]);
        assert!(ends.iter().all(Option::is_some), "{ends:?}");
    }
}
