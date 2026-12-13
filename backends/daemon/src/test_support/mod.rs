//! Fixtures shared by the daemon's tests: scripted engines over Unix socket pairs,
//! fake process-link engines (`testkit::process`), observation recorders, and updaters.
//!
//! Zero HTTP framework, tokenizer, or in-process engine-executor dependencies live here.

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

use proto::config::EngineArgs;
use proto::request::{Event, FinishReason, RequestId, wire};
use service::Connection;

use crate::config::{Config, LoggingConfig};
use crate::engine::client::{EngineClient, EngineInfo, EngineProcess, EngineState};
use crate::engine::control::ProcessSocket;
use crate::leader::Leader;

/// Served model name the test leaders serve under.
pub(crate) const SERVED_MODEL: &str = "sim-model";

/// What a test's scripted engine is given to respond ([`scripted_client`]).
pub(crate) enum Arrival<'a> {
    Submitted(&'a proto::request::Request),
    TakenOver(RequestId),
}

/// What a test's scripted engine received ([`scripted_client`]).
pub(crate) struct ScriptedEngine {
    pub(crate) submitted: Receiver<proto::request::Request>,
    /// The media each submission carried beside its frame, in order, by submission.
    pub(crate) media: Receiver<Vec<Vec<u8>>>,
    pub(crate) commands: Receiver<wire::Command>,
    /// Each call of the deployment's controllers, as the engine received it.
    pub(crate) tuned: Receiver<wire::TuneControllers>,
    /// Each program the engine was asked to take, as it received it. The engine answers it only
    /// once the test sends whether it took it to [`Self::answers`]; it answers none once that
    /// sender is dropped.
    pub(crate) programs: Receiver<wire::ApplyProgram>,
    /// Whether the engine took the program it was asked last (`ProgramApplied::swapped`).
    pub(crate) answers: std::sync::mpsc::Sender<bool>,
    /// What the engine answers when asked which weights another module's model reads that its
    /// ranks do not serve (`ReadAddedWeights`), from the question it was asked: none until a test
    /// states some, as an engine whose modules computed over the serving weights answers.
    pub(crate) added: Arc<std::sync::Mutex<AddedAnswer>>,
}

/// How a scripted engine answers the question which weights another module's model reads that
/// its ranks do not serve (`ReadAddedWeights`): a function of the question, called on the
/// engine's thread when the question arrives.
pub(crate) type AddedAnswer = Box<dyn FnMut(&wire::ReadAddedWeights) -> wire::AddedWeights + Send>;

/// The line a scripted engine's handler takes for a compute request whose response it delivers
/// elsewhere: `REPLY <address>\n` ([`scripted_client`]).
pub(crate) const REPLY: &[u8] = b"REPLY ";

/// The line a scripted engine's handler takes for a compute request answered on its own
/// connection, as one document: `COMPUTE\n` ([`scripted_client`]).
pub(crate) const COMPUTE: &[u8] = b"COMPUTE\n";

/// The line a scripted engine's handler takes for a compute request whose response streams on
/// its own connection: `STREAM\n` ([`scripted_client`]). Its handler formats each event as
/// `EVENT\n`, and keeps the stream alive with `IDLE\n` when it is asked to format no event.
pub(crate) const STREAM: &[u8] = b"STREAM\n";

/// The prefix of the bytes a scripted engine's handler takes for a video request naming its
/// references by URL, one per line after it: `MEDIA\n<url>\n...` ([`scripted_client`]). The
/// handler asks the daemon for them (`FetchMedia`) and responds with the media that came with
/// the answer, one after another, or with the answer's refusal, `REFUSED <position> <error>`.
pub(crate) const MEDIA: &[u8] = b"MEDIA\n";

/// The request a scripted engine's handler lowers a compute request to: as the engine's handler
/// does, it carries the trace id the daemon handed with the request's bytes.
fn lowered(trace: u64) -> proto::request::Request {
    let mut request = video_jobs::request();
    if let proto::request::Request::Generation(generation) = &mut request {
        generation.trace = trace;
    }
    request
}

/// How often the controllers a scripted engine stands for are due, unless its test states
/// another period ([`scripted_client`], [`scripted_client_with`]).
pub(crate) const SCRIPTED_PERIOD: std::time::Duration = std::time::Duration::from_millis(200);

/// Default test engine info.
pub(crate) fn engine_info() -> EngineInfo {
    EngineInfo {
        limits: proto::request::GenerationLimits::default(),
        schedulers: 1,
        segments: Vec::new(),
        capacity: wire::BatchCapacity {
            max_batch: 1,
            max_num_batched_tokens: 1,
            max_running_requests: 1,
        },
        prefix_seeds: Vec::new(),
        precopied: Default::default(),
        stats_period: std::time::Duration::from_secs(1),
        host_responses: None,
    }
}

/// Engine process `engine` of a test that runs no daemon: its process socket reaches nothing, so
/// a stop of the process fails. A scripted engine ends in order, reporting that it stopped, so
/// its client never stops it.
pub(crate) fn unsupervised(engine: u64) -> EngineProcess {
    EngineProcess {
        engine,
        processes: ProcessSocket::new(
            service::Endpoint::unix(std::path::Path::new(
                "/nonexistent/hlse-test/processes.sock",
            )),
            "test".to_owned(),
        ),
        control: None,
    }
}

/// What a test's node describes of a target's launch on its host (`process::Describe`): the
/// description, or why the description failed.
pub(crate) type Describe =
    dyn Fn(&proto::config::EngineArgs) -> Result<proto::config::Description, String> + Send;

/// The daemon's process socket as a test plays it, at a socket of a directory of its own: it
/// welcomes every connection and responds to each stop of an engine process once `stop` returned
/// for its launch number, with the error `stop` returns, if any, answers every claim it is asked
/// for and publishes every epoch it is asked to ([`Self::publications`]). It
/// copies every source it is asked to, recording each copy ([`Self::copies`]), describes a
/// target's launch as the test states
/// ([`Self::describing`]; [`Self::serve`] fails every description) and records each spawn it is
/// asked for ([`Self::spawns`]), which it refuses: no engine process starts.
/// Every other request is responded to with an error.
pub(crate) struct Supervision {
    pub(crate) processes: ProcessSocket,
    /// The process socket's endpoint, as an engine control names it.
    pub(crate) endpoint: service::Endpoint,
    spawns: Arc<std::sync::Mutex<Vec<u64>>>,
    publications: Arc<std::sync::Mutex<Vec<proto::process::PublishEpochs>>>,
    copies: Arc<std::sync::Mutex<Vec<proto::process::CopySource>>>,
    _directory: tempfile::TempDir,
}

impl Supervision {
    pub(crate) fn serve(stop: impl Fn(u64) -> Result<(), String> + Send + 'static) -> Self {
        Self::describing(
            stop,
            Box::new(|_| Err("the test describes no target".to_owned())),
        )
    }

    /// [`Self::serve`], with each description of a target's launch as `describe` states it.
    pub(crate) fn describing(
        stop: impl Fn(u64) -> Result<(), String> + Send + 'static,
        describe: Box<Describe>,
    ) -> Self {
        use proto::process::{downstream, reply, request, upstream};

        let directory = tempfile::tempdir().expect("a directory for the process socket");
        let path = directory.path().join("processes.sock");
        let listener = std::os::unix::net::UnixListener::bind(&path).expect("a process socket");
        let spawns = Arc::new(std::sync::Mutex::new(Vec::new()));
        let spawned = Arc::clone(&spawns);
        let publications = Arc::new(std::sync::Mutex::new(Vec::new()));
        let published = Arc::clone(&publications);
        let copies = Arc::new(std::sync::Mutex::new(Vec::new()));
        let copied = Arc::clone(&copies);
        std::thread::Builder::new()
            .name("test-supervision".into())
            .spawn(move || {
                for stream in listener.incoming() {
                    let Ok(stream) = stream else {
                        return;
                    };
                    let mut connection = Connection::new(stream).expect("a process connection");
                    if connection.recv_next::<proto::process::Hello>().is_err() {
                        continue;
                    }
                    let welcome = proto::process::Welcome {
                        build: proto::BUILD.to_owned(),
                        ..proto::process::Welcome::default()
                    };
                    if connection.deliver(&welcome).is_err() {
                        continue;
                    }
                    while let Ok(proto::process::Upstream {
                        kind: Some(upstream::Kind::Request(asked)),
                    }) = connection.recv_next::<proto::process::Upstream>()
                    {
                        let mut responded = proto::process::Reply {
                            id: asked.id,
                            ..proto::process::Reply::default()
                        };
                        match asked.kind {
                            Some(request::Kind::Stop(proto::process::Stop {
                                generation: Some(engine),
                                ..
                            })) => match stop(engine) {
                                // The stopped engine ended: the reply names it exited.
                                Ok(()) => {
                                    responded.kind =
                                        Some(reply::Kind::Stopped(proto::process::Stopped {
                                            exited: vec![engine],
                                        }));
                                }
                                Err(error) => responded.error = error,
                            },
                            Some(request::Kind::Claim(_)) => {
                                responded.kind =
                                    Some(reply::Kind::Claimed(proto::process::Claimed::default()));
                            }
                            Some(request::Kind::CopySource(copy)) => {
                                service::lock(&copied).push(copy);
                            }
                            Some(request::Kind::Spawn(spawn)) => {
                                service::lock(&spawned).push(spawn.generation);
                                responded.error = "the test starts no engine process".to_owned();
                            }
                            Some(request::Kind::Describe(asked)) => {
                                let launch = serde_json::from_slice(&asked.launch)
                                    .expect("a description's launch");
                                match describe(&launch) {
                                    Ok(description) => {
                                        responded.kind = Some(reply::Kind::Described(
                                            proto::process::Described {
                                                description: serde_json::to_vec(&description)
                                                    .expect("a description's encoding"),
                                            },
                                        ));
                                    }
                                    Err(error) => responded.error = error,
                                }
                            }
                            Some(request::Kind::PublishEpochs(publish)) => {
                                service::lock(&published).push(publish);
                                responded.kind = Some(reply::Kind::EpochsPublished(
                                    proto::process::EpochsPublished {},
                                ));
                            }
                            Some(request::Kind::ExpirePending(_)) => {
                                responded.kind = Some(reply::Kind::PendingExpired(
                                    proto::process::PendingExpired { expired: 0 },
                                ));
                            }
                            _ => {
                                responded.error =
                                    "the test serves stops, claims and publications alone"
                                        .to_owned();
                            }
                        }
                        let message = proto::process::Downstream {
                            kind: Some(downstream::Kind::Reply(responded)),
                        };
                        if connection.deliver(&message).is_err() {
                            break;
                        }
                    }
                }
            })
            .expect("start the test's supervision");
        Self {
            processes: ProcessSocket::new(service::Endpoint::unix(&path), "test".to_owned()),
            endpoint: service::Endpoint::unix(&path),
            spawns,
            publications,
            copies,
            _directory: directory,
        }
    }

    /// The launch number of every engine process the socket was asked to spawn, in order.
    pub(crate) fn spawns(&self) -> Vec<u64> {
        service::lock(&self.spawns).clone()
    }

    /// Every publication of epochs the socket was asked for, in order.
    pub(crate) fn publications(&self) -> Vec<proto::process::PublishEpochs> {
        service::lock(&self.publications).clone()
    }

    /// Every copy of a source the socket was asked for, in order, as its request named it (the
    /// leader's service fills the bytes, which no test's socket does). The record is shared, so a
    /// test reads it from where it observes the deployment while the leader acts: a scripted
    /// engine's answer to a question reads what each host held when it was asked.
    pub(crate) fn copies(&self) -> Arc<std::sync::Mutex<Vec<proto::process::CopySource>>> {
        Arc::clone(&self.copies)
    }
}

/// A client of a parked engine of epoch `epoch` and the engine's end of its request link, over
/// which a test states what the engine does, as a promoted target states `Serving` there.
pub(crate) fn parked_client(epoch: u64) -> (EngineClient, Connection) {
    let (daemon, engine) = UnixStream::pair().expect("a socket pair");
    let reader = Connection::new(daemon).expect("the daemon's end of the request link");
    let writer = reader.writer().expect("a write half of the request link");
    let client = EngineClient::new(
        reader,
        writer,
        epoch,
        engine_info(),
        EngineState::Parked,
        Box::new(|_| {}),
        unsupervised(1),
    )
    .expect("a client");
    let engine = Connection::new(engine).expect("the engine's end of the request link");
    (client, engine)
}

/// A client of a serving engine of epoch `epoch` that admits no request it is given, as an
/// engine whose admission gate holds every request does, and the engine's end of its request
/// link, over which a test reads what the daemon sent.
pub(crate) fn holding_client(epoch: u64) -> (EngineClient, Connection) {
    let (daemon, engine) = UnixStream::pair().expect("a socket pair");
    let reader = Connection::new(daemon).expect("the daemon's end of the request link");
    let writer = reader.writer().expect("a write half of the request link");
    let client = EngineClient::new(
        reader,
        writer,
        epoch,
        engine_info(),
        EngineState::Serving,
        Box::new(|_| {}),
        unsupervised(1),
    )
    .expect("a client");
    let engine = Connection::new(engine).expect("the engine's end of the request link");
    (client, engine)
}

/// A client of a serving engine of epoch `epoch` driven by `script` over a socket pair.
pub(crate) fn scripted_client(
    epoch: u64,
    script: impl Fn(Arrival<'_>) -> Vec<Event> + Send + 'static,
) -> (EngineClient, ScriptedEngine) {
    scripted_client_with(epoch, engine_info(), SCRIPTED_PERIOD, script)
}

/// A client of a serving engine of epoch `epoch` driven by `script`, which states the request's
/// events in the units an engine writes each step's events in: each
/// inner list is one frame, which the daemon reads as one step (`EventStream::same_step`).
pub(crate) fn scripted_steps_client(
    epoch: u64,
    script: impl Fn(Arrival<'_>) -> Vec<Vec<Event>> + Send + 'static,
) -> (EngineClient, ScriptedEngine) {
    scripted_units(epoch, engine_info(), SCRIPTED_PERIOD, script)
}

/// A client of a serving engine of epoch `epoch`, serving `info`, whose controllers are due
/// every `controller_period`, driven by `script`.
pub(crate) fn scripted_client_with(
    epoch: u64,
    info: EngineInfo,
    controller_period: std::time::Duration,
    script: impl Fn(Arrival<'_>) -> Vec<Event> + Send + 'static,
) -> (EngineClient, ScriptedEngine) {
    // Each event is a step of its own, as an engine that states its events one at a time.
    scripted_units(epoch, info, controller_period, move |arrival| {
        script(arrival)
            .into_iter()
            .map(|event| vec![event])
            .collect()
    })
}

/// [`scripted_client_with`] for a `script` that states its events in step units
/// ([`scripted_steps_client`]).
fn scripted_units(
    epoch: u64,
    info: EngineInfo,
    controller_period: std::time::Duration,
    script: impl Fn(Arrival<'_>) -> Vec<Vec<Event>> + Send + 'static,
) -> (EngineClient, ScriptedEngine) {
    let (daemon, engine) = UnixStream::pair().expect("a socket pair");
    let reader = Connection::new(daemon).expect("the daemon's end of the request link");
    let writer = reader.writer().expect("a write half of the request link");
    let mut engine = Connection::new(engine).expect("the engine's end of the request link");

    let (submissions, submitted) = std::sync::mpsc::channel();
    let (carried, media) = std::sync::mpsc::channel();
    let (commanded, commands) = std::sync::mpsc::channel();
    let (tunes, tuned) = std::sync::mpsc::channel();
    let (asked_programs, programs) = std::sync::mpsc::channel();
    let (answers, answered_programs) = std::sync::mpsc::channel::<bool>();
    let added: Arc<std::sync::Mutex<AddedAnswer>> = Arc::new(std::sync::Mutex::new(Box::new(
        |_: &wire::ReadAddedWeights| wire::AddedWeights::default(),
    )));
    let answered_weights = Arc::clone(&added);
    std::thread::Builder::new()
        .name("scripted-engine".into())
        .spawn(move || {
            let write = |engine: &mut Connection, kind: wire::from_engine::Kind| {
                engine.deliver(&wire::FromEngine { kind: Some(kind) })
            };
            // An event's media crosses as an engine on another host sends it: in bounded parts
            // ahead of the event that states it (`proto::media::PART_BYTES`).
            //
            // An engine loses its requests only once it told the daemon it serves no more, as the
            // engine's `lose_requests` states `Draining` and its failure states `Failed` first:
            // the daemon then holds a lost request's continuation until another engine serves,
            // instead of submitting it to this one again.
            let event_frames = |engine: &mut Connection, id: RequestId, events: Vec<Event>| {
                events.into_iter().try_for_each(|event| {
                    if matches!(
                        event,
                        Event::Migratable {
                            cause: proto::request::MigrationCause::Loss,
                            ..
                        }
                    ) {
                        let draining = wire::State {
                            state: wire::EngineState::Draining as i32,
                            info: None,
                            error: String::new(),
                            stage: String::new(),
                            fault: None,
                        };
                        write(engine, wire::from_engine::Kind::State(draining))?;
                    }
                    let (event, media) = event.to_wire(id);
                    if let Some(media) = media {
                        let bytes = media.bytes();
                        bytes
                            .chunks(proto::media::PART_BYTES)
                            .try_for_each(|data| {
                                let part = wire::MediaPart {
                                    size: bytes.len() as u64,
                                    data: data.to_vec(),
                                };
                                write(engine, wire::from_engine::Kind::ArtifactPart(part))
                            })?;
                    }
                    write(engine, wire::from_engine::Kind::Event(event))
                })
            };
            // A unit of several events is one frame; such a step carries no media.
            let events = |engine: &mut Connection, id: RequestId, units: Vec<Vec<Event>>| {
                units.into_iter().try_for_each(|unit| {
                    if unit.len() < 2 {
                        return event_frames(engine, id, unit);
                    }
                    let events = unit
                        .iter()
                        .map(|event| {
                            let (event, media) = event.to_wire(id);
                            assert!(
                                media.is_none(),
                                "a scripted step of several events carries no media"
                            );
                            event
                        })
                        .collect();
                    write(
                        engine,
                        wire::from_engine::Kind::Events(wire::Events { events }),
                    )
                })
            };
            while let Ok((frame, descriptors)) = engine.recv_next_with::<wire::ToEngine>() {
                // The media that rode the frame, as an engine on this host maps them.
                let mapped: Vec<Vec<u8>> = descriptors
                    .into_iter()
                    .map(|descriptor| {
                        use proto::request::ArtifactMedia as _;

                        proto::MappedMedia::whole(descriptor)
                            .expect("a medium the daemon sealed")
                            .bytes()
                            .to_vec()
                    })
                    .collect();
                let written = match frame.kind {
                    Some(wire::to_engine::Kind::Submit(submit)) => {
                        let _ = carried.send(mapped);
                        submit.requests.into_iter().try_for_each(|request| {
                            let id = RequestId(request.id);
                            let request = proto::request::Request::from_wire(request)
                                .expect("the daemon submits a request the interface states");
                            let accepted = wire::Accepted {
                                request: id.0,
                                scheduler: 0,
                                engine_request: id.0,
                                session: None,
                                owner: None,
                                endpoint: None,
                            };
                            // The submission is recorded before the engine answers it, so a test
                            // that read the answer to its end finds what the engine was given.
                            let answer = script(Arrival::Submitted(&request));
                            let _ = submissions.send(request);
                            write(&mut engine, wire::from_engine::Kind::Accepted(accepted))?;
                            events(&mut engine, id, answer)
                        })
                    }
                    Some(wire::to_engine::Kind::Command(command)) => {
                        let id = RequestId(command.request);
                        let taken_over = match &command.kind {
                            Some(wire::command::Kind::Takeover(takeover)) => {
                                Some(RequestId(takeover.engine_request))
                            }
                            _ => None,
                        };
                        // An engine ends a request it is told to cancel, as cancelled.
                        let cancelled =
                            matches!(command.kind, Some(wire::command::Kind::Cancel(_)));
                        let _ = commanded.send(command);
                        match taken_over {
                            Some(named) => {
                                events(&mut engine, id, script(Arrival::TakenOver(named)))
                            }
                            None if cancelled => event_frames(
                                &mut engine,
                                id,
                                vec![Event::Finished {
                                    reason: FinishReason::Cancelled,
                                    stop_reason: None,
                                    prompt_tokens: 0,
                                    completion_tokens: 0,
                                }],
                            ),
                            None => Ok(()),
                        }
                    }
                    // An engine shuts down in order: it ends what it holds and reports that it
                    // stopped before its link closes.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::Shutdown(_)),
                    })) => {
                        let stopped = wire::State {
                            state: wire::EngineState::Stopped as i32,
                            info: None,
                            error: String::new(),
                            stage: String::new(),
                            fault: None,
                        };
                        let _ = write(&mut engine, wire::from_engine::Kind::State(stopped));
                        break;
                    }
                    // A connection's bytes, which the engine's handlers answer as `http-api`
                    // answers `/health`: a complete request head with `200 OK`, after which the
                    // connection closes. A request head that accepts `text/event-stream` is a
                    // subscription to every event after its `last-event-id`, as `sql-query`
                    // accepts one.
                    // `GET /v1/capabilities`, which the engine's handler answers as
                    // `openai::Capabilities` does: the capabilities the daemon handed it, or
                    // 404 for a deployment that has none.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
                    })) if handle.input.starts_with(b"GET /v1/capabilities ") => {
                        let end = handle
                            .input
                            .windows(4)
                            .position(|window| window == b"\r\n\r\n")
                            .expect("a whole head");
                        let (status, body) = if handle.capabilities.is_empty() {
                            ("404 Not Found", Vec::new())
                        } else {
                            ("200 OK", handle.capabilities)
                        };
                        let mut response = format!(
                            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\n\
                             content-length: {}\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        response.extend_from_slice(&body);
                        let handled = wire::HandledBytes {
                            consumed: end as u64 + 4,
                            response,
                            ..Default::default()
                        };
                        let operated = wire::Operated {
                            id: handle.id,
                            reports: Some(wire::operated::Reports::HandledBytes(handled)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // A line `REPLY <address>`: a compute request whose response the handler
                    // delivers at `address` (`ComputeTask::reply_to`), opened there by
                    // `PREAMBLE\n`, acknowledged on its own connection by `ACK\n`, as `dynamo`
                    // answers a request-plane frame.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
                    })) if handle.input.starts_with(REPLY) => {
                        let handled = match handle.input.iter().position(|&byte| byte == b'\n') {
                            Some(end) => wire::HandledBytes {
                                consumed: end as u64 + 1,
                                response: b"ACK\n".to_vec(),
                                compute: Some(wire::ComputeTask {
                                    request: lowered(handle.trace).encode_wire(),
                                    session: b"reply".to_vec(),
                                    streamed: true,
                                    reply_to: Some(wire::ReplyTo {
                                        address: String::from_utf8_lossy(
                                            &handle.input[REPLY.len()..end],
                                        )
                                        .into_owned(),
                                        preamble: b"PREAMBLE\n".to_vec(),
                                    }),
                                    ..Default::default()
                                }),
                                ..Default::default()
                            },
                            None => wire::HandledBytes {
                                need_more: true,
                                ..Default::default()
                            },
                        };
                        let operated = wire::Operated {
                            id: handle.id,
                            reports: Some(wire::operated::Reports::HandledBytes(handled)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // A video request whose references the daemon resolves: the handler's ask.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
                    })) if handle.input.starts_with(MEDIA) => {
                        let urls = String::from_utf8_lossy(&handle.input[MEDIA.len()..])
                            .lines()
                            .map(str::to_owned)
                            .collect();
                        let operated = wire::Operated {
                            id: handle.id,
                            reports: Some(wire::operated::Reports::FetchMedia(wire::FetchMedia {
                                urls,
                                inline_bytes: 0,
                            })),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // The answer to that ask: the response holds the media that came with it.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::MediaFetched(fetched)),
                    })) => {
                        let response = if fetched.error.is_empty() {
                            mapped.concat()
                        } else {
                            format!("REFUSED {} {}", fetched.refused, fetched.error).into_bytes()
                        };
                        let handled = wire::HandledBytes {
                            consumed: 1,
                            response,
                            ..Default::default()
                        };
                        let operated = wire::Operated {
                            id: fetched.id,
                            reports: Some(wire::operated::Reports::HandledBytes(handled)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // A line `COMPUTE`: a compute request whose whole response the handler formats
                    // on its connection once its request ended; a line `STREAM`, one whose
                    // response streams there.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
                    })) if handle.input.starts_with(COMPUTE)
                        || handle.input.starts_with(STREAM) =>
                    {
                        let streamed = handle.input.starts_with(STREAM);
                        let handled = wire::HandledBytes {
                            consumed: if streamed { STREAM } else { COMPUTE }.len() as u64,
                            compute: Some(wire::ComputeTask {
                                request: lowered(handle.trace).encode_wire(),
                                session: b"compute".to_vec(),
                                streamed,
                                ..Default::default()
                            }),
                            ..Default::default()
                        };
                        let operated = wire::Operated {
                            id: handle.id,
                            reports: Some(wire::operated::Reports::HandledBytes(handled)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // A read of the engine's spans, which it answers as an engine reads its
                    // processes' rings: those of this process, which the test's daemon shares,
                    // so the daemon's own stages are read through the engine.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::ReadSpans(read)),
                    })) => {
                        let spans = service::span::spans(&service::span::records());
                        let (spans, next) =
                            service::span::page(spans, read.since, proto::SPAN_PAGE_BYTES)
                                .expect("the spans encode");
                        let operated = wire::Operated {
                            id: read.id,
                            reports: Some(wire::operated::Reports::Spans(wire::Spans {
                                spans,
                                epoch,
                                next,
                            })),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // A batch of a compute response's events, which the handler formats as one
                    // line `EVENT` each, and `DONE` after a terminal one, which finishes it; a
                    // batch of none, a streamed response's keep-alive, as `IDLE`.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::FormatEvents(format)),
                    })) => {
                        let finished = format.events.iter().any(|timed| {
                            timed.event.clone().is_some_and(|event| {
                                Event::from_wire(event, None)
                                    .is_ok_and(|(_, event)| event.is_terminal())
                            })
                        });
                        let mut response = b"EVENT\n".repeat(format.events.len());
                        if format.events.is_empty() {
                            response.extend_from_slice(b"IDLE\n");
                        }
                        if finished {
                            response.extend_from_slice(b"DONE\n");
                        }
                        let formatted = wire::FormattedEvents {
                            session: format.session,
                            response,
                            finished,
                            ..Default::default()
                        };
                        let operated = wire::Operated {
                            id: format.id,
                            reports: Some(wire::operated::Reports::FormattedEvents(formatted)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // A request to the video job endpoints, which the engine's handler answers
                    // as `openai::Videos` does: an operation on the leader's job records.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
                    })) if video_jobs::asked(&handle.input).is_some() => {
                        let handled = video_jobs::handled(&handle.input);
                        let operated = wire::Operated {
                            id: handle.id,
                            reports: Some(wire::operated::Reports::HandledBytes(handled)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::FormatJob(format)),
                    })) => {
                        let formatted = wire::FormattedEvents {
                            response: video_jobs::formatted(&format),
                            finished: true,
                            failed: format.failure.is_some(),
                            ..Default::default()
                        };
                        let operated = wire::Operated {
                            id: format.id,
                            reports: Some(wire::operated::Reports::FormattedEvents(formatted)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
                    })) => {
                        let end = handle
                            .input
                            .windows(4)
                            .position(|window| window == b"\r\n\r\n");
                        let head = end.map(|end| String::from_utf8_lossy(&handle.input[..end]));
                        let subscription = head
                            .as_deref()
                            .filter(|head| head.contains("accept: text/event-stream"))
                            .map(|head| wire::Subscription {
                                session: b"subscription".to_vec(),
                                after: head
                                    .lines()
                                    .find_map(|line| line.strip_prefix("last-event-id: "))
                                    .and_then(|id| id.parse().ok())
                                    .unwrap_or(0),
                                kinds: Vec::new(),
                            });
                        let response: &[u8] = match (&head, &subscription) {
                            (None, _) => b"",
                            (Some(_), Some(_)) => {
                                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n"
                            }
                            (Some(_), None) => {
                                b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\
                                  \r\n\r\nok"
                            }
                        };
                        let handled = wire::HandledBytes {
                            need_more: end.is_none(),
                            need_bytes: 0,
                            consumed: end.map_or(0, |end| end as u64 + 4),
                            response: response.to_vec(),
                            close_after: end.is_some() && subscription.is_none(),
                            compute: None,
                            subscription,
                            job: None,
                        };
                        let operated = wire::Operated {
                            id: handle.id,
                            reports: Some(wire::operated::Reports::HandledBytes(handled)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // The deployment's schedule this engine stands for routes every request to
                    // the last slot it is lent, so a test tells its routing from any of the
                    // leader's.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::Route(route)),
                    })) => {
                        let last = u32::try_from(route.slots.len())
                            .ok()
                            .and_then(|slots| slots.checked_sub(1));
                        let operated = wire::Operated {
                            id: route.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::Routed(wire::Routed {
                                prefill_slot: last,
                                decode_slot: last,
                            })),
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::RouteBatch(batch)),
                    })) => {
                        let last = u32::try_from(batch.slots.len())
                            .ok()
                            .and_then(|slots| slots.checked_sub(1));
                        let results = batch
                            .items
                            .iter()
                            .map(|_| wire::RoutedSlot { decode_slot: last })
                            .collect();
                        let operated = wire::Operated {
                            id: batch.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::RoutedBatch(
                                wire::RoutedBatch { results },
                            )),
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // A batch of a subscription's events, which the engine's handler answers as
                    // `sql-query` answers `SELECT * FROM events`: one message of the batch's
                    // rows, named by its last event.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::Notify(notify)),
                    })) => {
                        let rows: Vec<serde_json::Value> =
                            serde_json::from_slice(&notify.events_json)
                                .expect("a batch is a JSON array of rows");
                        let last = rows.last().map_or(0, |row| row["id"].as_u64().unwrap_or(0));
                        let message = format!(
                            "id: {last}\ndata: {}\n\n",
                            String::from_utf8_lossy(&notify.events_json)
                        );
                        let formatted = wire::FormattedEvents {
                            session: notify.session,
                            response: message.into_bytes(),
                            ..Default::default()
                        };
                        let operated = wire::Operated {
                            id: notify.id,
                            reports: Some(wire::operated::Reports::FormattedEvents(formatted)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // The deployment's controllers this engine stands for are one, `stepping`, due
                    // every `controller_period`, which asks for one more running request for each
                    // lifecycle event a call lends and answers nothing to a call that lends none.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::TuneControllers(tune)),
                    })) => {
                        if tune.snapshot_only {
                            let decision = wire::ControllerDecision {
                                policy_states: tune.policy_states.clone(),
                                ..Default::default()
                            };
                            let operated = wire::Operated {
                                id: tune.id,
                                reports: Some(wire::operated::Reports::ControllerDecision(
                                    decision,
                                )),
                                ..Default::default()
                            };
                            write(&mut engine, wire::from_engine::Kind::Operated(operated))
                        } else {
                            let proposed = (!tune.events.is_empty()).then(|| {
                                let mut options: hlse::options::Options =
                                    hlse::abi::decode(&tune.options)
                                        .expect("the daemon lends options that decode");
                                options.max_running_requests +=
                                    u32::try_from(tune.events.len()).unwrap_or(u32::MAX);
                                hlse::abi::encode(&options).expect("the options encode")
                            });
                            // Simulate a stateful controller advancing a counter in soft state
                            // across calls and across engine replacements.
                            let prev_count = tune
                                .policy_states
                                .iter()
                                .find(|p| p.interface == "Controller" && p.key == "stepping")
                                .and_then(|p| <[u8; 8]>::try_from(p.state.as_slice()).ok())
                                .map_or(0_u64, u64::from_le_bytes);
                            let next_count = prev_count.saturating_add(1);
                            let period =
                                u64::try_from(controller_period.as_nanos()).unwrap_or(u64::MAX);
                            let decision = wire::ControllerDecision {
                                answers: vec![wire::ControllerAnswer {
                                    controller: "stepping".to_owned(),
                                    proposed,
                                }],
                                next_ns: Some(tune.now_ns.saturating_add(period)),
                                policy_states: vec![wire::PolicyState {
                                    interface: "Controller".to_owned(),
                                    key: "stepping".to_owned(),
                                    state: next_count.to_le_bytes().to_vec(),
                                }],
                                ..Default::default()
                            };
                            let operated = wire::Operated {
                                id: tune.id,
                                reports: Some(wire::operated::Reports::ControllerDecision(
                                    decision,
                                )),
                                ..Default::default()
                            };
                            let _ = tunes.send(tune);
                            write(&mut engine, wire::from_engine::Kind::Operated(operated))
                        }
                    }
                    // A program the updater asks of the engine, answered as the test directs: the
                    // engine's thread waits for the answer, as an engine replies only once its
                    // next step boundary took the program or its build failed.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::ApplyProgram(apply)),
                    })) => {
                        let id = apply.id;
                        let _ = asked_programs.send(apply);
                        match answered_programs.recv() {
                            Ok(swapped) => {
                                let applied = wire::ProgramApplied {
                                    swapped,
                                    ..Default::default()
                                };
                                let operated = wire::Operated {
                                    id,
                                    reports: Some(wire::operated::Reports::ProgramApplied(applied)),
                                    ..Default::default()
                                };
                                write(&mut engine, wire::from_engine::Kind::Operated(operated))
                            }
                            Err(_) => Ok(()),
                        }
                    }
                    // The controllers this engine stands for state nothing of a lost target, so
                    // the built-in rule holds: a target lost once an epoch update's switch began
                    // rolls the update back.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::ReadTargetLost(read)),
                    })) => {
                        let stated = wire::TargetLostStated {
                            target_lost: wire::TargetLost::Rollback as i32,
                        };
                        let operated = wire::Operated {
                            id: read.id,
                            reports: Some(wire::operated::Reports::TargetLostStated(stated)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    // The weights another module's model reads beside the serving ones, as the
                    // test states them.
                    Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::ReadAddedWeights(read)),
                    })) => {
                        let mut answer = service::lock(&answered_weights);
                        let added = answer(&read);
                        drop(answer);
                        let operated = wire::Operated {
                            id: read.id,
                            reports: Some(wire::operated::Reports::AddedWeights(added)),
                            ..Default::default()
                        };
                        write(&mut engine, wire::from_engine::Kind::Operated(operated))
                    }
                    Some(
                        wire::to_engine::Kind::Engine(_)
                        | wire::to_engine::Kind::ConditionPart(_)
                        | wire::to_engine::Kind::Follow(_)
                        | wire::to_engine::Kind::CancelFollow(_)
                        | wire::to_engine::Kind::CacheSync(_),
                    )
                    | None => Ok(()),
                };
                if written.is_err() {
                    break;
                }
            }
        })
        .expect("start the scripted engine");

    let client = EngineClient::new(
        reader,
        writer,
        epoch,
        info,
        EngineState::Serving,
        Box::new(|_| {}),
        unsupervised(1),
    )
    .expect("a client");
    (
        client,
        ScriptedEngine {
            submitted,
            media,
            commands,
            tuned,
            programs,
            answers,
            added,
        },
    )
}

/// A [`Config`] with an explicit test `mem_fraction_static` (`0.7`), for unit tests that build
/// `Config` programmatically without going through a deployment manifest.
pub(crate) fn default_config() -> Config {
    let mut config = Config::default();
    config.engine.mem_fraction_static = Some(0.7);
    config
}

/// Builds a [`Leader`] over `clients` serving `model_name`.
pub(crate) fn leader_over(model_name: String, clients: Vec<Arc<EngineClient>>) -> Leader {
    let mut config = default_config();
    config.checkpoint.model = Some(model_name);
    leader_serving(config, crate::config::ModelKind::Chat, clients)
}

/// Builds a [`Leader`] over `clients` serving the deployment `options` states, of a model of
/// `kind` (the kind its checkpoint's format serves), under [`SERVED_MODEL`] and logging nothing.
pub(crate) fn leader_serving(
    mut options: Config,
    kind: crate::config::ModelKind,
    clients: Vec<Arc<EngineClient>>,
) -> Leader {
    options.checkpoint.served_model_name = Some(SERVED_MODEL.to_owned());
    options.engine.mem_fraction_static.get_or_insert(0.7);
    options.service.logging = LoggingConfig {
        log_requests: false,
        log_stats: false,
        ..LoggingConfig::default()
    };
    let observer = std::sync::Arc::new(crate::updates::observe::Observer::new(
        crate::updates::observe::span(&options),
    ));
    let (updater, epochs) = test_updater_with_epochs();
    Leader::new_optional(
        clients.into_iter().map(Some).collect(),
        &options,
        kind,
        observer,
        recorder(),
        updater,
        epochs,
    )
    .unwrap()
}

/// Builds a single-replica [`Leader`] backed by a [`scripted_client`].
pub(crate) fn scripted_leader() -> Leader {
    let (client, _engine) = scripted_client(1, |_| {
        vec![Event::Finished {
            reason: FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens: 1,
        }]
    });
    leader_over(SERVED_MODEL.to_owned(), vec![Arc::new(client)])
}

/// The video job endpoints as a scripted engine's handler serves them: the operations on the
/// leader's job records `openai::Videos` asks for, and the documents it formats of them.
pub(crate) mod video_jobs {
    use proto::request::wire;

    /// The fields a created job's lowering states of its output.
    pub(crate) const SIZE: &str = "1344x768";
    pub(crate) const NUM_FRAMES: u32 = 124;
    pub(crate) const TOTAL_STEPS: u32 = 8;

    /// Media bytes held in this process, which cross to the daemon in parts.
    #[derive(Debug)]
    struct Bytes(Vec<u8>);

    impl proto::request::ArtifactMedia for Bytes {
        fn bytes(&self) -> &[u8] {
            &self.0
        }

        fn descriptor(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
            None
        }
    }

    /// The video a request generated, `bytes` of `video/mp4`.
    pub(crate) fn artifact(bytes: Vec<u8>) -> proto::request::Event {
        proto::request::Event::Artifact(proto::request::ArtifactEvent {
            media_kind: proto::request::MediaKind::Video,
            content_type: "video/mp4".to_owned(),
            media: std::sync::Arc::new(Bytes(bytes)),
        })
    }

    /// The method and path of the request at the front of `input`, when it asks the video job
    /// endpoints (`/v1/videos` and below) and its head arrived whole.
    pub(crate) fn asked(input: &[u8]) -> Option<(String, String)> {
        let end = input.windows(4).position(|window| window == b"\r\n\r\n")?;
        let head = std::str::from_utf8(&input[..end]).ok()?;
        let mut line = head.lines().next()?.split(' ');
        let (method, path) = (line.next()?, line.next()?);
        path.starts_with("/v1/videos")
            .then(|| (method.to_owned(), path.to_owned()))
    }

    /// The video request a created job computes, as the engine lowers it: one request whose
    /// events the scripted engine's script states.
    pub(crate) fn request() -> proto::request::Request {
        proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
            trace: 0,
            request_id: Default::default(),
            prompt_token_ids: vec![1, 2, 3, 4],
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 1,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        }))
    }

    /// The handler's answer to the request at the front of `input`: the operation it asks of
    /// the job records, its session naming the operation.
    pub(crate) fn handled(input: &[u8]) -> wire::HandledBytes {
        use wire::job_request::Kind;

        let (method, path) = asked(input).expect("a request to the video job endpoints");
        let end = input
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("a whole head");
        let below = path.strip_prefix("/v1/videos").unwrap_or_default();
        let id = below.trim_start_matches('/');
        let kind = match (method.as_str(), id.split_once('/')) {
            ("POST", None) if id.is_empty() => Kind::Create(wire::JobCreate {
                task: Some(wire::ComputeTask {
                    request: request().encode_wire(),
                    ..Default::default()
                }),
                record: Some(wire::JobRecord {
                    model: super::SERVED_MODEL.to_owned(),
                    seconds: "5.167".to_owned(),
                    num_frames: NUM_FRAMES,
                    fps: 24,
                    size: SIZE.to_owned(),
                    total_steps: TOTAL_STEPS,
                    ..Default::default()
                }),
            }),
            ("GET", None) if id.is_empty() => Kind::List(wire::JobList {}),
            ("GET", Some((id, "content"))) => Kind::Content(id.to_owned()),
            ("GET", None) => Kind::Retrieve(id.to_owned()),
            ("DELETE", None) => Kind::Cancel(id.to_owned()),
            other => panic!("the video job endpoints serve no {other:?}"),
        };
        let session = match &kind {
            Kind::List(_) => b"list".to_vec(),
            _ => b"one".to_vec(),
        };
        wire::HandledBytes {
            consumed: end as u64 + 4,
            job: Some(wire::JobRequest {
                session,
                kind: Some(kind),
            }),
            ..Default::default()
        }
    }

    /// A job's record as the handler's document states it.
    fn document(record: &wire::JobRecord) -> serde_json::Value {
        let status = match wire::JobStatus::try_from(record.status) {
            Ok(wire::JobStatus::Queued) | Err(_) => "queued",
            Ok(wire::JobStatus::InProgress) => "in_progress",
            Ok(wire::JobStatus::Completed) => "completed",
            Ok(wire::JobStatus::Failed) => "failed",
        };
        serde_json::json!({
            "id": record.id,
            "status": status,
            "phase": record.phase,
            "completed_steps": record.completed_steps,
            "total_steps": record.total_steps,
            "size": record.size,
            "num_frames": record.num_frames,
            "created_at": record.created_at,
            "completed_at": record.completed_at,
            "expires_at": record.expires_at,
            "error": record.error.as_ref().map(|error| &error.code),
        })
    }

    /// The handler's response to `format`: the refusal's status and code, the media's head (the
    /// daemon writes its bytes after it), or the records' JSON document.
    pub(crate) fn formatted(format: &wire::FormatJob) -> Vec<u8> {
        let (status, head, body) = match (&format.failure, &format.media) {
            (Some(failure), _) => {
                let body = serde_json::json!({"error": {"code": failure.code}}).to_string();
                (
                    failure.status,
                    "content-type: application/json".to_owned(),
                    body,
                )
            }
            (None, Some(media)) => {
                let head = format!(
                    "content-type: {}\r\ncontent-length: {}",
                    media.content_type, media.length
                );
                return format!("HTTP/1.1 200 OK\r\n{head}\r\n\r\n").into_bytes();
            }
            (None, None) => {
                let body = if format.session == b"list" {
                    let data: Vec<_> = format.jobs.iter().map(document).collect();
                    serde_json::json!({"object": "list", "data": data})
                } else {
                    document(&format.jobs[0])
                };
                (
                    200,
                    "content-type: application/json".to_owned(),
                    body.to_string(),
                )
            }
        };
        format!(
            "HTTP/1.1 {status} X\r\n{head}\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }
}

/// A recorder of a store of its own, at revision 1.
pub(crate) fn recorder() -> crate::observation::record::Recorder {
    let store = crate::observation::Store::new(
        std::sync::Arc::new(crate::observation::System),
        crate::observation::Retention::default(),
    )
    .expect("the default retention is consistent");
    crate::observation::record::Recorder::new(store, 1)
}

/// What the leader did through its process link, as the fakes saw it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Seen {
    Request(Box<proto::process::request::Kind>),
    Command(u64, Box<proto::process::command::Kind>),
}

type Sent = Arc<std::sync::Mutex<Receiver<(u64, proto::process::Command)>>>;
type Taken = Arc<std::sync::Mutex<std::collections::VecDeque<(u64, proto::process::Command)>>>;

fn take_sent(sent: &Sent, taken: &Taken, timeline: &std::sync::Mutex<Vec<Seen>>) {
    let sent = service::lock(sent);
    let mut taken = service::lock(taken);
    let mut timeline = service::lock(timeline);
    while let Ok((engine, command)) = sent.try_recv() {
        if let Some(kind) = &command.kind {
            timeline.push(Seen::Command(engine, Box::new(kind.clone())));
        }
        taken.push_back((engine, command));
    }
}

type Arm = Box<dyn Fn(&mut testkit::process::Engine)>;

/// How many requests the nodes' thread replied to, which a test waits on instead of polling.
#[derive(Default)]
struct Answered {
    count: std::sync::Mutex<u64>,
    changed: std::sync::Condvar,
}

impl Answered {
    fn count(&self) -> u64 {
        *service::lock(&self.count)
    }

    fn bump(&self) {
        *service::lock(&self.count) += 1;
        self.changed.notify_all();
    }

    /// Waits until a reply after the `seen`th, or until `deadline`.
    fn wait_past(&self, seen: u64, deadline: std::time::Instant) {
        let mut count = service::lock(&self.count);
        while *count <= seen {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return;
            }
            count = self
                .changed
                .wait_timeout(count, left)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
    }
}

/// The engines' and node daemons' ends of a process link, played by `testkit::process`.
pub(crate) struct Engines {
    timeline: Arc<std::sync::Mutex<Vec<Seen>>>,
    commands: Sent,
    taken: Taken,
    reports: std::sync::mpsc::Sender<(u64, proto::process::Report)>,
    exits: std::sync::mpsc::Sender<crate::supervision::Termination>,
    greetings: std::sync::mpsc::Sender<crate::supervision::EngineHello>,
    controlled: std::sync::mpsc::Sender<crate::supervision::Start>,
    refusals: Arc<std::sync::Mutex<testkit::process::Refusals>>,
    armed: Option<Arm>,
    engines: std::collections::BTreeMap<u64, testkit::process::Engine>,
    started: usize,
    answered: Arc<Answered>,
    _waker: service::Waker,
}

impl Engines {
    pub(crate) fn link(
        refusals: testkit::process::Refusals,
    ) -> (Self, crate::supervision::processes::ProcessLink) {
        type Asked = (proto::process::Request, Sender<proto::process::Reply>);
        let (requests, asked) = std::sync::mpsc::channel::<Asked>();
        let (exits, exited) = std::sync::mpsc::channel();
        let (greetings, greeted) = std::sync::mpsc::channel();
        let (controlled, started) = std::sync::mpsc::channel();
        let (commands, sent) = std::sync::mpsc::channel();
        let sent: Sent = Arc::new(std::sync::Mutex::new(sent));
        let taken: Taken = Arc::default();
        let timeline = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (node_sent, node_taken, recorded) =
            (Arc::clone(&sent), Arc::clone(&taken), Arc::clone(&timeline));
        let refusals = Arc::new(std::sync::Mutex::new(refusals));
        let refused = Arc::clone(&refusals);
        let answered = Arc::new(Answered::default());
        let answering = Arc::clone(&answered);
        std::thread::spawn(move || {
            while let Ok((request, reply)) = asked.recv() {
                take_sent(&node_sent, &node_taken, &recorded);
                if let Some(kind) = &request.kind {
                    service::lock(&recorded).push(Seen::Request(Box::new(kind.clone())));
                }
                let reply_of = testkit::process::node_reply(&request, &service::lock(&refused));
                let _ = reply.send(reply_of);
                answering.bump();
            }
        });
        let (reports, reported) = std::sync::mpsc::channel();
        let waker = service::Waker::new().expect("a waker");
        let link = crate::supervision::processes::ProcessLink {
            requests: crate::supervision::ToService::new(requests, waker.wake()),
            greetings: greeted,
            exits: exited,
            started,
            commands: crate::supervision::ProcessCommands {
                commands: crate::supervision::ToService::new(commands, waker.wake()),
                reports: Arc::new(std::sync::Mutex::new(reported)),
            },
        };
        let engines = Self {
            timeline,
            commands: sent,
            taken,
            reports,
            exits,
            greetings,
            controlled,
            refusals,
            armed: None,
            engines: std::collections::BTreeMap::new(),
            started: 0,
            answered,
            _waker: waker,
        };
        (engines, link)
    }

    pub(crate) fn refuse(&self, refusals: testkit::process::Refusals) {
        *service::lock(&self.refusals) = refusals;
    }

    pub(crate) fn arm_spawned(&mut self, arm: impl Fn(&mut testkit::process::Engine) + 'static) {
        self.armed = Some(Box::new(arm));
    }

    pub(crate) fn serve(&mut self, generation: u64) {
        self.engines
            .insert(generation, testkit::process::Engine::serving(generation));
    }

    pub(crate) fn start_controlled(&mut self, host: &str, generation: u64, build: &str) {
        self.start_controlled_at(host, generation, build, None);
    }

    /// Starts engine `generation` on `host` for the daemon's engine control, as the service does
    /// for a launch that states `epoch`.
    pub(crate) fn start_controlled_at(
        &mut self,
        host: &str,
        generation: u64,
        build: &str,
        epoch: Option<u64>,
    ) {
        let _ = self.controlled.send(crate::supervision::Start {
            host: host.to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation,
            pid: testkit::process::pid(generation),
            epoch,
        });
        let engine = testkit::process::Engine::serving(generation);
        let _ = self.greetings.send(crate::supervision::EngineHello {
            engine: generation,
            build: build.to_owned(),
            version: proto::ENGINE_INTERFACE.newest(),
        });
        let _ = self.reports.send((generation, engine.started()));
        self.engines.insert(generation, engine);
    }

    pub(crate) fn start_spawned(&mut self, build: &str) -> bool {
        let spawns = self.spawns();
        let new = &spawns[self.started.min(spawns.len())..];
        for spawn in new {
            let launch: EngineArgs =
                serde_json::from_slice(&spawn.launch).expect("a launch the interface states");
            let mut engine = if launch.parked() {
                testkit::process::Engine::parked(spawn.generation)
            } else {
                testkit::process::Engine::serving(spawn.generation)
            };
            if let Some(arm) = &self.armed {
                arm(&mut engine);
            }
            let _ = self.greetings.send(crate::supervision::EngineHello {
                engine: spawn.generation,
                build: build.to_owned(),
                version: proto::ENGINE_INTERFACE.newest(),
            });
            let _ = self.reports.send((spawn.generation, engine.started()));
            self.engines.insert(spawn.generation, engine);
        }
        let started = !new.is_empty();
        self.started = spawns.len();
        started
    }

    pub(crate) fn deliver(&mut self) -> bool {
        let mut delivered = false;
        take_sent(&self.commands, &self.taken, &self.timeline);
        let taken = std::mem::take(&mut *service::lock(&self.taken));
        for (peer, command) in taken {
            delivered = true;
            let Some(engine) = self.engines.get_mut(&peer) else {
                continue;
            };
            for report in engine.command(command) {
                let _ = self.reports.send((peer, report));
            }
        }
        delivered
    }

    /// Runs `updater` until nothing changes: every engine's command delivered, every spawn
    /// started, and every request the nodes replied to, which they do from their own thread.
    pub(crate) fn run(&mut self, updater: &crate::updates::Updater, build: &str) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let seen = self.answered.count();
            let mut held_any = false;
            for (hold, _) in updater.hold_sanitizers() {
                updater.done(|now_ns| hold.done(now_ns));
                held_any = true;
            }
            updater.advance();
            let started = self.start_spawned(build);
            if !(self.deliver() || started || held_any) {
                if !updater.awaits_replies() || std::time::Instant::now() >= deadline {
                    return;
                }
                self.answered.wait_past(seen, deadline);
            }
        }
    }

    /// Advances `updater` until the nodes replied to every request it sent, which they do from
    /// their own thread, starting no engine and delivering no command.
    pub(crate) fn settle(&mut self, updater: &crate::updates::Updater) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let seen = self.answered.count();
            updater.advance();
            if !updater.awaits_replies() || std::time::Instant::now() >= deadline {
                return;
            }
            self.answered.wait_past(seen, deadline);
        }
    }

    pub(crate) fn engine(&mut self, generation: u64) -> &mut testkit::process::Engine {
        self.engines
            .get_mut(&generation)
            .expect("an engine of that generation")
    }

    pub(crate) fn received(&mut self, generation: u64) -> Vec<proto::process::command::Kind> {
        self.engine(generation).received().to_vec()
    }

    pub(crate) fn report(&self, generation: u64, report: proto::process::Report) {
        let _ = self.reports.send((generation, report));
    }

    pub(crate) fn greet(&self, generation: u64, build: &str) {
        let _ = self.greetings.send(crate::supervision::EngineHello {
            engine: generation,
            build: build.to_owned(),
            version: proto::ENGINE_INTERFACE.newest(),
        });
    }

    pub(crate) fn started(&self, host: &str, generation: u64) {
        let _ = self.controlled.send(crate::supervision::Start {
            host: host.to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation,
            pid: testkit::process::pid(generation),
            epoch: None,
        });
    }

    pub(crate) fn exit(&self, host: &str, generation: u64, status: &str) {
        self.fail(host, generation, status, "");
    }

    pub(crate) fn fail(&self, host: &str, generation: u64, status: &str, reason: &str) {
        let _ = self.exits.send(crate::supervision::Termination::stated(
            proto::process::Exit {
                host: host.to_owned(),
                group: crate::engine::control::ENGINE_GROUP.to_owned(),
                rank: 0,
                generation,
                status: status.to_owned(),
                reason: reason.to_owned(),
                retire_reason: proto::process::RetireReason::ProcessExited as i32,
            },
        ));
    }

    pub(crate) fn requests(&self) -> Vec<proto::process::request::Kind> {
        self.timeline()
            .into_iter()
            .filter_map(|seen| match seen {
                Seen::Request(kind) => Some(*kind),
                Seen::Command(..) => None,
            })
            .collect()
    }

    pub(crate) fn timeline(&self) -> Vec<Seen> {
        take_sent(&self.commands, &self.taken, &self.timeline);
        service::lock(&self.timeline).clone()
    }

    pub(crate) fn spawns(&self) -> Vec<proto::process::Spawn> {
        self.requests()
            .into_iter()
            .filter_map(|kind| match kind {
                proto::process::request::Kind::Spawn(spawn) => Some(spawn),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn claims(&self) -> Vec<proto::process::Claim> {
        self.requests()
            .into_iter()
            .filter_map(|kind| match kind {
                proto::process::request::Kind::Claim(claim) => Some(claim),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn publications(&self) -> Vec<proto::process::PublishEpochs> {
        self.requests()
            .into_iter()
            .filter_map(|kind| match kind {
                proto::process::request::Kind::PublishEpochs(publish) => Some(publish),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn give_ups(&self) -> Vec<proto::process::GiveUpEpochs> {
        self.requests()
            .into_iter()
            .filter_map(|kind| match kind {
                proto::process::request::Kind::GiveUpEpochs(give_up) => Some(give_up),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn stops(&self) -> Vec<Option<u64>> {
        self.requests()
            .into_iter()
            .filter_map(|kind| match kind {
                proto::process::request::Kind::Stop(stop) => Some(stop.generation),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn retentions(&self) -> Vec<proto::process::KeepWeights> {
        self.requests()
            .into_iter()
            .filter_map(|kind| match kind {
                proto::process::request::Kind::KeepWeights(keep) => Some(keep),
                _ => None,
            })
            .collect()
    }
}

/// An updater over fresh epoch records whose engines and nodes are fakes.
pub(crate) fn test_updater_with_epochs() -> (Arc<crate::updates::Updater>, Arc<crate::epoch::Epochs>)
{
    let epochs = Arc::new(crate::epoch::Epochs::default());
    let (_engines, link) = Engines::link(testkit::process::Refusals::default());
    let processes = crate::supervision::processes::Processes::new(
        Arc::clone(&epochs),
        "deployment".to_owned(),
        link,
        recorder(),
    );
    (
        Arc::new(crate::updates::Updater::new(Arc::clone(&epochs), processes)),
        epochs,
    )
}

/// A deployment name no other test of this process uses.
pub(crate) fn unique_deployment() -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("sim-{}-{next}", std::process::id())
}

/// A daemon's TCP link to an engine through a relay on this host, whose engine-to-daemon
/// direction a test can hold: the network delaying what the engine sends while the engine's
/// writes complete. The daemon-to-engine direction always passes.
pub(crate) struct DelayedLink {
    /// Whether the engine's bytes are held, and the relay's wake when that changes.
    held: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
}

impl DelayedLink {
    /// Opens a link over loopback: returns the daemon's end, the engine's end and the link's
    /// hold.
    pub(crate) fn open() -> (Connection, Connection, Self) {
        use std::net::{TcpListener, TcpStream};

        // Each end is one connection to the relay, which copies between its two sides.
        let pair = || {
            let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback listener");
            let end = TcpStream::connect(listener.local_addr().expect("its address"))
                .expect("a connection to the relay");
            let (side, _) = listener.accept().expect("the relay's side");
            (end, side)
        };
        let (daemon, daemon_side) = pair();
        let (engine, engine_side) = pair();

        let held = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let (to_engine, from_daemon) = (
            engine_side.try_clone().expect("the relay's engine side"),
            daemon_side.try_clone().expect("the relay's daemon side"),
        );
        std::thread::spawn(move || relay(from_daemon, to_engine, None));
        let gate = Arc::clone(&held);
        std::thread::spawn(move || relay(engine_side, daemon_side, Some(&gate)));

        let daemon = Connection::new(daemon).expect("the daemon's end");
        let engine = Connection::new(engine).expect("the engine's end");
        (daemon, engine, Self { held })
    }

    /// Holds every byte the engine sends from now on in the relay.
    pub(crate) fn hold(&self) {
        *service::lock(&self.held.0) = true;
    }

    /// Passes the bytes held, and every later one, on to the daemon.
    pub(crate) fn release(&self) {
        *service::lock(&self.held.0) = false;
        self.held.1.notify_all();
    }
}

/// Copies what `from` reads to `to` until either end closes, waiting before each write while
/// `gate` holds; closes `to`'s write side at the end, as the peer's close passes on.
fn relay(
    mut from: std::net::TcpStream,
    mut to: std::net::TcpStream,
    gate: Option<&(std::sync::Mutex<bool>, std::sync::Condvar)>,
) {
    use std::io::{Read as _, Write as _};

    let mut buffer = vec![0_u8; 64 << 10];
    loop {
        let read = match from.read(&mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(read) => read,
        };
        if let Some((held, changed)) = gate {
            let mut holding = service::lock(held);
            while *holding {
                holding = changed
                    .wait(holding)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        if to.write_all(&buffer[..read]).is_err() {
            break;
        }
    }
    let _ = to.shutdown(std::net::Shutdown::Write);
}
