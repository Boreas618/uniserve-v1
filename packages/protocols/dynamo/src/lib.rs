//! Dynamo's protocols as a package: the deployment as one Dynamo worker.
//!
//! - [`DynamoHandler`] serves Dynamo's TCP request plane and its TCP response plane: a frontend
//!   or router sends the worker's `generate` endpoint a frame of a control header and a token
//!   request on a connection it keeps for many frames, and reads one acknowledgement per frame
//!   there. The response stream goes over a connection the worker dials back to the frontend's
//!   response server, which the control header's `connection_info` names: the handler asks the
//!   base to deliver the response there (`Request::reply_to`), opened by Dynamo's handshake and
//!   prologue, then each output, `complete_final` and the sentinel ([`plane`], [`wire`]). The
//!   frontend cancels a stream by sending `stop` or `kill` on that connection, which the base
//!   takes as the request's cancellation: the peer of a reply-to connection speaking.
//! - [`Worker`], a controller, registers the worker in Dynamo's discovery through etcd (a lease,
//!   its model card and its instance, renewed and revoked) and applies the decisions of Dynamo's
//!   planner to the deployment's replicas ([`worker`]).
//!
//! [`register`] registers the request plane alone. A deployment that registers itself in Dynamo
//! calls [`register_with`] in its `main` with its [`Settings`]: the etcd gateway it reaches
//! (an entry of its `server_config.egress`), the address frontends reach it at, and its page
//! size.
//!
//! A worker whose [`Settings::events`] states a port publishes on Dynamo's event plane: each
//! data-parallel rank's KV events and load, which Dynamo's KV-aware router subscribes to
//! ([`events`]).

pub mod etcd;
pub mod events;
pub mod plane;
pub mod wire;
pub mod worker;

use hlse::handler::{AuthScope, Declaration, ErrorFormat, Framing, Handler, Output};
use hlse::request::{Action, Generate, Prompt, ReplyTo, Request, SamplingParams, TokenBound};
use serde::{Deserialize, Serialize};
use serde_json::json;

pub use plane::{Incoming, decode_request_frame, encode_ack, encode_two_part, parse_two_part};
pub use worker::{Settings, Worker};

/// Extra field storing Dynamo control metadata across `Handler::accept` -> `Handler::respond`.
const CONTROL_EXTRA: &str = "dynamo.control";

/// Protocol state persisted across steps on a Dynamo request.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DynamoState {
    acknowledged: bool,
    prompt_tokens: u32,
    generated_tokens: u32,
    min_tokens: u32,
    stop_token_ids: Vec<u32>,
    eos_token_ids: Vec<u32>,
    ignore_eos: bool,
}

/// Dynamo TCP request-plane [`Handler`].
pub struct DynamoHandler;

impl Handler for DynamoHandler {
    fn declare(&self) -> Declaration {
        Declaration {
            framing: Framing::BinaryLengthPrefixed {
                path_marker: "dynamo".to_owned(),
                max_path_len: 512,
                auth_header: "authorization".to_owned(),
            },
            auth: AuthScope::ApiKey,
            error_format: ErrorFormat::BinaryPrefixed {
                prefix: "Server unavailable: ".to_owned(),
            },
            ..Declaration::default()
        }
    }

    fn accept(&self, bytes: &[u8]) -> hlse::Result<Option<(usize, Request)>> {
        let Some((consumed, frame)) = plane::decode_request_frame(bytes)? else {
            return Ok(None);
        };
        let (header, body) = match plane::parse_two_part(&frame.payload) {
            Ok(parts) => parts,
            Err(error) => {
                return Ok(Some((
                    consumed,
                    Request::reply(plane::encode_ack(Some(&error))),
                )));
            }
        };
        let control: wire::Control = match serde_json::from_slice(header) {
            Ok(control) => control,
            Err(error) => {
                return Ok(Some((
                    consumed,
                    Request::reply(plane::encode_ack(Some(&format!(
                        "invalid control header: {error}"
                    )))),
                )));
            }
        };
        if control
            .payload_codec
            .as_deref()
            .is_some_and(|codec| codec != "json")
        {
            return Ok(Some((
                consumed,
                Request::reply(plane::encode_ack(Some(
                    "the worker reads JSON requests, as its instance states",
                ))),
            )));
        }
        let req_doc: wire::Request = match serde_json::from_slice(body) {
            Ok(req) => req,
            Err(error) => {
                return Ok(Some((
                    consumed,
                    Request::reply(plane::encode_ack(Some(&format!(
                        "invalid Dynamo request body: {error}"
                    )))),
                )));
            }
        };

        // A Dynamo token request is a generation of its token identifiers, with its stop
        // conditions and sampling options as the base's sampling parameters; the control block
        // stays with it so `respond` can frame the Dynamo response stream. An unstated bound
        // takes the room the context leaves.
        let stops = &req_doc.stop_conditions;
        let sampling = &req_doc.sampling_options;
        // Dynamo's `top_k`, as vLLM's: -1 keeps every candidate, and a count below it is refused.
        let top_k = match SamplingParams::top_k_of(sampling.top_k) {
            Ok(top_k) => top_k,
            Err(message) => {
                return Ok(Some((
                    consumed,
                    Request::reply(plane::encode_ack(Some(&message))),
                )));
            }
        };
        let ignore_eos = stops.ignore_eos.unwrap_or(false);
        let min_tokens = stops.min_tokens.unwrap_or(0);
        let explicit_stops = stops.stop_token_ids.clone().unwrap_or_default();
        let eos_ids = req_doc.eos_token_ids.clone();
        // Forward both explicit `stop_token_ids` and (unless `ignore_eos`) `eos_token_ids` to the
        // engine's native stop set so generation terminates immediately at the exact token.
        let mut combined_stops = explicit_stops.clone();
        if !ignore_eos {
            combined_stops.extend_from_slice(&eos_ids);
        }
        combined_stops.sort_unstable();
        combined_stops.dedup();

        let defaults = SamplingParams::default();
        let params = SamplingParams {
            max_tokens: stops
                .max_tokens
                .map_or(TokenBound::Remaining { cap: None }, TokenBound::Stated),
            min_tokens,
            ignore_eos,
            temperature: sampling.temperature.unwrap_or(defaults.temperature),
            top_p: sampling.top_p.unwrap_or(defaults.top_p),
            top_k,
            min_p: sampling.min_p.unwrap_or(defaults.min_p),
            // A seed is an integer of 64 bits, its sign reinterpreted.
            seed: sampling.seed.map(|seed| seed as u64),
            presence_penalty: sampling
                .presence_penalty
                .unwrap_or(defaults.presence_penalty),
            frequency_penalty: sampling
                .frequency_penalty
                .unwrap_or(defaults.frequency_penalty),
            repetition_penalty: sampling
                .repetition_penalty
                .unwrap_or(defaults.repetition_penalty),
            stop_token_ids: combined_stops,
            ..defaults
        };
        // The response goes over the connection the worker dials back to the frontend's response
        // server, opened by the handshake that names the stream and the prologue.
        let reply_to = match control.connection_info.response_stream() {
            Ok(stream) => ReplyTo {
                address: stream.address.clone(),
                preamble: plane::response_preamble(&stream.subject),
            },
            Err(message) => {
                return Ok(Some((
                    consumed,
                    Request::reply(plane::encode_ack(Some(&message))),
                )));
            }
        };
        let prompt_tokens = u32::try_from(req_doc.token_ids.len()).unwrap_or(u32::MAX);
        let generate = Generate::new(vec![Prompt::Tokens(req_doc.token_ids.clone())], params);
        let meta = json!({
            "path": frame.path,
            "control_id": control.id,
            "room": wire::room(&req_doc),
            "connection_info": {
                "transport": control.connection_info.transport,
                "info": control.connection_info.info,
            }
        });
        let init_state = DynamoState {
            acknowledged: false,
            prompt_tokens,
            generated_tokens: 0,
            min_tokens,
            stop_token_ids: explicit_stops,
            eos_token_ids: eos_ids,
            ignore_eos,
        };
        let mut req = Request::generate(generate)
            .streamed()
            .reply_to(reply_to)
            .with_extra(CONTROL_EXTRA, meta.to_string());
        if let Ok(encoded) = hlse::abi::encode(&init_state) {
            req.keep(encoded);
        }
        Ok(Some((consumed, req)))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> hlse::handler::Response {
        if let Some(Action::Reply(bytes)) = request.action() {
            return hlse::handler::Response::finished(bytes.clone());
        }
        let mut state: DynamoState = hlse::abi::decode(request.state()).unwrap_or_default();
        // The first response, on the request-plane connection, acknowledges the frame (`0u32`);
        // every later one goes to the response stream.
        if outputs.is_empty() {
            state.acknowledged = true;
            let kept = hlse::abi::encode(&state).unwrap_or_default();
            return hlse::handler::Response::more(plane::encode_ack(None)).keeping(kept);
        }
        // A request the base refused before computing it is answered once, on the request-plane
        // connection, before any acknowledgement: the frame is refused there.
        if !state.acknowledged {
            let message = outputs
                .iter()
                .find_map(|output| match output {
                    Output::Failed(failure) => Some(failure.message.as_str()),
                    _ => None,
                })
                .unwrap_or("the request was refused");
            return hlse::handler::Response::finished(plane::encode_ack(Some(message)));
        }
        let mut wire_bytes = Vec::new();
        let mut finished = false;
        for output in outputs {
            match output {
                Output::Prompt { prompt_tokens, .. } => {
                    state.prompt_tokens = *prompt_tokens;
                }
                Output::Tokens { ids, .. } => {
                    if finished {
                        continue;
                    }
                    // Enforce `stop_token_ids` and `eos_token_ids` above `min_tokens`, truncating
                    // out-of-bounds post-stop tokens and finishing immediately.
                    let mut emit_ids = Vec::with_capacity(ids.len());
                    let mut stop_reason: Option<&'static str> = None;
                    for &id in ids {
                        state.generated_tokens = state.generated_tokens.saturating_add(1);
                        if state.generated_tokens > state.min_tokens {
                            if state.stop_token_ids.contains(&id) {
                                stop_reason = Some("stop");
                                break;
                            }
                            if !state.ignore_eos && state.eos_token_ids.contains(&id) {
                                stop_reason = Some("eos");
                                break;
                            }
                        }
                        emit_ids.push(id);
                    }
                    if !emit_ids.is_empty() {
                        let frame = wire::output(json!({"token_ids": emit_ids}));
                        if let Ok(encoded) = serde_json::to_vec(&frame) {
                            wire_bytes.extend_from_slice(&plane::encode_two_part(&[], &encoded));
                        }
                    }
                    if let Some(reason) = stop_reason {
                        let frame = wire::output(json!({
                            "token_ids": [],
                            "finish_reason": reason,
                            "completion_usage": {
                                "prompt_tokens": state.prompt_tokens,
                                "completion_tokens": state.generated_tokens,
                                "total_tokens": state.prompt_tokens.saturating_add(state.generated_tokens),
                            }
                        }));
                        if let Ok(encoded) = serde_json::to_vec(&frame) {
                            wire_bytes.extend_from_slice(&plane::encode_two_part(&[], &encoded));
                        }
                        finished = true;
                    }
                }
                Output::Finished { reason, usage, .. } => {
                    if finished {
                        continue;
                    }
                    let frame = wire::output(json!({
                        "token_ids": [],
                        "finish_reason": reason,
                        "completion_usage": {
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                            "total_tokens": usage.prompt_tokens.saturating_add(usage.completion_tokens),
                        }
                    }));
                    if let Ok(encoded) = serde_json::to_vec(&frame) {
                        wire_bytes.extend_from_slice(&plane::encode_two_part(&[], &encoded));
                    }
                }
                // The request ended: every choice finished.
                Output::Done(_) => finished = true,
                Output::Failed(failure) => {
                    let frame = wire::error(&failure.message);
                    if let Ok(encoded) = serde_json::to_vec(&frame) {
                        wire_bytes.extend_from_slice(&plane::encode_two_part(&[], &encoded));
                    }
                    finished = true;
                }
                _ => {}
            }
        }
        if finished {
            if let Ok(done) = serde_json::to_vec(&wire::complete()) {
                wire_bytes.extend_from_slice(&plane::encode_two_part(&[], &done));
            }
            if let Ok(sentinel) = serde_json::to_vec(&json!("sentinel")) {
                wire_bytes.extend_from_slice(&plane::encode_two_part(&sentinel, &[]));
            }
        }
        if finished {
            hlse::handler::Response::finished(wire_bytes)
        } else {
            let kept = hlse::abi::encode(&state).unwrap_or_default();
            hlse::handler::Response::more(wire_bytes).keeping(kept)
        }
    }
}

/// Registers the request plane's handler at `/dynamo`.
pub fn register() {
    hlse::register::protocol::handler("/dynamo", DynamoHandler);
}

/// Registers the request plane and the deployment's Dynamo worker of `settings`, which keeps the
/// deployment registered in Dynamo's discovery and applies its planner's decisions, and, when
/// the settings state a port for it, the worker's event plane.
pub fn register_with(settings: Settings) {
    register();
    if settings.events.is_some() {
        hlse::register::protocol::probe("dynamo.events", events::EventPlane::new(settings.clone()));
    }
    hlse::register::policy::controller(worker::CONTROLLER, Worker::new(settings));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamo_handler_accepts_fragmented_request_plane_frame_and_responds() {
        let control = json!({
            "id": "ctx-1",
            "payload_codec": "json",
            "connection_info": {
                "transport": "tcp_server",
                "info": "{\"address\":\"127.0.0.1:9000\",\"subject\":\"s\",\"context\":\"ctx-1\",\"stream_type\":\"response\"}"
            }
        });
        let req_body = json!({
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 8}
        });
        let two_part = plane::encode_two_part(
            &serde_json::to_vec(&control).unwrap(),
            &serde_json::to_vec(&req_body).unwrap(),
        );
        let wire = plane::encode_request_frame("1/dynamo/backend/generate", b"{}", &two_part);

        // Partial frame returns Ok(None).
        assert!(
            DynamoHandler
                .accept(&wire[..wire.len() - 3])
                .unwrap()
                .is_none()
        );

        // Complete frame returns consumed length and a completion of its token identifiers.
        let (consumed, req) = DynamoHandler.accept(&wire).unwrap().unwrap();
        assert_eq!(consumed, wire.len());
        assert!(req.is_streamed());
        let Some(Action::Generate(generate)) = req.action() else {
            panic!("expected Action::Generate");
        };
        assert_eq!(generate.prompts, vec![Prompt::Tokens(vec![1, 2, 3])]);
        assert_eq!(generate.params.max_tokens, TokenBound::Stated(8));

        // The response goes to the frontend's response server the control header names, opened
        // by the call-home handshake for its subject and the prologue.
        let reply_to = req.replies_to().expect("a response delivered elsewhere");
        assert_eq!(reply_to.address, "127.0.0.1:9000");
        let (handshake, rest) = two_parts(&reply_to.preamble);
        assert_eq!(
            handshake,
            json!({"subject": "s", "stream_type": "response"})
        );
        let (prologue, rest) = two_parts(rest);
        assert_eq!(prologue, json!({"error": null}));
        assert!(rest.is_empty());

        // The first response acknowledges the frame on its connection (4 zero bytes).
        let ack = DynamoHandler.respond(&req, &[]);
        assert!(!ack.finished);
        assert_eq!(ack.bytes, 0u32.to_be_bytes());
        let mut req = req;
        req.keep(ack.state);

        // Token + Finished respond emits two-part frames ending in sentinel.
        let out = DynamoHandler.respond(
            &req,
            &[
                Output::Tokens {
                    ids: vec![42],
                    logprobs: None,
                    reasoning: false,
                    offset: 0,
                },
                Output::Finished {
                    reason: "stop".to_owned(),
                    stop: None,
                    tool_calls: 0,
                    usage: hlse::handler::Usage {
                        prompt_tokens: 3,
                        completion_tokens: 1,
                        cached_tokens: 0,
                    },
                },
                Output::Done(hlse::handler::Usage {
                    prompt_tokens: 3,
                    completion_tokens: 1,
                    cached_tokens: 0,
                }),
            ],
        );
        assert!(out.finished);
        assert!(
            out.bytes
                .windows(b"sentinel".len())
                .any(|w| w == b"sentinel")
        );
    }

    /// The JSON header of the header-only two-part message at the front of `bytes`, and the
    /// bytes after it.
    fn two_parts(bytes: &[u8]) -> (serde_json::Value, &[u8]) {
        let length = |at: usize| {
            usize::try_from(u64::from_be_bytes(bytes[at..at + 8].try_into().unwrap())).unwrap()
        };
        let (header, body) = (length(0), length(8));
        assert_eq!(body, 0);
        let header_bytes = &bytes[24..24 + header];
        (
            serde_json::from_slice(header_bytes).unwrap(),
            &bytes[24 + header..],
        )
    }

    /// A frame of a generation of `[1]` whose control header names `connection_info`.
    fn frame(connection_info: serde_json::Value) -> Vec<u8> {
        let control = json!({"id": "ctx", "connection_info": connection_info});
        let body = json!({"token_ids": [1]});
        let two_part = plane::encode_two_part(
            &serde_json::to_vec(&control).unwrap(),
            &serde_json::to_vec(&body).unwrap(),
        );
        plane::encode_request_frame("1/dynamo/backend/generate", b"{}", &two_part)
    }

    #[test]
    fn a_request_refused_before_its_acknowledgement_refuses_the_frame() {
        let info = json!({"address": "127.0.0.1:9000", "subject": "s", "context": "ctx",
                          "stream_type": "response"});
        let wire = frame(json!({"transport": "tcp_server", "info": info.to_string()}));
        let (_, request) = DynamoHandler.accept(&wire).unwrap().unwrap();

        let refused = DynamoHandler.respond(
            &request,
            &[Output::Failed(hlse::handler::Failure {
                status: 400,
                code: "invalid_request".to_owned(),
                message: "the prompt exceeds the context".to_owned(),
                param: None,
            })],
        );
        assert!(refused.finished);
        assert_eq!(
            refused.bytes,
            plane::encode_ack(Some("the prompt exceeds the context"))
        );
    }

    #[test]
    fn a_response_plane_other_than_tcp_is_refused_in_the_acknowledgement() {
        let wire = frame(json!({"transport": "quic", "info": "{}"}));
        let (_, request) = DynamoHandler.accept(&wire).unwrap().unwrap();
        let Some(Action::Reply(ack)) = request.action() else {
            panic!("expected the refusal as the acknowledgement");
        };
        assert_eq!(
            ack,
            &plane::encode_ack(Some(
                "the worker answers on the `tcp_server` response plane, not `quic`"
            ))
        );
    }

    #[test]
    fn a_top_k_below_minus_one_is_refused_in_the_acknowledgement() {
        let control = json!({
            "id": "ctx-2",
            "connection_info": {"transport": "tcp_server", "info": "{}"}
        });
        let body = json!({"token_ids": [1], "sampling_options": {"top_k": -2}});
        let two_part = plane::encode_two_part(
            &serde_json::to_vec(&control).unwrap(),
            &serde_json::to_vec(&body).unwrap(),
        );
        let wire = plane::encode_request_frame("1/dynamo/backend/generate", b"{}", &two_part);

        let (_, request) = DynamoHandler.accept(&wire).unwrap().unwrap();
        let Some(Action::Reply(ack)) = request.action() else {
            panic!("expected the refusal as the acknowledgement");
        };
        assert_eq!(
            ack,
            &plane::encode_ack(Some("top_k must be -1 (disable), or at least 1, got -2."))
        );
    }

    #[test]
    fn dynamo_forwards_and_enforces_stop_token_ids_and_eos_token_ids() {
        let control = json!({
            "id": "ctx-stop",
            "payload_codec": "json",
            "connection_info": {
                "transport": "tcp_server",
                "info": "{\"address\":\"127.0.0.1:9000\",\"subject\":\"s\",\"context\":\"ctx-stop\",\"stream_type\":\"response\"}"
            }
        });
        let body = json!({
            "token_ids": [1, 2],
            "eos_token_ids": [99],
            "stop_conditions": {
                "max_tokens": 16,
                "min_tokens": 1,
                "stop_token_ids": [55]
            }
        });
        let two_part = plane::encode_two_part(
            &serde_json::to_vec(&control).unwrap(),
            &serde_json::to_vec(&body).unwrap(),
        );
        let wire = plane::encode_request_frame("1/dynamo/backend/generate", b"{}", &two_part);

        let (_, mut req) = DynamoHandler.accept(&wire).unwrap().unwrap();
        let Some(Action::Generate(generate)) = req.action() else {
            panic!("expected Generate");
        };
        assert_eq!(generate.params.stop_token_ids, vec![55, 99]);

        let ack = DynamoHandler.respond(&req, &[]);
        req.keep(ack.state);

        // Multi-token step `[55, 77, 55, 88]`: token 0 (`55`) is at generated=1 <= min_tokens=1
        // so allowed; token 1 (`77`) allowed; token 2 (`55`) triggers stop -> `88` dropped and
        // stream finishes immediately!
        let out = DynamoHandler.respond(
            &req,
            &[Output::Tokens {
                ids: vec![55, 77, 55, 88],
                logprobs: None,
                reasoning: false,
                offset: 0,
            }],
        );
        assert!(out.finished, "must stop immediately on stop_token_ids");
        let text = String::from_utf8_lossy(&out.bytes);
        assert!(text.contains("[55,77]"), "pre-stop tokens kept: {text}");
        assert!(
            !text.contains("88"),
            "post-stop token must not leak: {text}"
        );
        assert!(text.contains("\"finish_reason\":\"stop\""), "{text}");
    }
}
