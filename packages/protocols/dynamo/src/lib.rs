//! Dynamo's protocols as a package: the deployment as one Dynamo worker.
//!
//! - [`DynamoHandler`] serves Dynamo's TCP request plane: a frontend or router sends the
//!   worker's `generate` endpoint a frame of a control header and a token request, and the
//!   handler acknowledges it and computes the request ([`plane`], [`wire`]). Dynamo reads the
//!   response stream on a connection the worker dials back to the control header's
//!   `connection_info`, which a handler cannot open yet; the handler writes the stream on the
//!   request connection, where Dynamo's frontend does not read it.
//! - [`Worker`], a controller, registers the worker in Dynamo's discovery through etcd (a lease,
//!   its model card and its instance, renewed and revoked) and applies the decisions of Dynamo's
//!   planner to the deployment's replicas ([`worker`]).
//!
//! [`register`] registers the request plane alone. A deployment that registers itself in Dynamo
//! calls [`register_with`] in its `main` with its [`Settings`]: the etcd gateway it reaches
//! (an entry of its `server_config.egress`), the address frontends reach it at, and its page
//! size.
//!
//! Dynamo's event plane (each worker's KV events and loads, which KV-aware routers subscribe
//! to) is not published: its publishers listen for subscribers, which no package can.
//! [`wire`] states its messages.

pub mod etcd;
pub mod plane;
pub mod wire;
pub mod worker;

use evoserve::handler::{Handler, Output};
use evoserve::request::{Action, Generate, Prompt, Request, SamplingParams, TokenBound};
use serde_json::json;

pub use plane::{Incoming, decode_request_frame, encode_ack, encode_two_part, parse_two_part};
pub use worker::{Settings, Worker};

/// Extra field storing Dynamo control metadata across `Handler::accept` -> `Handler::respond`.
const CONTROL_EXTRA: &str = "dynamo.control";

/// Dynamo TCP request-plane [`Handler`].
pub struct DynamoHandler;

impl Handler for DynamoHandler {
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {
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
        let defaults = SamplingParams::default();
        let params = SamplingParams {
            max_tokens: stops
                .max_tokens
                .map_or(TokenBound::Room { cap: None }, TokenBound::Stated),
            min_tokens: stops.min_tokens.unwrap_or(0),
            ignore_eos: stops.ignore_eos.unwrap_or(false),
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
            ..defaults
        };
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
        let req = Request::generate(generate)
            .streamed()
            .with_extra(CONTROL_EXTRA, meta.to_string());
        Ok(Some((consumed, req)))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> evoserve::handler::Response {
        if let Some(Action::Reply(bytes)) = request.action() {
            return evoserve::handler::Response::finished(bytes.clone());
        }
        // First response on the request-plane socket acknowledges receipt (`0u32`).
        if outputs.is_empty() {
            return evoserve::handler::Response::more(plane::encode_ack(None));
        }
        let mut wire_bytes = Vec::new();
        let mut finished = false;
        for output in outputs {
            match output {
                Output::Tokens { ids, .. } => {
                    let frame = wire::output(json!({"token_ids": ids}));
                    if let Ok(encoded) = serde_json::to_vec(&frame) {
                        wire_bytes.extend_from_slice(&plane::encode_two_part(&[], &encoded));
                    }
                }
                Output::Finished { reason, usage, .. } => {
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
            evoserve::handler::Response::finished(wire_bytes)
        } else {
            evoserve::handler::Response::more(wire_bytes)
        }
    }
}

/// Registers the request plane's handler at `/dynamo`.
pub fn register() {
    evoserve::register::handler("/dynamo", DynamoHandler);
}

/// Registers the request plane and the deployment's Dynamo worker of `settings`, which keeps the
/// deployment registered in Dynamo's discovery and applies its planner's decisions.
pub fn register_with(settings: Settings) {
    register();
    evoserve::register::controller("dynamo.worker", Worker::new(settings));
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

        // Initial respond emits 4-byte zero ACK.
        let ack = DynamoHandler.respond(&req, &[]);
        assert!(!ack.finished);
        assert_eq!(ack.bytes, 0u32.to_be_bytes());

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
                    usage: evoserve::handler::Usage {
                        prompt_tokens: 3,
                        completion_tokens: 1,
                        cached_tokens: 0,
                    },
                },
                Output::Done(evoserve::handler::Usage {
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
}
