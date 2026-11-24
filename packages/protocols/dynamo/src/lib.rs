//! Dynamo protocol package: replaces `crates/daemon/src/sidecar/`.
//!
//! Splits Dynamo's three roles into standard EvoServe package interfaces that compile to
//! `wasm32-unknown-unknown` with zero `reqwest`, `zeromq`, or `tokio` dependency:
//! - [`DynamoHandler`] (`Handler`): TCP request-plane framing, acknowledgements, bootstrap rooms,
//!   and response-stream encoding;
//! - [`DynamoController`] (`Controller`): etcd v3 JSON discovery/planner client and minimal-churn
//!   prefill/decode role assignment;
//! - [`DynamoProbe`] (`Probe`): Dynamo `RouterEvent` (XXH3 block hashing) and `ActiveLoad`
//!   MessagePack + ZMTP 3.0 event encoding.

pub mod etcd;
pub mod plane;
pub mod roles;
pub mod wire;

use std::collections::BTreeMap;

use serde_json::{Value, json};
use evoserve::controller::Controller;
use evoserve::handler::{Handler, Output};
use evoserve::options::Options;
use evoserve::probe::{Function, Probe, Span};
use evoserve::request::{Action, Generate, Prompt, Request, SamplingParams, TokenBound};
use evoserve::time::Duration;

pub use plane::{Incoming, decode_request_frame, encode_ack, encode_two_part, parse_two_part};
pub use roles::{Role, assign};
pub use wire::{
    BLOCK_SEED, Block, Card, Control, Envelope, Kind, KvData, KvEvent, Load, Removed, RouterEvent,
    Stored, frames, tokens_hash,
};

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
        let defaults = SamplingParams::default();
        let params = SamplingParams {
            max_tokens: stops
                .max_tokens
                .map_or(TokenBound::Room { cap: None }, TokenBound::Stated),
            min_tokens: stops.min_tokens.unwrap_or(0),
            ignore_eos: stops.ignore_eos.unwrap_or(false),
            temperature: sampling.temperature.unwrap_or(defaults.temperature),
            top_p: sampling.top_p.unwrap_or(defaults.top_p),
            // Dynamo's -1, as vLLM's, keeps every candidate.
            top_k: sampling
                .top_k
                .map_or(0, |count| u32::try_from(count).unwrap_or(0)),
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

/// Dynamo planner role-assignment [`Controller`].
pub struct DynamoController {
    period: Duration,
    roles: BTreeMap<u32, Role>,
    last_decision: Option<i64>,
}

impl DynamoController {
    /// Creates a planner controller reconciling every `period_secs` seconds.
    pub fn new(period_secs: u64) -> Self {
        Self {
            period: Duration::from_secs(period_secs.max(1)),
            roles: BTreeMap::new(),
            last_decision: None,
        }
    }

    /// Applies a planner decision `(decision_id, prefill_workers, decode_workers)` over `replicas`.
    pub fn apply_decision(
        &mut self,
        replicas: &[u32],
        decision_id: i64,
        prefill: i64,
        decode: i64,
    ) -> Option<BTreeMap<u32, Role>> {
        if decision_id < 0 || self.last_decision == Some(decision_id) {
            return None;
        }
        self.last_decision = Some(decision_id);
        let current: BTreeMap<u32, Role> = replicas
            .iter()
            .map(|&n| (n, self.roles.get(&n).copied().unwrap_or(Role::Mixed)))
            .collect();
        let next = roles::assign(&current, prefill, decode);
        self.roles.clone_from(&next);
        Some(next)
    }

    /// Returns the currently assigned roles.
    pub fn roles(&self) -> &BTreeMap<u32, Role> {
        &self.roles
    }
}

impl Controller for DynamoController {
    fn period(&self) -> Duration {
        self.period
    }

    fn tune(&mut self, _options: &Options) -> Option<Options> {
        // Role reconciliation updates discovery via etcd over dialed connections; no static
        // serving option mutation is required on idle ticks.
        None
    }
}

/// Dynamo KV event & active-load [`Probe`].
pub struct DynamoProbe {
    worker_id: u64,
    publisher_id: u64,
    sequence: u64,
    event_id: u64,
}

impl DynamoProbe {
    /// Creates a new Dynamo event probe for `worker_id`.
    pub fn new(worker_id: u64, publisher_id: u64) -> Self {
        Self {
            worker_id,
            publisher_id,
            sequence: 0,
            event_id: 0,
        }
    }

    /// Encodes a batch of [`RouterEvent`]s as Dynamo's 4-frame MessagePack envelope wrapped in
    /// ZMTP 3.0 wire bytes.
    pub fn encode_kv_events(
        &mut self,
        published_at_ms: u64,
        events: &[RouterEvent],
    ) -> Result<Vec<u8>, String> {
        let payload = rmp_serde::to_vec_named(events).map_err(|e| e.to_string())?;
        let env = Envelope {
            publisher_id: self.publisher_id,
            sequence: self.sequence,
            published_at: published_at_ms,
            topic: wire::KV_EVENTS,
            payload,
        };
        self.sequence = self.sequence.saturating_add(1);
        let parts = wire::frames(&env).map_err(|e| e.to_string())?;
        Ok(kv_events::zmtp::encode_multipart(&parts))
    }

    /// Encodes active worker loads into Dynamo's `kv_metrics` ZMTP 3.0 wire bytes.
    pub fn encode_loads(
        &mut self,
        published_at_ms: u64,
        loads: &[Load],
    ) -> Result<Vec<u8>, String> {
        let payload = serde_json::to_vec(loads).map_err(|e| e.to_string())?;
        let env = Envelope {
            publisher_id: self.publisher_id,
            sequence: self.sequence,
            published_at: published_at_ms,
            topic: wire::KV_METRICS,
            payload,
        };
        self.sequence = self.sequence.saturating_add(1);
        let parts = wire::frames(&env).map_err(|e| e.to_string())?;
        Ok(kv_events::zmtp::encode_multipart(&parts))
    }

    /// Allocates the next monotonic Dynamo event identifier.
    pub fn next_event_id(&mut self) -> u64 {
        let id = self.event_id;
        self.event_id = self.event_id.saturating_add(1);
        id
    }

    /// Worker identifier advertised in emitted events.
    pub fn worker_id(&self) -> u64 {
        self.worker_id
    }
}

impl Probe for DynamoProbe {
    fn enabled(&self, function: &Function) -> bool {
        function.is("kv.block_event")
    }

    fn on_close(&mut self, span: &Span) {
        let record = span.record();
        if !record.is_empty()
            && let Ok(val) = serde_json::from_slice::<Value>(&record)
            && val.get("op").and_then(Value::as_str) == Some("flush")
        {
            let _ = self.next_event_id();
            evoserve::counter!("dynamo_kv_events_flushed_total").increment(1);
        }
    }
}

/// Computes a BLAKE3 hex checksum of a model-card file payload.
pub fn file_checksum(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// Registers the Dynamo `Handler`, `Controller`, and `Probe`.
pub fn register() {
    evoserve::register::handler("/dynamo", DynamoHandler);
    evoserve::register::controller("dynamo.planner", DynamoController::new(5));
    evoserve::register::probe("dynamo.events", DynamoProbe::new(0, 1));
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
        assert!(out.bytes.windows(b"sentinel".len()).any(|w| w == b"sentinel"));
    }

    #[test]
    fn dynamo_controller_and_probe_round_trip() {
        let mut ctrl = DynamoController::new(5);
        let assigned = ctrl.apply_decision(&[0, 1, 2, 3], 1, 1, 2).unwrap();
        assert_eq!(assigned[&0], Role::Prefill);
        assert_eq!(assigned[&1], Role::Decode);
        assert_eq!(assigned[&2], Role::Decode);
        assert_eq!(assigned[&3], Role::Mixed);
        // Duplicate decision id is ignored.
        assert!(ctrl.apply_decision(&[0, 1, 2, 3], 1, 2, 2).is_none());

        let mut probe = DynamoProbe::new(7, 99);
        let zmtp_bytes = probe
            .encode_kv_events(
                1234,
                &[RouterEvent {
                    worker_id: 7,
                    storage_tier: "device",
                    residency_domain: "worker",
                    event: KvEvent {
                        event_id: 0,
                        data: KvData::Cleared,
                        dp_rank: 0,
                    },
                }],
            )
            .unwrap();
        let frames = kv_events::zmtp::decode_multipart(&zmtp_bytes).unwrap();
        assert_eq!(frames.len(), 4);
        assert_eq!(frames[0], b"kv-events");
        assert_eq!(file_checksum(b"abc").len(), 64);
    }
}
