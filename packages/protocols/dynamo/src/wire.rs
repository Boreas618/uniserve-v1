//! What a worker writes and reads on Dynamo's planes, as Dynamo's own types state them
//! (`lib/runtime` and `lib/llm` of `ai-dynamo/dynamo`): its discovery records
//! (`DiscoveryInstance::{Endpoint, Model}`, `ModelDeploymentCard`), the request a frontend sends
//! and the stream a worker answers, the keys of the planner's virtual connector, and the
//! messages of the event plane (KV events, loads), XXH3 block hashing and MessagePack frames.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use xxhash_rust::xxh3::xxh3_64_with_seed;

pub const BLOCK_SEED: u64 = 1337;
pub const KV_EVENTS: &str = "kv-events";
pub const KV_METRICS: &str = "kv_metrics";
pub const ENDPOINT: &str = "generate";
pub const DECODE: &str = "backend";
pub const PREFILL: &str = "prefill";
pub const PREFILL_WORKERS: &str = "num_prefill_workers";
pub const DECODE_WORKERS: &str = "num_decode_workers";
pub const DECISION: &str = "decision_id";
pub const SCALED: &str = "scaled_decision_id";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Prefill,
    Decode,
    Aggregated,
}

impl Kind {
    pub fn component(self) -> &'static str {
        match self {
            Self::Prefill => PREFILL,
            Self::Decode | Self::Aggregated => DECODE,
        }
    }

    pub fn worker_type(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Aggregated => "aggregated",
        }
    }
}

fn escape(field: &str) -> String {
    field.replace('%', "%25").replace('/', "%2F")
}

pub fn endpoint_path(instance: u64, namespace: &str, component: &str) -> String {
    format!(
        "{instance:x}/{}/{}/{}",
        escape(namespace),
        escape(component),
        escape(ENDPOINT)
    )
}

pub fn instance_key(namespace: &str, component: &str, instance: u64) -> String {
    format!("v1/instances/{namespace}/{component}/{ENDPOINT}/{instance:x}")
}

pub fn card_key(namespace: &str, component: &str, instance: u64) -> String {
    format!("v1/mdc/{namespace}/{component}/{ENDPOINT}/{instance:x}")
}

/// A segment of an event record's key: ASCII letters, digits, `-` and `_` as they are, every
/// other byte `%XX` (Dynamo's `encode_event_segment`).
fn event_segment(segment: &str) -> String {
    segment
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_' {
                char::from(byte).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect()
}

/// The prefix of the event-plane records of `bucket` (`v1/event_channels`, `v1/event_sources`)
/// at the `generate` endpoint of `component`, of every topic.
pub fn event_prefix(bucket: &str, namespace: &str, component: &str) -> String {
    format!(
        "{bucket}/namespace/{}/component/{}/endpoint/{}/topic/",
        event_segment(namespace),
        event_segment(component),
        event_segment(ENDPOINT),
    )
}

/// The key of the event-plane record of `bucket` of the publisher `publisher` of `topic` at the
/// `generate` endpoint of `component`.
pub fn event_key(
    bucket: &str,
    namespace: &str,
    component: &str,
    topic: &str,
    publisher: u64,
) -> String {
    format!(
        "{}{}/{publisher:x}",
        event_prefix(bucket, namespace, component),
        event_segment(topic),
    )
}

/// The `generate` endpoint of `component`, as a record's scope names it.
fn endpoint_id(namespace: &str, component: &str) -> Value {
    json!({"namespace": namespace, "component": component, "name": ENDPOINT})
}

/// The record of the channel publisher `publisher` publishes `topic` on: its ZMQ PUB socket at
/// `endpoint` (`tcp://<host>:<port>`).
pub fn event_channel(
    namespace: &str,
    component: &str,
    topic: &str,
    publisher: u64,
    endpoint: &str,
) -> Value {
    json!({
        "type": "EventChannel",
        "scope": {"kind": "endpoint", "endpoint": endpoint_id(namespace, component)},
        "topic": topic,
        "instance_id": publisher,
        "transport": {"kind": "Zmq", "config": {"endpoint": endpoint}},
    })
}

/// The record naming publisher `publisher` of [`KV_EVENTS`] the source of the KV state of rank
/// `rank` of worker `worker`, with no recovery endpoint.
pub fn event_source(
    namespace: &str,
    component: &str,
    publisher: u64,
    worker: u64,
    rank: u32,
) -> Value {
    json!({
        "type": "EventSource",
        "scope": {"kind": "endpoint", "endpoint": endpoint_id(namespace, component)},
        "topic": KV_EVENTS,
        "publisher_id": publisher,
        "metadata": {
            "kv_state_endpoint": endpoint_id(namespace, component),
            "worker": {"worker_id": worker, "dp_rank": rank},
            "publisher_id": publisher,
        },
    })
}

pub fn planner_prefix(namespace: &str) -> String {
    format!("v1/{namespace}/planner/")
}

pub fn instance(namespace: &str, component: &str, instance: u64, address: &str) -> Value {
    json!({
        "type": "Endpoint",
        "component": component,
        "endpoint": ENDPOINT,
        "namespace": namespace,
        "instance_id": instance,
        "transport": {"tcp": format!("{address}/{}", endpoint_path(instance, namespace, component))},
        "device_type": "cuda",
        "request_plane_codec": "json",
    })
}

pub struct Card<'a> {
    pub namespace: &'a str,
    pub instance: u64,
    pub kind: Kind,
    pub model: &'a str,
    pub source: &'a str,
    pub context_length: u32,
    pub block_size: u32,
    pub total_blocks: Option<u64>,
    pub max_num_seqs: Option<u64>,
    pub max_num_batched_tokens: Option<u64>,
    pub ranks: u32,
    pub bootstrap: Option<(&'a str, u16)>,
    pub files: serde_json::Map<String, Value>,
    /// Whether the worker publishes its ranks' KV events on Dynamo's event plane.
    pub events: bool,
}

impl Card<'_> {
    pub fn record(&self) -> Value {
        let (model_type, needs) = match self.kind {
            Kind::Prefill => ("Prefill", json!([["decode"]])),
            Kind::Decode => ("Chat | Completions", json!([["prefill"]])),
            Kind::Aggregated => ("Chat | Completions", json!([])),
        };
        let mut runtime = json!({
            "context_length": self.context_length,
            "total_kv_blocks": self.total_blocks,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "data_parallel_start_rank": 0,
            "data_parallel_size": self.ranks,
            // The worker serves no `worker_kv_query` endpoint for a router to recover its
            // index from: Dynamo reads an unstated flag as one it does.
            "enable_local_indexer": false,
            // Explicitly declare KV event publishing status (never omit false or claim true
            // unless both the Dynamo event plane and deployment `kv_events_config.endpoint` are on).
            "kv_event_publishing_enabled": self.events,
        });
        if let Some((host, port)) = self.bootstrap {
            runtime["disaggregated_endpoint"] =
                json!({"bootstrap_host": host, "bootstrap_port": port});
        }
        let slug: String = self
            .model
            .to_lowercase()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let mut card = json!({
            "display_name": self.model,
            "slug": slug,
            "source_path": self.source,
            "context_length": self.context_length,
            "kv_cache_block_size": self.block_size,
            "migration_limit": 0,
            "model_type": model_type,
            "model_input": "Tokens",
            "worker_type": self.kind.worker_type(),
            "needs": needs,
            "runtime_config": runtime,
        });
        for (field, file) in &self.files {
            card[field] = file.clone();
        }
        json!({
            "type": "Model",
            "namespace": self.namespace,
            "component": self.kind.component(),
            "endpoint": ENDPOINT,
            "instance_id": self.instance,
            "card_json": card,
        })
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Control {
    pub id: String,
    #[serde(default)]
    pub payload_codec: Option<String>,
    pub connection_info: Connection,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Connection {
    pub transport: String,
    pub info: String,
}

/// Where a frontend reads a request's response stream over TCP (Dynamo's
/// `TcpStreamConnectionInfo`, the `info` of a `tcp_server` connection): its response server's
/// `host:port`, the subject the stream is registered under, the request's context and the
/// stream's type, `response`.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct ResponseStream {
    pub address: String,
    pub subject: String,
    pub context: String,
    pub stream_type: String,
}

/// The transport of a response stream a worker dials back (`ResponsePlaneMode::Tcp`).
pub const TCP_RESPONSE: &str = "tcp_server";

impl Connection {
    /// The TCP response stream this connection information names, or why it names none the
    /// worker can answer on: another response transport (QUIC, Velo), information that does not
    /// parse, or a stream that is not a response stream.
    pub fn response_stream(&self) -> Result<ResponseStream, String> {
        if self.transport != TCP_RESPONSE {
            return Err(format!(
                "the worker answers on the `{TCP_RESPONSE}` response plane, not `{}`",
                self.transport
            ));
        }
        let stream: ResponseStream = serde_json::from_str(&self.info)
            .map_err(|error| format!("invalid response connection info: {error}"))?;
        if stream.stream_type != "response" {
            return Err(format!(
                "the connection info names a `{}` stream, not a response stream",
                stream.stream_type
            ));
        }
        Ok(stream)
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Request {
    pub token_ids: Vec<u32>,
    #[serde(default)]
    pub stop_conditions: Stops,
    #[serde(default)]
    pub sampling_options: Sampling,
    #[serde(default)]
    pub eos_token_ids: Vec<u32>,
    #[serde(default)]
    pub routing: Option<Routing>,
    #[serde(default)]
    pub bootstrap_info: Option<Bootstrap>,
    #[serde(default)]
    pub prefill_result: Option<PrefillResult>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Stops {
    pub max_tokens: Option<u32>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub min_tokens: Option<u32>,
    pub ignore_eos: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub seed: Option<i64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Routing {
    pub prefill_worker_id: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Bootstrap {
    pub bootstrap_host: String,
    pub bootstrap_port: u16,
    pub bootstrap_room: u64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PrefillResult {
    pub disaggregated_params: Value,
}

pub fn room(request: &Request) -> Option<u64> {
    request
        .bootstrap_info
        .as_ref()
        .map(|b| b.bootstrap_room)
        .or_else(|| {
            request
                .prefill_result
                .as_ref()?
                .disaggregated_params
                .get("bootstrap_room")?
                .as_u64()
        })
}

pub fn output(output: Value) -> Value {
    json!({"data": {"data": output}, "complete_final": false})
}

pub fn complete() -> Value {
    json!({"complete_final": true})
}

pub fn error(message: &str) -> Value {
    json!({
        "data": {"event": "error", "error": {"error_type": "Unknown", "message": message}},
        "complete_final": false,
    })
}

/// Dynamo XXH3-64 block hash over little-endian token bytes with seed 1337.
pub fn tokens_hash(tokens: &[u32]) -> u64 {
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    xxh3_64_with_seed(&bytes, BLOCK_SEED)
}

/// One KV event of a worker's rank as Dynamo's router reads it (`RouterEvent` of
/// `lib/kv-router`): `worker_id` is the worker's instance id, `storage_tier` the medium in
/// snake case (`device`, `host_pinned`, `external`). Its residency domain is left out, which
/// Dynamo reads as the worker's own; a stated null is refused.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RouterEvent {
    pub worker_id: u64,
    pub storage_tier: &'static str,
    pub event: KvEvent,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct KvEvent {
    pub event_id: u64,
    pub data: KvData,
    pub dp_rank: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KvData {
    Stored(Stored),
    Removed(Removed),
    Cleared,
}

/// Blocks stored after the block whose `block_hash` is `parent_hash` (none: at the root).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Stored {
    pub parent_hash: Option<u64>,
    pub start_position: Option<u32>,
    pub blocks: Vec<Block>,
}

/// A stored block: `block_hash` the worker's own identity of it, `tokens_hash` the router's hash
/// of its tokens ([`tokens_hash`]), which a request's blocks are matched by.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Block {
    pub block_hash: u64,
    pub tokens_hash: u64,
    pub mm_extra_info: Option<()>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Removed {
    pub block_hashes: Vec<u64>,
}

/// A rank's load (Dynamo's `ActiveLoad`), published alone on [`KV_METRICS`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Load {
    pub worker_id: u64,
    pub dp_rank: u32,
    pub active_decode_blocks: Option<u64>,
    pub active_prefill_tokens: Option<u64>,
    pub kv_used_blocks: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Envelope<'a> {
    pub publisher_id: u64,
    pub sequence: u64,
    pub published_at: u64,
    pub topic: &'a str,
    #[serde(with = "serde_bytes")]
    pub payload: Vec<u8>,
}

/// The four ZMQ frames of a message on Dynamo's direct ZMQ event plane: the topic, the
/// publisher's id and the message's sequence (each big-endian), and the envelope as MessagePack
/// with named fields behind a version byte (1) and its length (big-endian `u32`).
pub fn frames(envelope: &Envelope<'_>) -> Result<[Vec<u8>; 4], rmp_serde::encode::Error> {
    let encoded = rmp_serde::to_vec_named(envelope)?;
    let mut frame = Vec::with_capacity(5 + encoded.len());
    frame.push(1);
    frame.extend_from_slice(
        &u32::try_from(encoded.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    frame.extend_from_slice(&encoded);
    Ok([
        envelope.topic.as_bytes().to_vec(),
        envelope.publisher_id.to_be_bytes().to_vec(),
        envelope.sequence.to_be_bytes().to_vec(),
        frame,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh3_test_vector_matches_dynamo() {
        assert_eq!(
            xxh3_64_with_seed(b"test data", BLOCK_SEED),
            13_226_331_709_069_118_873
        );
        let bytes: Vec<u8> = [1u32, 2, 3, 4]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        assert_eq!(tokens_hash(&[1, 2, 3, 4]), xxh3_64_with_seed(&bytes, 1337));
    }
}
