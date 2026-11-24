//! An etcd v3 client over etcd's JSON gateway (`/v3/...`, grpc-gateway's mapping of the KV and
//! Lease services), carried by the deployment's outbound connections
//! (`evoserve::base::connect`).
//!
//! Every call is one HTTP/1.1 `POST` on a connection of its own, closed after the answer. Keys
//! and values cross the gateway in base64, and 64-bit integers (lease ids, TTLs) as decimal
//! strings, as grpc-gateway writes Protobuf's `int64`.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use evoserve::base;
use evoserve::handler::http;
use evoserve::time::{Duration, Instant};
use evoserve::{Error, Result};
use serde::Deserialize;
use serde_json::{Value, json};

/// The most bytes one read of the connection takes.
const READ_BYTES: u32 = 64 * 1024;

/// An etcd cluster reached through its JSON gateway.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Etcd {
    /// The gateway's `host:port`, an entry of the deployment's `server_config.egress`.
    address: String,
    /// How long one call waits for its answer.
    timeout: Duration,
}

/// A lease's id and the seconds it has left (`LeaseGrantResponse`, `LeaseKeepAliveResponse`).
#[derive(Debug, Deserialize)]
struct LeaseAnswer {
    #[serde(rename = "ID", default)]
    id: Option<String>,
    /// Absent once the lease expired: grpc-gateway leaves out a zero.
    #[serde(rename = "TTL", default)]
    ttl: Option<String>,
}

/// One key-value pair of a range (`mvccpb.KeyValue`).
#[derive(Debug, Deserialize)]
struct KeyValue {
    key: String,
    #[serde(default)]
    value: String,
}

/// The pairs of a range (`RangeResponse`).
#[derive(Debug, Deserialize)]
struct RangeAnswer {
    #[serde(default)]
    kvs: Vec<KeyValue>,
}

/// Whether a transaction's comparisons held (`TxnResponse`).
#[derive(Debug, Deserialize)]
struct TxnAnswer {
    #[serde(default)]
    succeeded: bool,
}

/// `bytes` in base64, as the gateway carries `bytes` fields.
fn encode(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}

/// The bytes of the gateway's base64 `text`.
fn decode(text: &str) -> Result<Vec<u8>> {
    STANDARD.decode(text).map_err(|error| {
        Error::new(format!(
            "etcd answered `{text}`, which is not base64: {error}"
        ))
    })
}

/// The decimal `int64` the gateway writes as a string.
fn integer(text: &str) -> Result<i64> {
    text.parse()
        .map_err(|error| Error::new(format!("etcd answered `{text}` for an integer: {error}")))
}

/// The exclusive end of the range of every key that starts with `prefix` (etcd's `range_end`
/// of a prefix: the prefix with its last byte below `0xff` incremented).
pub fn range_end(prefix: &str) -> Vec<u8> {
    let mut end = prefix.as_bytes().to_vec();
    while let Some(last) = end.pop() {
        if last < 0xff {
            end.push(last + 1);
            return end;
        }
    }
    vec![0]
}

impl Etcd {
    /// The etcd whose JSON gateway listens at `address` (`host:port`), each call waiting at
    /// most `timeout` for its answer.
    pub fn new(address: impl Into<String>, timeout: Duration) -> Self {
        Self {
            address: address.into(),
            timeout,
        }
    }

    /// Grants a lease of `ttl` seconds and returns its id.
    pub fn grant(&self, ttl: u64) -> Result<i64> {
        let answer: LeaseAnswer = self.call("/v3/lease/grant", &json!({"TTL": ttl.to_string()}))?;
        answer
            .id
            .as_deref()
            .ok_or_else(|| Error::new("etcd granted a lease of no id"))
            .and_then(integer)
    }

    /// Renews `lease` and returns the seconds it has left: 0 once it expired, when the keys it
    /// held are gone.
    pub fn keep_alive(&self, lease: i64) -> Result<i64> {
        // The keep-alive is a stream of the Lease service; the gateway answers its one message
        // with one `{"result": ...}` object.
        #[derive(Deserialize)]
        struct Streamed {
            result: LeaseAnswer,
        }

        let answer: Streamed =
            self.call("/v3/lease/keepalive", &json!({"ID": lease.to_string()}))?;
        answer.result.ttl.as_deref().map_or(Ok(0), integer)
    }

    /// Revokes `lease`, deleting every key it holds.
    pub fn revoke(&self, lease: i64) -> Result<()> {
        self.call::<Value>("/v3/lease/revoke", &json!({"ID": lease.to_string()}))
            .map(drop)
    }

    /// Creates `key` with `value` under `lease` if no key `key` exists. Returns whether it was
    /// created.
    pub fn create(&self, key: &str, value: &[u8], lease: i64) -> Result<bool> {
        let key = encode(key.as_bytes());
        let body = json!({
            "compare": [{"key": key, "target": "VERSION", "result": "EQUAL", "version": "0"}],
            "success": [{"request_put": {
                "key": key,
                "value": encode(value),
                "lease": lease.to_string(),
            }}],
        });
        let answer: TxnAnswer = self.call("/v3/kv/txn", &body)?;
        Ok(answer.succeeded)
    }

    /// Sets `key` to `value`, held by no lease.
    pub fn put(&self, key: &str, value: &[u8]) -> Result<()> {
        let body = json!({"key": encode(key.as_bytes()), "value": encode(value)});
        self.call::<Value>("/v3/kv/put", &body).map(drop)
    }

    /// Deletes `key`.
    pub fn delete(&self, key: &str) -> Result<()> {
        let body = json!({"key": encode(key.as_bytes())});
        self.call::<Value>("/v3/kv/deleterange", &body).map(drop)
    }

    /// Every key that starts with `prefix`, with its value, in key order.
    pub fn range(&self, prefix: &str) -> Result<Vec<(String, Vec<u8>)>> {
        let body = json!({
            "key": encode(prefix.as_bytes()),
            "range_end": encode(&range_end(prefix)),
        });
        let answer: RangeAnswer = self.call("/v3/kv/range", &body)?;
        answer
            .kvs
            .iter()
            .map(|pair| {
                let key = String::from_utf8(decode(&pair.key)?).map_err(|error| {
                    Error::new(format!("etcd answered a key not UTF-8: {error}"))
                })?;
                Ok((key, decode(&pair.value)?))
            })
            .collect()
    }

    /// The gateway's answer to `body` at `path`, decoded as `T`.
    ///
    /// # Errors
    ///
    /// A connection the deployment's egress refuses, no complete answer within the timeout, a
    /// status other than 2xx (its body stated), or an answer `T` does not decode.
    fn call<T: for<'de> Deserialize<'de>>(&self, path: &str, body: &Value) -> Result<T> {
        let request = http::Request::new(
            "POST",
            path,
            vec![
                ("host".to_owned(), self.address.clone()),
                ("content-type".to_owned(), "application/json".to_owned()),
                ("connection".to_owned(), "close".to_owned()),
            ],
            body.to_string().into_bytes(),
        );

        let connection = base::connect(&self.address)?;
        let answer = self.exchange(connection, &request.to_http1_bytes());
        let closed = base::connection_close(connection);
        let response = answer?;
        closed?;

        if !(200..300).contains(&response.status()) {
            return Err(Error::new(format!(
                "etcd answered {path} with {}: {}",
                response.status(),
                String::from_utf8_lossy(response.bytes())
            )));
        }
        serde_json::from_slice(response.bytes()).map_err(|error| {
            Error::new(format!("etcd's answer to {path} does not decode: {error}"))
        })
    }

    /// Writes `request` on `connection` and reads until its answer is complete.
    fn exchange(&self, connection: u32, request: &[u8]) -> Result<http::Response> {
        base::connection_write(connection, request)?;

        // A read returns what arrived, empty when nothing waits, so the answer is read until it
        // parses whole or the timeout passes.
        let started = Instant::now();
        let mut received = Vec::new();
        loop {
            if let Some((_, response)) = http::parse_response(&received)? {
                return Ok(response);
            }
            if Instant::now() - started > self.timeout {
                return Err(Error::new(format!(
                    "etcd at {} gave no complete answer within {:?}",
                    self.address, self.timeout
                )));
            }
            received.extend(base::connection_read(connection, READ_BYTES)?);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prefix_range_ends_after_its_last_key() {
        assert_eq!(range_end("v1/dynamo/planner/"), b"v1/dynamo/planner0");
        assert_eq!(range_end("a\u{7f}"), b"a\x80");
    }
}
