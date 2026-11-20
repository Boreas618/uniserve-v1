//! Pure-Rust etcd v3 JSON gateway HTTP/1.1 request builder & response parser (zero `reqwest`).

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

fn encode(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}

fn decode(text: &str) -> Result<Vec<u8>, String> {
    STANDARD
        .decode(text)
        .map_err(|e| format!("`{text}` is not base64: {e}"))
}

/// The exclusive range end immediately following every key with prefix `prefix`.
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

/// Builds an HTTP/1.1 POST request targeting etcd's JSON gateway at `host` and `path`.
pub fn http_post_json(host: &str, path: &str, body: &Value) -> Vec<u8> {
    let payload = body.to_string();
    format!(
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )
    .into_bytes()
}

/// Lease grant request body (`/v3/lease/grant`).
pub fn grant_body(ttl_secs: u64) -> Value {
    json!({"TTL": ttl_secs.to_string()})
}

/// Lease keepalive request body (`/v3/lease/keepalive`).
pub fn keep_alive_body(lease: i64) -> Value {
    json!({"ID": lease.to_string()})
}

/// Lease revoke request body (`/v3/lease/revoke`).
pub fn revoke_body(lease: i64) -> Value {
    json!({"ID": lease.to_string()})
}

/// Create-if-absent transaction body (`/v3/kv/txn`).
pub fn create_body(key: &str, value: &Value, lease: i64) -> Result<Value, String> {
    let encoded_key = encode(key.as_bytes());
    let encoded_val = encode(&serde_json::to_vec(value).map_err(|e| e.to_string())?);
    Ok(json!({
        "compare": [{"key": encoded_key, "target": "VERSION", "result": "EQUAL", "version": "0"}],
        "success": [{"request_put": {
            "key": encoded_key,
            "value": encoded_val,
            "lease": lease.to_string(),
        }}],
        "failure": [{"request_range": {"key": encoded_key}}],
    }))
}

/// Put key body (`/v3/kv/put`).
pub fn put_body(key: &str, value: &[u8], lease: Option<i64>) -> Value {
    let mut body = json!({"key": encode(key.as_bytes()), "value": encode(value)});
    if let Some(lease) = lease {
        body["lease"] = json!(lease.to_string());
    }
    body
}

/// Delete key body (`/v3/kv/deleterange`).
pub fn delete_body(key: &str) -> Value {
    json!({"key": encode(key.as_bytes())})
}

/// Prefix range query body (`/v3/kv/range`).
pub fn range_body(prefix: &str) -> Value {
    json!({
        "key": encode(prefix.as_bytes()),
        "range_end": encode(&range_end(prefix)),
    })
}

/// Decodes the `kvs` array returned by `/v3/kv/range`.
pub fn decode_range_response(response: &Value) -> Result<Vec<(String, Vec<u8>)>, String> {
    let Some(kvs) = response.get("kvs").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    kvs.iter()
        .map(|kv| {
            let key = kv.get("key").and_then(Value::as_str).unwrap_or_default();
            let value = kv.get("value").and_then(Value::as_str).unwrap_or_default();
            let key = String::from_utf8(decode(key)?).map_err(|e| format!("key not UTF-8: {e}"))?;
            Ok((key, decode(value)?))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_range_end_and_http_post_encoding() {
        assert_eq!(range_end("v1/dynamo/planner/"), b"v1/dynamo/planner0");
        assert_eq!(range_end("a\u{7f}"), b"a\x80");
        let wire = http_post_json("127.0.0.1:2379", "/v3/lease/grant", &grant_body(30));
        assert!(wire.starts_with(b"POST /v3/lease/grant HTTP/1.1\r\n"));
    }
}
