//! Pure-Rust Dynamo TCP request-plane and two-part message framing (zero `tokio`).

use evoserve::{Error, Result};

/// Maximum Dynamo request frame size (`DYN_TCP_MAX_MESSAGE_SIZE` = 32 MiB).
pub const MAX_FRAME: usize = 32 << 20;

/// One decoded request-plane frame (`path`, `headers`, `payload`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Incoming {
    pub path: String,
    pub headers: Vec<u8>,
    pub payload: Vec<u8>,
}

/// Encodes a Dynamo request-plane frame `[u16 path_len][path][u16 hdr_len][hdr][u32 pay_len][pay]`.
pub fn encode_request_frame(path: &str, headers: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + path.len() + headers.len() + payload.len());
    out.extend_from_slice(&(u16::try_from(path.len()).unwrap_or(u16::MAX)).to_be_bytes());
    out.extend_from_slice(path.as_bytes());
    out.extend_from_slice(&(u16::try_from(headers.len()).unwrap_or(u16::MAX)).to_be_bytes());
    out.extend_from_slice(headers);
    out.extend_from_slice(&(u32::try_from(payload.len()).unwrap_or(u32::MAX)).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Incrementally parses one Dynamo request-plane frame from `bytes`.
/// Returns `Ok(None)` when more bytes are needed.
pub fn decode_request_frame(bytes: &[u8]) -> Result<Option<(usize, Incoming)>> {
    let mut pos = 0usize;
    let Some(path_len_bytes) = bytes.get(pos..pos + 2) else {
        return Ok(None);
    };
    let path_len = usize::from(u16::from_be_bytes([path_len_bytes[0], path_len_bytes[1]]));
    pos += 2;
    let Some(path_bytes) = bytes.get(pos..pos + path_len) else {
        return Ok(None);
    };
    pos += path_len;

    let Some(hdr_len_bytes) = bytes.get(pos..pos + 2) else {
        return Ok(None);
    };
    let hdr_len = usize::from(u16::from_be_bytes([hdr_len_bytes[0], hdr_len_bytes[1]]));
    pos += 2;
    let Some(hdr_bytes) = bytes.get(pos..pos + hdr_len) else {
        return Ok(None);
    };
    pos += hdr_len;

    let Some(pay_len_bytes) = bytes.get(pos..pos + 4) else {
        return Ok(None);
    };
    let pay_len = u32::from_be_bytes([
        pay_len_bytes[0],
        pay_len_bytes[1],
        pay_len_bytes[2],
        pay_len_bytes[3],
    ]) as usize;
    if pay_len > MAX_FRAME {
        return Err(Error::new(format!(
            "request frame of {pay_len} bytes exceeds {MAX_FRAME}"
        )));
    }
    pos += 4;
    let Some(pay_bytes) = bytes.get(pos..pos + pay_len) else {
        return Ok(None);
    };
    pos += pay_len;

    let path = std::str::from_utf8(path_bytes)
        .map_err(|e| Error::new(format!("endpoint path is not UTF-8: {e}")))?
        .to_owned();
    Ok(Some((
        pos,
        Incoming {
            path,
            headers: hdr_bytes.to_vec(),
            payload: pay_bytes.to_vec(),
        },
    )))
}

/// Encodes a request-plane acknowledgement (`0u32` on accept, or `len + "Server unavailable: ..."`).
pub fn encode_ack(refused: Option<&str>) -> Vec<u8> {
    match refused {
        None => 0u32.to_be_bytes().to_vec(),
        Some(reason) => {
            let text = format!("Server unavailable: {reason}");
            let len = u32::try_from(text.len()).unwrap_or(u32::MAX);
            let mut out = Vec::with_capacity(4 + text.len());
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(text.as_bytes());
            out
        }
    }
}

/// The bytes a worker opens a response stream with on the connection it dials back to the
/// frontend's response server (Dynamo's `TcpClient::create_response_stream`): the call-home
/// handshake, a header-only message `{"subject", "stream_type": "response"}` that maps the
/// connection to the stream the frontend registered under `subject`, then the stream's prologue,
/// a header-only `{"error": null}` stating the worker took the request.
pub fn response_preamble(subject: &str) -> Vec<u8> {
    let handshake = serde_json::json!({"subject": subject, "stream_type": "response"});
    let prologue = serde_json::json!({"error": null});
    let mut preamble = encode_two_part(handshake.to_string().as_bytes(), &[]);
    preamble.extend_from_slice(&encode_two_part(prologue.to_string().as_bytes(), &[]));
    preamble
}

/// Encodes a two-part Dynamo message `[u64 header_len][u64 body_len][u64 0][header][body]`.
pub fn encode_two_part(header: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + header.len() + body.len());
    out.extend_from_slice(&(header.len() as u64).to_be_bytes());
    out.extend_from_slice(&(body.len() as u64).to_be_bytes());
    out.extend_from_slice(&0u64.to_be_bytes());
    out.extend_from_slice(header);
    out.extend_from_slice(body);
    out
}

/// Splits a two-part Dynamo message into `(header, body)`, rejecting overflow or truncation.
pub fn parse_two_part(message: &[u8]) -> std::result::Result<(&[u8], &[u8]), String> {
    let prefix: &[u8; 24] = message
        .get(..24)
        .ok_or_else(|| "two-part message shorter than 24-byte prefix".to_owned())?
        .try_into()
        .map_err(|_| "two-part prefix error".to_owned())?;
    let rest = &message[24..];
    let header_len = usize::try_from(u64::from_be_bytes([
        prefix[0], prefix[1], prefix[2], prefix[3], prefix[4], prefix[5], prefix[6], prefix[7],
    ]))
    .map_err(|_| "two-part header length overflow".to_owned())?;
    let body_len = usize::try_from(u64::from_be_bytes([
        prefix[8], prefix[9], prefix[10], prefix[11], prefix[12], prefix[13], prefix[14],
        prefix[15],
    ]))
    .map_err(|_| "two-part body length overflow".to_owned())?;
    let total = header_len
        .checked_add(body_len)
        .ok_or_else(|| "two-part message length overflow".to_owned())?;
    if total > MAX_FRAME || rest.len() != total {
        return Err(format!(
            "two-part message declared {header_len}+{body_len} bytes, got {}",
            rest.len()
        ));
    }
    Ok(rest.split_at(header_len))
}
