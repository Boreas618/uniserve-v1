//! Pure-Rust ZMTP 3.0 NULL-security framing for PUB/SUB sockets (zero `zeromq` or `tokio`).

/// Encodes a 64-byte ZMTP 3.0 NULL-mechanism greeting.
pub fn encode_greeting() -> Vec<u8> {
    let mut g = vec![0u8; 64];
    g[0] = 0xff;
    g[9] = 0x7f;
    g[10] = 3; // major version 3
    g[11] = 0; // minor version 0
    g[12..16].copy_from_slice(b"NULL");
    g
}

/// Encodes a ZMTP 3.0 `READY` command advertising `socket_type` (`"PUB"`, `"SUB"`, `"ROUTER"`).
pub fn encode_ready(socket_type: &str) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(5); // len("READY")
    body.extend_from_slice(b"READY");
    // Property "Socket-Type"
    let key = b"Socket-Type";
    body.push(key.len() as u8);
    body.extend_from_slice(key);
    body.extend_from_slice(&(socket_type.len() as u32).to_be_bytes());
    body.extend_from_slice(socket_type.as_bytes());
    encode_frame(&body, true, false)
}

/// Encodes one ZMTP 3.0 frame (`command` bit 0x04, `more` bit 0x01, `long` bit 0x02).
pub fn encode_frame(payload: &[u8], command: bool, more: bool) -> Vec<u8> {
    let mut flags = 0u8;
    if more {
        flags |= 0x01;
    }
    if command {
        flags |= 0x04;
    }
    let mut out = Vec::new();
    if payload.len() < 256 {
        out.push(flags);
        out.push(payload.len() as u8);
    } else {
        out.push(flags | 0x02);
        out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

/// Encodes a multipart ZMTP 3.0 message (`more=true` on all frames except the last).
pub fn encode_multipart(frames: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for (idx, frame) in frames.iter().enumerate() {
        let more = idx + 1 < frames.len();
        out.extend_from_slice(&encode_frame(frame, false, more));
    }
    out
}

/// Decodes one complete multipart ZMTP 3.0 message from `bytes`, returning `None` if incomplete.
pub fn decode_multipart(bytes: &[u8]) -> Option<Vec<Vec<u8>>> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    loop {
        let flags = *bytes.get(pos)?;
        pos += 1;
        let is_long = (flags & 0x02) != 0;
        let more = (flags & 0x01) != 0;
        let len = if is_long {
            let raw: [u8; 8] = bytes.get(pos..pos + 8)?.try_into().ok()?;
            pos += 8;
            usize::try_from(u64::from_be_bytes(raw)).ok()?
        } else {
            let len = usize::from(*bytes.get(pos)?);
            pos += 1;
            len
        };
        let data = bytes.get(pos..pos + len)?;
        pos += len;
        out.push(data.to_vec());
        if !more {
            return Some(out);
        }
    }
}
