//! Pure-Rust ZMTP 3.0 NULL-security framing (zero `zeromq` or `tokio`) and the two socket roles
//! a KV event publisher plays over the base's connections: a PUB socket ([`Pub`]) that
//! subscribers dial or that dials a bound subscriber, and a ROUTER socket ([`Router`]) that
//! answers replay requests.
//!
//! Each peer is one connection: the socket greets it (a 64-byte greeting and a `READY` command
//! naming its type) when it is taken or dialed, and reads what the peer sends with [`Reader`],
//! which skips the peer's greeting and its commands. A PUB sends every message to every peer;
//! a ZMQ SUB peer keeps only those its subscription prefixes, as libzmq's does on receipt.

use evoserve::base;

/// Bytes of a ZMTP 3.0 greeting.
const GREETING: usize = 64;

/// Bytes one read of a peer takes at most.
const READ: u32 = 64 * 1024;

/// Encodes a 64-byte ZMTP 3.0 NULL-mechanism greeting.
pub fn encode_greeting() -> Vec<u8> {
    let mut g = vec![0u8; GREETING];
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
    let mut reader = Reader::default();
    reader.feed(bytes);
    reader.next()
}

/// One frame at the front of `bytes`: its flags, payload and length on the wire; `None` while
/// incomplete.
fn frame(bytes: &[u8]) -> Option<(u8, &[u8], usize)> {
    let flags = *bytes.first()?;
    let (len, head): (usize, usize) = if flags & 0x02 != 0 {
        let raw: [u8; 8] = bytes.get(1..9)?.try_into().ok()?;
        (usize::try_from(u64::from_be_bytes(raw)).ok()?, 9)
    } else {
        (usize::from(*bytes.get(1)?), 2)
    };
    let payload = bytes.get(head..head.checked_add(len)?)?;
    Some((flags, payload, head + len))
}

/// The messages a peer sends, parsed from its byte stream as it arrives: its greeting and its
/// commands (`READY`, ZMTP 3.1's `SUBSCRIBE`) are skipped, each multipart message is yielded
/// whole. A reader made by `default` reads a stream past its greeting.
#[derive(Debug, Default)]
pub struct Reader {
    buffer: Vec<u8>,
    /// Bytes of the peer's greeting still to skip.
    greeting: usize,
}

impl Reader {
    /// The reader of a peer whose greeting is still to arrive.
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            greeting: GREETING,
        }
    }

    /// Appends bytes the peer sent.
    pub fn feed(&mut self, bytes: &[u8]) {
        let skipped = self.greeting.min(bytes.len());
        self.greeting -= skipped;
        self.buffer.extend_from_slice(&bytes[skipped..]);
    }

    /// The next complete message, its frames in order; `None` until one arrived whole.
    #[allow(
        clippy::should_implement_trait,
        reason = "a reader is fed between its reads"
    )]
    pub fn next(&mut self) -> Option<Vec<Vec<u8>>> {
        loop {
            let mut at = 0usize;
            let mut frames = Vec::new();
            let command = loop {
                let (flags, payload, len) = frame(&self.buffer[at..])?;
                at += len;
                if flags & 0x04 != 0 {
                    break true;
                }
                frames.push(payload.to_vec());
                if flags & 0x01 == 0 {
                    break false;
                }
            };
            self.buffer.drain(..at);
            if !command {
                return Some(frames);
            }
        }
    }
}

/// What greets a peer of a socket of `socket_type`.
fn handshake(socket_type: &str) -> Vec<u8> {
    let mut bytes = encode_greeting();
    bytes.extend_from_slice(&encode_ready(socket_type));
    bytes
}

/// Logs `message` as a warning of the KV event publisher.
fn warn(message: &str) {
    base::log(evoserve::abi::Level::Warn, message);
}

/// A listener handle that listens again once the base no longer serves it (its listener lost
/// to the daemon's exec).
#[derive(Debug)]
struct Listening {
    address: String,
    handle: Option<u32>,
}

impl Listening {
    fn new(address: String) -> Self {
        Self {
            address,
            handle: None,
        }
    }

    /// Every connection waiting on the listener, listening first when it does not.
    fn accept(&mut self) -> Vec<u32> {
        let handle = match self.handle {
            Some(handle) => handle,
            None => match base::listen(&self.address) {
                Ok(handle) => *self.handle.insert(handle),
                Err(error) => {
                    warn(&format!("listening on {}: {error}", self.address));
                    return Vec::new();
                }
            },
        };
        let mut taken = Vec::new();
        loop {
            match base::listener_accept(handle) {
                Ok(Some(connection)) => taken.push(connection),
                Ok(None) => return taken,
                Err(_) => {
                    // The listener no longer serves: listen again at the next call.
                    let _ = base::listener_close(handle);
                    self.handle = None;
                    return taken;
                }
            }
        }
    }
}

impl Drop for Listening {
    fn drop(&mut self) {
        if let Some(handle) = self.handle {
            let _ = base::listener_close(handle);
        }
    }
}

/// A ZMQ PUB socket over the base's connections, at `<host>:<port>`: bound, every subscriber
/// that dials it is a peer; dialed, the subscriber's bound socket is its one peer.
#[derive(Debug)]
pub struct Pub {
    address: String,
    listening: Option<Listening>,
    peers: Vec<u32>,
    /// Whether the last dial of a dialing socket's subscriber failed.
    unreachable: bool,
}

impl Pub {
    /// A PUB socket at `address`, which it binds when `bind` and dials otherwise.
    pub fn new(address: String, bind: bool) -> Self {
        Self {
            listening: bind.then(|| Listening::new(address.clone())),
            address,
            peers: Vec::new(),
            unreachable: false,
        }
    }

    /// Whether the socket is at `address`, bound as `bind` states.
    pub fn is_at(&self, address: &str, bind: bool) -> bool {
        self.address == address && self.listening.is_some() == bind
    }

    /// Admits the subscribers that dialed since the last call, greeted; a dialed socket dials its
    /// subscriber when it has none. What peers sent is read and dropped (a PUB socket's peers
    /// send only their subscriptions, which a ZMQ SUB peer also applies on receipt), and a peer
    /// whose connection fails is dropped (a subscriber dials again). The publisher calls it at
    /// every flush, with or without a message to send, so a subscriber that dials while nothing
    /// is published is greeted and receives the next message whole.
    pub fn admit(&mut self) {
        let joined = match &mut self.listening {
            Some(listening) => listening.accept(),
            None if self.peers.is_empty() => match base::connect(&self.address) {
                Ok(connection) => {
                    self.unreachable = false;
                    vec![connection]
                }
                Err(error) => {
                    // A subscriber that stays down is dialed again at every flush; its first
                    // refusal alone is logged.
                    if !std::mem::replace(&mut self.unreachable, true) {
                        warn(&format!(
                            "dialing the subscriber at {}: {error}",
                            self.address
                        ));
                    }
                    Vec::new()
                }
            },
            None => Vec::new(),
        };
        let greeting = handshake("PUB");
        for connection in joined {
            if base::connection_write(connection, &greeting).is_ok() {
                self.peers.push(connection);
            } else {
                let _ = base::connection_close(connection);
            }
        }
        self.peers.retain(|&connection| {
            let live = base::connection_read(connection, READ).is_ok();
            if !live {
                let _ = base::connection_close(connection);
            }
            live
        });
    }

    /// Sends the message of `frames` to every admitted peer ([`Pub::admit`]); a peer whose
    /// connection fails is dropped.
    pub fn send(&mut self, frames: &[Vec<u8>]) {
        let wire = encode_multipart(frames);
        self.peers.retain(|&connection| {
            let live = base::connection_write(connection, &wire).is_ok();
            if !live {
                let _ = base::connection_close(connection);
            }
            live
        });
    }
}

impl Drop for Pub {
    fn drop(&mut self) {
        for &connection in &self.peers {
            let _ = base::connection_close(connection);
        }
    }
}

/// A ZMQ ROUTER socket bound over the base's connections: each peer that dials it sends
/// requests, each answered on its own connection.
#[derive(Debug)]
pub struct Router {
    listening: Listening,
    peers: Vec<(u32, Reader)>,
}

impl Router {
    /// A ROUTER socket bound at `address` (`<host>:<port>`).
    pub fn new(address: String) -> Self {
        Self {
            listening: Listening::new(address),
            peers: Vec::new(),
        }
    }

    /// The address the socket binds.
    pub fn address(&self) -> &str {
        &self.listening.address
    }

    /// Answers every request the peers sent since the last call: `answer` maps a request's
    /// frames (as a ROUTER reads them, without the peer's identity, which the connection is) to
    /// the messages written back to its peer, in order. Peers that dialed since join first.
    pub fn serve(&mut self, mut answer: impl FnMut(&[Vec<u8>]) -> Vec<Vec<Vec<u8>>>) {
        let greeting = handshake("ROUTER");
        for connection in self.listening.accept() {
            if base::connection_write(connection, &greeting).is_ok() {
                self.peers.push((connection, Reader::new()));
            } else {
                let _ = base::connection_close(connection);
            }
        }
        self.peers.retain_mut(|(connection, reader)| {
            let live = loop {
                match base::connection_read(*connection, READ) {
                    Ok(bytes) if bytes.is_empty() => break true,
                    Ok(bytes) => reader.feed(&bytes),
                    Err(_) => break false,
                }
            };
            let mut written = live;
            while written && let Some(request) = reader.next() {
                for message in answer(&request) {
                    if base::connection_write(*connection, &encode_multipart(&message)).is_err() {
                        written = false;
                        break;
                    }
                }
            }
            if !written {
                let _ = base::connection_close(*connection);
            }
            written
        });
    }
}

impl Drop for Router {
    fn drop(&mut self) {
        for (connection, _) in &self.peers {
            let _ = base::connection_close(*connection);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A peer's greeting, its `READY` and a subscription command are skipped; its messages come
    /// whole however their bytes arrive, short and long frames alike.
    #[test]
    fn a_reader_yields_whole_messages_past_the_greeting_and_commands() {
        let mut stream = handshake("REQ");
        stream.extend_from_slice(&encode_frame(b"\x09SUBSCRIBE", true, false));
        let long = vec![7u8; 300];
        stream.extend_from_slice(&encode_multipart(&[
            Vec::new(),
            5u64.to_be_bytes().to_vec(),
        ]));
        stream.extend_from_slice(&encode_multipart(std::slice::from_ref(&long)));

        let mut reader = Reader::new();
        for chunk in stream.chunks(7) {
            reader.feed(chunk);
        }
        assert_eq!(
            reader.next(),
            Some(vec![Vec::new(), 5u64.to_be_bytes().to_vec()])
        );
        assert_eq!(reader.next(), Some(vec![long]));
        assert_eq!(reader.next(), None);

        let mut partial = Reader::new();
        partial.feed(&stream[..GREETING + 3]);
        assert_eq!(partial.next(), None);
    }
}
