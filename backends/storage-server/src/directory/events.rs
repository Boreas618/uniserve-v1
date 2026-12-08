//! Mooncake Store's object events, as its master publishes them, and the keys they state the
//! store holds.
//!
//! A master started with `--enable_kv_events --kv_events_bind_endpoint=tcp://HOST:PORT`
//! publishes on a ZMQ PUB socket every object it stores and removes
//! (`mooncake-store/src/kv_event/kv_event_publisher.cpp`), batched, each batch three frames: an
//! empty topic, the batch's sequence number (eight bytes, big-endian, from 1) and a MessagePack
//! array `[timestamp_ms, events, dp_rank]`. Each event is a map; the entries read here are
//! `event_type` (`stored` or `removed`), `object_key`, and `medium` (the replica's medium, such
//! as `cpu`). Every other entry emitted by the master is skipped.
//!
//! The Mooncake connector names a page's object `hlse_{hex(page key)}_{hex(pool
//! layout)}_{kv head offset}-{kv head count}` (`crate::mooncake`), one object per page, rank part
//! and representation. The directory parses and retains the full `(page key, layout, kv head
//! offset, kv head count, medium)` identity so different layouts, dtypes, or tensor-parallel
//! head slices never collide into false cache hits. Malformed keys or objects that are not
//! HLSE's are skipped.
//!
//! The subscription runs on a managed joinable thread ([`Subscription`]) with bounded TCP connect,
//! handshake, read, and write timeouts and an explicit shutdown signal woken on drop.

use std::collections::{HashMap, HashSet};
use std::io;
use std::net::{TcpStream, ToSocketAddrs as _};
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use ::storage::protocol::Key;
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use serde::Deserialize;

/// How long the subscription waits before it connects again after its connection to the master
/// failed or could not be made.
const RECONNECT: Duration = Duration::from_secs(1);

/// Timeout for establishing a TCP connection to Mooncake's event publisher.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Timeout for ZMTP handshake frames, mid-message frame reads, and PONG writes.
const IO_TIMEOUT: Duration = Duration::from_secs(5);

/// The prefix of the object keys the Mooncake connector writes pages under.
const PREFIX: &str = "hlse_";

/// The representation and rank head slice encoded in a Mooncake object key's suffix
/// (`_{hex(layout)}_{kv_head_offset}-{kv_head_count}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ObjectShape {
    pub(crate) layout: Key,
    pub(crate) kv_head_offset: u32,
    pub(crate) kv_head_count: u32,
}

/// Full structured identity of one HLSE page object in Mooncake Store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ObjectKey {
    pub(crate) page: Key,
    pub(crate) shape: ObjectShape,
}

/// One object event of the master's, of a page of HLSE's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObjectEvent {
    /// Whether the object was stored; removed otherwise.
    pub(crate) stored: bool,
    /// The parsed page key, pool layout, and rank head slice.
    pub(crate) key: ObjectKey,
    /// The replica's storage medium (for example `"cpu"`).
    pub(crate) medium: Option<String>,
}

/// Which objects Mooncake Store holds, indexed by page key and partitioned by exact
/// `(ObjectShape, medium)` so cross-TP and cross-dtype objects never cause false cache hits.
#[derive(Default)]
pub(crate) struct Store {
    /// Per page key, the exact `(layout, kv_head_offset, kv_head_count)` shapes and replica
    /// media currently held by the store.
    objects: HashMap<Key, HashMap<ObjectShape, HashSet<Option<String>>>>,
    /// The sequence number of the last batch applied.
    last: Option<u64>,
}

impl Store {
    /// Applies batch `sequence`'s `events`. A sequence number below the last one is a master
    /// that restarted, whose store holds nothing of what its predecessor's did.
    pub(crate) fn apply(&mut self, sequence: u64, events: &[ObjectEvent]) {
        if let Some(last) = self.last {
            if sequence <= last {
                tracing::info!(
                    sequence,
                    last,
                    "Mooncake's master restarted: the store's keys are learned anew"
                );
                self.objects.clear();
            } else if sequence != last + 1 {
                tracing::debug!(
                    lost = sequence - last - 1,
                    "Mooncake's master skipped event batches"
                );
            }
        }
        self.last = Some(sequence);

        for event in events {
            if event.stored {
                self.objects
                    .entry(event.key.page)
                    .or_default()
                    .entry(event.key.shape)
                    .or_default()
                    .insert(event.medium.clone());
                continue;
            }
            if let Some(shapes) = self.objects.get_mut(&event.key.page) {
                if let Some(media) = shapes.get_mut(&event.key.shape) {
                    media.remove(&event.medium);
                    if media.is_empty() {
                        shapes.remove(&event.key.shape);
                    }
                }
                if shapes.is_empty() {
                    self.objects.remove(&event.key.page);
                }
            }
        }
    }

    /// Whether the store holds at least one replica of `page` with exact `shape`.
    pub(crate) fn holds_shape(&self, page: &Key, shape: &ObjectShape) -> bool {
        self.objects
            .get(page)
            .is_some_and(|shapes| shapes.contains_key(shape))
    }

    /// The leading keys of `chain` for which the store holds any HLSE object (used when the
    /// directory leader has no local host-region shape metadata for a deployment).
    pub(crate) fn leading(&self, chain: &[Key]) -> u32 {
        let held = chain
            .iter()
            .take_while(|key| self.objects.contains_key(*key))
            .count();
        u32::try_from(held).unwrap_or(u32::MAX)
    }

    /// The leading keys of `chain` held by the store for a deployment's host-region shape groups.
    /// Each group in `shape_groups` lists the exact `(layout, kv_head_offset, kv_head_count)`
    /// parts of one host region; a page hits only if every part in at least one group is present,
    /// preventing false hits across incompatible TP sharding or dtypes. Falls back to
    /// [`Self::leading`] when `shape_groups` is empty (a standalone leader with no local parts).
    pub(crate) fn leading_matching(&self, chain: &[Key], shape_groups: &[Vec<ObjectShape>]) -> u32 {
        if shape_groups.is_empty() {
            return self.leading(chain);
        }
        let held = chain
            .iter()
            .take_while(|key| {
                shape_groups.iter().any(|group| {
                    !group.is_empty() && group.iter().all(|shape| self.holds_shape(key, shape))
                })
            })
            .count();
        u32::try_from(held).unwrap_or(u32::MAX)
    }
}

/// An event as the master's map states it: the entries read here, every other skipped.
#[derive(Deserialize)]
struct Wire {
    #[serde(default)]
    event_type: Option<String>,
    #[serde(default)]
    object_key: Option<String>,
    #[serde(default)]
    medium: Option<String>,
}

/// The events of HLSE's pages the batch `payload` states: `[timestamp, events, dp_rank]`,
/// each event a map. An event of another kind, or of an object that does not match HLSE's
/// full key format, is skipped.
///
/// # Errors
///
/// Fails for a payload that is no such batch.
pub(crate) fn decode(payload: &[u8]) -> Result<Vec<ObjectEvent>, String> {
    let (_, events, _): (serde::de::IgnoredAny, Vec<Wire>, serde::de::IgnoredAny) =
        rmp_serde::from_slice(payload).map_err(|error| error.to_string())?;
    let decoded = events
        .into_iter()
        .filter_map(|event| {
            let stored = match event.event_type.as_deref() {
                Some("stored") => true,
                Some("removed") => false,
                _ => return None,
            };
            let object_key = event.object_key?;
            let key = parse_object_key(&object_key)?;
            Some(ObjectEvent {
                stored,
                key,
                medium: event.medium,
            })
        })
        .collect();
    Ok(decoded)
}

/// Parses a 64-character ASCII hexadecimal string into a 32-byte [`Key`].
fn parse_hex_key(digits: &str) -> Option<Key> {
    if digits.len() != 64 || !digits.is_ascii() {
        return None;
    }
    let mut key = [0_u8; 32];
    for (index, byte) in key.iter_mut().enumerate() {
        *byte = u8::from_str_radix(digits.get(index * 2..index * 2 + 2)?, 16).ok()?;
    }
    Some(Key(key))
}

/// Parses a full Mooncake connector object key:
/// `hlse_{64-hex page}_{64-hex layout}_{kv_head_offset}-{kv_head_count}`.
/// Rejects truncated, malformed, or zero-head-count keys instead of dropping the suffix.
fn parse_object_key(object: &str) -> Option<ObjectKey> {
    let rest = object.strip_prefix(PREFIX)?;
    let (page_hex, rest) = rest.split_once('_')?;
    let (layout_hex, heads) = rest.split_once('_')?;
    let (offset_str, count_str) = heads.split_once('-')?;

    let page = parse_hex_key(page_hex)?;
    let layout = parse_hex_key(layout_hex)?;
    let kv_head_offset: u32 = offset_str.parse().ok()?;
    let kv_head_count: u32 = count_str.parse().ok()?;
    if kv_head_count == 0 {
        return None;
    }

    Some(ObjectKey {
        page,
        shape: ObjectShape {
            layout,
            kv_head_offset,
            kv_head_count,
        },
    })
}

/// A subscription to the master's events on a managed, joinable thread.
pub(crate) struct Subscription {
    batches: mpsc::Receiver<(u64, Vec<ObjectEvent>)>,
    /// The read end of the pipe the thread writes a byte into after each batch.
    wake: OwnedFd,
    /// Fast atomic check observed inside connect and read loops.
    shutdown_flag: Arc<AtomicBool>,
    /// Write end of the shutdown wake pipe polled alongside the event TCP socket and reconnect
    /// backoff so `Drop` wakes the background thread immediately without periodic polling.
    shutdown_tx: OwnedFd,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Subscription {
    /// Subscribes to the publisher at `endpoint` (`host:port`) on a managed background thread.
    ///
    /// # Errors
    ///
    /// Fails when the wake pipes or the thread cannot be made.
    pub(crate) fn start(endpoint: String) -> io::Result<Self> {
        let flags = rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK;
        let (reader, writer) = rustix::pipe::pipe_with(flags)?;
        let (shutdown_rx, shutdown_tx) = rustix::pipe::pipe_with(flags)?;
        let (sender, batches) = mpsc::channel();
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let thread_flag = Arc::clone(&shutdown_flag);
        let thread = std::thread::Builder::new()
            .name("hlse-mooncake-events".into())
            .spawn(move || subscribe(&endpoint, &sender, &writer, &shutdown_rx, &thread_flag))?;
        Ok(Self {
            batches,
            wake: reader,
            shutdown_flag,
            shutdown_tx,
            thread: Some(thread),
        })
    }

    /// The descriptor that is readable once a batch arrived.
    pub(crate) fn wake(&self) -> BorrowedFd<'_> {
        self.wake.as_fd()
    }

    /// Every batch that arrived, in order, with its sequence number.
    pub(crate) fn drain(&self) -> Vec<(u64, Vec<ObjectEvent>)> {
        let mut drained = [0_u8; 64];
        while matches!(rustix::io::read(&self.wake, &mut drained), Ok(read) if read > 0) {}
        self.batches.try_iter().collect()
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::Release);
        let _ = rustix::io::write(&self.shutdown_tx, &[1]);
        if let Some(handle) = self.thread.take()
            && handle.thread().id() != std::thread::current().id()
            && handle.join().is_err()
        {
            tracing::warn!("the Mooncake events subscription thread panicked");
        }
    }
}

/// Maximum single ZMTP frame payload accepted from the event stream (64 MiB).
const MAX_ZMTP_FRAME: usize = 64 * 1024 * 1024;

/// Connects to `address` with a bounded [`CONNECT_TIMEOUT`] per resolved socket address.
fn connect_with_timeout(
    address: &str,
    timeout: Duration,
    shutdown: &AtomicBool,
) -> io::Result<TcpStream> {
    let mut last_err = None;
    for addr in address.to_socket_addrs()? {
        if shutdown.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "subscription shutting down",
            ));
        }
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(error) => last_err = Some(error),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        io::Error::new(
            io::ErrorKind::AddrNotAvailable,
            format!("no socket addresses resolved for {address}"),
        )
    }))
}

/// Waits up to `duration` for `shutdown_rx` to become readable, returning `true` when shutting
/// down.
fn wait_reconnect(duration: Duration, shutdown_rx: BorrowedFd<'_>, shutdown: &AtomicBool) -> bool {
    let deadline = Instant::now() + duration;
    loop {
        if shutdown.load(Ordering::Acquire) {
            return true;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        let spec = Timespec::try_from(remaining).unwrap_or_default();
        let mut fds = [PollFd::new(&shutdown_rx, PollFlags::IN)];
        match poll(&mut fds, Some(&spec)) {
            Ok(0) => return shutdown.load(Ordering::Acquire),
            Ok(_) => {
                if !fds[0].revents().is_empty() {
                    return true;
                }
            }
            Err(rustix::io::Errno::INTR) => continue,
            Err(_) => return shutdown.load(Ordering::Acquire),
        }
    }
}

/// Builds a 64-byte ZMTP 3.0 NULL-mechanism greeting (client role).
fn zmtp_greeting() -> [u8; 64] {
    let mut out = [0_u8; 64];
    out[0] = 0xFF;
    out[9] = 0x7F;
    out[10] = 3; // major version 3
    out[11] = 0; // minor version 0
    out[12..16].copy_from_slice(b"NULL");
    out
}

/// Encodes one ZMTP 3.0 frame (`flags`: bit 0 = MORE, bit 1 = LONG, bit 2 = COMMAND).
fn write_zmtp_frame(stream: &mut impl io::Write, flags: u8, body: &[u8]) -> io::Result<()> {
    if body.len() < 256 {
        stream.write_all(&[flags & !0x02, body.len() as u8])?;
    } else {
        stream.write_all(&[flags | 0x02])?;
        stream.write_all(&(body.len() as u64).to_be_bytes())?;
    }
    stream.write_all(body)
}

/// Finishes reading one ZMTP 3.0 frame whose leading `flags` byte has already been read.
fn read_zmtp_frame_rest(stream: &mut impl io::Read, flags: u8) -> io::Result<(u8, Vec<u8>)> {
    let len = if flags & 0x02 != 0 {
        let mut raw = [0_u8; 8];
        stream.read_exact(&mut raw)?;
        usize::try_from(u64::from_be_bytes(raw))
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZMTP frame size overflow"))?
    } else {
        let mut raw = [0_u8; 1];
        stream.read_exact(&mut raw)?;
        usize::from(raw[0])
    };
    if len > MAX_ZMTP_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("ZMTP frame exceeds {MAX_ZMTP_FRAME} bytes: {len}"),
        ));
    }
    let mut body = vec![0_u8; len];
    stream.read_exact(&mut body)?;
    Ok((flags, body))
}

/// Reads one ZMTP 3.0 frame, returning `(flags, body)`.
fn read_zmtp_frame(stream: &mut impl io::Read) -> io::Result<(u8, Vec<u8>)> {
    let mut header = [0_u8; 1];
    stream.read_exact(&mut header)?;
    read_zmtp_frame_rest(stream, header[0])
}

/// Completes a ZMTP 3.0 NULL-security SUB handshake and subscribes to the empty topic `""`.
fn zmtp_sub_handshake(stream: &mut TcpStream) -> io::Result<()> {
    use io::{Read as _, Write as _};

    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;

    stream.write_all(&zmtp_greeting())?;
    let mut peer = [0_u8; 64];
    stream.read_exact(&mut peer)?;
    if peer[0] != 0xFF || peer[9] != 0x7F || peer[10] < 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "peer did not send a valid ZMTP 3.x greeting",
        ));
    }

    // READY command with property Socket-Type = SUB.
    let mut ready = Vec::with_capacity(32);
    ready.push(5);
    ready.extend_from_slice(b"READY");
    ready.push(11);
    ready.extend_from_slice(b"Socket-Type");
    ready.extend_from_slice(&3_u32.to_be_bytes());
    ready.extend_from_slice(b"SUB");
    write_zmtp_frame(stream, 0x04, &ready)?;

    // Wait for peer's READY command.
    let (flags, body) = read_zmtp_frame(stream)?;
    if flags & 0x04 == 0 || body.first().copied() != Some(5) || body.get(1..6) != Some(b"READY") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "peer did not send a ZMTP READY command",
        ));
    }

    // Subscribe to all topics (empty prefix): ZMTP 3.0 data frame `[0x01]`.
    write_zmtp_frame(stream, 0x00, &[0x01])?;
    stream.flush()
}

/// Reads the next multipart data message over ZMTP 3.0, replying to PING commands inline.
///
/// While idle between messages, blocks in `poll(2)` on `[stream, shutdown_rx]` with no periodic
/// timeout so shutdown wakes immediately without polling; once the first byte of a frame arrives,
/// applies [`IO_TIMEOUT`] so a stalled or half-sent message fails and reconnects cleanly. Returns
/// `Ok(None)` when `shutdown` is signalled.
fn read_zmtp_message(
    stream: &mut TcpStream,
    shutdown_rx: BorrowedFd<'_>,
    shutdown: &AtomicBool,
) -> io::Result<Option<Vec<Vec<u8>>>> {
    use io::Read as _;

    let mut frames = Vec::new();
    loop {
        if shutdown.load(Ordering::Acquire) {
            return Ok(None);
        }
        let (flags, body) = if frames.is_empty() {
            loop {
                if shutdown.load(Ordering::Acquire) {
                    return Ok(None);
                }
                let mut fds = [
                    PollFd::new(stream, PollFlags::IN),
                    PollFd::new(&shutdown_rx, PollFlags::IN),
                ];
                match poll(&mut fds, None) {
                    Ok(_) => {
                        if !fds[1].revents().is_empty() || shutdown.load(Ordering::Acquire) {
                            return Ok(None);
                        }
                        if !fds[0].revents().is_empty() {
                            break;
                        }
                    }
                    Err(rustix::io::Errno::INTR) => continue,
                    Err(err) => return Err(err.into()),
                }
            }
            // Once data or EOF is ready on the socket, bound the frame/message with `IO_TIMEOUT`.
            stream.set_read_timeout(Some(IO_TIMEOUT))?;
            let mut header = [0_u8; 1];
            match stream.read(&mut header) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "ZMTP peer closed connection",
                    ));
                }
                Ok(_) => read_zmtp_frame_rest(stream, header[0])?,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        } else {
            read_zmtp_frame(stream)?
        };

        if flags & 0x04 != 0 {
            if body.first().copied() == Some(4) && body.get(1..5) == Some(b"PING") {
                let mut pong = Vec::with_capacity(body.len());
                pong.push(4);
                pong.extend_from_slice(b"PONG");
                if body.len() > 7 {
                    pong.extend_from_slice(&body[7..]);
                }
                let _ = write_zmtp_frame(stream, 0x04, &pong);
            }
            continue;
        }
        frames.push(body);
        if flags & 0x01 == 0 {
            return Ok(Some(frames));
        }
    }
}

/// The subscription's thread: connects to `endpoint` via pure-Rust ZMTP 3.0 SUB over TCP and
/// sends each batch until `shutdown` is signalled or the receiver drops.
fn subscribe(
    endpoint: &str,
    sender: &mpsc::Sender<(u64, Vec<ObjectEvent>)>,
    wake: &OwnedFd,
    shutdown_rx: &OwnedFd,
    shutdown: &AtomicBool,
) {
    let address = endpoint.strip_prefix("tcp://").unwrap_or(endpoint);
    while !shutdown.load(Ordering::Acquire) {
        let mut stream = match connect_with_timeout(address, CONNECT_TIMEOUT, shutdown) {
            Ok(stream) => stream,
            Err(error) => {
                if shutdown.load(Ordering::Acquire) {
                    return;
                }
                tracing::debug!(%error, endpoint, "Mooncake's master publishes no events yet");
                if wait_reconnect(RECONNECT, shutdown_rx.as_fd(), shutdown) {
                    return;
                }
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        if let Err(error) = zmtp_sub_handshake(&mut stream) {
            if shutdown.load(Ordering::Acquire) {
                return;
            }
            tracing::debug!(%error, endpoint, "ZMTP handshake with Mooncake's master failed");
            if wait_reconnect(RECONNECT, shutdown_rx.as_fd(), shutdown) {
                return;
            }
            continue;
        }
        tracing::info!(endpoint, "subscribed to Mooncake's object events");

        loop {
            let frames = match read_zmtp_message(&mut stream, shutdown_rx.as_fd(), shutdown) {
                Ok(Some(frames)) => frames,
                Ok(None) => return,
                Err(error) => {
                    if shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    tracing::warn!(%error, endpoint, "the subscription to Mooncake's events failed");
                    break;
                }
            };
            let [_, sequence, payload] = frames.as_slice() else {
                tracing::debug!(frames = frames.len(), "an event message of another shape");
                continue;
            };
            let Ok(sequence) = <[u8; 8]>::try_from(sequence.as_slice()).map(u64::from_be_bytes)
            else {
                tracing::debug!("an event batch without its sequence number");
                continue;
            };
            let events = match decode(payload) {
                Ok(events) => events,
                Err(error) => {
                    tracing::debug!(%error, "an event batch that does not decode");
                    continue;
                }
            };
            if sender.send((sequence, events)).is_err() {
                return;
            }
            let _ = rustix::io::write(wake, &[1]);
        }
        if wait_reconnect(RECONNECT, shutdown_rx.as_fd(), shutdown) {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read as _, Write as _};
    use std::time::Instant;

    use super::*;

    fn object(key: u8, layout: u8, heads: &str) -> String {
        format!(
            "{PREFIX}{}_{}_{heads}",
            Key([key; 32]).hex(),
            Key([layout; 32]).hex()
        )
    }

    /// A batch as the master packs it (`kv_event_publisher.cpp`, `event_type` + `object_key` +
    /// `medium`, alongside ignored auxiliary metadata fields).
    fn batch(events: &[(&str, &str, &str)]) -> Vec<u8> {
        use rmp::encode::{write_array_len, write_map_len, write_nil, write_str, write_uint};

        let mut out = Vec::new();
        write_array_len(&mut out, 3).unwrap();
        write_uint(&mut out, 1_795_012_729_927).unwrap();
        write_array_len(&mut out, events.len() as u32).unwrap();
        for (kind, key, medium) in events {
            write_map_len(&mut out, 5).unwrap();
            write_str(&mut out, "event_id").unwrap();
            write_uint(&mut out, 1).unwrap();
            write_str(&mut out, "event_type").unwrap();
            write_str(&mut out, kind).unwrap();
            write_str(&mut out, "medium").unwrap();
            write_str(&mut out, medium).unwrap();
            write_str(&mut out, "object_key").unwrap();
            write_str(&mut out, key).unwrap();
            write_str(&mut out, "parent_hash").unwrap();
            write_nil(&mut out).unwrap();
        }
        write_uint(&mut out, 0).unwrap();
        out
    }

    /// The store holds a page while any object of its key stands, on any medium; another
    /// client's object counts for nothing.
    #[test]
    fn the_store_holds_a_page_while_any_object_of_its_key_stands() {
        let (part0, part1) = (object(1, 9, "0-2"), object(1, 9, "2-2"));
        let second = object(2, 9, "0-2");
        let mut store = Store::default();
        let stored = decode(&batch(&[
            ("stored", &part0, "cpu"),
            ("stored", &part1, "cpu"),
            ("stored", &second, "cpu"),
            ("stored", "0x1a2b", "cpu"),
        ]))
        .unwrap();
        assert_eq!(stored.len(), 3);
        store.apply(1, &stored);
        let chain = [Key([1; 32]), Key([2; 32]), Key([3; 32])];
        assert_eq!(store.leading(&chain), 2);

        store.apply(2, &decode(&batch(&[("removed", &part0, "cpu")])).unwrap());
        assert_eq!(store.leading(&chain), 2);
        store.apply(3, &decode(&batch(&[("removed", &part1, "cpu")])).unwrap());
        assert_eq!(store.leading(&chain), 0);
        assert_eq!(store.leading(&[Key([2; 32])]), 1);
    }

    /// `parse_object_key` preserves layout and KV head slice fields and rejects truncated or
    /// malformed keys so unrelated representations never alias.
    #[test]
    fn parse_object_key_validates_full_layout_and_head_suffix() {
        let valid = object(1, 9, "4-2");
        assert_eq!(
            parse_object_key(&valid),
            Some(ObjectKey {
                page: Key([1; 32]),
                shape: ObjectShape {
                    layout: Key([9; 32]),
                    kv_head_offset: 4,
                    kv_head_count: 2,
                },
            })
        );

        let page_hex = Key([1; 32]).hex();
        let layout_hex = Key([9; 32]).hex();
        // Missing layout/heads suffix.
        assert_eq!(parse_object_key(&format!("{PREFIX}{page_hex}")), None);
        // Truncated layout.
        assert_eq!(
            parse_object_key(&format!("{PREFIX}{page_hex}_abcd_0-2")),
            None
        );
        // Zero head count.
        assert_eq!(
            parse_object_key(&format!("{PREFIX}{page_hex}_{layout_hex}_0-0")),
            None
        );
        // Trailing garbage.
        assert_eq!(
            parse_object_key(&format!("{PREFIX}{page_hex}_{layout_hex}_0-2_extra")),
            None
        );
    }

    /// Queries filtered by deployment shape do not produce false cache hits across different
    /// dtypes/layouts or tensor-parallel head slices, and require all parts of a region.
    #[test]
    fn store_isolates_hits_across_layouts_and_tp_head_slices() {
        let mut store = Store::default();
        // Stored by TP=2 with layout 1 (parts 0-2 and 2-2).
        let tp2_p0 = object(1, 1, "0-2");
        let tp2_p1 = object(1, 1, "2-2");
        store.apply(
            1,
            &decode(&batch(&[
                ("stored", &tp2_p0, "cpu"),
                ("stored", &tp2_p1, "cpu"),
            ]))
            .unwrap(),
        );
        let chain = [Key([1; 32])];

        // Exact matching TP=2 + layout 1 hits.
        let tp2_layout1 = vec![vec![
            ObjectShape {
                layout: Key([1; 32]),
                kv_head_offset: 0,
                kv_head_count: 2,
            },
            ObjectShape {
                layout: Key([1; 32]),
                kv_head_offset: 2,
                kv_head_count: 2,
            },
        ]];
        assert_eq!(store.leading_matching(&chain, &tp2_layout1), 1);

        // Different dtype/layout (layout 2) misses.
        let tp2_layout2 = vec![vec![
            ObjectShape {
                layout: Key([2; 32]),
                kv_head_offset: 0,
                kv_head_count: 2,
            },
            ObjectShape {
                layout: Key([2; 32]),
                kv_head_offset: 2,
                kv_head_count: 2,
            },
        ]];
        assert_eq!(store.leading_matching(&chain, &tp2_layout2), 0);

        // Different TP sharding (TP=1: 0-4) with same layout misses.
        let tp1_layout1 = vec![vec![ObjectShape {
            layout: Key([1; 32]),
            kv_head_offset: 0,
            kv_head_count: 4,
        }]];
        assert_eq!(store.leading_matching(&chain, &tp1_layout1), 0);

        // Removing one TP=2 shard drops the TP=2 match even while the other shard remains.
        store.apply(2, &decode(&batch(&[("removed", &tp2_p1, "cpu")])).unwrap());
        assert_eq!(store.leading_matching(&chain, &tp2_layout1), 0);
    }

    /// A batch numbered below the last is a master that restarted: what the store held is
    /// forgotten.
    #[test]
    fn a_restarted_master_starts_the_store_anew() {
        let mut store = Store::default();
        let first = object(1, 9, "0-4");
        store.apply(5, &decode(&batch(&[("stored", &first, "cpu")])).unwrap());
        store.apply(1, &[]);
        assert_eq!(store.leading(&[Key([1; 32])]), 0);
    }

    /// Dropping `Subscription` joins its background thread promptly even while connected to an
    /// idle ZMTP PUB server that sends no further frames.
    #[test]
    fn subscription_shuts_down_and_joins_promptly_against_idle_peer() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let (connected_tx, connected_rx) = mpsc::channel::<()>();

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let mut peer = [0_u8; 64];
            let _ = stream.read_exact(&mut peer);
            let _ = stream.write_all(&zmtp_greeting());

            // Read client READY and reply with PUB READY.
            let _ = read_zmtp_frame(&mut stream);
            let mut ready = Vec::new();
            ready.push(5);
            ready.extend_from_slice(b"READY");
            ready.push(11);
            ready.extend_from_slice(b"Socket-Type");
            ready.extend_from_slice(&3_u32.to_be_bytes());
            ready.extend_from_slice(b"PUB");
            let _ = write_zmtp_frame(&mut stream, 0x04, &ready);
            // Read client subscription frame.
            let _ = read_zmtp_frame(&mut stream);
            let _ = connected_tx.send(());

            // Hold socket open silently until peer closes.
            let mut buf = [0_u8; 16];
            let _ = stream.read(&mut buf);
        });

        let subscription = Subscription::start(endpoint).unwrap();
        connected_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let started = Instant::now();
        drop(subscription);
        assert!(
            started.elapsed() < Duration::from_millis(200),
            "Subscription::drop must wake event-driven poll immediately without periodic read timeouts"
        );
        server.join().unwrap();
    }
}
