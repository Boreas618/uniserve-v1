//! Dynamo's TCP request plane, the worker's side (`lib/runtime/src/pipeline/network`): the
//! request frames a frontend sends to a worker's endpoint, acknowledged one by one, and the
//! response stream the worker opens back to the frontend's response server.
//!
//! A request frame is the endpoint's path (`u16` length, big-endian), the request's headers as a
//! JSON object (`u16` length) and its payload (`u32` length): a two-part message whose header is
//! the control message ([`wire::Control`]) and whose body is the request in the codec the
//! instance states, JSON here. Every frame is acknowledged as it is read, with an empty `u32`
//! length, or with the reason it is refused (`Server unavailable: ...`).
//!
//! A two-part message is its header's and its body's lengths and a checksum (`u64` each,
//! big-endian; the checksum 0, which a receiver does not check) followed by the header and the
//! body. The response stream is one TCP connection to the frontend's response server: the
//! handshake naming the stream's subject, the prologue, one data message per output, the data
//! message that completes the stream, and the sentinel. The frontend cancels the request on the
//! same connection, with a header message of `"stop"` or `"kill"`, after which the stream sends
//! nothing more.

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use super::wire;

/// The largest request frame a worker reads (Dynamo's default `DYN_TCP_MAX_MESSAGE_SIZE`).
const MAX_FRAME: usize = 32 << 20;

/// A request a frontend sent to an endpoint.
pub(super) struct Incoming {
    /// The endpoint's path, which names the worker ([`wire::endpoint_path`]).
    pub(super) path: String,
    pub(super) control: wire::Control,
    pub(super) request: wire::Request,
}

/// What takes each request: `Err` with the reason a frame is refused, which its acknowledgement
/// states.
pub(super) type Dispatch = Arc<dyn Fn(Incoming) -> Result<(), String> + Send + Sync>;

/// Serves `listener`'s connections, each frame of each passed to `dispatch`, until `stop`.
pub(super) async fn serve(listener: TcpListener, dispatch: Dispatch, stop: CancellationToken) {
    loop {
        let accepted = tokio::select! {
            () = stop.cancelled() => return,
            accepted = listener.accept() => accepted,
        };
        let Ok((stream, peer)) = accepted else {
            continue;
        };
        let dispatch = Arc::clone(&dispatch);
        let stop = stop.clone();
        tokio::spawn(async move {
            tokio::select! {
                () = stop.cancelled() => {}
                result = connection(stream, &dispatch) => {
                    if let Err(error) = result {
                        debug!(%peer, "a request-plane connection ended: {error:#}");
                    }
                }
            }
        });
    }
}

/// Reads the frames of one frontend connection and acknowledges each.
async fn connection(mut stream: TcpStream, dispatch: &Dispatch) -> Result<()> {
    loop {
        let mut length = [0u8; 2];
        if stream.read_exact(&mut length).await.is_err() {
            return Ok(());
        }
        let path = read_text(&mut stream, usize::from(u16::from_be_bytes(length))).await?;
        // The headers (the path again, the request's id, its trace) state nothing the worker
        // serves by: they are read past.
        stream.read_exact(&mut length).await?;
        read_bytes(&mut stream, usize::from(u16::from_be_bytes(length))).await?;
        let mut payload_length = [0u8; 4];
        stream.read_exact(&mut payload_length).await?;
        let payload_length = u32::from_be_bytes(payload_length) as usize;
        if payload_length > MAX_FRAME {
            bail!("a request frame of {payload_length} bytes is over {MAX_FRAME}");
        }
        let payload = read_bytes(&mut stream, payload_length).await?;

        let refused = match parts(&payload) {
            Ok((header, body)) => match incoming(path, header, body) {
                Ok(incoming) => dispatch(incoming).err(),
                Err(error) => Some(format!("{error:#}")),
            },
            Err(error) => Some(format!("{error:#}")),
        };
        match refused {
            None => stream.write_all(&0u32.to_be_bytes()).await?,
            Some(reason) => {
                let reason = format!("Server unavailable: {reason}");
                let length = u32::try_from(reason.len()).unwrap_or(u32::MAX);
                stream.write_all(&length.to_be_bytes()).await?;
                stream.write_all(reason.as_bytes()).await?;
            }
        }
    }
}

async fn read_bytes(stream: &mut TcpStream, length: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; length];
    stream.read_exact(&mut bytes).await?;
    Ok(bytes)
}

async fn read_text(stream: &mut TcpStream, length: usize) -> Result<String> {
    String::from_utf8(read_bytes(stream, length).await?).context("an endpoint path is not UTF-8")
}

/// Parses and validates the `(header, body)` lengths of a two-part frame prefix against
/// `max_bytes`, rejecting overflow or oversized payloads before allocation.
fn decode_two_part_lengths(lengths: &[u8; 24], max_bytes: usize) -> Result<(usize, usize)> {
    let header = u64::from_be_bytes([
        lengths[0], lengths[1], lengths[2], lengths[3], lengths[4], lengths[5], lengths[6],
        lengths[7],
    ]);
    let body = u64::from_be_bytes([
        lengths[8],
        lengths[9],
        lengths[10],
        lengths[11],
        lengths[12],
        lengths[13],
        lengths[14],
        lengths[15],
    ]);
    let header = usize::try_from(header).context("a two-part header length")?;
    let body = usize::try_from(body).context("a two-part body length")?;
    let total = header
        .checked_add(body)
        .context("a two-part message length overflows")?;
    if total > max_bytes {
        bail!("a two-part frame of {total} bytes is over {max_bytes}");
    }
    Ok((header, body))
}

/// Reads one control message frame from a frontend response connection, validating its declared
/// length against `max_bytes` before allocating. Returns `Ok(None)` on clean EOF.
async fn read_control_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>> {
    let mut lengths = [0u8; 24];
    match reader.read_exact(&mut lengths).await {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let (header, body) = decode_two_part_lengths(&lengths, max_bytes)?;
    let mut bytes = vec![0u8; header + body];
    reader.read_exact(&mut bytes).await?;
    Ok(serde_json::from_slice(&bytes[..header]).ok())
}

/// The header and body of a two-part message.
fn parts(message: &[u8]) -> Result<(&[u8], &[u8])> {
    let prefix: &[u8; 24] = message
        .get(..24)
        .context("a two-part message shorter than its lengths")?
        .try_into()?;
    let rest = &message[24..];
    let (header, body) = decode_two_part_lengths(prefix, rest.len())?;
    if rest.len() != header + body {
        bail!(
            "a two-part message states {header} and {body} bytes and holds {}",
            rest.len()
        );
    }
    Ok(rest.split_at(header))
}

fn incoming(path: String, header: &[u8], body: &[u8]) -> Result<Incoming> {
    let control: wire::Control =
        serde_json::from_slice(header).context("the request's control message")?;
    if control
        .payload_codec
        .as_deref()
        .is_some_and(|codec| codec != "json")
    {
        bail!("the worker reads JSON requests, as its instance states");
    }
    let request: wire::Request = serde_json::from_slice(body).context("the request")?;
    Ok(Incoming {
        path,
        control,
        request,
    })
}

/// A two-part message of `header` and `body`.
pub(super) fn message(header: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + header.len() + body.len());
    out.extend_from_slice(&(header.len() as u64).to_be_bytes());
    out.extend_from_slice(&(body.len() as u64).to_be_bytes());
    out.extend_from_slice(&0u64.to_be_bytes());
    out.extend_from_slice(header);
    out.extend_from_slice(body);
    out
}

/// Streams `outputs` (each a data frame's JSON) to the frontend at `control`'s response
/// server until the channel closes, then completes the stream. A `"stop"` or `"kill"` from the
/// frontend cancels `cancel` and ends the stream there, as Dynamo's streams end; the stream also
/// ends, unfinished, when `cancel` is cancelled otherwise.
pub(super) async fn respond(
    control: &wire::Control,
    mut outputs: mpsc::Receiver<Value>,
    cancel: CancellationToken,
) -> Result<()> {
    if control.connection_info.transport != "tcp_server" {
        bail!(
            "the response plane `{}` is not TCP",
            control.connection_info.transport
        );
    }
    let home: wire::Home = serde_json::from_str(&control.connection_info.info)
        .context("the response stream's connection")?;
    if home.stream_type != "response" || home.context != control.id {
        bail!("the response connection names another stream");
    }
    let stream = TcpStream::connect(&home.address).await.with_context(|| {
        format!(
            "connecting to the frontend's response server {}",
            home.address
        )
    })?;
    let (mut reader, mut writer) = stream.into_split();

    // The frontend's control messages: a cancellation, which ends the stream.
    let watching = cancel.clone();
    let watch = tokio::spawn(async move {
        loop {
            match read_control_frame(&mut reader, MAX_FRAME).await {
                Ok(Some(control)) if matches!(control.as_str(), "stop" | "kill") => {
                    watching.cancel();
                    return;
                }
                Ok(Some(_)) => {}
                Ok(None) => return,
                Err(error) => {
                    warn!(
                        error = %error,
                        "ending response stream watch after invalid control frame"
                    );
                    return;
                }
            }
        }
    });

    let handshake = json!({"subject": home.subject, "stream_type": "response"});
    writer
        .write_all(&message(&serde_json::to_vec(&handshake)?, &[]))
        .await?;
    writer
        .write_all(&message(&serde_json::to_vec(&json!({"error": null}))?, &[]))
        .await?;
    loop {
        let output = tokio::select! {
            () = cancel.cancelled() => {
                watch.abort();
                return Ok(());
            }
            output = outputs.recv() => output,
        };
        match output {
            Some(output) => {
                writer
                    .write_all(&message(&[], &serde_json::to_vec(&output)?))
                    .await?;
            }
            None => break,
        }
    }
    writer
        .write_all(&message(&[], &serde_json::to_vec(&wire::complete())?))
        .await?;
    writer
        .write_all(&message(&serde_json::to_vec(&json!("sentinel"))?, &[]))
        .await?;
    writer.flush().await?;
    // The frontend closes the stream once it read the sentinel.
    let closed = tokio::time::timeout(std::time::Duration::from_secs(10), watch).await;
    if closed.is_err() {
        warn!(
            subject = home.subject,
            "the frontend kept the response stream open after its end"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tokio::io::AsyncWriteExt as _;

    use super::{MAX_FRAME, decode_two_part_lengths, message, parts, read_control_frame};

    #[test]
    fn a_two_part_message_splits_into_its_header_and_body() {
        let encoded = message(b"head", b"body!");
        assert_eq!(&encoded[16..24], &[0; 8], "no checksum");
        assert_eq!(parts(&encoded).unwrap(), (&b"head"[..], &b"body!"[..]));
        assert!(parts(&encoded[..encoded.len() - 1]).is_err());
        assert!(parts(&encoded[..20]).is_err());
    }

    #[test]
    fn decode_two_part_lengths_rejects_oversized_and_overflowing_frames() {
        let mut oversized = [0u8; 24];
        oversized[..8].copy_from_slice(&((MAX_FRAME as u64) + 1).to_be_bytes());
        assert!(decode_two_part_lengths(&oversized, MAX_FRAME).is_err());

        let mut overflowing = [0u8; 24];
        overflowing[..8].copy_from_slice(&u64::MAX.to_be_bytes());
        overflowing[8..16].copy_from_slice(&1u64.to_be_bytes());
        assert!(decode_two_part_lengths(&overflowing, MAX_FRAME).is_err());
    }

    #[tokio::test]
    async fn read_control_frame_rejects_oversized_header_without_allocating() {
        let (mut client, mut server) = tokio::io::duplex(64);
        let mut prefix = [0u8; 24];
        prefix[..8].copy_from_slice(&(u64::MAX / 2).to_be_bytes());
        prefix[8..16].copy_from_slice(&(u64::MAX / 2).to_be_bytes());
        client.write_all(&prefix).await.unwrap();
        drop(client);

        let error = read_control_frame(&mut server, MAX_FRAME)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("over"), "{error}");
    }

    #[tokio::test]
    async fn read_control_frame_reads_stop_and_clean_eof() {
        let (mut client, mut server) = tokio::io::duplex(128);
        let stop = message(br#""stop""#, &[]);
        client.write_all(&stop).await.unwrap();
        drop(client);

        assert_eq!(
            read_control_frame(&mut server, MAX_FRAME).await.unwrap(),
            Some("stop".to_owned())
        );
        assert_eq!(
            read_control_frame(&mut server, MAX_FRAME).await.unwrap(),
            None
        );
    }
}
