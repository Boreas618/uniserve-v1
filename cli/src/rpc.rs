//! Shared Unix-socket JSON-line RPC helpers for talking to a local `hlse` daemon.

use std::io::{BufRead as _, BufReader, ErrorKind, Read as _, Write as _};
use std::ops::ControlFlow;
use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use daemon::connections::command::{Report, Submit};
use service::UnixSocket;

/// Maximum bytes accepted in one newline-delimited JSON [`Report`] line from the daemon.
const MAX_REPORT_LINE_BYTES: usize = 16 << 20;

/// Connects to the daemon command socket at `socket`.
///
/// Returns `Ok(None)` only when no daemon is listening (`NotFound` or `ConnectionRefused`).
/// Permission errors and other I/O failures propagate immediately instead of masquerading as an
/// absent daemon.
pub(crate) fn connect_optional(socket: &Path) -> Result<Option<UnixSocket>> {
    match UnixSocket::connect(socket) {
        Ok(stream) => Ok(Some(stream)),
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::NotFound | ErrorKind::ConnectionRefused
            ) =>
        {
            Ok(None)
        }
        Err(error) => Err(error)
            .with_context(|| format!("connecting to the daemon socket at {}", socket.display())),
    }
}

/// Serializes `submit` as a single newline-delimited JSON line and writes it to `stream`.
pub(crate) fn send_submit(stream: &mut UnixSocket, submit: &Submit, context: &str) -> Result<()> {
    let mut line = serde_json::to_vec(submit).context("encoding the daemon command")?;
    line.push(b'\n');
    stream
        .write_all(&line)
        .with_context(|| context.to_owned())?;
    Ok(())
}

/// Reads one newline-delimited UTF-8 line bounded to `limit` payload bytes (excluding trailing
/// `\n` or `\r\n`).
///
/// Returns `Ok(None)` cleanly on EOF before any bytes are read. Fails without unbounded allocation
/// if a peer sends more than `limit` payload bytes without a newline delimiter.
fn read_bounded_line<R: std::io::BufRead>(
    reader: &mut R,
    limit: usize,
    context: &str,
) -> Result<Option<String>> {
    let mut raw = Vec::new();
    // Read at most `limit` payload bytes + `\r\n` + 1 sentinel byte to detect overflow without
    // unbounded allocation while accepting lines of exact length `limit` followed by `\n`/`\r\n`.
    let max_wire = limit.saturating_add(2);
    let read = reader
        .take(max_wire.saturating_add(1) as u64)
        .read_until(b'\n', &mut raw)
        .with_context(|| context.to_owned())?;
    if read == 0 {
        return Ok(None);
    }
    if raw.last() == Some(&b'\n') {
        raw.pop();
        if raw.last() == Some(&b'\r') {
            raw.pop();
        }
    }
    ensure!(
        raw.len() <= limit,
        "{context}: daemon report line exceeded {limit}-byte bound"
    );
    let text = String::from_utf8(raw).with_context(|| format!("{context}: invalid UTF-8"))?;
    Ok(Some(text))
}

/// Reads a single JSON-line [`Report`] from `stream`.
pub(crate) fn read_one_report(stream: UnixSocket, context: &str) -> Result<Report> {
    let mut reader = BufReader::new(stream);
    let response = read_bounded_line(&mut reader, MAX_REPORT_LINE_BYTES, context)?
        .with_context(|| format!("{context}: daemon closed the socket without replying"))?;
    serde_json::from_str::<Report>(&response).with_context(|| format!("{context}: {response}"))
}

/// Streams JSON-line [`Report`]s from `stream` into `on_report` until `on_report` returns
/// [`ControlFlow::Break`] or the daemon closes the socket.
pub(crate) fn read_reports<T>(
    stream: UnixSocket,
    mut on_report: impl FnMut(Report) -> Result<ControlFlow<T>>,
) -> Result<Option<T>> {
    let mut reader = BufReader::new(stream);
    while let Some(line) = read_bounded_line(
        &mut reader,
        MAX_REPORT_LINE_BYTES,
        "reading the daemon's report",
    )? {
        let report: Report = serde_json::from_str(&line)
            .with_context(|| format!("reading the daemon's report {line}"))?;
        if let ControlFlow::Break(value) = on_report(report)? {
            return Ok(Some(value));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connect_optional_distinguishes_absent_socket_from_non_socket_errors() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("hlse-nonexistent-command-socket-test.sock");
        assert!(connect_optional(&missing).unwrap().is_none());

        // A path whose parent is a regular file fails with ENOTDIR, which must propagate rather
        // than being collapsed into `Ok(None)` like NotFound / ConnectionRefused.
        let file = tempfile::NamedTempFile::new().unwrap();
        let invalid = file.path().join("daemon.sock");
        let err = connect_optional(&invalid).unwrap_err();
        assert!(
            err.to_string().contains("connecting to the daemon socket"),
            "{err:#}"
        );
    }

    #[test]
    fn send_submit_and_read_one_report_round_trip() {
        let (mut client, mut server) = UnixSocket::pair().unwrap();
        let submit = Submit::Stats {
            names: vec!["tokens".to_owned()],
            last_s: 60.0,
            every_s: 5.0,
        };
        send_submit(&mut client, &submit, "sending stats").unwrap();

        let mut line = String::new();
        BufReader::new(&mut server).read_line(&mut line).unwrap();
        let decoded: Submit = serde_json::from_str(&line).unwrap();
        assert!(matches!(decoded, Submit::Stats { names, .. } if names == ["tokens"]));

        let reply = serde_json::to_string(&Report::Series {
            lines: vec!["tokens: 42".to_owned()],
        })
        .unwrap();
        writeln!(server, "{reply}").unwrap();
        drop(server);

        let report = read_one_report(client, "reading stats").unwrap();
        assert!(matches!(report, Report::Series { lines } if lines == ["tokens: 42"]));
    }

    #[test]
    fn bounded_line_reader_rejects_oversized_frame_without_unbounded_allocation() {
        // Exact `limit` payload bytes followed by `\n` or `\r\n` must be accepted.
        let exact_lf = format!("{}\n", "x".repeat(64));
        let mut cursor = std::io::Cursor::new(exact_lf.into_bytes());
        let line = read_bounded_line(&mut cursor, 64, "reading test report")
            .unwrap()
            .expect("exact limit + LF accepted");
        assert_eq!(line.len(), 64);

        let exact_crlf = format!("{}\r\n", "y".repeat(64));
        let mut cursor = std::io::Cursor::new(exact_crlf.into_bytes());
        let line = read_bounded_line(&mut cursor, 64, "reading test report")
            .unwrap()
            .expect("exact limit + CRLF accepted");
        assert_eq!(line.len(), 64);

        // `limit + 1` payload bytes followed by `\n` must be rejected.
        let one_over = format!("{}\n", "z".repeat(65));
        let mut cursor = std::io::Cursor::new(one_over.into_bytes());
        let err = read_bounded_line(&mut cursor, 64, "reading test report").unwrap_err();
        assert!(
            err.to_string().contains("exceeded 64-byte bound"),
            "{err:#}"
        );

        // Unterminated oversized input must fail without unbounded allocation.
        let oversized = vec![b'a'; 128];
        let mut cursor = std::io::Cursor::new(oversized);
        let err = read_bounded_line(&mut cursor, 64, "reading test report").unwrap_err();
        assert!(
            err.to_string().contains("exceeded 64-byte bound"),
            "{err:#}"
        );
    }
}
