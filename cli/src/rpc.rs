//! Shared Unix-socket JSON-line RPC helpers for talking to a local `hlse` daemon.

use std::io::{BufRead as _, BufReader, ErrorKind, Write as _};
use std::ops::ControlFlow;
use std::os::unix::net::UnixStream;
use std::path::Path;

use anyhow::{Context as _, Result};
use daemon::connections::command::{Report, Submit};

/// Connects to the daemon command socket at `socket`.
///
/// Returns `Ok(None)` only when no daemon is listening (`NotFound` or `ConnectionRefused`).
/// Permission errors and other I/O failures propagate immediately instead of masquerading as an
/// absent daemon.
pub(crate) fn connect_optional(socket: &Path) -> Result<Option<UnixStream>> {
    match UnixStream::connect(socket) {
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
pub(crate) fn send_submit(stream: &mut UnixStream, submit: &Submit, context: &str) -> Result<()> {
    let mut line = serde_json::to_vec(submit).context("encoding the daemon command")?;
    line.push(b'\n');
    stream
        .write_all(&line)
        .with_context(|| context.to_owned())?;
    Ok(())
}

/// Reads a single JSON-line [`Report`] from `stream`.
pub(crate) fn read_one_report(stream: UnixStream, context: &str) -> Result<Report> {
    let mut response = String::new();
    BufReader::new(stream)
        .read_line(&mut response)
        .with_context(|| context.to_owned())?;
    serde_json::from_str::<Report>(&response).with_context(|| format!("{context}: {response}"))
}

/// Streams JSON-line [`Report`]s from `stream` into `on_report` until `on_report` returns
/// [`ControlFlow::Break`] or the daemon closes the socket.
pub(crate) fn read_reports<T>(
    stream: UnixStream,
    mut on_report: impl FnMut(Report) -> Result<ControlFlow<T>>,
) -> Result<Option<T>> {
    let reader = BufReader::new(stream);
    for line in reader.lines() {
        let line = line.context("reading the daemon's report")?;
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
    use std::os::unix::net::UnixStream;

    use super::*;

    #[test]
    fn connect_optional_distinguishes_absent_socket_from_non_socket_errors() {
        let missing = std::env::temp_dir().join("hlse-nonexistent-command-socket-test.sock");
        let _ = std::fs::remove_file(&missing);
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
        let (mut client, mut server) = UnixStream::pair().unwrap();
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
}
