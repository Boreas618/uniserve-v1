//! `uniserve-media`: dedicated subprocess codec/probe/mux backend wrapping FFmpeg.
//!
//! Reads one JSON [`media::subprocess::Request`] per line on stdin and writes one JSON
//! [`media::subprocess::Response`] per line on stdout.

use std::io::{self, BufRead as _, Write as _};

use media::subprocess::{Request, Response, Service};

fn main() -> io::Result<()> {
    let service = Service::new();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Request>(&line) {
            Ok(request) => service.dispatch(request),
            Err(error) => Response::Error {
                message: format!("invalid request JSON: {error}"),
            },
        };
        serde_json::to_writer(&mut out, &response).map_err(io::Error::other)?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}
