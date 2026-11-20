//! `uniserve-download`: dedicated subprocess backend for Hugging Face Hub downloads and
//! SSRF-checked HTTP fetches.
//!
//! Reads one JSON [`download::Request`] per line on stdin and writes one JSON
//! [`download::Response`] per line on stdout.

use std::io::{self, BufRead as _, Write as _};

use download::protocol::{Request, Response, dispatch};

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Request>(&line) {
            Ok(request) => dispatch(request).await,
            Err(error) => Response::Error {
                message: format!("invalid request JSON: {error}"),
            },
        };
        serde_json::to_writer(&mut out, &response)?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}
