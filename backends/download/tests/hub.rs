//! Hugging Face Hub checkpoint resolution (`download::HubSource`) against a loopback stand-in for
//! the Hub endpoint (`HF_ENDPOINT`): what a resolution returns as a checkpoint, which names it
//! lets become paths, and how long it waits for a Hub that stops answering.
//!
//! The stub serves a revision's listing (`/api/models/<repo>/revision/<rev>?blobs=true`) and each
//! file's `resolve` URL the way the Hub does (sizes, blob ids and LFS digests in the listing;
//! `Range` requests answered with `206` and `Content-Range`). Nothing leaves the host.

#![cfg(test)]

use std::io::{BufRead as _, BufReader, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use download::{CheckpointSource as _, HubSettings, HubSource};
use sha2::{Digest as _, Sha256};

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

/// How the stub answers a request for one file.
#[derive(Clone)]
enum Answer {
    /// The file's bytes, from the requested offset.
    Bytes,
    /// A server error.
    Fail,
    /// The response's headers and the first `n` bytes, then the connection closes.
    Cut(usize),
    /// The response's headers, then nothing.
    Stall,
}

/// One file the stub lists and serves.
#[derive(Clone)]
struct Served {
    name: String,
    bytes: Vec<u8>,
    /// Listed as an LFS file with this SHA-256 (the bytes' own unless a test states another).
    lfs: Option<String>,
    answer: Answer,
}

impl Served {
    fn new(name: &str, bytes: &[u8]) -> Self {
        Self {
            name: name.to_owned(),
            bytes: bytes.to_vec(),
            lfs: None,
            answer: Answer::Bytes,
        }
    }

    /// The file listed as LFS content with its true SHA-256.
    fn lfs(mut self) -> Self {
        self.lfs = Some(hex(&Sha256::digest(&self.bytes)));
        self
    }

    fn answered(mut self, answer: Answer) -> Self {
        self.answer = answer;
        self
    }
}

/// The listing the stub returns.
#[derive(Clone)]
enum Listing {
    /// `sha` and the served files.
    Files(&'static str),
    /// The response's headers and nothing more.
    Stall,
}

/// A request the stub saw: its path and its `Range` header.
#[derive(Clone, Debug)]
struct Seen {
    path: String,
    range: Option<String>,
}

/// A loopback stand-in for the Hub and every request it saw.
struct Stub {
    endpoint: String,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Stub {
    fn start(listing: Listing, files: Vec<Served>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&seen);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { return };
                let (listing, files, recorded) =
                    (listing.clone(), files.clone(), Arc::clone(&recorded));
                // Each connection on its own thread, so a stalled answer holds only its own.
                std::thread::spawn(move || answer(stream, &listing, &files, &recorded));
            }
        });
        Self { endpoint, seen }
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

fn answer(stream: TcpStream, listing: &Listing, files: &[Served], seen: &Mutex<Vec<Seen>>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
    let mut range = None;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).unwrap_or(0) == 0 || header == "\r\n" {
            break;
        }
        if let Some(value) = header.to_ascii_lowercase().strip_prefix("range: bytes=") {
            range = Some(value.trim().to_owned());
        }
    }
    seen.lock().unwrap().push(Seen {
        path: path.clone(),
        range: range.clone(),
    });

    let mut out = stream;
    let head = |out: &mut TcpStream, status: &str, headers: &[String], length: usize| {
        let mut text = format!("HTTP/1.1 {status}\r\nconnection: close\r\n");
        for header in headers {
            text.push_str(header);
            text.push_str("\r\n");
        }
        text.push_str(&format!("content-length: {length}\r\n\r\n"));
        let _ = out.write_all(text.as_bytes());
        let _ = out.flush();
    };

    if path.starts_with("/api/models/") {
        let sha = match listing {
            Listing::Files(sha) => sha,
            Listing::Stall => {
                head(&mut out, "200 OK", &[], 100);
                std::thread::sleep(Duration::from_secs(30));
                return;
            }
        };
        let siblings: Vec<String> = files
            .iter()
            .map(|file| {
                let lfs = file.lfs.as_ref().map_or_else(String::new, |sha256| {
                    format!(
                        ",\"lfs\":{{\"sha256\":\"{sha256}\",\"size\":{},\"pointerSize\":134}}",
                        file.bytes.len()
                    )
                });
                format!(
                    "{{\"rfilename\":{},\"size\":{},\"blobId\":\"{}\"{lfs}}}",
                    serde_json::to_string(&file.name).unwrap(),
                    file.bytes.len(),
                    hex(&Sha256::digest(file.name.as_bytes()))[..40].to_owned(),
                )
            })
            .collect();
        let body = format!("{{\"sha\":{sha:?},\"siblings\":[{}]}}", siblings.join(","));
        head(&mut out, "200 OK", &[], body.len());
        let _ = out.write_all(body.as_bytes());
        return;
    }

    // `/<owner>/<name>/resolve/<sha>/<file>`.
    let Some(file) = path
        .split_once("/resolve/")
        .and_then(|(_, rest)| rest.split_once('/'))
        .and_then(|(_, name)| files.iter().find(|file| file.name == name))
    else {
        head(&mut out, "404 Not Found", &[], 0);
        return;
    };
    let start = range
        .as_deref()
        .and_then(|range| range.split('-').next())
        .and_then(|start| start.parse::<usize>().ok())
        .unwrap_or(0);
    let body = &file.bytes[start.min(file.bytes.len())..];
    let (status, headers) = if range.is_some() {
        let last = file.bytes.len().saturating_sub(1);
        (
            "206 Partial Content",
            vec![format!(
                "content-range: bytes {start}-{last}/{}",
                file.bytes.len()
            )],
        )
    } else {
        ("200 OK", Vec::new())
    };
    match file.answer {
        Answer::Bytes => {
            head(&mut out, status, &headers, body.len());
            let _ = out.write_all(body);
        }
        Answer::Fail => head(&mut out, "500 Internal Server Error", &[], 0),
        Answer::Cut(count) => {
            head(&mut out, status, &headers, body.len());
            let _ = out.write_all(&body[..count.min(body.len())]);
        }
        Answer::Stall => {
            head(&mut out, status, &headers, body.len());
            std::thread::sleep(Duration::from_secs(30));
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn settings(cache: &Path, endpoint: &str, timeout: Duration) -> HubSettings {
    HubSettings {
        cache: cache.to_path_buf(),
        fallback_caches: Vec::new(),
        endpoint: Some(endpoint.to_owned()),
        token: None,
        offline: false,
        timeout,
        listing_timeout: timeout,
    }
}

fn source(cache: &Path, endpoint: &str) -> HubSource {
    HubSource::with_settings(settings(cache, endpoint, Duration::from_secs(10)))
}

fn snapshot(cache: &Path) -> PathBuf {
    cache.join("models--org--model/snapshots").join(SHA)
}

/// A download that ends part-way is not a checkpoint: the resolution fails, a cache-only lookup
/// finds nothing, and the next resolution lists the revision again, fetches only what is missing
/// (resuming the cut file where it stopped) and returns the snapshot once every listed file is
/// present with its listed bytes. A resolution after that reads the snapshot without the Hub.
#[tokio::test]
async fn an_interrupted_download_resumes_and_is_complete_only_once_every_file_is_present() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("hub");
    let config = Served::new("config.json", b"{\"max_position_embeddings\": 4096}");
    let weights: Vec<u8> = (0..20_000u32).map(|index| (index % 251) as u8).collect();
    let model = Served::new("model.safetensors", &weights).lfs();

    let cut = Stub::start(
        Listing::Files(SHA),
        vec![config.clone(), model.clone().answered(Answer::Cut(8_000))],
    );
    let first = source(&cache, &cut.endpoint)
        .resolve("org/model", None)
        .await;
    assert!(first.is_err(), "a cut transfer fails the resolution");
    assert_eq!(
        source(&cache, &cut.endpoint)
            .resolve_cached("org/model")
            .unwrap(),
        None,
        "the cache holds no complete snapshot of the revision"
    );

    let hub = Stub::start(Listing::Files(SHA), vec![config.clone(), model.clone()]);
    let resolved = source(&cache, &hub.endpoint)
        .resolve("org/model", None)
        .await
        .expect("the second resolution completes the snapshot");
    assert_eq!(resolved.directory, snapshot(&cache));
    assert_eq!(
        std::fs::read(resolved.directory.join("config.json")).unwrap(),
        config.bytes
    );
    assert_eq!(
        std::fs::read(resolved.directory.join("model.safetensors")).unwrap(),
        weights
    );
    let fetched: Vec<Seen> = hub
        .seen()
        .into_iter()
        .filter(|seen| seen.path.contains("/resolve/"))
        .collect();
    assert_eq!(
        fetched.len(),
        1,
        "only the missing file is fetched: {fetched:?}"
    );
    assert!(fetched[0].path.ends_with("/model.safetensors"));
    assert_eq!(
        fetched[0].range.as_deref(),
        Some("8000-"),
        "the cut file resumes where it stopped"
    );

    let before = hub.seen().len();
    let again = source(&cache, &hub.endpoint)
        .resolve("org/model", None)
        .await
        .unwrap();
    assert_eq!(again.directory, resolved.directory);
    assert_eq!(
        hub.seen().len(),
        before,
        "a complete snapshot needs no Hub request"
    );
}

/// A file whose bytes differ from what the listing states, or that fails at the Hub, never
/// enters the snapshot, and the snapshot is not complete.
#[tokio::test]
async fn a_file_that_differs_from_its_listing_is_refused() {
    let wrong_digest = Served::new("model.safetensors", &[7u8; 4096]).lfs();
    let wrong_digest = Served {
        lfs: Some("ab".repeat(32)),
        ..wrong_digest
    };
    let failing = Served::new("model.safetensors", &[7u8; 4096]).answered(Answer::Fail);
    for file in [wrong_digest, failing] {
        let root = tempfile::tempdir().unwrap();
        let cache = root.path().join("hub");
        let hub = Stub::start(
            Listing::Files(SHA),
            vec![Served::new("config.json", b"{}"), file],
        );
        let resolved = source(&cache, &hub.endpoint)
            .resolve("org/model", None)
            .await;
        assert!(resolved.is_err());
        assert!(!snapshot(&cache).join("model.safetensors").exists());
        assert_eq!(
            source(&cache, &hub.endpoint)
                .resolve_cached(&format!("org/model@{SHA}"))
                .unwrap(),
            None
        );
    }
}

/// A listed name that is not a relative path of plain segments, and a listed commit that is not a
/// commit id, fail the resolution before anything is written in their name.
#[tokio::test]
async fn listed_names_and_commits_that_leave_the_snapshot_are_refused() {
    let root = tempfile::tempdir().unwrap();
    let outside = root.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    let absolute = outside.join("placed.txt");

    for name in [
        "../../../../outside/escaped.txt".to_owned(),
        absolute.display().to_string(),
        "weights//shard.bin".to_owned(),
        "./config.json".to_owned(),
        "weights/../../escaped.txt".to_owned(),
        "nul\0.txt".to_owned(),
    ] {
        let cache = root.path().join("hub");
        let hub = Stub::start(
            Listing::Files(SHA),
            vec![Served::new(&name, b"placed by the Hub")],
        );
        let resolved = source(&cache, &hub.endpoint)
            .resolve("org/model", None)
            .await;
        assert!(resolved.is_err(), "{name:?} is refused");
        assert!(
            hub.seen()
                .iter()
                .all(|seen| !seen.path.contains("/resolve/")),
            "nothing is fetched for {name:?}"
        );
        assert!(
            !snapshot(&cache).exists(),
            "no snapshot is made for {name:?}"
        );
    }
    assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);

    let cache = root.path().join("hub-commit");
    let hub = Stub::start(
        Listing::Files("../../../elsewhere"),
        vec![Served::new("config.json", b"{}")],
    );
    let resolved = source(&cache, &hub.endpoint)
        .resolve("org/model", None)
        .await;
    assert!(resolved.is_err(), "a listed commit must be a commit id");
    assert!(!cache.join("models--org--model/refs/main").exists());
    assert!(!root.path().join("elsewhere").exists());
}

/// A Hub that stops sending, whether in the listing or in a file, fails the resolution within the
/// stated timeout rather than holding it.
#[tokio::test]
async fn a_hub_that_stops_sending_fails_the_resolution_within_its_timeout() {
    let timeout = Duration::from_millis(300);
    let stalls = [
        Stub::start(Listing::Stall, Vec::new()),
        Stub::start(
            Listing::Files(SHA),
            vec![Served::new("model.safetensors", &[1u8; 1024]).answered(Answer::Stall)],
        ),
    ];
    for hub in stalls {
        let root = tempfile::tempdir().unwrap();
        let started = Instant::now();
        let resolved = HubSource::with_settings(settings(root.path(), &hub.endpoint, timeout))
            .resolve("org/model", None)
            .await;
        let elapsed = started.elapsed();
        assert!(resolved.is_err());
        assert!(
            elapsed < Duration::from_secs(5),
            "the resolution ended after {elapsed:?}"
        );
    }
}
