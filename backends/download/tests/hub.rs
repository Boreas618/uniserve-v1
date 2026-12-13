//! Hugging Face Hub checkpoint resolution (`download::Hub`) against a loopback stand-in for
//! the Hub endpoint (`HF_ENDPOINT`): what a resolution returns as a checkpoint, which names it
//! lets become paths, how it resumes partial/full `.incomplete` blobs, and how long it waits for
//! a Hub that stops answering.
//!
//! The stub serves a revision's listing (`/api/models/<repo>/revision/<rev>?blobs=true`) and each
//! file's `resolve` URL the way the Hub does (sizes, Git blob SHA-1 ids and LFS SHA-256 digests in
//! the listing; `Range` requests answered with `206` and `Content-Range`, or `416` when out of
//! range). Nothing leaves the host.

#![cfg(test)]

use std::io::{BufRead as _, BufReader, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use download::{Hub, HubAsset, HubSettings, RetryConfig};
use sha2::{Digest as _, Sha256};

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

/// Computes the Git blob SHA-1 (`sha1("blob <len>\0" + bytes)`) for the test stub.
fn git_blob_sha1(bytes: &[u8]) -> String {
    let mut state: [u32; 5] = [
        0x6745_2301,
        0xefcd_ab89,
        0x98ba_dcfe,
        0x1032_5476,
        0xc3d2_e1f0,
    ];
    let mut data = format!("blob {}\0", bytes.len()).into_bytes();
    data.extend_from_slice(bytes);
    let bit_len = (data.len() as u64) * 8;
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in data.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = state;
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc),
                _ => (b ^ c ^ d, 0xca62_c1d6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    hex(&out)
}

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
    /// Optional override for the listed non-LFS Git blob SHA-1.
    blob_id: Option<String>,
    answer: Answer,
}

impl Served {
    fn new(name: &str, bytes: &[u8]) -> Self {
        Self {
            name: name.to_owned(),
            bytes: bytes.to_vec(),
            lfs: None,
            blob_id: None,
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
                let blob_id = file
                    .blob_id
                    .clone()
                    .unwrap_or_else(|| git_blob_sha1(&file.bytes));
                format!(
                    "{{\"rfilename\":{},\"size\":{},\"blobId\":\"{blob_id}\"{lfs}}}",
                    serde_json::to_string(&file.name).unwrap(),
                    file.bytes.len(),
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
    if range.is_some() && start >= file.bytes.len() {
        head(&mut out, "416 Range Not Satisfiable", &[], 0);
        return;
    }
    let body = &file.bytes[start..];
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
        retry: RetryConfig::default(),
    }
}

fn hub_client(cache: &Path, endpoint: &str) -> Hub {
    Hub::new(settings(cache, endpoint, Duration::from_secs(10))).unwrap()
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
    let asset = HubAsset::parse("org/model").unwrap();

    let cut = Stub::start(
        Listing::Files(SHA),
        vec![config.clone(), model.clone().answered(Answer::Cut(8_000))],
    );
    let first = hub_client(&cache, &cut.endpoint).snapshot(&asset).await;
    assert!(first.is_err(), "a cut transfer fails the resolution");
    assert_eq!(
        hub_client(&cache, &cut.endpoint)
            .try_cached_snapshot(&asset)
            .unwrap(),
        None,
        "the cache holds no complete snapshot of the revision"
    );

    let hub = Stub::start(Listing::Files(SHA), vec![config.clone(), model.clone()]);
    let resolved = hub_client(&cache, &hub.endpoint)
        .snapshot(&asset)
        .await
        .expect("the second resolution completes the snapshot");
    assert_eq!(resolved.directory(), snapshot(&cache));
    assert_eq!(
        std::fs::read(resolved.directory().join("config.json")).unwrap(),
        config.bytes
    );
    assert_eq!(
        std::fs::read(resolved.directory().join("model.safetensors")).unwrap(),
        weights
    );
    // Lock files belong under `<repo>/.locks/`, never polluting `blobs/`.
    let repo_dir = cache.join("models--org--model");
    assert!(repo_dir.join(".locks").is_dir());
    let blob_locks: Vec<_> = std::fs::read_dir(repo_dir.join("blobs"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "lock"))
        .collect();
    assert!(
        blob_locks.is_empty(),
        "blobs/ must not contain .lock files: {blob_locks:?}"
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
    let again = hub_client(&cache, &hub.endpoint)
        .snapshot(&asset)
        .await
        .unwrap();
    assert_eq!(again.directory(), resolved.directory());
    assert_eq!(
        hub.seen().len(),
        before,
        "a complete snapshot needs no Hub request"
    );
}

/// If a previous crash left `<blob>.incomplete` at `have == file.size`, a valid partial file is
/// promoted without issuing a `Range: bytes=<size>-` (HTTP 416) request, while a corrupt full-size
/// partial file is discarded and re-downloaded cleanly.
#[tokio::test]
async fn full_size_incomplete_blob_promotes_valid_or_redownloads_corrupt_without_416() {
    let weights: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
    let model = Served::new("model.safetensors", &weights).lfs();
    let blob_name = model.lfs.clone().unwrap();
    let asset = HubAsset::parse("org/model").unwrap();

    // Case 1: valid full-size `.incomplete` -> promoted directly with zero `/resolve/` requests.
    let root1 = tempfile::tempdir().unwrap();
    let cache1 = root1.path().join("hub");
    let blobs1 = cache1.join("models--org--model/blobs");
    std::fs::create_dir_all(&blobs1).unwrap();
    std::fs::write(blobs1.join(format!("{blob_name}.incomplete")), &weights).unwrap();

    let hub1 = Stub::start(Listing::Files(SHA), vec![model.clone()]);
    let snap1 = hub_client(&cache1, &hub1.endpoint)
        .snapshot(&asset)
        .await
        .expect("valid full-size incomplete promotes cleanly");
    assert_eq!(
        std::fs::read(snap1.directory().join("model.safetensors")).unwrap(),
        weights
    );
    assert!(
        hub1.seen()
            .iter()
            .all(|seen| !seen.path.contains("/resolve/")),
        "no HTTP download needed when full-size .incomplete matches SHA-256"
    );

    // Case 2: corrupt full-size `.incomplete` -> truncated and downloaded from byte 0.
    let root2 = tempfile::tempdir().unwrap();
    let cache2 = root2.path().join("hub");
    let blobs2 = cache2.join("models--org--model/blobs");
    std::fs::create_dir_all(&blobs2).unwrap();
    std::fs::write(
        blobs2.join(format!("{blob_name}.incomplete")),
        vec![0xaa; weights.len()],
    )
    .unwrap();

    let hub2 = Stub::start(Listing::Files(SHA), vec![model]);
    let snap2 = hub_client(&cache2, &hub2.endpoint)
        .snapshot(&asset)
        .await
        .expect("corrupt full-size incomplete recovers cleanly");
    assert_eq!(
        std::fs::read(snap2.directory().join("model.safetensors")).unwrap(),
        weights
    );
    let fetches: Vec<_> = hub2
        .seen()
        .into_iter()
        .filter(|s| s.path.contains("/resolve/"))
        .collect();
    assert_eq!(fetches.len(), 1);
    assert_eq!(fetches[0].range, None, "corrupt file re-downloaded from 0");
}

/// A file whose bytes differ from what the listing states (both LFS SHA-256 and non-LFS Git blob
/// SHA-1), or that fails at the Hub, never enters the snapshot, and the snapshot is not complete.
#[tokio::test]
async fn a_file_that_differs_from_its_listing_is_refused() {
    let wrong_lfs = Served {
        lfs: Some("ab".repeat(32)),
        ..Served::new("model.safetensors", &[7u8; 4096]).lfs()
    };
    let wrong_git_blob = Served {
        blob_id: Some("cd".repeat(20)),
        ..Served::new("model.safetensors", b"tampered non-lfs payload")
    };
    let failing = Served::new("model.safetensors", &[7u8; 4096]).answered(Answer::Fail);
    let asset = HubAsset::parse("org/model").unwrap();
    let pinned_asset = HubAsset::parse(&format!("org/model@{SHA}")).unwrap();

    for file in [wrong_lfs, wrong_git_blob, failing] {
        let root = tempfile::tempdir().unwrap();
        let cache = root.path().join("hub");
        let hub = Stub::start(
            Listing::Files(SHA),
            vec![Served::new("config.json", b"{}"), file],
        );
        let resolved = hub_client(&cache, &hub.endpoint).snapshot(&asset).await;
        assert!(resolved.is_err());
        assert!(!snapshot(&cache).join("model.safetensors").exists());
        assert_eq!(
            hub_client(&cache, &hub.endpoint)
                .try_cached_snapshot(&pinned_asset)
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
    let asset = HubAsset::parse("org/model").unwrap();

    for name in [
        "".to_owned(),
        ".".to_owned(),
        "../../../../outside/escaped.txt".to_owned(),
        absolute.display().to_string(),
        "weights//shard.bin".to_owned(),
        "weights/".to_owned(),
        "./config.json".to_owned(),
        "a/./b".to_owned(),
        "weights/../../escaped.txt".to_owned(),
        "nul\0.txt".to_owned(),
    ] {
        let cache = root.path().join("hub");
        let hub = Stub::start(
            Listing::Files(SHA),
            vec![Served::new(&name, b"placed by the Hub")],
        );
        let resolved = hub_client(&cache, &hub.endpoint).snapshot(&asset).await;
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

    // Plain relative paths (including dotfiles and nested paths) and known Git blob SHA-1 vectors
    // are accepted through the public snapshot API.
    let accepted_cache = root.path().join("hub-accepted");
    let accepted_hub = Stub::start(
        Listing::Files(SHA),
        vec![
            Served {
                blob_id: Some("e69de29bb2d1d6434b8b29ae775ad8c2e48c5391".to_owned()),
                ..Served::new(".gitattributes", b"")
            },
            Served {
                blob_id: Some("ce013625030ba8dba906f756967f9e9ca394464a".to_owned()),
                ..Served::new("a/.hidden", b"hello\n")
            },
            Served::new("a/b/c.safetensors", b"weights"),
        ],
    );
    let accepted = hub_client(&accepted_cache, &accepted_hub.endpoint)
        .snapshot(&asset)
        .await
        .expect("valid plain relative paths and Git blob SHA-1 vectors succeed");
    assert_eq!(
        std::fs::read(accepted.directory().join(".gitattributes")).unwrap(),
        b""
    );
    assert_eq!(
        std::fs::read(accepted.directory().join("a/.hidden")).unwrap(),
        b"hello\n"
    );

    let cache = root.path().join("hub-commit");
    let hub = Stub::start(
        Listing::Files("../../../elsewhere"),
        vec![Served::new("config.json", b"{}")],
    );
    let resolved = hub_client(&cache, &hub.endpoint).snapshot(&asset).await;
    assert!(resolved.is_err(), "a listed commit must be a commit id");
    assert!(!cache.join("models--org--model/refs/main").exists());
    assert!(!root.path().join("elsewhere").exists());
}

/// When the requested revision is already a pinned 40-hex commit SHA, a Hub or mirror answering
/// with a different commit SHA is refused before any snapshot or ref is written.
#[tokio::test]
async fn pinned_commit_mismatch_from_hub_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("hub");
    let pinned_sha = "1111111111111111111111111111111111111111";
    let wrong_sha = "2222222222222222222222222222222222222222";
    let hub = Stub::start(
        Listing::Files(wrong_sha),
        vec![Served::new("config.json", b"{}")],
    );
    let asset = HubAsset::parse(&format!("org/model@{pinned_sha}")).unwrap();

    let err = hub_client(&cache, &hub.endpoint)
        .snapshot(&asset)
        .await
        .unwrap_err();
    assert!(
        matches!(err, download::Error::Remote { .. }),
        "expected Error::Remote, got {err:?}"
    );
    assert!(!cache.join("models--org--model/snapshots").exists());
    assert!(!cache.join("models--org--model/refs").exists());
}

/// A Hub that stops sending, whether in the listing or in a file, fails the resolution within the
/// stated timeout rather than holding it.
#[tokio::test]
async fn a_hub_that_stops_sending_fails_the_resolution_within_its_timeout() {
    let timeout = Duration::from_millis(300);
    let asset = HubAsset::parse("org/model").unwrap();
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
        let resolved = Hub::new(settings(root.path(), &hub.endpoint, timeout))
            .unwrap()
            .snapshot(&asset)
            .await;
        let elapsed = started.elapsed();
        assert!(resolved.is_err());
        assert!(
            elapsed < Duration::from_secs(5),
            "the resolution ended after {elapsed:?}"
        );
    }
}
