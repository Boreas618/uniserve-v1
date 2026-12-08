//! A point's result bundle, and the archive of the runs a new run supersedes.
//!
//! Every file is written whole under a temporary name in its directory, synced,
//! then renamed into place, so a reader sees an old file or the new one; a
//! spooled file ([`Spool`]) is the exception, written a line at a time as a
//! load's records arrive. JSON is
//! written with sorted keys, so equal payloads give identical files. Media
//! samples are content-addressed (the digest of their bytes and an extension),
//! so identical outputs of different requests share one file.

use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use service::lock;
use sha2::{Digest, Sha256};

use crate::record::{DecodedImage, canonical, hex, sorted};

/// One bundle's directory and its `samples/`.
pub struct Bundle {
    directory: PathBuf,
    samples: PathBuf,
}

/// Writes `data` to `path` atomically: a temporary file in the same directory,
/// synced, renamed into place.
pub fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let directory = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let mut temporary = tempfile::Builder::new()
        .prefix(&format!(
            ".{}.",
            path.file_name()
                .map(|name| name.to_string_lossy())
                .unwrap_or_default()
        ))
        .suffix(".tmp")
        .tempfile_in(directory)?;
    temporary.write_all(data)?;
    temporary.as_file().sync_all()?;
    temporary
        .persist(path)
        .map_err(|error| anyhow::anyhow!("writing {}: {}", path.display(), error.error))?;
    Ok(())
}

impl Bundle {
    /// Creates the bundle's directories.
    pub fn create(directory: &Path) -> Result<Self> {
        let samples = directory.join("samples");
        std::fs::create_dir_all(&samples)
            .with_context(|| format!("creating {}", samples.display()))?;
        Ok(Self {
            directory: directory.to_path_buf(),
            samples,
        })
    }

    /// A JSON file, indented, keys sorted.
    pub fn write_json(&self, name: &str, payload: &Value) -> Result<PathBuf> {
        let path = self.directory.join(name);
        let mut text = serde_json::to_string_pretty(&sorted(payload))?;
        text.push('\n');
        write_atomic(&path, text.as_bytes())?;
        Ok(path)
    }

    /// A JSON Lines file, one value a line, keys sorted.
    pub fn write_jsonl(&self, name: &str, payloads: &[Value]) -> Result<PathBuf> {
        let path = self.directory.join(name);
        let mut text = String::new();
        for payload in payloads {
            text.push_str(&serde_json::to_string(&sorted(payload))?);
            text.push('\n');
        }
        write_atomic(&path, text.as_bytes())?;
        Ok(path)
    }

    /// A text file.
    pub fn write_text(&self, name: &str, text: &str) -> Result<PathBuf> {
        let path = self.directory.join(name);
        write_atomic(&path, text.as_bytes())?;
        Ok(path)
    }

    /// An image sample, reused when the same bytes are already stored.
    ///
    /// # Errors
    ///
    /// When a sample of the same name holds other bytes.
    pub fn write_image(&self, image: &DecodedImage) -> Result<PathBuf> {
        let path = self.samples.join(&image.sample_filename);
        if path.exists() {
            ensure!(
                std::fs::read(&path)? == image.data,
                "content-addressed image sample collision"
            );
            return Ok(path);
        }
        write_atomic(&path, &image.data)?;
        Ok(path)
    }

    /// The path of a named artifact in this bundle's directory.
    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.join(name)
    }

    /// Writes a video body to `<media_dir>/<request_id>.mp4` when a media
    /// directory is stated, or content-addressed under `samples/<sha256>.mp4`,
    /// returning its path and SHA-256 hex digest.
    pub fn write_video(
        &self,
        media_dir: Option<&str>,
        request_id: &str,
        body: &[u8],
    ) -> Result<(PathBuf, String)> {
        let checksum = hex(&Sha256::digest(body));
        let path = match media_dir.filter(|media| !media.is_empty()) {
            Some(media) => {
                ensure!(
                    Path::new(request_id)
                        .file_name()
                        .is_some_and(|file| file == request_id)
                        && request_id != "."
                        && request_id != "..",
                    "media request ID must be a single file name"
                );
                Path::new(media).join(format!("{request_id}.mp4"))
            }
            None => self.samples.join(format!("{checksum}.mp4")),
        };
        Self::write_original(&path, body)?;
        Ok((path, checksum))
    }

    /// A response body kept as it arrived, even one inspection rejected, at a
    /// request-qualified path; different bytes are never written over it.
    pub fn write_original(path: &Path, data: &[u8]) -> Result<PathBuf> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if path.exists() {
            if std::fs::read(path)? != data {
                bail!("original media already exists: {}", path.display());
            }
            return Ok(path.to_path_buf());
        }
        write_atomic(path, data)?;
        Ok(path.to_path_buf())
    }
}

/// The directory under an output root that holds superseded runs, as
/// `superseded/<point>/<UTC time>/<role>`.
pub const SUPERSEDED: &str = "superseded";

/// Moves an earlier run's evidence of `point` out of its canonical paths:
/// every path of `evidence` (by the name each keeps in the archive) that holds
/// a file or a non-empty directory moves under
/// `<output_root>/superseded/<point>/<UTC time>`; `None` when none held any.
///
/// # Errors
///
/// When an archive of the same point and time exists.
pub fn supersede(
    output_root: &Path,
    point: &str,
    evidence: &[(String, PathBuf)],
) -> Result<Option<PathBuf>> {
    let held: Vec<&(String, PathBuf)> = evidence
        .iter()
        .filter(|(_, path)| {
            path.is_file()
                || std::fs::read_dir(path).is_ok_and(|mut entries| entries.next().is_some())
        })
        .collect();
    if held.is_empty() {
        return Ok(None);
    }
    // Microseconds keep two supersessions of one point apart.
    let now = time::OffsetDateTime::now_utc();
    let stamp = format!(
        "{:04}{:02}{:02}T{:02}{:02}{:02}.{:06}Z",
        now.year(),
        u8::from(now.month()),
        now.day(),
        now.hour(),
        now.minute(),
        now.second(),
        now.microsecond()
    );
    let archive = output_root.join(SUPERSEDED).join(point).join(stamp);
    ensure!(
        !archive.exists(),
        "the archive {} exists",
        archive.display()
    );
    std::fs::create_dir_all(&archive)?;
    for (name, path) in held {
        let destination = archive.join(name);
        if let Some(parent) = destination.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Atomic rename within one filesystem; cross-device moves (`EXDEV`)
        // stage into a temporary path on the destination mount, rename into
        // place, and only then remove the source. Any other rename error fails
        // without touching the source.
        match std::fs::rename(path, &destination) {
            Ok(()) => {}
            Err(error)
                if error.kind() == std::io::ErrorKind::CrossesDevices
                    || error.raw_os_error() == Some(libc::EXDEV) =>
            {
                let parent = destination
                    .parent()
                    .context("archive destination has no parent directory")?;
                if path.is_dir() {
                    let staged = tempfile::Builder::new()
                        .prefix(".supersede.")
                        .tempdir_in(parent)?;
                    copy_tree(path, staged.path())?;
                    std::fs::rename(staged.keep(), &destination).with_context(|| {
                        format!("committing staged archive {}", destination.display())
                    })?;
                    std::fs::remove_dir_all(path)?;
                } else {
                    let staged = tempfile::Builder::new()
                        .prefix(".supersede.")
                        .tempfile_in(parent)?;
                    std::fs::copy(path, staged.path())?;
                    staged.as_file().sync_data()?;
                    staged.persist(&destination).map_err(|err| {
                        anyhow::anyhow!(
                            "committing staged {}: {}",
                            destination.display(),
                            err.error
                        )
                    })?;
                    std::fs::remove_file(path)?;
                }
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("moving {} to {}", path.display(), destination.display())
                });
            }
        }
    }
    Ok(Some(archive))
}

fn copy_tree(source: &Path, destination: &Path) -> Result<()> {
    if source.is_file() {
        std::fs::copy(source, destination)?;
        return Ok(());
    }
    std::fs::create_dir_all(destination)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        copy_tree(&entry.path(), &destination.join(entry.file_name()))?;
    }
    Ok(())
}

/// The canonical JSON digest form, for the summary's identities.
pub fn digest_text(value: &Value) -> String {
    canonical(&sorted(value))
}

/// A JSON Lines file of a bundle written one line at a time on a dedicated
/// writer thread as records arrive, so Tokio worker threads never block on
/// disk I/O. [`Spool::finish`] flushes and calls `sync_data()` before closing.
#[derive(Clone)]
pub struct Spool {
    inner: Arc<SpoolInner>,
}

struct SpoolInner {
    path: PathBuf,
    state: Mutex<SpoolState>,
}

struct SpoolState {
    sender: Option<mpsc::Sender<String>>,
    writer: Option<JoinHandle<Result<()>>>,
    error: Option<String>,
}

impl Drop for SpoolInner {
    fn drop(&mut self) {
        let mut state = lock(&self.state);
        state.sender.take();
        let writer = state.writer.take();
        drop(state);
        if let Some(writer) = writer {
            let _ = writer.join();
        }
    }
}

impl Spool {
    /// Queues one value to be written as a JSON line. Serialization or channel
    /// errors are retained and returned by [`Spool::finish`], since a load's
    /// request cannot stop the load.
    pub fn write(&self, value: &Value) {
        let mut line = match serde_json::to_string(&sorted(value)) {
            Ok(line) => line,
            Err(error) => {
                lock(&self.inner.state).error.get_or_insert_with(|| {
                    format!(
                        "serializing record for {}: {error}",
                        self.inner.path.display()
                    )
                });
                return;
            }
        };
        line.push('\n');
        let mut state = lock(&self.inner.state);
        let Some(sender) = state.sender.as_ref() else {
            return;
        };
        if sender.send(line).is_err() {
            state.error.get_or_insert_with(|| {
                format!(
                    "writing {}: spool writer exited early",
                    self.inner.path.display()
                )
            });
        }
    }

    /// Flushes, syncs (`sync_data`), and closes the file; returns the first
    /// serialization, write, or sync error, if any.
    ///
    /// # Errors
    ///
    /// When any record could not be serialized, written, or synced.
    pub fn finish(&self) -> Result<()> {
        let writer = {
            let mut state = lock(&self.inner.state);
            state.sender.take();
            state.writer.take()
        };
        let writer_result = match writer {
            Some(handle) => handle
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("spool writer thread panicked"))),
            None => Ok(()),
        };
        let queued_error = lock(&self.inner.state).error.take();
        writer_result?;
        if let Some(error) = queued_error {
            bail!(error);
        }
        Ok(())
    }
}

impl Bundle {
    /// Opens the bundle's JSON Lines file `name` afresh, to be written a line
    /// at a time by a dedicated background writer thread.
    ///
    /// # Errors
    ///
    /// When the file cannot be created or the writer thread cannot start.
    pub fn spool(&self, name: &str) -> Result<Spool> {
        let path = self.directory.join(name);
        let file =
            std::fs::File::create(&path).with_context(|| format!("creating {}", path.display()))?;
        let (sender, receiver) = mpsc::channel::<String>();
        let writer_path = path.clone();
        let writer = std::thread::Builder::new()
            .name("eval-spool".to_owned())
            .spawn(move || -> Result<()> {
                let mut out = BufWriter::new(file);
                let mut first_error: Option<anyhow::Error> = None;
                for line in receiver {
                    if first_error.is_none()
                        && let Err(error) = out.write_all(line.as_bytes())
                    {
                        first_error = Some(
                            anyhow::Error::new(error)
                                .context(format!("writing {}", writer_path.display())),
                        );
                    }
                }
                if let Some(error) = first_error {
                    return Err(error);
                }
                out.flush()
                    .with_context(|| format!("flushing {}", writer_path.display()))?;
                out.into_inner()
                    .map_err(|error| error.into_error())
                    .and_then(|file| file.sync_data())
                    .with_context(|| format!("syncing {}", writer_path.display()))?;
                Ok(())
            })
            .context("starting spool writer thread")?;
        Ok(Spool {
            inner: Arc::new(SpoolInner {
                path,
                state: Mutex::new(SpoolState {
                    sender: Some(sender),
                    writer: Some(writer),
                    error: None,
                }),
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn spool_writes_in_order_and_syncs_on_finish() {
        let dir = tempfile::tempdir().unwrap();
        let bundle = Bundle::create(dir.path()).unwrap();
        let spool = bundle.spool("requests.jsonl").unwrap();
        spool.write(&json!({"b": 1, "a": 2}));
        spool.write(&json!({"id": "second"}));
        spool.finish().unwrap();
        // Second finish call is idempotent.
        spool.finish().unwrap();

        let content = std::fs::read_to_string(dir.path().join("requests.jsonl")).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines, vec![r#"{"a":2,"b":1}"#, r#"{"id":"second"}"#]);
    }

    #[test]
    fn supersede_preserves_source_on_non_exdev_rename_failure() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("point");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::write(source.join("run.json"), "{}").unwrap();
        // Passing an existing regular file as output_root forces a non-EXDEV failure
        // without touching the source evidence.
        let bad_root = dir.path().join("not-a-dir");
        std::fs::write(&bad_root, "blocker").unwrap();

        let result = supersede(&bad_root, "point", &[("bundle".to_owned(), source.clone())]);
        assert!(result.is_err());
        assert!(
            source.join("run.json").exists(),
            "source must remain intact on failure"
        );
    }
}
