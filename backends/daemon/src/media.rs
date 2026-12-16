//! The media a video request names by URL, resolved by the leader daemon under the deployment's
//! media policy (`media_config`) while the request's handler waits in the engine (`FetchMedia`,
//! answered with `MediaFetched`, [`crate::engine::client`]).
//!
//! The engine reads the `data:` references a request carries itself; the leader resolves the
//! others, so the engine opens no file the client names and makes no network connection:
//!
//! - `file://<path>` is read only below `media_config.directory`, and refused when the
//!   deployment states none. A path outside the directory, its `.` and `..` segments resolved, is
//!   refused before the file system is consulted, so a request cannot learn which files exist
//!   elsewhere. The path is then made canonical, so a symbolic link that leads out of the
//!   directory is refused, and the canonical path is opened without following a final symbolic
//!   link, so a link swapped in after the check is refused too. Only a non-empty regular file is
//!   read.
//! - `http(s)://` is fetched unless `media_config.allow_remote` is off, by the
//!   `hlse-download` helper ([`download::Client::fetch_media`]), which enforces the
//!   destination, redirect, time and size rules of the policy on every hop; the daemon links no
//!   HTTP client. A request's fetches run in turn on one helper of its own, and every fetch holds
//!   one of `media_config.max_concurrent_fetches` slots across the deployment while it runs.
//!
//! Each medium holds at most `media_config.max_bytes`, and a request's media, its `data:`
//! references included, at most `media_config.max_request_bytes` in total. A refusal names the
//! position of the URL at fault, which the engine reports as the request's field.

use std::ffi::OsStr;
use std::io::Read as _;
use std::os::unix::ffi::OsStrExt as _;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::Context as _;
use proto::MappedMedia;
use proto::config::MediaConfig;
use proto::request::ArtifactMedia as _;
use service::download::{self, MediaFetch};
use tokio::sync::Semaphore;

/// What starts the `hlse-download` helper a request's `http(s)` fetches run on.
pub(crate) type Helper = Arc<dyn Fn() -> std::io::Result<download::Client> + Send + Sync>;

/// The refusal of one URL of a request: its position among the URLs asked, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub(crate) position: usize,
    pub(crate) message: String,
}

/// The resolver of the media a deployment's video requests name by URL, under one
/// `media_config`. One serves every request of the deployment's daemon image: it holds the
/// slots that bound the deployment's concurrent fetches.
pub struct Connector {
    /// The media directory, by its canonical path; `file://` is refused without one.
    directory: Option<PathBuf>,
    config: MediaConfig,
    /// One slot per fetch in progress, `max_concurrent_fetches` of them.
    slots: Semaphore,
    helper: Helper,
}

impl std::fmt::Debug for Connector {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Connector")
            .field("directory", &self.directory)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Connector {
    /// The connector of `config`, whose `http(s)` fetches run on the `hlse-download` helper
    /// beside the daemon's executable.
    ///
    /// # Errors
    ///
    /// A `media_config.directory` that is not a directory named by its canonical path.
    pub(crate) fn new(config: &MediaConfig) -> anyhow::Result<Self> {
        Self::with_helper(config, Arc::new(spawn_helper))
    }

    /// The connector of `config`, whose `http(s)` fetches run on the helpers `helper` starts.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub(crate) fn with_helper(config: &MediaConfig, helper: Helper) -> anyhow::Result<Self> {
        let directory = config.directory.as_deref().map(canonical).transpose()?;
        Ok(Self {
            directory,
            config: config.clone(),
            slots: Semaphore::new(config.max_concurrent_fetches.get()),
            helper,
        })
    }

    /// The media `urls` name, in order, for a request whose `data:` references hold
    /// `inline_bytes`.
    ///
    /// # Errors
    ///
    /// The refusal of the first URL that cannot be resolved under the policy, or whose medium
    /// takes the request past its total.
    pub(crate) async fn resolve(
        &self,
        urls: &[String],
        inline_bytes: u64,
    ) -> Result<Vec<Arc<MappedMedia>>, Refusal> {
        let total = self.config.max_request_bytes;
        let mut taken = inline_bytes;
        // The request's helper, started at its first `http(s)` reference and ended with it.
        let mut helper: Option<download::Client> = None;
        let mut media = Vec::with_capacity(urls.len());

        for (position, url) in urls.iter().enumerate() {
            let refuse = |message: String| Refusal { position, message };
            let medium = match scheme(url).as_deref() {
                Some("file") => self.read(url).await,
                Some("http" | "https") => self.fetch(url, &mut helper).await,
                _ => Err("the URL must be a data:, file://, http:// or https:// URL".to_owned()),
            }
            .map_err(refuse)?;

            taken = taken.saturating_add(medium.bytes().len() as u64);
            if let Some(total) = total
                && taken > total
            {
                return Err(refuse(format!(
                    "the request's media exceed {total} bytes in total"
                )));
            }
            media.push(Arc::new(medium));
        }
        Ok(media)
    }

    /// Reads the `file://` medium `url` names below the media directory.
    async fn read(&self, url: &str) -> Result<MappedMedia, String> {
        let Some(directory) = self.directory.clone() else {
            return Err(
                "file:// media is refused: the deployment states no `media_config.directory`"
                    .to_owned(),
            );
        };
        let path = file_path(url)?;
        let max_bytes = self.config.max_bytes;
        tokio::task::spawn_blocking(move || read_below(&directory, &path, max_bytes))
            .await
            .map_err(|error| format!("reading the file did not complete: {error}"))?
    }

    /// Fetches the `http(s)` medium `url` names on the request's helper, holding one of the
    /// deployment's fetch slots while it runs.
    async fn fetch(
        &self,
        url: &str,
        helper: &mut Option<download::Client>,
    ) -> Result<MappedMedia, String> {
        if !self.config.allow_remote {
            return Err(
                "http(s) media is refused: the deployment sets `media_config.allow_remote = false`"
                    .to_owned(),
            );
        }
        // The semaphore is never closed, so acquiring it only waits.
        let _slot = self
            .slots
            .acquire()
            .await
            .map_err(|_| "the deployment fetches no more media".to_owned())?;

        let fetch = MediaFetch {
            url: url.to_owned(),
            allow_private: self.config.allow_private,
            timeout: self.config.timeout,
            connect_timeout: self.config.connect_timeout,
            max_redirects: self.config.max_redirects,
            max_bytes: self.config.max_bytes,
        };
        let client = helper.take();
        let start = Arc::clone(&self.helper);
        // The helper's calls block; the request's helper returns with its answer, and one that
        // failed is dropped, which ends its process.
        let (client, answered) = tokio::task::spawn_blocking(move || {
            let mut client = match client {
                Some(client) => client,
                None => match start() {
                    Ok(client) => client,
                    Err(error) => return (None, Err(error)),
                },
            };
            let answered = client.fetch_media(fetch, None);
            (answered.is_ok().then_some(client), answered)
        })
        .await
        .map_err(|error| format!("the fetch did not complete: {error}"))?;
        *helper = client;

        match answered {
            Ok(Ok((file, bytes))) => MappedMedia::map(file, bytes)
                .map_err(|error| format!("the fetched medium does not map: {error}")),
            Ok(Err(refused)) => Err(refused),
            Err(error) => {
                tracing::warn!(%error, "the media fetch helper failed");
                Err("the URL could not be fetched: the fetch helper failed".to_owned())
            }
        }
    }
}

/// Starts the `hlse-download` helper beside the daemon's executable (or on `PATH`), which
/// inherits the daemon's environment.
fn spawn_helper() -> std::io::Result<download::Client> {
    let executable = service::image::installed_path()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("hlse-download")))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("hlse-download"));
    download::Client::spawn(std::process::Command::new(executable))
}

/// `directory`, which must be a directory named by its canonical path: a `file://` path is
/// compared with it before the file system is consulted, so it has one spelling.
fn canonical(directory: &Path) -> anyhow::Result<PathBuf> {
    let resolved = std::fs::canonicalize(directory)
        .with_context(|| format!("`media_config.directory` {}", directory.display()))?;
    anyhow::ensure!(
        resolved == directory,
        "`media_config.directory` {} is not its canonical path; state it as {}",
        directory.display(),
        resolved.display()
    );
    anyhow::ensure!(
        resolved.is_dir(),
        "`media_config.directory` {} is not a directory",
        directory.display()
    );
    Ok(resolved)
}

/// The scheme of `url`, lowercased; `None` for a URL without one.
fn scheme(url: &str) -> Option<String> {
    let (scheme, _) = url.split_once(':')?;
    let valid = scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    valid.then(|| scheme.to_ascii_lowercase())
}

/// The absolute path a `file:` URL names (`file:///path`, `file://localhost/path` or
/// `file:/path`), percent-decoded, with its `.` and `..` segments resolved as URL parsing
/// resolves them.
///
/// # Errors
///
/// A URL that names another host, a relative path, a query or fragment, or an escape that does
/// not decode.
fn file_path(url: &str) -> Result<PathBuf, String> {
    let invalid = || "a file:// URL must name an absolute path on this host".to_owned();
    let rest = &url["file:".len()..];
    let path = match rest.strip_prefix("//") {
        Some(authority_and_path) => {
            let split = authority_and_path.find('/').ok_or_else(invalid)?;
            let (host, path) = authority_and_path.split_at(split);
            if !(host.is_empty() || host.eq_ignore_ascii_case("localhost")) {
                return Err(invalid());
            }
            path
        }
        None => rest,
    };
    if !path.starts_with('/') {
        return Err(invalid());
    }
    if path.contains(['?', '#']) {
        return Err("a file:// URL names a path alone, without a query or fragment".to_owned());
    }

    let decoded = percent_decode(path)
        .ok_or_else(|| "a file:// URL holds an escape that does not decode".to_owned())?;
    let mut resolved = PathBuf::from("/");
    for component in Path::new(OsStr::from_bytes(&decoded)).components() {
        match component {
            Component::Normal(segment) => resolved.push(segment),
            Component::ParentDir => {
                resolved.pop();
            }
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
        }
    }
    Ok(resolved)
}

/// `text` with each `%XX` escape decoded to its byte; `None` when an escape is malformed.
fn percent_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let escape = std::str::from_utf8(bytes.get(index + 1..index + 3)?).ok()?;
            decoded.push(u8::from_str_radix(escape, 16).ok()?);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    Some(decoded)
}

/// Reads the non-empty regular file `path` names below `directory`, of at most `max_bytes`, into
/// a sealed memory file.
///
/// `path` is absolute with its `.` and `..` segments resolved ([`file_path`]).
fn read_below(directory: &Path, path: &Path, max_bytes: u64) -> Result<MappedMedia, String> {
    let shown = path.display();
    let outside = || format!("{shown} lies outside the media directory");
    if !path.starts_with(directory) {
        return Err(outside());
    }
    // A canonical path resolves every symbolic link, so a path that leaves the directory through
    // one ends outside it.
    let canonical = std::fs::canonicalize(path).map_err(|_| format!("{shown} does not exist"))?;
    if !canonical.starts_with(directory) {
        return Err(outside());
    }
    // A final symbolic link swapped in after the check is refused, and a FIFO does not block the
    // open: a file that is not regular is refused below.
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&canonical)
        .map_err(|error| format!("{shown} cannot be opened: {error}"))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("{shown} cannot be read: {error}"))?;
    if !metadata.is_file() {
        return Err(format!("{shown} is not a regular file"));
    }
    let too_large = || format!("{shown} exceeds {max_bytes} bytes");
    if metadata.len() > max_bytes {
        return Err(too_large());
    }
    // The file may grow after its length was read: the read stops one byte past the limit.
    let mut bytes = Vec::with_capacity(usize::try_from(metadata.len()).unwrap_or(0));
    (&mut file)
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| format!("{shown} cannot be read: {error}"))?;
    if bytes.len() as u64 > max_bytes {
        return Err(too_large());
    }
    if bytes.is_empty() {
        return Err(format!("{shown} is empty"));
    }
    MappedMedia::copy(&bytes).map_err(|error| format!("{shown} could not be held: {error}"))
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::net::{SocketAddr, TcpListener};
    use std::num::NonZeroUsize;
    use std::os::unix::net::UnixStream;
    use std::process::Command;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use service::Connection;

    use super::*;

    /// A media policy reading `file://` below `directory`, fetching from loopback origins.
    fn config(directory: Option<&Path>) -> MediaConfig {
        MediaConfig {
            directory: directory.map(Path::to_path_buf),
            allow_private: true,
            ..MediaConfig::default()
        }
    }

    /// Helpers that serve the fetch service `hlse-download` runs (`::download::Service`) on a
    /// thread of this test over a socketpair; a `sleep` stands for the process each supervises.
    fn in_process() -> Helper {
        Arc::new(|| {
            let (ours, theirs) = UnixStream::pair()?;
            let theirs = Connection::new(theirs)?;
            std::thread::spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                // The service ends once the client closes its end.
                let _ = ::download::Service::new().serve(theirs, None, &runtime);
            });
            let child = Command::new("sleep").arg("600").spawn()?;
            download::Client::attach(child, Connection::new(ours)?)
        })
    }

    /// The media directory of a test, by its canonical path, with `name` holding `bytes`.
    fn directory_with(name: &str, bytes: &[u8]) -> (tempfile::TempDir, PathBuf) {
        let scratch = tempfile::tempdir().unwrap();
        let directory = std::fs::canonicalize(scratch.path()).unwrap().join("media");
        std::fs::create_dir(&directory).unwrap();
        std::fs::write(directory.join(name), bytes).unwrap();
        (scratch, directory)
    }

    /// An HTTP/1.1 origin on a loopback port that answers every request with `body` after
    /// `delay`, counting the most requests it held at once.
    fn origin(body: &'static [u8], delay: Duration) -> (SocketAddr, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (held, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let observed = Arc::clone(&most);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else {
                    return;
                };
                let (held, most) = (Arc::clone(&held), Arc::clone(&most));
                std::thread::spawn(move || {
                    let now = held.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(now, Ordering::SeqCst);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    while reader.read_line(&mut line).is_ok_and(|read| read > 0) {
                        if line == "\r\n" {
                            break;
                        }
                        line.clear();
                    }
                    std::thread::sleep(delay);
                    let head = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        body.len()
                    );
                    held.fetch_sub(1, Ordering::SeqCst);
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(body);
                });
            }
        });
        (address, observed)
    }

    /// A `file://` medium below the directory is read, spelled with `localhost`, an escape or a
    /// `.` segment alike.
    #[tokio::test]
    async fn a_file_below_the_directory_is_read() {
        let (_scratch, directory) = directory_with("key frame.png", b"a keyframe");
        let connector = Connector::with_helper(&config(Some(&directory)), in_process()).unwrap();
        let shown = directory.display();
        let urls = [
            format!("file://{shown}/key frame.png"),
            format!("file://localhost{shown}/./key%20frame.png"),
        ];

        let media = connector.resolve(&urls, 0).await.unwrap();
        assert_eq!(media.len(), 2);
        assert!(media.iter().all(|medium| medium.bytes() == b"a keyframe"));
    }

    /// A path that leaves the directory, through `..` segments or through a symbolic link, is
    /// refused, naming its position; so is `file://` without a directory.
    #[tokio::test]
    async fn a_file_outside_the_directory_is_refused() {
        let (scratch, directory) = directory_with("inside.png", b"inside");
        let secret = std::fs::canonicalize(scratch.path())
            .unwrap()
            .join("secret");
        std::fs::write(&secret, b"secret").unwrap();
        std::os::unix::fs::symlink(&secret, directory.join("link.png")).unwrap();
        let connector = Connector::with_helper(&config(Some(&directory)), in_process()).unwrap();
        let shown = directory.display();

        for escape in [
            format!("file://{shown}/../secret"),
            format!("file://{shown}/%2E%2E/secret"),
            format!("file://{shown}/link.png"),
        ] {
            let urls = [format!("file://{shown}/inside.png"), escape.clone()];
            let refused = connector.resolve(&urls, 0).await.unwrap_err();
            assert_eq!(refused.position, 1, "{escape}");
            assert!(
                refused
                    .message
                    .ends_with("lies outside the media directory"),
                "{escape}: {}",
                refused.message
            );
        }

        let without = Connector::with_helper(&config(None), in_process()).unwrap();
        let refused = without
            .resolve(&[format!("file://{shown}/inside.png")], 0)
            .await
            .unwrap_err();
        assert!(
            refused.message.contains("media_config.directory"),
            "{refused:?}"
        );
    }

    /// A media directory not named by its canonical path is refused when the connector is made.
    #[test]
    fn a_directory_not_named_canonically_is_refused() {
        let (_scratch, directory) = directory_with("a.png", b"a");
        let spelled = directory.join("..").join("media");
        let error = Connector::with_helper(&config(Some(&spelled)), in_process()).unwrap_err();
        assert!(
            error.to_string().contains("not its canonical path"),
            "{error}"
        );
    }

    /// An `http` medium is fetched through the helper; a URL of another scheme, `http` when the
    /// deployment refuses remote media, and a loopback origin when it refuses private
    /// destinations are refused.
    #[tokio::test]
    async fn http_media_are_fetched_under_the_policy() {
        let (address, _) = origin(b"a reference", Duration::ZERO);
        let url = format!("http://{address}/reference.mp4");
        let connector = Connector::with_helper(&config(None), in_process()).unwrap();
        let media = connector
            .resolve(std::slice::from_ref(&url), 0)
            .await
            .unwrap();
        assert_eq!(media[0].bytes(), b"a reference");

        let refused = connector
            .resolve(&["ftp://example.com/a.png".to_owned()], 0)
            .await
            .unwrap_err();
        assert!(refused.message.contains("data:, file://"), "{refused:?}");

        let local = Connector::with_helper(
            &MediaConfig {
                allow_remote: false,
                ..config(None)
            },
            in_process(),
        )
        .unwrap();
        let refused = local
            .resolve(std::slice::from_ref(&url), 0)
            .await
            .unwrap_err();
        assert!(refused.message.contains("allow_remote"), "{refused:?}");

        let public = Connector::with_helper(&MediaConfig::default(), in_process()).unwrap();
        let refused = public.resolve(&[url], 0).await.unwrap_err();
        assert!(refused.message.contains("not public"), "{refused:?}");
    }

    /// A request's media, its `data:` bytes included, are held to the request's total.
    #[tokio::test]
    async fn a_request_is_held_to_its_media_total() {
        let (_scratch, directory) = directory_with("a.png", &[1; 64]);
        let connector = Connector::with_helper(
            &MediaConfig {
                max_request_bytes: Some(100),
                ..config(Some(&directory))
            },
            in_process(),
        )
        .unwrap();
        let url = format!("file://{}/a.png", directory.display());

        assert!(
            connector
                .resolve(std::slice::from_ref(&url), 36)
                .await
                .is_ok()
        );
        let refused = connector.resolve(&[url], 37).await.unwrap_err();
        assert_eq!(
            refused.message,
            "the request's media exceed 100 bytes in total"
        );
    }

    /// The deployment's fetches in progress never exceed `max_concurrent_fetches`, whatever the
    /// requests that ask at once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fetches_in_progress_are_capped() {
        let (address, most) = origin(b"a reference", Duration::from_millis(200));
        let connector = Arc::new(
            Connector::with_helper(
                &MediaConfig {
                    max_concurrent_fetches: NonZeroUsize::new(1).unwrap(),
                    ..config(None)
                },
                in_process(),
            )
            .unwrap(),
        );
        let requests: Vec<_> = (0..3)
            .map(|index| {
                let connector = Arc::clone(&connector);
                let url = format!("http://{address}/{index}");
                tokio::spawn(async move { connector.resolve(&[url], 0).await })
            })
            .collect();
        for request in requests {
            assert!(request.await.unwrap().is_ok());
        }
        assert_eq!(most.load(Ordering::SeqCst), 1);
    }
}
