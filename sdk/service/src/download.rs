//! The interface of `evoserve-download`, the helper process that resolves and downloads
//! checkpoints, and the client a supervisor speaks it with.
//!
//! The supervisor starts the helper with one end of a Unix `socketpair` (`--channel FD`), the read
//! end of a lifeline pipe (`--lifeline FD`, whose end of file ends the helper) and an exit-reason
//! memory file ([`crate::exit_reason`]). On the channel it sends [`Request`]s and receives
//! [`Response`]s, MessagePack frames of a [`Connection`]. The helper reads its Hub settings (cache
//! directories, endpoint, token, offline mode, timeouts) from its own environment, which it
//! inherits from the command the supervisor starts it with.
//!
//! A resolution may download for a long time, so while it runs the helper sends
//! [`Response::Resolving`] every [`HEARTBEAT`]: the client bounds its wait by the helper's silence
//! ([`SILENCE`]) rather than by the transfer's length, and a helper silent that long is wedged and
//! is ended (killed and reaped) before the call reports its failure. A call a caller cancels ends
//! the helper the same way, so a resolution has ended when its call returns.
//!
//! The helper also fetches the media a video request names by an `http(s)` URL
//! ([`Request::FetchMedia`]), under the deployment's media policy (`media_config`), and answers
//! with the medium in a sealed memory file whose descriptor rides the response's frame.
//!
//! This module links no Hub or HTTP client: a process that only supervises the helper, such as
//! the daemon, depends on this crate alone.

use std::io;
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, FromRawFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::{Connection, Message};

/// The option naming the helper's inherited end of the channel socketpair.
pub const CHANNEL_OPTION: &str = "--channel";

/// The option naming the helper's inherited read end of the lifeline pipe.
pub const LIFELINE_OPTION: &str = "--lifeline";

/// How often the helper reports that a request is still being resolved.
pub const HEARTBEAT: Duration = Duration::from_secs(1);

/// The longest a client waits without any frame from the helper: many [`HEARTBEAT`]s, so a helper
/// this silent is wedged rather than slow.
pub const SILENCE: Duration = Duration::from_secs(60);

/// Upper bound on one frame of the interface, which carries paths and file lists only.
const MAX_MESSAGE_BYTES: usize = 16 << 20;

/// How a locator is resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Lookup {
    /// From the local cache alone, without network I/O: [`Response::NotFound`] when absent.
    Cached,
    /// Through the helper's sources (a local path, the Hub, or another registered source),
    /// fetching what the cache lacks.
    Fetched,
    /// As a pinned Hub release (`hf://<owner>/<name>@<revision>[/<folder>]`), fetching what the
    /// cache lacks: the helper refuses any other locator, a local path included.
    Pinned,
}

/// A request to the helper.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Request {
    /// Whether the helper answers: [`Response::Pong`].
    Ping,
    /// Resolves `locator` as `lookup` states, downloading only `files` of it when stated (every
    /// file otherwise).
    ResolveCheckpoint {
        locator: String,
        files: Option<Vec<String>>,
        lookup: Lookup,
    },
    /// Fetches the medium an `http(s)` URL names, as [`MediaFetch`] bounds it:
    /// [`Response::Media`] with its sealed memory file, or [`Response::Error`] naming why it was
    /// refused.
    FetchMedia(MediaFetch),
}

/// One `http(s)` medium to fetch and the policy that bounds the fetch (`media_config`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaFetch {
    pub url: String,
    /// Whether the URL and its redirects may reach an address outside public unicast space
    /// (loopback, private, shared, link-local, unique-local and the other special-purpose blocks).
    pub allow_private: bool,
    /// The time the whole fetch may take, its redirects and body included.
    pub timeout: Duration,
    /// The time one connection may take to establish.
    pub connect_timeout: Duration,
    /// The redirects the fetch follows before it fails.
    pub max_redirects: u32,
    /// The most bytes the medium may hold.
    pub max_bytes: u64,
}

/// A response of the helper.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Response {
    /// The answer to [`Request::Ping`].
    Pong,
    /// The request is still being resolved; sent every [`HEARTBEAT`] until its answer.
    Resolving,
    /// The checkpoint's local directory and the files resolved in it.
    Checkpoint(Checkpoint),
    /// A [`Lookup::Cached`] resolution found nothing in the cache.
    NotFound,
    /// The fetched medium: `bytes` long, in the sealed memory file whose descriptor rides this
    /// frame.
    Media { bytes: u64 },
    /// The resolution failed.
    Error { message: String },
}

/// A resolved checkpoint: its local directory, the files resolved in it (relative to it), and
/// the locator locked at the commit the resolution read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    pub directory: PathBuf,
    pub files: Vec<String>,
    /// What resolves to `directory` whatever the requested locator's revision names later:
    /// `hf://<owner>/<name>@<commit>[/<folder>]` for a Hub snapshot; `None` for a local directory,
    /// read in place, and for a source that states no commit.
    pub locked: Option<String>,
}

impl Message for Request {
    const MAX_BYTES: usize = MAX_MESSAGE_BYTES;

    fn encode(&self) -> io::Result<Vec<u8>> {
        crate::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        crate::msgpack::decode(payload)
    }
}

impl Message for Response {
    const MAX_BYTES: usize = MAX_MESSAGE_BYTES;

    fn encode(&self) -> io::Result<Vec<u8>> {
        crate::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        crate::msgpack::decode(payload)
    }
}

/// A supervised helper process and the channel to it. One helper serves any number of calls in
/// turn; dropping the client closes the channel and the lifeline, and kills and reaps a helper
/// that has not exited.
pub struct Client {
    child: Child,
    connection: Connection,
    /// The write end of the lifeline pipe: closing it ends the helper.
    lifeline: Option<OwnedFd>,
    reason: OwnedFd,
    /// The longest a call waits without a frame from the helper.
    silence: Duration,
}

impl Client {
    /// Starts the helper `command` names (the `evoserve-download` executable, with the
    /// environment its Hub settings are read from) with the channel, the lifeline and the exit
    /// reason file. Its standard input and output are null and its standard error is inherited.
    ///
    /// # Errors
    ///
    /// Returns the error of creating the socketpair, the pipe or the exit reason file, or of
    /// starting the process.
    pub fn spawn(mut command: Command) -> io::Result<Self> {
        let (ours, theirs) = UnixStream::pair()?;
        let (lifeline_read, lifeline_write) = lifeline()?;
        let reason = crate::exit_reason::create()?;

        command
            .arg(CHANNEL_OPTION)
            .arg(theirs.as_raw_fd().to_string())
            .arg(LIFELINE_OPTION)
            .arg(lifeline_read.as_raw_fd().to_string())
            .args(crate::logging::arguments())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        crate::inherit(&mut command, [theirs.as_fd(), lifeline_read.as_fd()]);
        crate::exit_reason::inherit(&mut command, &reason);

        let mut child = command.spawn().map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("starting {}: {error}", command.get_program().display()),
            )
        })?;
        // The helper holds its own copies now; ours would keep its channel and lifeline open.
        drop(theirs);
        drop(lifeline_read);

        let connection = match Connection::new(ours) {
            Ok(connection) => connection,
            Err(error) => {
                // The helper never gets a channel: end it and reap it rather than leave a zombie.
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        };

        Ok(Self {
            child,
            connection,
            lifeline: Some(lifeline_write),
            reason,
            silence: SILENCE,
        })
    }

    /// A client of a helper the caller started itself: `child`, which serves the interface on the
    /// other end of `connection`. The client supervises it as one it started: it ends `child`
    /// when a call is cancelled or met by silence, and when it is dropped. The helper states no
    /// exit reason to this client.
    ///
    /// # Errors
    ///
    /// Returns the error of creating the exit reason file.
    pub fn attach(child: Child, connection: Connection) -> io::Result<Self> {
        Ok(Self {
            child,
            connection,
            lifeline: None,
            reason: crate::exit_reason::create()?,
            silence: SILENCE,
        })
    }

    /// The client, whose calls wait at most `silence` without a frame from the helper in place
    /// of [`SILENCE`].
    #[must_use]
    pub fn with_silence(mut self, silence: Duration) -> Self {
        self.silence = silence;
        self
    }

    /// The process id of the helper.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// The error the helper stated it ended with, empty when it stated none.
    pub fn exit_reason(&self) -> String {
        crate::exit_reason::read(&self.reason)
    }

    /// Sends `request` and waits for its response, skipping the helper's
    /// [`Response::Resolving`] reports. `cancel`, when given, ends the wait once it is readable.
    ///
    /// # Errors
    ///
    /// Returns a transport or codec error, with the helper's exit status and exit reason when it
    /// has ended. A call cancelled (`Interrupted`) or met by [`SILENCE`] (`TimedOut`) ends the
    /// helper, killed and reaped, before it returns.
    pub fn call(
        &mut self,
        request: &Request,
        cancel: Option<BorrowedFd<'_>>,
    ) -> io::Result<Response> {
        self.exchange(request, cancel)
            .map(|(response, _descriptors)| response)
    }

    /// As [`Client::call`], with the descriptors that rode the response's frame.
    fn exchange(
        &mut self,
        request: &Request,
        cancel: Option<BorrowedFd<'_>>,
    ) -> io::Result<(Response, Vec<OwnedFd>)> {
        if let Err(error) = self.connection.deliver(request) {
            return Err(self.transport_error("sending a request", error));
        }

        let mut deadline = Instant::now() + self.silence;
        loop {
            match self.connection.try_recv_with::<Response>() {
                Ok(Some((Response::Resolving, _))) => deadline = Instant::now() + self.silence,
                Ok(Some(answered)) => return Ok(answered),
                Ok(None) => {}
                Err(error) => return Err(self.transport_error("receiving a response", error)),
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.end();
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "evoserve-download sent nothing for {:?}; it was ended",
                        self.silence
                    ),
                ));
            }

            let cancelled = match cancel {
                Some(cancel) => self.connection.wait_or(cancel, remaining),
                None => self.connection.wait(remaining).map(|()| false),
            }
            .map_err(|error| self.transport_error("receiving a response", error))?;
            if cancelled {
                self.end();
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "the call to evoserve-download was cancelled; it was ended",
                ));
            }
        }
    }

    /// Checks that the helper answers.
    ///
    /// # Errors
    ///
    /// As [`Client::call`], and when the helper answers anything but [`Response::Pong`].
    pub fn ping(&mut self) -> io::Result<()> {
        match self.call(&Request::Ping, None)? {
            Response::Pong => Ok(()),
            other => Err(unexpected("Ping", &other)),
        }
    }

    /// Resolves `locator` as `lookup` states, downloading only `files` of it when stated; `None`
    /// when a [`Lookup::Cached`] resolution finds nothing in the cache.
    ///
    /// # Errors
    ///
    /// As [`Client::call`], and the helper's own error (`Other`) when the resolution failed.
    pub fn resolve(
        &mut self,
        locator: &str,
        files: Option<Vec<String>>,
        lookup: Lookup,
        cancel: Option<BorrowedFd<'_>>,
    ) -> io::Result<Option<Checkpoint>> {
        let request = Request::ResolveCheckpoint {
            locator: locator.to_owned(),
            files,
            lookup,
        };

        match self.call(&request, cancel)? {
            Response::Checkpoint(checkpoint) => Ok(Some(checkpoint)),
            Response::NotFound => Ok(None),
            Response::Error { message } => Err(io::Error::other(message)),
            other => Err(unexpected("ResolveCheckpoint", &other)),
        }
    }

    /// Fetches the `http(s)` medium `fetch` names: the sealed memory file that holds it and its
    /// length, or the helper's refusal of it (the URL's scheme, a non-public destination, a
    /// redirect past the limit, the time limit, the size limit, the origin's status or a
    /// transport failure), which names the URL's own terms and never a redirect's target or an
    /// address.
    ///
    /// # Errors
    ///
    /// As [`Client::call`], and `InvalidData` when the helper answers with no medium.
    pub fn fetch_media(
        &mut self,
        fetch: MediaFetch,
        cancel: Option<BorrowedFd<'_>>,
    ) -> io::Result<Result<(OwnedFd, u64), String>> {
        match self.exchange(&Request::FetchMedia(fetch), cancel)? {
            (Response::Media { bytes }, descriptors) => {
                let [file]: [OwnedFd; 1] = descriptors.try_into().map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "evoserve-download answered FetchMedia without one memory file",
                    )
                })?;
                Ok(Ok((file, bytes)))
            }
            (Response::Error { message }, _) => Ok(Err(message)),
            (other, _) => Err(unexpected("FetchMedia", &other)),
        }
    }

    /// Closes the channel and waits for the helper to exit.
    ///
    /// # Errors
    ///
    /// Returns the error of waiting for the helper.
    pub fn close(mut self) -> io::Result<ExitStatus> {
        self.connection.shutdown();
        let status = self.child.wait()?;
        self.lifeline.take();
        Ok(status)
    }

    /// Kills the helper and reaps it: its exit is what proves its request ended.
    fn end(&mut self) {
        self.connection.shutdown();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// `error` of `action`, with the helper's exit status and the reason it stated when it ended.
    fn transport_error(&mut self, action: &str, error: io::Error) -> io::Error {
        let mut detail = format!("{action} on the evoserve-download channel: {error}");
        if let Some(status) = self.child.try_wait().ok().flatten() {
            detail.push_str(&format!(" (it exited with {status})"));
        }
        let reason = self.exit_reason();
        if !reason.is_empty() {
            detail.push_str(&format!(": {reason}"));
        }

        io::Error::new(error.kind(), detail)
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.connection.shutdown();
        self.lifeline.take();
        if matches!(self.child.try_wait(), Ok(None) | Err(_)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// A response that does not answer `request`.
fn unexpected(request: &str, response: &Response) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("evoserve-download answered {request} with {response:?}"),
    )
}

/// A close-on-exec pipe: (read end, write end).
fn lifeline() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut ends = [0; 2];
    // SAFETY: `pipe2` initializes both elements of `ends` on success.
    if unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `pipe2` returned two new descriptors this function owns exclusively.
    Ok(unsafe { (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1])) })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::Cancel;

    /// A stand-in for `evoserve-download` that takes its channel and never answers, recording
    /// its pid.
    fn silent_helper(directory: &Path) -> (PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt as _;

        let script = directory.join("evoserve-download");
        let pid = directory.join("pid");
        std::fs::write(
            &script,
            format!("#!/bin/sh\necho $$ > '{}'\nexec sleep 60\n", pid.display()),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        (script, pid)
    }

    /// Spawns the stand-in `script` as the helper.
    ///
    /// A process another test forks while `script` is still open for writing holds it open until
    /// it execs, and an exec of `script` meanwhile fails with `ETXTBSY`; the spawn is tried
    /// again then.
    fn spawn_stand_in(script: &Path) -> Client {
        for _ in 0..100 {
            match Client::spawn(Command::new(script)) {
                Ok(client) => return client,
                Err(error) if error.kind() == io::ErrorKind::ExecutableFileBusy => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("spawning the stand-in helper: {error}"),
            }
        }
        panic!("the stand-in helper stayed busy");
    }

    /// Whether the process the pid file names is gone, reaped included: a zombie still has its
    /// entry.
    fn reaped(pid_file: &Path) -> bool {
        let pid = std::fs::read_to_string(pid_file).unwrap();
        !Path::new("/proc").join(pid.trim()).exists()
    }

    /// A helper that sends nothing ends the wait once its silence outlasts the bound, and the
    /// helper is ended and reaped before the call reports its failure.
    #[test]
    fn a_silent_helper_is_ended_once_its_silence_outlasts_the_bound() {
        let directory = tempfile::tempdir().unwrap();
        let (script, pid) = silent_helper(directory.path());
        let mut client = spawn_stand_in(&script).with_silence(Duration::from_millis(300));

        let started = Instant::now();
        let resolved = client.resolve("Org/Model", None, Lookup::Fetched, None);
        let elapsed = started.elapsed();

        assert_eq!(resolved.unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!(elapsed >= Duration::from_millis(300), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(10), "{elapsed:?}");
        assert!(reaped(&pid), "the silent helper is reaped");
    }

    /// Cancelling a call ends its wait at once, and the helper is ended and reaped first.
    #[test]
    fn a_cancelled_call_ends_its_helper() {
        let directory = tempfile::tempdir().unwrap();
        let (script, pid) = silent_helper(directory.path());
        let mut client = spawn_stand_in(&script);
        let (cancel, cancellation) = Cancel::new().unwrap();
        let cancelling = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            drop(cancel);
        });

        let started = Instant::now();
        let resolved = client.resolve(
            "Org/Model",
            None,
            Lookup::Fetched,
            Some(cancellation.as_fd()),
        );
        let elapsed = started.elapsed();
        cancelling.join().unwrap();

        assert_eq!(resolved.unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert!(elapsed < Duration::from_secs(10), "{elapsed:?}");
        assert!(reaped(&pid), "the cancelled helper is reaped");
    }
}
