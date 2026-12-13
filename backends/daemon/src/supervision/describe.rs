//! The descriptions of epoch updates' targets this node runs (`process::Describe`): each one the
//! `engine` command of the daemon's image in its describe mode (`engine --describe`), which opens
//! the target's model on the meta device for this host's ranks and states what placing each of
//! them on each of the host's GPUs costs against what the host's Storage Server retains
//! (`engine::describe`). The daemon executes no package code; the description's process does.
//!
//! A description runs on a thread of its own, which waits for its process, so the node's service
//! goes on serving meanwhile. The thread leaves its reply and wakes the service through a socket
//! the service polls ([`Descriptions::descriptor`]); the service then delivers the reply to its
//! asker ([`Descriptions::ended`]). A process that has not ended within [`BOUND`] is killed and
//! its description fails, so no description outlives the leader's wait for it, which is longer.

use std::io::{Read as _, Write as _};
use std::os::fd::{AsRawFd as _, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use proto::process::{Described, Reply, reply};

use super::supervisor::Requester;

/// How long a description's process may run: opening the target's model on the meta device for
/// each of the host's ranks and reading the host's weights manifests, without any device memory
/// or checkpoint read. The leader waits a little longer for the reply, so a description that
/// overruns fails here, with its own reason, and its process ends with it.
pub(crate) const BOUND: Duration = Duration::from_secs(600);

/// The descriptions running on this node and the replies of those that ended.
#[derive(Default)]
pub(crate) struct Descriptions {
    ended: Arc<Mutex<Vec<(Requester, Reply)>>>,
    /// The socket pair a description's thread wakes the service through as it ends: the end the
    /// service polls, and the end the threads write, made with the first description.
    wake: Option<(UnixStream, Arc<UnixStream>)>,
}

impl Descriptions {
    /// Starts the description `describing` asks for, request `id` of `asker`, as the `engine`
    /// command of `image`; its reply comes through [`Self::ended`].
    ///
    /// # Errors
    ///
    /// When the input cannot be encoded, the wake cannot be made or the thread cannot start;
    /// nothing runs then.
    pub(crate) fn start(
        &mut self,
        image: &std::path::Path,
        (asker, id): (Requester, u64),
        describing: &proto::config::Describing,
    ) -> Result<(), String> {
        let input = serde_json::to_vec(describing)
            .map_err(|error| format!("encoding the description's input: {error}"))?;
        let mut command = Command::new(image);
        command.arg(proto::ENGINE_COMMAND).arg("--describe");
        command.envs(proto::ENGINE_RUNTIME_ENV);
        command.args(::service::logging::arguments());
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        if self.wake.is_none() {
            let (polled, written) = UnixStream::pair()
                .map_err(|error| format!("making the description's wake: {error}"))?;
            polled
                .set_nonblocking(true)
                .map_err(|error| format!("making the description's wake: {error}"))?;
            self.wake = Some((polled, Arc::new(written)));
        }
        let Some((_, written)) = &self.wake else {
            return Err("the description's wake is made before it starts".to_owned());
        };
        let written = Arc::clone(written);
        let ended = Arc::clone(&self.ended);
        std::thread::Builder::new()
            .name("describe".to_owned())
            .spawn(move || {
                // The process's whole time, from its start to its end, and both instants on the
                // host's clock: against the instants the process logs its phases at, the rest is
                // its start and its exit.
                let began = Instant::now();
                let spawned_unix_ms = unix_ms();
                let ran = run(command, &input, BOUND);
                tracing::info!(
                    ms = began.elapsed().as_secs_f64() * 1e3,
                    spawned_unix_ms,
                    ended_unix_ms = unix_ms(),
                    ended = ran.is_ok(),
                    "the description's process ended"
                );
                let kind = ran.map(|description| reply::Kind::Described(Described { description }));
                let reply = match kind {
                    Ok(kind) => Reply {
                        id,
                        kind: Some(kind),
                        ..Reply::default()
                    },
                    Err(error) => Reply {
                        id,
                        error,
                        ..Reply::default()
                    },
                };
                ::service::lock(&ended).push((asker, reply));
                // A full socket already wakes the service.
                let _ = (&*written).write(b"x");
            })
            .map_err(|error| format!("starting the description's thread: {error}"))?;
        Ok(())
    }

    /// The descriptor the service polls, readable once a description ended; none before the
    /// first description.
    pub(crate) fn descriptor(&self) -> Option<RawFd> {
        self.wake.as_ref().map(|(polled, _)| polled.as_raw_fd())
    }

    /// The replies of the descriptions that ended since the last call, each with its asker.
    pub(crate) fn ended(&self) -> Vec<(Requester, Reply)> {
        if let Some((polled, _)) = &self.wake {
            let mut drained = [0_u8; 64];
            while matches!((&*polled).read(&mut drained), Ok(read) if read > 0) {}
        }
        std::mem::take(&mut *::service::lock(&self.ended))
    }
}

/// Runs the description `command` starts over `input` and returns what it wrote: the
/// description's JSON (`proto::config::Description`). A process still running after `bound` is
/// killed and reaped, and the description fails.
///
/// The wait follows the process's output: a description writes its result whole and ends, so
/// the end of its output is its end, and the reply goes as soon as it ends, without a polling
/// interval's delay on every update's path.
fn run(mut command: Command, input: &[u8], bound: Duration) -> Result<Vec<u8>, String> {
    let deadline = Instant::now() + bound;
    let mut child = command
        .spawn()
        .map_err(|error| format!("starting the description: {error}"))?;
    // Open the child's kernel `pidfd` immediately while unreaped so post-stdout exit waiting
    // blocks in `poll(2)` with zero polling timers.
    let pidfd = service::pidfd_open(child.id()).ok();
    // The output is read beside the input's write, so a description larger than the pipe's
    // buffer does not block its process before it ends.
    let (output_ended, output_end) = std::sync::mpsc::channel();
    let reading = child.stdout.take().map(|mut stdout| {
        std::thread::spawn(move || {
            let mut written = Vec::new();
            let read = stdout.read_to_end(&mut written).map(|_| written);
            // The waiter may have stopped waiting; the output is joined either way.
            let _ = output_ended.send(());
            read
        })
    });
    let passed = child
        .stdin
        .take()
        .map_or(Ok(()), |mut stdin| stdin.write_all(input));

    let overran = || {
        format!(
            "the description did not end within {} s and was killed",
            bound.as_secs()
        )
    };
    let waited = output_end.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    let status = match waited {
        // The output ended, or no output was taken: wait for process exit bounded strictly by
        // `deadline` via `pidfd` (or `waitid(WNOWAIT)` if `pidfd_open` failed).
        Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            wait_child_until(&mut child, pidfd.as_ref(), deadline, bound)
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(overran())
        }
    }?;
    passed.map_err(|error| format!("passing the description its input: {error}"))?;
    if !status.success() {
        return Err(format!(
            "the description ended with {status}; this node's log states why"
        ));
    }
    match reading.map(std::thread::JoinHandle::join) {
        Some(Ok(Ok(written))) => Ok(written),
        Some(Ok(Err(error))) => Err(format!("reading the description: {error}")),
        Some(Err(_)) | None => Err("reading the description: no output".to_owned()),
    }
}

/// Waits for `child` to exit strictly within `deadline` without timer polling: blocks on `pidfd`
/// via `poll(2)` when available, or on a `waitid(P_PID, ..., WEXITED | WNOWAIT)` waiter thread
/// (leaving `child` unreaped until the caller reaps or kills it so PID reuse cannot race
/// `child.kill()`).
fn wait_child_until(
    child: &mut Child,
    pidfd: Option<&OwnedFd>,
    deadline: Instant,
    bound: Duration,
) -> Result<ExitStatus, String> {
    let overran = || {
        format!(
            "the description did not end within {} s and was killed",
            bound.as_secs()
        )
    };
    if let Some(fd) = pidfd {
        loop {
            match child.try_wait() {
                Ok(Some(status)) => return Ok(status),
                Ok(None) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(overran());
                    }
                    let timeout = rustix::time::Timespec {
                        tv_sec: i64::try_from(remaining.as_secs()).unwrap_or(i64::MAX),
                        tv_nsec: i64::from(remaining.subsec_nanos()),
                    };
                    let mut fds = [rustix::event::PollFd::new(fd, rustix::event::PollFlags::IN)];
                    let _ = rustix::event::poll(&mut fds, Some(&timeout));
                }
                Err(error) => return Err(format!("awaiting the description: {error}")),
            }
        }
    }

    if let Some(status) = child
        .try_wait()
        .map_err(|error| format!("awaiting the description: {error}"))?
    {
        return Ok(status);
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        let _ = child.kill();
        let _ = child.wait();
        return Err(overran());
    }

    let Some(pid) = i32::try_from(child.id())
        .ok()
        .and_then(rustix::process::Pid::from_raw)
    else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("awaiting the description: invalid child pid".to_owned());
    };
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<std::io::Result<()>>(1);
    let waiter = std::thread::spawn(move || {
        let res = loop {
            match rustix::process::waitid(
                rustix::process::WaitId::Pid(pid),
                rustix::process::WaitIdOptions::EXITED | rustix::process::WaitIdOptions::NOWAIT,
            ) {
                Ok(_) => break Ok(()),
                Err(rustix::io::Errno::INTR) => continue,
                Err(errno) => break Err(std::io::Error::from(errno)),
            }
        };
        let _ = done_tx.send(res);
    });

    match done_rx.recv_timeout(remaining) {
        Ok(Ok(())) => {
            let _ = waiter.join();
            child
                .wait()
                .map_err(|error| format!("awaiting the description: {error}"))
        }
        Ok(Err(error)) => {
            let _ = child.kill();
            let _ = waiter.join();
            let _ = child.wait();
            Err(format!("awaiting the description: {error}"))
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            // `child` is still unreaped (`WNOWAIT`), so `child.kill()` cannot race PID reuse and
            // immediately unblocks `waiter`.
            let _ = child.kill();
            let _ = waiter.join();
            let _ = child.wait();
            Err(overran())
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            let _ = child.kill();
            let _ = waiter.join();
            let _ = child.wait();
            Err("awaiting the description: exit waiter stopped unexpectedly".to_owned())
        }
    }
}

/// The host clock's instant now, in milliseconds since the Unix epoch.
fn unix_ms() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |since| since.as_secs_f64() * 1e3)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A description that ends returns what its process wrote; one that outruns its bound fails
    /// naming the bound, and its process is ended and reaped, so nothing of it stays on the node.
    #[test]
    fn a_description_past_its_bound_is_killed_and_fails() {
        let mut echo = Command::new("cat");
        echo.stdin(Stdio::piped()).stdout(Stdio::piped());
        assert_eq!(
            run(echo, b"{}", Duration::from_secs(10)).as_deref(),
            Ok(&b"{}"[..])
        );

        let pid_file = tempfile::NamedTempFile::new().unwrap();
        let mut stuck = Command::new("sh");
        stuck
            .arg("-c")
            .arg(format!(
                "echo $$ > {}; exec sleep 600",
                pid_file.path().display()
            ))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        let began = Instant::now();
        let failed = run(stuck, b"", Duration::from_millis(500));
        assert!(
            failed
                .as_ref()
                .is_err_and(|reason| reason.contains("did not end within")),
            "{failed:?}"
        );
        assert!(began.elapsed() < Duration::from_secs(60));
        let pid = std::fs::read_to_string(pid_file.path()).unwrap();
        assert!(
            !std::path::Path::new(&format!("/proc/{}", pid.trim())).exists(),
            "the killed description's process {} was reaped",
            pid.trim()
        );
    }

    /// Even when `pidfd_open` is unavailable (`pidfd == None`), `wait_child_until` must enforce
    /// `deadline`, kill the hung child, and reap it without blocking unboundedly or polling.
    #[test]
    fn wait_child_without_pidfd_enforces_deadline_and_reaps() {
        let mut stuck = Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = stuck.id();
        let bound = Duration::from_millis(80);
        let started = Instant::now();
        let err = wait_child_until(&mut stuck, None, started + bound, bound).unwrap_err();
        let elapsed = started.elapsed();

        assert!(err.contains("did not end within"), "{err}");
        assert!(elapsed >= bound, "returned early: {elapsed:?}");
        assert!(
            elapsed < Duration::from_secs(5),
            "fallback waiter ignored deadline: {elapsed:?}"
        );
        assert!(
            !std::path::Path::new(&format!("/proc/{pid}")).exists(),
            "hung child {pid} must be killed and reaped"
        );
    }
}
