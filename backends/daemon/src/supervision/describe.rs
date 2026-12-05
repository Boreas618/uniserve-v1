//! The descriptions of epoch updates' targets this node runs (`process::Describe`): each one the
//! `engine` command of the daemon's image in its describe mode (`engine --describe`), which opens
//! the target's model on the meta device for this host's ranks and states what placing each of
//! them on each of the host's GPUs costs against what the host's Storage Server retains
//! (`engine::describe`). The daemon executes no package code; the description's process does.
//!
//! A description runs on a thread of its own, which waits for its process, so the node's service
//! goes on serving meanwhile. The thread leaves its reply and wakes the service through a socket
//! the service polls ([`Descriptions::descriptor`]); the service then delivers the reply to its
//! asker ([`Descriptions::ended`]). The leader bounds how long it waits for the reply.

use std::io::{Read as _, Write as _};
use std::os::fd::{AsRawFd as _, RawFd};
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use proto::process::{Described, Reply, reply};

use super::supervisor::Asker;

/// The descriptions running on this node and the replies of those that ended.
#[derive(Default)]
pub(crate) struct Descriptions {
    ended: Arc<Mutex<Vec<(Asker, Reply)>>>,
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
        (asker, id): (Asker, u64),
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
                let kind = run(command, &input)
                    .map(|description| reply::Kind::Described(Described { description }));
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
    pub(crate) fn ended(&self) -> Vec<(Asker, Reply)> {
        if let Some((polled, _)) = &self.wake {
            let mut drained = [0_u8; 64];
            while matches!((&*polled).read(&mut drained), Ok(read) if read > 0) {}
        }
        std::mem::take(&mut *::service::lock(&self.ended))
    }
}

/// Runs the description `command` starts over `input` and returns what it wrote: the
/// description's JSON (`proto::config::Description`).
fn run(mut command: Command, input: &[u8]) -> Result<Vec<u8>, String> {
    let mut child = command
        .spawn()
        .map_err(|error| format!("starting the description: {error}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(input)
            .map_err(|error| format!("passing the description its input: {error}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|error| format!("awaiting the description: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "the description ended with {}; this node's log states why",
            output.status
        ));
    }
    Ok(output.stdout)
}
