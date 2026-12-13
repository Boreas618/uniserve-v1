//! The channel between a daemon and its successor process, and the order of what crosses it.
//!
//! A daemon that passes its deployment on (the predecessor) has its supervisor shell start the
//! next image as a process of its own (the successor, `serve --succeed FD`), with one end of a
//! Unix socket pair at that descriptor. The two speak in four steps, the predecessor serving on
//! through the first two:
//!
//! 1. **CheckpointOffer.** The predecessor states what the successor would go on with: the handoff's
//!    format, the versions its connections speak and the configurations it would serve with. The
//!    successor checks that it reads all of it and binds what it serves at a new address, then
//!    answers that it accepts or why it refuses, and ends when it refuses.
//! 2. **Storage.** When a storage server serves the node, the predecessor sends the successor its
//!    end of another socket pair, on which the server passes itself on while it serves
//!    (`storage_server::Storage::take`): every client, tensor and buffer pool crosses, and the
//!    successor's server serves them before the daemon's own state crosses.
//! 3. **Boundary.** The predecessor stops its deployment at a boundary and sends its state, with
//!    every descriptor it names, in one frame. The successor goes on with it and answers that it
//!    serves, or why it does not.
//! 4. **Pass.** Once the successor serves, the predecessor makes it the shell's serving process
//!    (`service::shell::Shell::pass`), tells it so, and ends.
//!
//! The predecessor keeps its own copy of every descriptor it sent until it ends, so it goes on
//! serving whenever the successor does not: a successor that refuses or abandons after it took
//! the storage server over hands the server back on a socket pair of its own, whose end its
//! refusal carries, and ends. Neither process runs its destructors once the other owns what they
//! both hold: the one that ends exits at once ([`end`]), since closing a listener removes its
//! socket's file and dropping the daemon ends its processes.

use std::io::{Read as _, Seek as _, Write as _};
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::mpsc::Receiver;

use anyhow::Context as _;
use builder::sysroot::Named;
use serde::{Deserialize, Serialize};
use service::{Connection, HandoverReply};
use tracing::{info, warn};

use super::CheckpointOffer;

/// The option of `hlse serve` that names the successor's end of its channel to the predecessor.
pub const OPTION: &str = "succeed";

/// What the predecessor sends its successor, in this order.
#[derive(Debug, Serialize, Deserialize)]
enum ToSuccessor {
    /// What the successor would go on with ([`CheckpointOffer`]).
    Propose(CheckpointOffer),
    /// The frame carries the successor's end of the channel the node's storage server passes
    /// itself on through.
    Storage,
    /// The predecessor's state at its boundary, encoded in a memfd passed as the frame's last
    /// descriptor (`bytes` long); the preceding descriptors are the ones the handoff names, in
    /// order.
    Boundary { bytes: usize },
    /// The predecessor goes on serving: the successor gives back what it took and ends.
    Abandon,
    /// The successor is the shell's serving process from now on.
    Passed,
}

impl service::Message for ToSuccessor {
    fn encode(&self) -> std::io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> std::io::Result<Self> {
        service::msgpack::decode_lenient(payload)
    }
}

/// Ends this process at once with `code`, after its log is written, without running any
/// destructor: what it holds is the other process's from now on.
pub(super) fn end(code: i32) -> ! {
    service::logging::flush();
    std::process::exit(code)
}

/// The executable this process starts its children from, which the storage server it takes
/// over runs its children from too.
fn program() -> anyhow::Result<storage_server::Program> {
    let mut prefix = service::logging::arguments();
    prefix.push(storage::SERVICE.to_owned());
    storage_server::Program::running(prefix)
        .context("opening this daemon's image for the storage server's children")
}

/// The successor process as its predecessor sees it.
pub(super) struct Successor {
    pid: u32,
    /// Readable once the successor exited.
    pidfd: OwnedFd,
    channel: Connection,
    /// Whether the successor took the node's storage server over.
    storage: bool,
}

/// Why a successor did not serve the boundary it was sent, with the storage server it handed
/// back, when it had taken it over.
pub(super) struct CheckpointError {
    pub(super) error: anyhow::Error,
    pub(super) storage: Option<Box<storage_server::Storage>>,
}

impl Successor {
    /// Has the supervisor shell start `image` as this daemon's successor, in an environment that
    /// states `sysroot` (`None` keeps this process's), leading a session of its own as the
    /// serving process does.
    ///
    /// # Errors
    ///
    /// Fails when this process runs under no shell, or the shell cannot start the image.
    pub(super) fn start(image: &OwnedFd, sysroot: Option<&Named>) -> anyhow::Result<Self> {
        let shell = service::shell::get()?;
        let (ours, theirs) = UnixStream::pair().context("making the successor's channel")?;
        let mut command = service::shell::Command::new(super::image_name(image)?);
        command
            .args(service::logging::arguments())
            .args(["serve".to_owned(), format!("--{OPTION}")])
            .arg(theirs.as_raw_fd().to_string());
        match sysroot {
            Some(Named::Path(path)) => {
                command.env(builder::sysroot::VARIABLE, path.as_os_str());
            }
            Some(Named::Unset) => {
                command.env_remove(builder::sysroot::VARIABLE);
            }
            None => {}
        }
        command.session().inherit_owned(OwnedFd::from(theirs));
        let (pid, pidfd) = shell
            .spawn_successor(image.as_fd(), command)
            .context("starting the successor process")?
            .into_parts()
            .context("extracting the successor pidfd")?;
        info!(successor = pid, "the daemon's successor process starts");
        Ok(Self {
            pid,
            pidfd,
            channel: Connection::new(ours).context("opening the successor's channel")?,
            storage: false,
        })
    }

    /// Sends `proposal` and waits for the successor's answer.
    ///
    /// # Errors
    ///
    /// Why the successor refuses it, after which it ends; or its channel failed.
    pub(super) fn propose(&mut self, proposal: CheckpointOffer) -> anyhow::Result<()> {
        self.channel
            .deliver(&ToSuccessor::Propose(proposal))
            .context("sending the successor the proposal")?;
        match self.answer()? {
            (HandoverReply::Accepted, _) => Ok(()),
            (HandoverReply::Refused { reason }, _) => {
                anyhow::bail!("the successor refuses the proposal: {reason}")
            }
            (HandoverReply::Serving { .. } | HandoverReply::Prepared(()), _) => {
                anyhow::bail!("the successor answered out of turn")
            }
        }
    }

    /// Begins the storage server's switchover to the successor: `switch` asks the server to pass
    /// itself on at the end of a socket pair it is given (`StorageNode::switch_storage`),
    /// returning where its outcome is told, or `None` when no server serves, and the successor is
    /// sent the other end. The caller waits for the outcome, as its thread can wait, and states it
    /// ([`Self::storage_switched`]).
    ///
    /// # Errors
    ///
    /// Fails when the server cannot be asked or the successor's channel failed.
    pub(super) fn switch_storage(
        &mut self,
        switch: impl FnOnce(UnixStream) -> anyhow::Result<Option<Receiver<Result<(), String>>>>,
    ) -> anyhow::Result<Option<Receiver<Result<(), String>>>> {
        let (ours, theirs) = UnixStream::pair().context("making the storage server's channel")?;
        let Some(told) = switch(ours)? else {
            return Ok(None);
        };
        self.channel
            .send_with(&ToSuccessor::Storage, &[theirs.as_fd()])
            .and_then(|()| self.channel.flush())
            .context("sending the successor the storage server's channel")?;
        Ok(Some(told))
    }

    /// States the outcome of the storage server's switchover ([`Self::switch_storage`]), as its
    /// receiver told it.
    ///
    /// # Errors
    ///
    /// Fails when the server did not pass itself on, which it then serves on here; the
    /// successor ends then.
    pub(super) fn storage_switched(
        &mut self,
        told: Result<Result<(), String>, std::sync::mpsc::RecvError>,
    ) -> anyhow::Result<()> {
        match told {
            Ok(Ok(())) => {
                self.storage = true;
                info!("the storage server serves in the successor");
                Ok(())
            }
            Ok(Err(reason)) => {
                anyhow::bail!("the storage server did not pass itself on: {reason}")
            }
            Err(_) => anyhow::bail!("the storage server ended while it passed itself on"),
        }
    }

    /// Sends the boundary, `checkpoint` with the `descriptors` it names, and waits for the
    /// successor's answer: `Ok` once it serves.
    ///
    /// # Errors
    ///
    /// Why it does not serve, with the storage server it handed back to this process (the node
    /// `node`'s) when its refusal did; the caller abandons it otherwise ([`Self::abandon`]).
    pub(super) fn cross(
        &mut self,
        checkpoint: Vec<u8>,
        descriptors: &[BorrowedFd<'_>],
        node: &str,
    ) -> Result<(), CheckpointError> {
        // Carry the serialized boundary in a memfd appended after the checkpoint's descriptors so
        // multi-megabyte active stream sessions cross in one page-cache pass instead of chunked
        // Unix-socket writes.
        let sent = (|| -> anyhow::Result<()> {
            let bytes = checkpoint.len();
            let fd = rustix::fs::memfd_create("hlse-checkpoint", rustix::fs::MemfdFlags::CLOEXEC)
                .context("creating the boundary's memfd")?;
            let mut file = std::fs::File::from(fd);
            file.write_all(&checkpoint)
                .context("writing the boundary to its memfd")?;
            file.rewind().context("rewinding the boundary's memfd")?;
            let mut all = Vec::with_capacity(descriptors.len() + 1);
            all.extend_from_slice(descriptors);
            all.push(file.as_fd());
            self.channel
                .send_with(&ToSuccessor::Boundary { bytes }, &all)
                .and_then(|()| self.channel.flush())
                .context("sending the successor the boundary")?;
            Ok(())
        })();
        // Only a refusal hands the storage server back here; on every other failure the caller
        // abandons the successor ([`Self::abandon`]), which hands it back if it can.
        if let Err(error) = sent {
            return Err(CheckpointError {
                error,
                storage: None,
            });
        }
        match self.answer() {
            Ok((HandoverReply::Serving { .. }, _)) => Ok(()),
            Ok((HandoverReply::Refused { reason }, channel)) => Err(CheckpointError {
                error: anyhow::anyhow!("the successor does not serve the boundary: {reason}"),
                storage: self.take_back(node, channel).map(Box::new),
            }),
            Ok((HandoverReply::Accepted | HandoverReply::Prepared(()), _)) => {
                Err(CheckpointError {
                    error: anyhow::anyhow!("the successor answered the boundary out of turn"),
                    storage: None,
                })
            }
            Err(error) => Err(CheckpointError {
                error,
                storage: None,
            }),
        }
    }

    /// Makes the successor the shell's serving process and tells it so; this process serves
    /// nothing afterwards.
    ///
    /// # Errors
    ///
    /// Fails when the shell does not take the successor as its serving process.
    pub(super) fn pass(mut self) -> anyhow::Result<()> {
        service::shell::get()?
            .pass(self.pid)
            .context("making the successor the shell's serving process")?;
        if let Err(error) = self.channel.deliver(&ToSuccessor::Passed) {
            warn!(%error, "telling the successor it serves failed");
        }
        Ok(())
    }

    /// Tells the successor this daemon goes on serving, and takes back the storage server it
    /// took over, as the node `node`'s; the successor ends.
    pub(super) fn abandon(mut self, node: &str) -> Option<storage_server::Storage> {
        if let Err(error) = self.channel.deliver(&ToSuccessor::Abandon) {
            warn!(%error, "telling the successor this daemon goes on failed");
        }
        if !self.storage {
            return None;
        }
        match self.answer() {
            Ok((HandoverReply::Refused { .. }, channel)) => self.take_back(node, channel),
            Ok(_) | Err(_) => self.take_back(node, None),
        }
    }

    /// The storage server the successor hands back on `channel`, the end its refusal carried,
    /// taken over as the node `node`'s; `None` when it took none over. A server it took over and
    /// does not hand back is lost, which is logged.
    fn take_back(
        &mut self,
        node: &str,
        channel: Option<OwnedFd>,
    ) -> Option<storage_server::Storage> {
        if !std::mem::take(&mut self.storage) {
            return None;
        }
        let taken = channel
            .context("the successor that held the storage server does not hand it back")
            .and_then(|channel| {
                let (storage, _) =
                    storage_server::Storage::take(UnixStream::from(channel), node, program()?)?;
                Ok(storage)
            });
        match taken {
            Ok(storage) => Some(storage),
            Err(error) => {
                warn!("the storage server the successor held is lost: {error:#}");
                None
            }
        }
    }

    /// The successor's next answer, with the descriptor its frame carried.
    fn answer(&mut self) -> anyhow::Result<(HandoverReply, Option<OwnedFd>)> {
        let (answer, mut descriptors) = self
            .channel
            .recv_next_with::<HandoverReply>()
            .context("the successor's channel ended")?;
        Ok((answer, descriptors.pop()))
    }
}

impl Drop for Successor {
    /// Reaps the successor once it exited, on a thread of its own: a successor that did not
    /// serve ends once its channel closed.
    fn drop(&mut self) {
        let pid = self.pid;
        let Ok(pidfd) = self.pidfd.try_clone() else {
            return;
        };
        let reaped = std::thread::Builder::new()
            .name("successor-reap".to_owned())
            .spawn(move || {
                let mut ready = [rustix::event::PollFd::new(
                    &pidfd,
                    rustix::event::PollFlags::IN,
                )];
                while let Err(rustix::io::Errno::INTR) = rustix::event::poll(&mut ready, None) {}
                if let Ok(shell) = service::shell::get()
                    && let Err(error) = shell.reap(pid)
                {
                    warn!(successor = pid, %error, "reaping the successor failed");
                }
            });
        if let Err(error) = reaped {
            warn!(successor = pid, %error, "the successor is not reaped");
        }
    }
}

/// The predecessor as its successor sees it.
///
/// Until this process serves, everything it took over is the predecessor's to go on with: every
/// failure on the way ends in [`Predecessor::refuse`], which hands the storage server back and
/// ends this process without dropping anything it took over.
pub(super) struct Predecessor {
    channel: Connection,
    /// The predecessor's process id, whose storage clients the successor re-binds to itself.
    pid: i32,
    /// The storage server this process took over, while it holds it.
    storage: Option<storage_server::Handle>,
    /// The taken storage server's owner, with the highest epoch its ledger names of each
    /// deployment, until the boundary's restore takes it ([`Self::take_storage`]). Held here so
    /// that no failure drops it, which would stop the server.
    taken: Option<(storage_server::Storage, Vec<(String, u64)>)>,
    /// Whose the socket files of the listeners this process restores are: the predecessor's
    /// until this process told it that it serves ([`Self::serve`]).
    inheritance: service::Inheritance,
}

/// What the predecessor sent after the proposal.
pub(super) enum Sent {
    /// Its boundary: the serialized checkpoint and its descriptor table.
    Boundary {
        checkpoint: Vec<u8>,
        fds: service::FdTable,
    },
    /// It goes on serving.
    Abandoned,
}

impl Predecessor {
    /// The predecessor at the other end of `channel`, this process's end, which its command
    /// line named.
    ///
    /// # Errors
    ///
    /// Fails when the descriptor is no connected Unix socket.
    pub(super) fn new(channel: OwnedFd) -> anyhow::Result<Self> {
        let pid = rustix::net::sockopt::socket_peercred(&channel)
            .context("reading the predecessor's process id")?
            .pid
            .as_raw_nonzero()
            .get();
        Ok(Self {
            channel: Connection::new(UnixStream::from(channel))
                .context("opening the predecessor's channel")?,
            pid,
            storage: None,
            taken: None,
            inheritance: service::Inheritance::new(),
        })
    }

    /// The inheritance the listeners this process restores are restored under: their socket
    /// files stay the predecessor's until this process serves.
    pub(super) fn inheritance(&self) -> &service::Inheritance {
        &self.inheritance
    }

    /// The predecessor's proposal.
    ///
    /// # Errors
    ///
    /// Fails when the channel ends or the proposal does not read.
    pub(super) fn proposal(&mut self) -> anyhow::Result<CheckpointOffer> {
        match self.channel.recv_next::<ToSuccessor>() {
            Ok(ToSuccessor::Propose(proposal)) => Ok(proposal),
            Ok(other) => anyhow::bail!("the predecessor sent {other:?} before its proposal"),
            Err(error) => Err(anyhow::Error::new(error).context("reading the proposal")),
        }
    }

    /// Tells the predecessor this process goes on with its proposal.
    ///
    /// # Errors
    ///
    /// Fails when the channel fails.
    pub(super) fn accept(&mut self) -> anyhow::Result<()> {
        self.channel
            .deliver(&HandoverReply::<()>::Accepted)
            .context("accepting the proposal")
    }

    /// Waits for what the predecessor sends after its proposal, taking the storage server over
    /// as the node `node`'s when it passes it on first ([`Self::take_storage`]).
    ///
    /// # Errors
    ///
    /// Fails when the channel ends or the storage server cannot be taken over, which then
    /// serves on in the predecessor.
    pub(super) fn wait(&mut self, node: &str) -> anyhow::Result<Sent> {
        loop {
            let (sent, mut descriptors) = self
                .channel
                .recv_next_with::<ToSuccessor>()
                .context("the predecessor's channel ended")?;
            match sent {
                ToSuccessor::Storage => {
                    let channel = descriptors
                        .pop()
                        .context("the predecessor sent no storage server's channel")?;
                    let (taken, highest) =
                        storage_server::Storage::take(UnixStream::from(channel), node, program()?)?;
                    self.storage = Some(taken.handle());
                    self.taken = Some((taken, highest));
                }
                ToSuccessor::Boundary { bytes } => {
                    let fd = descriptors
                        .pop()
                        .context("the predecessor's boundary lacks its memfd")?;
                    let mut file = std::fs::File::from(fd);
                    file.rewind().context("rewinding the boundary's memfd")?;
                    let mut checkpoint = vec![0u8; bytes];
                    file.read_exact(&mut checkpoint)
                        .context("reading the boundary from its memfd")?;
                    return Ok(Sent::Boundary {
                        checkpoint,
                        fds: service::FdTable::from_fds(descriptors),
                    });
                }
                ToSuccessor::Abandon => return Ok(Sent::Abandoned),
                other => anyhow::bail!("the predecessor sent {other:?} out of turn"),
            }
        }
    }

    /// The storage server this process took over, for the boundary's restore, with the highest
    /// epoch its ledger names of each deployment. A refusal after this still hands it back,
    /// from its thread, whoever owns it here.
    pub(super) fn take_storage(&mut self) -> Option<(storage_server::Storage, Vec<(String, u64)>)> {
        self.taken.take()
    }

    /// Re-binds the predecessor's storage clients to this process and tells the predecessor
    /// this process serves; then waits until the predecessor passed it the shell's serving role
    /// or ended.
    pub(super) fn serve(mut self) {
        if let Some(storage) = &self.storage {
            storage.rebind(self.pid);
        }
        if let Err(error) = self.channel.deliver(&HandoverReply::<()>::Serving {
            pid: std::process::id(),
        }) {
            warn!(%error, "telling the predecessor this process serves failed");
            return;
        }
        // The predecessor lets go of its sockets once it reads that this process serves: their
        // files are this process's to remove from now on.
        self.inheritance.serve();
        match self.channel.recv_next::<ToSuccessor>() {
            Ok(ToSuccessor::Passed) => info!("this process is the shell's serving process"),
            Ok(other) => warn!("the predecessor sent {other:?} once this process served"),
            Err(error) => warn!(%error, "the predecessor ended without passing the serving role"),
        }
    }

    /// Tells the predecessor this process does not go on, for `reason`, handing back the storage
    /// server it took over, and ends this process without dropping anything it took over.
    pub(super) fn refuse(&mut self, reason: &anyhow::Error) -> ! {
        warn!("this process does not succeed the daemon: {reason:#}");
        let reason = format!("{reason:#}");
        match self.storage.take() {
            Some(storage) => {
                let handed = UnixStream::pair()
                    .context("making the channel the storage server is handed back through")
                    .and_then(|(ours, theirs)| {
                        let told = storage.switch_to(ours, None);
                        self.channel
                            .send_with(&HandoverReply::<()>::Refused { reason }, &[theirs.as_fd()])
                            .and_then(|()| self.channel.flush())
                            .context("refusing")?;
                        drop(theirs);
                        match told.recv() {
                            Ok(Ok(())) => Ok(()),
                            Ok(Err(why)) => anyhow::bail!("{why}"),
                            Err(_) => anyhow::bail!("the storage server ended"),
                        }
                    });
                match handed {
                    Ok(()) => info!("the storage server serves in the predecessor again"),
                    Err(error) => warn!("handing the storage server back failed: {error:#}"),
                }
            }
            None => {
                if let Err(error) = self
                    .channel
                    .deliver(&HandoverReply::<()>::Refused { reason })
                {
                    warn!(%error, "telling the predecessor this process refuses failed");
                }
            }
        }
        end(1)
    }

    /// Unwraps `result` or refuses the succession before anything taken over is dropped.
    pub(super) fn require<T, E: Into<anyhow::Error>>(&mut self, result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => self.refuse(&error.into()),
        }
    }
}
