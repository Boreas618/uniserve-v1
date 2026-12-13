//! Background doorbell relay forwarding buffer-pool descriptor rings onto a scheduler channel.

use crossbeam_channel::Receiver;
use storage::QueuePair;

/// Forwards the rings of a scheduler's doorbell to its loop (`Scheduler::run`).
///
/// The loop waits on its inbox, a channel, and the doorbell is a descriptor, which a channel
/// cannot be waited on together with. The relay's thread blocks on the doorbell, takes each
/// ring and sends it on a channel of its own, which the loop waits on beside its inbox; rings
/// the loop has not taken yet coalesce into one. The thread ends when the relay is dropped:
/// it waits on its end of a socket pair beside the doorbell, whose other end the relay holds.
pub(in crate::scheduler) struct Relay {
    /// One message per ring the loop has not taken yet, at most one.
    pub(in crate::scheduler) rings: Receiver<()>,
    /// Closing it ends the thread.
    stop: std::os::unix::net::UnixStream,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Relay {
    /// Starts the relay of `queue`'s doorbell.
    ///
    /// # Errors
    ///
    /// Fails when the doorbell cannot be duplicated, the socket pair made, or the thread
    /// started.
    pub(in crate::scheduler) fn start(queue: &QueuePair) -> std::io::Result<Self> {
        let doorbell = queue.doorbell().try_clone_to_owned()?;
        Self::start_fd(doorbell)
    }

    fn start_fd(doorbell: std::os::fd::OwnedFd) -> std::io::Result<Self> {
        let (stop, stopped) = std::os::unix::net::UnixStream::pair()?;
        let (ring, rings) = crossbeam_channel::bounded(1);
        let thread = std::thread::Builder::new()
            .name("scheduler-doorbell".into())
            .spawn(move || relay_loop(doorbell, stopped, ring))?;
        Ok(Self {
            rings,
            stop,
            thread: Some(thread),
        })
    }
}

/// Polls `doorbell` and `stopped` until either `stopped` closes, `doorbell` encounters a fatal
/// poll error/hangup (`POLLERR | POLLHUP | POLLNVAL`), or `read` fails fatally; dropping `ring`
/// notifies the scheduler loop that the doorbell closed instead of spinning at 100% CPU.
fn relay_loop(
    doorbell: std::os::fd::OwnedFd,
    stopped: std::os::unix::net::UnixStream,
    ring: crossbeam_channel::Sender<()>,
) {
    use std::os::fd::AsRawFd as _;

    let mut count = [0_u8; 8];
    loop {
        let mut descriptors = [
            libc::pollfd {
                fd: doorbell.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: stopped.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: poll borrows this live array only for the call.
        let polled = unsafe { libc::poll(descriptors.as_mut_ptr(), 2, -1) };
        if polled < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return;
        }
        // The relay's end closed: the scheduler stopped.
        if descriptors[1].revents != 0 {
            return;
        }
        let revents = descriptors[0].revents;
        if revents & libc::POLLIN != 0 {
            // SAFETY: an eventfd/pipe read into a live 8-byte buffer; fd is non-blocking.
            let n = unsafe { libc::read(doorbell.as_raw_fd(), count.as_mut_ptr().cast(), 8) };
            if n > 0 {
                // A full channel already holds a ring the loop has not taken.
                let _ = ring.try_send(());
            } else if n == 0 {
                return;
            } else {
                let kind = std::io::Error::last_os_error().kind();
                if !matches!(
                    kind,
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                ) {
                    return;
                }
            }
        }
        if revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
            return;
        }
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        // Closing the relay's end of the socket pair ends the thread's poll.
        let _ = self.stop.shutdown(std::net::Shutdown::Both);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod relay_tests {
    use std::io::Write as _;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use super::Relay;

    #[test]
    fn relay_exits_on_doorbell_hup_instead_of_spinning() {
        let (mut writer, reader) = UnixStream::pair().unwrap();
        reader.set_nonblocking(true).unwrap();
        let relay = Relay::start_fd(reader.into()).unwrap();

        writer.write_all(&1u64.to_ne_bytes()).unwrap();
        relay
            .rings
            .recv_timeout(Duration::from_secs(2))
            .expect("relay should forward readable doorbell ring");

        drop(writer);
        let closed = relay.rings.recv_timeout(Duration::from_secs(2));
        assert!(
            matches!(
                closed,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected)
            ),
            "closing the doorbell peer must terminate Relay cleanly, got {closed:?}"
        );
    }
}
