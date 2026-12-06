//! Outbound connections a package dials (`hlse::base::connect`), carried by the same
//! [`Connections`] machine and OS backend as the connections the listeners accept.
//!
//! A package's dial reaches the daemon as an address; the daemon dials it only when the
//! deployment's egress allowlist (`server_config.egress`) names it exactly, and only under the
//! machine's [`Dial`] permit, which the dial settles by the connection it established
//! (`Establish`) or by its failure (`DialFailed`): a refused, unreachable or timed-out dial is a
//! stated outcome of the machine, and an exec's handover starts only once no dial is outstanding
//! (no connection is dialed outside the handover, `hlse_core::connections`). A dialed
//! connection is served as an accepted one (its bytes buffered by the machine, its writes
//! ordered, carried across an exec), except that the bytes its peer sends are the package's to
//! read ([`ConnectionManager::receive`]) and never reach a handler, and its peer's close leaves
//! the bytes received before it readable.

use std::sync::Mutex;
use std::time::Duration;

use hlse_core::connections::{ConnId, Dial, Input, Output};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::watch;
use tokio_util::either::Either;
use tokio_util::sync::CancellationToken;

use super::{CLIENT_LISTENER, ConnectionManager, ManagerState, intake_of, refusal};

/// The longest a dial waits for its peer: a caller's own bound is shorter when its deadline is.
/// A peer that answers neither a connect nor a refusal in it is unreachable for the package.
pub(crate) const DIAL_TIMEOUT: Duration = Duration::from_secs(10);

/// A dial the machine asked for and that has not settled: dropped unsettled, as when the task
/// dialing is cancelled, it settles as failed, so no dial holds an exec's handover back.
struct Dialing<'a> {
    state: &'a Mutex<ManagerState>,
    intake: &'a watch::Sender<(bool, u64)>,
    dial: Option<Dial>,
}

impl Dialing<'_> {
    /// Settles the dial with `input`, made from it, and publishes the intake the machine states.
    fn settle(&mut self, settle: impl FnOnce(Dial) -> Input) -> Vec<Output> {
        let Some(dial) = self.dial.take() else {
            return Vec::new();
        };
        let mut state = service::lock(self.state);
        let outputs = state.step(settle(dial));
        let intake = intake_of(&state.machine);
        drop(state);
        self.intake.send_replace(intake);
        outputs
    }
}

impl Drop for Dialing<'_> {
    fn drop(&mut self) {
        self.settle(Dial::failed);
    }
}

impl ConnectionManager {
    /// Dials `address` for a package when `egress` (the deployment's `server_config.egress`)
    /// names it, waiting at most `timeout` for the peer, and serves the connection under
    /// `shutdown` once it is established. Returns the connection's identity, which the package's
    /// sends, receives and hangup name.
    ///
    /// # Errors
    ///
    /// The refusal of an address outside `egress`, a dial the machine does not ask for (an exec
    /// stopped the intake), and the failure of the dial itself (refused, unreachable, timed out),
    /// which the machine records as the dial's outcome.
    pub(crate) async fn dial(
        self: &std::sync::Arc<Self>,
        address: &str,
        egress: &[String],
        timeout: Duration,
        shutdown: CancellationToken,
    ) -> Result<ConnId, String> {
        if !egress.iter().any(|allowed| allowed == address) {
            return Err(format!(
                "{address} is not an address of the deployment's `server_config.egress`"
            ));
        }

        let asked = {
            let mut state = service::lock(&self.state);
            let outputs = state.step(Input::Connect {
                address: address.to_owned(),
            });
            let intake = intake_of(&state.machine);
            drop(state);
            self.intake.send_replace(intake);
            match refusal(&outputs) {
                Some(fault) => Err(format!("the dial of {address} is refused: {fault}")),
                None => outputs
                    .into_iter()
                    .find_map(|output| match output {
                        Output::Connect(dial) => Some(dial),
                        _ => None,
                    })
                    .ok_or_else(|| format!("the dial of {address} was not asked")),
            }
        };
        let mut dialing = Dialing {
            state: &self.state,
            intake: &self.intake,
            dial: Some(asked?),
        };

        let connected = tokio::time::timeout(timeout.min(DIAL_TIMEOUT), connect(address)).await;
        let stream = match connected {
            Ok(Ok(stream)) => stream,
            Ok(Err(error)) => {
                dialing.settle(Dial::failed);
                return Err(format!("dialing {address} failed: {error}"));
            }
            Err(_) => {
                dialing.settle(Dial::failed);
                return Err(format!("dialing {address} timed out"));
            }
        };
        let (unix, fd) = match &stream {
            Either::Left(tcp) => (false, std::os::fd::AsFd::as_fd(tcp).try_clone_to_owned()),
            Either::Right(uds) => (true, std::os::fd::AsFd::as_fd(uds).try_clone_to_owned()),
        };
        let fd = match fd {
            Ok(fd) => fd,
            Err(error) => {
                dialing.settle(Dial::failed);
                return Err(format!("keeping the socket of {address}: {error}"));
            }
        };

        // The identity is allocated and the connection served under the lock the establishment
        // steps under, so no other input names it before its reader runs.
        let Some(dial) = dialing.dial.take() else {
            return Err(format!("the dial of {address} settled already"));
        };
        let mut state = service::lock(&self.state);
        let id: ConnId = state.next_id;
        state.next_id = state.next_id.saturating_add(1);
        let outputs = state.step(dial.established(id));
        self.intake.send_replace(intake_of(&state.machine));
        let established = outputs.iter().any(
            |output| matches!(output, Output::Established(established) if established.connection() == id),
        );
        if !established {
            let fault = refusal(&outputs)
                .map(ToString::to_string)
                .unwrap_or_default();
            return Err(format!(
                "the connections machine refused the connection to {address}: {fault}"
            ));
        }
        self.attach(
            &mut state,
            id,
            CLIENT_LISTENER,
            Some(address.to_owned()),
            unix,
            fd,
            stream,
            shutdown,
        );
        Ok(id)
    }

    /// Hands a package up to `max_bytes` of the bytes dialed connection `id` received and it has
    /// not read, in order and each once: the machine commits them as read (inbound order, exactly
    /// once). Empty when none waits.
    ///
    /// # Errors
    ///
    /// When `id` is no open dialed connection, while an exec holds the connections, and once the
    /// peer closed and every byte it sent was read (the connection then closes).
    pub(crate) fn receive(&self, id: ConnId, max_bytes: usize) -> Result<Vec<u8>, String> {
        let mut state = service::lock(&self.state);
        let eof = dialed(&state, id)?;
        if state.machine.execing() {
            return Err(format!(
                "connection {id} is held for the daemon's exec; read it again"
            ));
        }
        let unread = state.machine.unread(id).len();
        if unread == 0 {
            if eof {
                let _ = state.step(Input::Close { connection: id });
                return Err(format!("the peer of connection {id} closed it"));
            }
            return Ok(Vec::new());
        }

        // One read is one handler-less call over the unread bytes: started and committed under
        // the lock, so no call is in flight when the lock is released.
        let len = unread.min(max_bytes);
        if len == 0 {
            return Ok(Vec::new());
        }
        let outputs = state.step(Input::AcceptStart {
            connection: id,
            len,
        });
        let call = outputs
            .into_iter()
            .find_map(|output| match output {
                Output::Call(call) => Some(call),
                _ => None,
            })
            .ok_or_else(|| format!("the connections machine refused reading connection {id}"))?;
        let outputs = state.step(call.commit(len));
        if let Some(fault) = refusal(&outputs) {
            return Err(format!("reading connection {id}: {fault}"));
        }
        Ok(outputs
            .into_iter()
            .find_map(|output| match output {
                Output::Delivered(delivered) => Some(delivered.bytes().to_vec()),
                _ => None,
            })
            .unwrap_or_default())
    }

    /// Queues `bytes` to be written to dialed connection `id` after every byte queued before,
    /// under the engine generation the machine states alive (outbound order, exactly once or
    /// closed).
    ///
    /// # Errors
    ///
    /// When `id` is no open dialed connection, or the machine refuses the bytes (no engine
    /// generation is alive, the connection closed).
    pub(crate) fn send(&self, id: ConnId, bytes: Vec<u8>) -> Result<(), String> {
        let mut state = service::lock(&self.state);
        dialed(&state, id)?;
        let generation = state
            .engine()
            .ok_or_else(|| format!("no engine generation is alive to write connection {id}"))?;
        let outputs = state.step(Input::Respond {
            connection: id,
            generation,
            bytes,
        });
        match refusal(&outputs) {
            Some(fault) => Err(format!("writing connection {id}: {fault}")),
            None => Ok(()),
        }
    }

    /// Closes dialed connection `id` once the bytes queued before are written.
    ///
    /// # Errors
    ///
    /// When `id` is no open dialed connection.
    pub(crate) fn hangup(&self, id: ConnId) -> Result<(), String> {
        let mut state = service::lock(&self.state);
        dialed(&state, id)?;
        let _ = state.step(Input::Close { connection: id });
        Ok(())
    }

    /// Records that the peer of `id` closed its side, when `id` is a dialed connection: it stays
    /// open for the package to read what the peer sent before. Whether `id` is dialed.
    pub(super) fn peer_closed(&self, id: ConnId) -> bool {
        let mut state = service::lock(&self.state);
        match state.live.get_mut(&id) {
            Some(conn) if conn.dialed.is_some() => {
                conn.eof = true;
                conn.heard.send_replace(true);
                true
            }
            _ => false,
        }
    }
}

/// Whether the peer of `id`, an open dialed connection of `state`, closed its side.
fn dialed(state: &super::ManagerState, id: ConnId) -> Result<bool, String> {
    match state.live.get(&id) {
        Some(conn) if conn.dialed.is_some() => Ok(conn.eof),
        Some(_) => Err(format!("connection {id} was not dialed")),
        None => Err(format!("connection {id} is closed")),
    }
}

/// Connects to `address`: `unix:<path>` over a Unix socket, `<host>:<port>` over TCP.
async fn connect(address: &str) -> std::io::Result<Either<TcpStream, UnixStream>> {
    match address.strip_prefix("unix:") {
        Some(path) => UnixStream::connect(path).await.map(Either::Right),
        None => TcpStream::connect(address).await.map(Either::Left),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::net::TcpListener;

    use super::*;

    /// A local peer to dial, and the allowlist that names it.
    async fn peer() -> (TcpListener, Vec<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        (listener, vec![address])
    }

    /// Reads from dialed connection `id` until `len` bytes arrived.
    async fn received(manager: &ConnectionManager, id: ConnId, len: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while bytes.len() < len {
            bytes.extend(manager.receive(id, 3).unwrap());
            assert!(
                tokio::time::Instant::now() < deadline,
                "the peer's bytes arrive"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        bytes
    }

    /// A package's bytes reach the peer in the order it sent them, and the peer's bytes reach
    /// the package in order and once, a read at a time; no handler is handed them.
    #[tokio::test]
    async fn a_dialed_connection_carries_both_streams_in_order() {
        let (listener, egress) = peer().await;
        let manager = ConnectionManager::new(64 * 1024);
        let handled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen = Arc::clone(&handled);
        manager.set_consumer(super::super::Consumer::Sync(Arc::new(move |_, _, _| {
            seen.store(true, std::sync::atomic::Ordering::SeqCst);
            super::super::ByteDecision::NeedMore
        })));

        let shutdown = CancellationToken::new();
        let id = manager
            .dial(&egress[0], &egress, DIAL_TIMEOUT, shutdown.clone())
            .await
            .unwrap();
        let (mut socket, _) = listener.accept().await.unwrap();

        manager.send(id, b"hello ".to_vec()).unwrap();
        manager.send(id, b"collector".to_vec()).unwrap();
        let mut sent = vec![0; 15];
        socket.read_exact(&mut sent).await.unwrap();
        assert_eq!(sent, b"hello collector");

        socket.write_all(b"HTTP/1.1 200 OK\r\n").await.unwrap();
        assert_eq!(received(&manager, id, 17).await, b"HTTP/1.1 200 OK\r\n");
        assert!(
            manager.receive(id, 64).unwrap().is_empty(),
            "each byte is read once"
        );
        assert!(!handled.load(std::sync::atomic::Ordering::SeqCst));

        manager.hangup(id).unwrap();
        let mut rest = Vec::new();
        socket.read_to_end(&mut rest).await.unwrap();
        assert!(rest.is_empty());
        assert!(manager.send(id, b"late".to_vec()).is_err());
        shutdown.cancel();
    }

    /// An address outside the allowlist is refused before any dial, and a dial the peer refuses
    /// fails as the dial's stated outcome: neither leaves a dial outstanding.
    #[tokio::test]
    async fn a_refused_dial_is_an_outcome_and_leaves_no_dial_outstanding() {
        // A port this test holds bound without listening on it: a connection to it is refused,
        // and while it stays bound no other socket of the host can take the port and accept the
        // dial, which a port a closed listener freed does not guarantee.
        let closed = tokio::net::TcpSocket::new_v4().unwrap();
        closed.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let egress = vec![closed.local_addr().unwrap().to_string()];
        let manager = ConnectionManager::new(64 * 1024);
        let shutdown = CancellationToken::new();

        let outside = manager
            .dial("127.0.0.1:9", &egress, DIAL_TIMEOUT, shutdown.clone())
            .await;
        assert!(outside.unwrap_err().contains("server_config.egress"));

        let refused = manager
            .dial(&egress[0], &egress, DIAL_TIMEOUT, shutdown.clone())
            .await;
        assert!(refused.unwrap_err().contains("failed"), "the dial fails");
        let state = service::lock(&manager.state);
        assert_eq!(state.machine.dialing(), 0);
        assert!(state.live.is_empty());
        assert_eq!(*manager.intake.borrow(), (true, 0));
    }

    /// The bytes a peer sent before it closed stay readable; once read, the next read states
    /// the close.
    #[tokio::test]
    async fn a_closed_peer_leaves_its_bytes_readable() {
        let (listener, egress) = peer().await;
        let manager = ConnectionManager::new(64 * 1024);
        let shutdown = CancellationToken::new();
        let id = manager
            .dial(&egress[0], &egress, DIAL_TIMEOUT, shutdown.clone())
            .await
            .unwrap();
        let (mut socket, _) = listener.accept().await.unwrap();
        socket.write_all(b"bye").await.unwrap();
        drop(socket);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let mut bytes = Vec::new();
        let closed = loop {
            match manager.receive(id, 64) {
                Ok(read) => bytes.extend(read),
                Err(error) => break error,
            }
            assert!(tokio::time::Instant::now() < deadline, "the close is read");
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        assert_eq!(bytes, b"bye");
        assert!(closed.contains("closed"), "{closed}");
        assert!(manager.receive(id, 64).is_err());
        shutdown.cancel();
    }

    /// An exec's handover holds a dialed connection with the bytes it received and has not
    /// read: the next image hands them to the package's read, keeps the connection dialed, and
    /// writes to the same peer: a connection survives a daemon exec.
    #[tokio::test]
    async fn a_handover_keeps_a_dialed_connections_bytes() {
        let (listener, egress) = peer().await;
        let manager = ConnectionManager::new(64 * 1024);
        let shutdown = CancellationToken::new();
        let id = manager
            .dial(&egress[0], &egress, DIAL_TIMEOUT, shutdown.clone())
            .await
            .unwrap();
        let (mut socket, _) = listener.accept().await.unwrap();
        socket.write_all(b"before").await.unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while service::lock(&manager.state).machine.unread(id).len() < 6 {
            assert!(tokio::time::Instant::now() < deadline, "the bytes arrive");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        let accepting = manager.stop_accepting().await;
        let driving = manager.stop_driving_accepts().await;
        let mut fds = service::FdTable::new();
        let (snap, held) = manager.checkpoint(&mut fds).await.unwrap();
        assert_eq!(
            snap.connections[0].dialed.as_deref(),
            Some(egress[0].as_str())
        );
        socket.write_all(b" after").await.unwrap();
        shutdown.cancel();
        let _replaced = std::mem::ManuallyDrop::new((held, driving, accepting));

        let next = CancellationToken::new();
        let resumed = ConnectionManager::restore(snap, &mut fds, next.clone()).unwrap();
        assert_eq!(received(&resumed, id, 12).await, b"before after");
        assert_eq!(
            resumed.listener_of(id),
            None,
            "a dialed connection has no listener"
        );
        resumed.send(id, b"ack".to_vec()).unwrap();
        let mut ack = [0; 3];
        socket.read_exact(&mut ack).await.unwrap();
        assert_eq!(&ack, b"ack");
        next.cancel();
    }
}
