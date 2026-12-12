//! Inbound connections a package listens for (`hlse::base::listen`, `listener_accept`,
//! `listener_close`): the sockets a publisher binds for its subscribers to dial, such as a ZMQ
//! PUB or ROUTER socket.
//!
//! The leader daemon binds each listener for the engines that ask ([`Inbound::listen`]) and
//! takes one connection from its backlog when a package asks ([`Inbound::accept`]), never
//! ahead of the ask. Each take runs under the machine's [`Grant`](super::Take), the permit the
//! client listener's accept loop takes connections under, so a connection a package's listener
//! takes is a connection of the machine like any other: its bytes ordered and buffered, carried
//! across an exec (C3), and none taken while an exec stops the intake (C4). Such a connection
//! is the package's as a dialed one is ([`ConnectionManager::receive`], `send`, `hangup`): its
//! bytes never reach a handler.
//!
//! A listener belongs to the engines that hold it. An engine that listens on an address another
//! engine of the deployment holds shares that listener, as an epoch's engines do while one
//! succeeds the other on the same port; the listener closes once no engine holds it, its last
//! holder released it ([`Inbound::unlisten`]) or its process link closed
//! ([`Inbound::release`]), which also closes the connections that engine took, so a subscriber
//! of an engine that ended dials again and reaches the engine that serves. The listening
//! sockets are not handed to the daemon's next image: an exec closes them, and a package whose
//! accept the next image refuses listens again. Listener identities start at a value drawn from
//! the clock, so an identity an engine kept across an exec names no listener of the next image.

use std::collections::{BTreeMap, BTreeSet};
use std::io::ErrorKind;
use std::net::{SocketAddr, ToSocketAddrs as _};
use std::sync::{Arc, Mutex};

use hlse_core::connections::ConnId;
use tokio::net::TcpSocket;
use tokio_util::either::Either;
use tokio_util::sync::CancellationToken;

use super::{CLIENT_LISTENER, ConnectionManager};

/// The backlog of a package's listener: connections the kernel completes before a package
/// takes them, as many as a publisher's subscribers dial at once.
const BACKLOG: u32 = 1024;

/// The listeners packages hold on this node and the connections each engine took from them.
pub(crate) struct Inbound {
    held: Mutex<FrozenListeners>,
}

#[derive(Default)]
struct FrozenListeners {
    /// The identity the next listener takes.
    next: u64,
    listeners: BTreeMap<u64, Listening>,
    /// The connections each engine took from a listener and that may still be open.
    taken: BTreeMap<u64, Vec<ConnId>>,
}

/// One bound listener and the engines that hold it.
struct Listening {
    address: SocketAddr,
    /// Non-blocking, so a take with no connection waiting returns at once.
    socket: std::net::TcpListener,
    engines: BTreeSet<u64>,
}

impl Inbound {
    /// No listener held.
    pub(crate) fn new() -> Self {
        // Unique across the daemon's images (see the module's documentation).
        let next = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |since| {
                u64::try_from(since.as_nanos()).unwrap_or(u64::MAX >> 1)
            })
            .max(1);
        Self {
            held: Mutex::new(FrozenListeners {
                next,
                ..FrozenListeners::default()
            }),
        }
    }

    /// Listens on `address` (`<host>:<port>`) for `engine` and returns the listener's identity:
    /// the listener another engine holds at the same address, or a new one.
    ///
    /// # Errors
    ///
    /// When `address` resolves to no socket address, or the system refuses the bind (the port
    /// is taken by another process).
    pub(crate) fn listen(&self, engine: u64, address: &str) -> Result<u64, String> {
        let resolved = address
            .to_socket_addrs()
            .map_err(|error| format!("{address} is no address to listen on: {error}"))?
            .next()
            .ok_or_else(|| format!("{address} resolves to no address"))?;
        let mut held = service::lock(&self.held);
        if let Some((&id, listening)) = held
            .listeners
            .iter_mut()
            .find(|(_, listening)| listening.address == resolved)
        {
            listening.engines.insert(engine);
            return Ok(id);
        }

        let socket = bind(resolved).map_err(|error| format!("listening on {address}: {error}"))?;
        // A port the system picked (0) is the one the listener is known by from then on.
        let resolved = socket.local_addr().unwrap_or(resolved);
        let id = held.next;
        held.next = held.next.wrapping_add(1).max(1);
        held.listeners.insert(
            id,
            Listening {
                address: resolved,
                socket,
                engines: BTreeSet::from([engine]),
            },
        );
        tracing::info!(engine, %address, listener = id, "a package listens");
        Ok(id)
    }

    /// Takes one connection waiting on `listener` for `engine`, under a take the machine grants,
    /// and serves it under `shutdown` as the package's; `None` when none waits.
    ///
    /// # Errors
    ///
    /// When `engine` holds no listener `listener` (released, or of the daemon's previous image),
    /// while an exec stops the intake, and when the machine refuses the connection.
    pub(crate) fn accept(
        &self,
        connections: &Arc<ConnectionManager>,
        engine: u64,
        listener: u64,
        shutdown: CancellationToken,
    ) -> Result<Option<ConnId>, String> {
        let mut held = service::lock(&self.held);
        let listening = held
            .listeners
            .get(&listener)
            .filter(|listening| listening.engines.contains(&engine))
            .ok_or_else(|| format!("listener {listener} is held by no engine that asks"))?;
        let take = connections
            .take(CLIENT_LISTENER)
            .ok_or_else(|| "the daemon's exec holds the intake; accept again".to_owned())?;
        // The take, dropped unused, is settled as untaken.
        let (stream, peer) = match listening.socket.accept() {
            Ok(accepted) => accepted,
            Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(None),
            Err(error) => return Err(format!("accepting on listener {listener}: {error}")),
        };
        let stream = stream
            .set_nonblocking(true)
            .and_then(|()| stream.set_nodelay(true))
            .and_then(|()| tokio::net::TcpStream::from_std(stream))
            .map_err(|error| format!("serving the connection of {peer}: {error}"))?;
        let id = connections
            .register_owned(take, Either::Left(stream), Some(peer.to_string()), shutdown)
            .map_err(|error| error.to_string())?;

        let taken = held.taken.entry(engine).or_default();
        taken.retain(|&open| connections.is_live(open));
        taken.push(id);
        Ok(Some(id))
    }

    /// Releases `engine`'s hold of `listener`, which closes once no engine holds it. The
    /// connections it took stay the package's.
    ///
    /// # Errors
    ///
    /// When `engine` holds no listener `listener`.
    pub(crate) fn unlisten(&self, engine: u64, listener: u64) -> Result<(), String> {
        let mut held = service::lock(&self.held);
        let listening = held
            .listeners
            .get_mut(&listener)
            .filter(|listening| listening.engines.contains(&engine))
            .ok_or_else(|| format!("listener {listener} is held by no engine that asks"))?;
        listening.engines.remove(&engine);
        if listening.engines.is_empty() {
            held.listeners.remove(&listener);
            tracing::info!(engine, listener, "a package's listener closed");
        }
        Ok(())
    }

    /// Releases everything `engine` holds, as its process link closed: its hold of each
    /// listener, and the connections it took, which close once their queued bytes are written.
    pub(crate) fn release(&self, connections: &ConnectionManager, engine: u64) {
        let mut held = service::lock(&self.held);
        held.listeners.retain(|_, listening| {
            listening.engines.remove(&engine);
            !listening.engines.is_empty()
        });
        for id in held.taken.remove(&engine).unwrap_or_default() {
            // A connection the package closed already is no longer live.
            let _ = connections.hangup(id);
        }
    }
}

/// A non-blocking listening socket bound at `address`, reusing a port a previous image of the
/// daemon left in `TIME_WAIT`.
fn bind(address: SocketAddr) -> std::io::Result<std::net::TcpListener> {
    let socket = if address.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    socket.set_reuseaddr(true)?;
    socket.bind(address)?;
    socket.listen(BACKLOG)?.into_std()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::net::TcpStream;

    use super::*;

    /// Takes one connection from `listener` for `engine`, waiting for the kernel to complete it.
    async fn accepted(
        inbound: &Inbound,
        manager: &Arc<ConnectionManager>,
        engine: u64,
        listener: u64,
        shutdown: &CancellationToken,
    ) -> ConnId {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(id) = inbound
                .accept(manager, engine, listener, shutdown.clone())
                .unwrap()
            {
                return id;
            }
            assert!(tokio::time::Instant::now() < deadline, "the dial arrives");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// The address `listener` of `inbound` is bound to.
    fn bound(inbound: &Inbound, listener: u64) -> SocketAddr {
        service::lock(&inbound.held).listeners[&listener]
            .socket
            .local_addr()
            .unwrap()
    }

    /// A connection a package's listener takes carries both streams in order between the peer
    /// that dialed and the package, and none of its bytes reach a handler; with none waiting,
    /// an accept returns none at once.
    #[tokio::test]
    async fn a_package_takes_a_dialed_peer_as_its_own_connection() {
        let manager = ConnectionManager::new(64 * 1024);
        let handled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen = Arc::clone(&handled);
        manager.set_consumer(super::super::Consumer::Sync(Arc::new(move |_, _, _| {
            seen.store(true, std::sync::atomic::Ordering::SeqCst);
            super::super::ByteDecision::NeedMore
        })));
        let inbound = Inbound::new();
        let shutdown = CancellationToken::new();

        let listener = inbound.listen(1, "127.0.0.1:0").unwrap();
        assert_eq!(
            inbound
                .accept(&manager, 1, listener, shutdown.clone())
                .unwrap(),
            None
        );
        let mut peer = TcpStream::connect(bound(&inbound, listener)).await.unwrap();
        let id = accepted(&inbound, &manager, 1, listener, &shutdown).await;

        manager.send(id, b"greeting".to_vec()).unwrap();
        let mut greeting = [0; 8];
        peer.read_exact(&mut greeting).await.unwrap();
        assert_eq!(&greeting, b"greeting");

        peer.write_all(b"subscribe").await.unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let mut read = Vec::new();
        while read.len() < 9 {
            read.extend(manager.receive(id, 64).unwrap());
            assert!(tokio::time::Instant::now() < deadline, "the bytes arrive");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(read, b"subscribe");
        assert!(!handled.load(std::sync::atomic::Ordering::SeqCst));
        shutdown.cancel();
    }

    /// An engine that listens on an address another engine holds shares its listener; the
    /// listener serves until its last holder releases it, and an engine that holds none is
    /// refused its accepts.
    #[tokio::test]
    async fn engines_share_a_listener_until_the_last_releases_it() {
        let manager = ConnectionManager::new(64 * 1024);
        let inbound = Inbound::new();
        let shutdown = CancellationToken::new();

        let first = inbound.listen(1, "127.0.0.1:0").unwrap();
        let address = bound(&inbound, first).to_string();
        let second = inbound.listen(2, &address).unwrap();
        assert_eq!(first, second, "one listener serves the address");
        assert!(
            inbound
                .accept(&manager, 3, first, shutdown.clone())
                .is_err()
        );

        inbound.unlisten(1, first).unwrap();
        assert!(
            inbound
                .accept(&manager, 1, first, shutdown.clone())
                .is_err()
        );
        let _peer = TcpStream::connect(&address).await.unwrap();
        accepted(&inbound, &manager, 2, first, &shutdown).await;

        // A dial the listener queued and no engine took observes the close on this test's own
        // socket: closing a listener resets the connections still in its accept queue, whatever
        // another socket on the host does with the port it frees.
        let mut queued = TcpStream::connect(&address).await.unwrap();
        inbound.unlisten(2, first).unwrap();
        let mut byte = [0; 1];
        let read = tokio::time::timeout(Duration::from_secs(10), queued.read(&mut byte))
            .await
            .expect("the listener's close reaches the dial it queued");
        assert!(
            matches!(&read, Err(error) if error.kind() == std::io::ErrorKind::ConnectionReset),
            "the listener closed with its last holder: {read:?}"
        );
        shutdown.cancel();
    }

    /// An engine whose link closed releases its listeners and closes the connections it took,
    /// so their peers see the close and dial again.
    #[tokio::test]
    async fn an_ended_engine_closes_what_it_took() {
        let manager = ConnectionManager::new(64 * 1024);
        let inbound = Inbound::new();
        let shutdown = CancellationToken::new();

        // A loopback address no other test listens on, so the port the listener frees stays free
        // for this test's check: on 127.0.0.1 another test's listener may take the freed port.
        let listener = inbound.listen(1, "127.0.0.2:0").unwrap();
        let address = bound(&inbound, listener);
        let mut peer = TcpStream::connect(address).await.unwrap();
        accepted(&inbound, &manager, 1, listener, &shutdown).await;

        inbound.release(&manager, 1);
        let mut rest = Vec::new();
        tokio::time::timeout(Duration::from_secs(10), peer.read_to_end(&mut rest))
            .await
            .expect("the peer sees the close")
            .unwrap();
        assert!(rest.is_empty());

        // The listener closed: its address binds again, which a socket listening on it refuses
        // whatever SO_REUSEADDR says. The bound socket then holds the port without listening, so
        // a dial to it is refused and no other socket can take the port and accept it.
        let held = tokio::net::TcpSocket::new_v4().unwrap();
        held.set_reuseaddr(true).unwrap();
        held.bind(address)
            .expect("the listener closed and freed its address");
        assert!(
            TcpStream::connect(address).await.is_err(),
            "nothing listens on the released address"
        );
        shutdown.cancel();
    }
}
