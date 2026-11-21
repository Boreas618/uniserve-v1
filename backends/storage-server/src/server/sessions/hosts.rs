//! The buffer pools' conversations with other hosts' Storage Servers: the
//! hosts of the ranks of another host that a transfer or a crossing writes
//! into.
//!
//! Every call to another host blocks until it responds, so each conversation
//! runs on a helper thread of its own, never on the server's main loop, and
//! reports to the main loop through notices ([`Notifier`]). Each connection
//! fails a call once the protocol's bound of its request passes without an
//! response (`storage::protocol::Request::remote_deadline`). A helper that waits
//! for another host's task blocks on that connection and on the pipe its main
//! loop stops it through (`Stop`), until its task's end, its stop or its
//! deadline.
//!
//! A transfer into a rank of another host, or a crossing into a main process there, runs on
//! that host's Transfer Server: the helper submits it there as a head of the deployment, its
//! sources on this host named as regions of another host ([`Region::Remote`]) at the address the
//! connection leaves this host from, and waits for its end, which it reports. The main loop's
//! stop cancels it there. The pages of a put or a prefetch that lie in such a rank's part of a
//! host region are moved by that host's connector: the helper asks it there as a head of the
//! deployment, one task per part ([`Request::Pages`]), and reports each part's results.
//!
//! [`Request::Pages`]: storage::protocol::Request::Pages

use std::io;
use std::os::fd::{AsFd as _, OwnedFd};
use std::time::{Duration, Instant};

use storage::client::Wait;
use storage::protocol::{Priority, Region, Request, Role, Span, TaskStatus};
use storage::{Client, Error, Result};
use uniserve::kv::Transport;

use super::Pages;
use super::polling::{Notice, Notifier};

/// Which end of a span that runs on another host is storage of this host, which that host
/// reaches as a region of another host ([`Region::Remote`]) at the address the connection leaves
/// this host from, over the transport stated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Here {
    /// Neither: both lie on the running host or on a host the span names.
    Neither,
    /// The source, which the running host READs.
    Source(Transport),
    /// The destination, which the running host WRITEs.
    Destination(Transport),
}

/// How the main loop stops a helper that waits for another host's task: the write end of a pipe
/// whose read end the helper waits on. Stopping writes to it, and dropping it closes it, which
/// stops the helper alike: a helper whose pool task is gone stops too.
pub(super) struct Stop(OwnedFd);

impl Stop {
    /// A stop and the read end its helper waits on.
    ///
    /// # Errors
    ///
    /// Fails when the pipe cannot be made.
    pub(super) fn new() -> io::Result<(Self, OwnedFd)> {
        let (reader, writer) = rustix::pipe::pipe_with(rustix::pipe::PipeFlags::CLOEXEC)?;
        Ok((Self(writer), reader))
    }

    /// Stops the helper.
    pub(super) fn stop(&self) {
        // A pipe whose buffer is full holds bytes already, which stop the helper as well.
        let _ = rustix::io::write(&self.0, &[1]);
    }
}

/// A transfer of the pool task `number` that runs on the Transfer Server of
/// the host whose Storage Server listens at `endpoint`, submitted there as
/// a head of `deployment`'s `epoch`. Each span's ends are that host's own
/// storage or another host's region, or, as its [`Here`] states, storage of
/// this host, whose server listens on `port`. Notices the main loop of its end
/// ([`Server::end_pool_task`]); its stop (`cancel`, [`Stop`]) cancels it, as does `limit`
/// passing.
///
/// # Errors
///
/// Fails when the helper thread cannot be started.
pub(super) fn transfer_at(
    notifier: Notifier,
    number: u64,
    endpoint: String,
    session: (String, u64),
    spans: Vec<(Span, Here)>,
    port: Option<u16>,
    (cancel, limit): (OwnedFd, Duration),
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("remote-transfer".into())
        .spawn(move || {
            let ended = transfer(&endpoint, session, spans, port, &cancel, limit);
            let ok = ended.unwrap_or_else(|error| {
                tracing::warn!(endpoint, %error, "a transfer into a rank of another host failed");
                false
            });
            notifier.send(Notice::TaskEnded { number, ok });
        })?;
    Ok(())
}

/// Runs a transfer at another host's Storage Server ([`transfer_at`]).
/// Returns whether it copied every span. Once interrupted or past `limit`, the remote task is
/// cancelled and waited on until the remote server reports `TaskEnded` or its TCP connection
/// closes, preserving A5 (blocks are never freed while the remote Transfer Server may still read
/// or write them).
fn transfer(
    endpoint: &str,
    (deployment, epoch): (String, u64),
    spans: Vec<(Span, Here)>,
    port: Option<u16>,
    cancel: &OwnedFd,
    limit: Duration,
) -> Result<bool> {
    let role = Role::Head {
        deployment,
        epoch,
        generation: 0,
        claim: None,
    };
    let mut client = Client::connect_remote(endpoint, role)?;

    // This host as the other one reaches it: the address the connection
    // leaves from, and the port this server listens on.
    let here = if spans.iter().any(|(_, here)| *here != Here::Neither) {
        let port = port.ok_or_else(|| {
            Error::Protocol("this host's Storage Server accepts no other host".into())
        })?;
        let socket = std::net::TcpStream::from(client.as_fd().try_clone_to_owned()?);
        Some(std::net::SocketAddr::new(socket.local_addr()?.ip(), port).to_string())
    } else {
        None
    };
    let spans = spans
        .into_iter()
        .map(|(mut span, end)| {
            let remote = |region: Region, here: &String, transport| Region::Remote {
                endpoint: here.clone(),
                region: Box::new(region),
                transport,
            };
            match (end, &here) {
                (Here::Source(transport), Some(here)) => {
                    span.source = remote(span.source, here, transport);
                }
                (Here::Destination(transport), Some(here)) => {
                    span.destination = remote(span.destination, here, transport);
                }
                _ => {}
            }
            span
        })
        .collect();
    let task = client.copy(spans, Priority::Request, 0)?;

    // Wait for the remote task's `TaskEnded`. On stop (`cancel`) or after `limit`, submit
    // `Request::Cancel` without blocking on its response bound and keep waiting on the socket
    // until `TaskEnded` arrives or the remote server disconnects (detected via EOF/reset or TCP
    // keepalive). Never report the pool task ended while the remote task is still live.
    let mut cancel_request: Option<u64> = None;
    loop {
        let interrupt = cancel_request.is_none().then(|| cancel.as_fd());
        match client.wait_task(task, interrupt, Some(Instant::now() + limit))? {
            Wait::Done((_, status)) => {
                if let Some(id) = cancel_request {
                    let _ = client.take(id);
                }
                return Ok(status == TaskStatus::Complete);
            }
            Wait::Interrupted => {
                if cancel_request.is_none() {
                    let request = Request::Cancel {
                        tasks: vec![task],
                        update: None,
                    };
                    cancel_request = Some(client.submit(&request, &[])?);
                }
            }
            Wait::TimedOut => {
                if let Some(id) = cancel_request {
                    let _ = client.take(id);
                    tracing::warn!(
                        endpoint,
                        task,
                        limit_s = limit.as_secs(),
                        "still waiting for another host to report the end of a cancelled transfer"
                    );
                } else {
                    tracing::warn!(
                        endpoint,
                        task,
                        limit_s = limit.as_secs(),
                        "transfer on another host passed its limit; cancelling and waiting for its end"
                    );
                    let request = Request::Cancel {
                        tasks: vec![task],
                        update: None,
                    };
                    cancel_request = Some(client.submit(&request, &[])?);
                }
            }
        }
    }
}

/// The pages of a put (`upload`) or a prefetch of the pool task `number` of
/// `session` that lie in parts of a host region on the host whose Storage
/// Server listens at `endpoint`, each part named by its region and index:
/// that host's connector moves them, asked there as a head of the
/// deployment's epoch, one task per part. Notices the main loop of each
/// part's results ([`Server::pool_pages_moved`]). A part that could not be
/// asked moved nothing, as did one whose end is not heard within `limit`
/// once stopped ([`Stop`]): the task was stopped, and nothing more is heard
/// of that host.
///
/// # Errors
///
/// Fails when the helper thread cannot be started.
pub(super) fn pages_at(
    notifier: Notifier,
    number: u64,
    endpoint: String,
    (session, upload): ((String, u64), bool),
    parts: Vec<(String, u32, Pages)>,
    (stop, limit): (OwnedFd, Duration),
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("remote-pages".into())
        .spawn(move || {
            let results = pages_there(&endpoint, session, upload, &parts, (&stop, limit))
                .unwrap_or_else(|error| {
                    tracing::warn!(endpoint, %error, "pages of a rank of another host failed");
                    Vec::new()
                });
            let moved_parts = parts
                .into_iter()
                .enumerate()
                .map(|(index, (.., (_, keys)))| {
                    let moved = results.get(index).cloned().flatten().unwrap_or_default();
                    (keys, moved)
                })
                .collect();
            notifier.send(Notice::PagesMoved {
                number,
                parts: moved_parts,
            });
        })?;
    Ok(())
}

/// Has the connector of another host's Storage Server move pages
/// ([`pages_at`]). Returns per part the results its connector reported,
/// `None` for one it refused or did not report on: once the task was
/// stopped and `limit` passed, or once the connection failed.
///
/// # Errors
///
/// When that host's server cannot be reached.
fn pages_there(
    endpoint: &str,
    (deployment, epoch): (String, u64),
    upload: bool,
    parts: &[(String, u32, Pages)],
    (stop, limit): (&OwnedFd, Duration),
) -> Result<Vec<Option<Vec<bool>>>> {
    let role = Role::Head {
        deployment,
        epoch,
        generation: 0,
        claim: None,
    };
    let mut client = Client::connect_remote(endpoint, role)?;
    let mut tasks = Vec::with_capacity(parts.len());
    for (region, part, (pages, _)) in parts {
        let asked = client.pages(region.clone(), *part, pages.clone(), upload);
        tasks.push(asked.map_err(|error| {
            tracing::warn!(endpoint, region, part, %error, "another host's connector refused pages");
        }));
    }

    let mut results: Vec<Option<Vec<bool>>> = vec![None; parts.len()];
    let mut waiting: Vec<u64> = tasks
        .iter()
        .filter_map(|task| task.as_ref().ok())
        .copied()
        .collect();
    // Until stopped, a part's results are waited for as long as its task runs; once stopped, for
    // `limit` more.
    let mut stopped: Option<Instant> = None;
    while !waiting.is_empty() {
        let deadline = stopped.map(|at| at + limit);
        let interrupt = stopped.is_none().then(|| stop.as_fd());
        match client.wait_pages(&waiting, interrupt, deadline) {
            Ok(Wait::Done((task, moved))) => {
                waiting.retain(|waited| *waited != task);
                let at = tasks
                    .iter()
                    .position(|asked| asked.as_ref().is_ok_and(|asked| *asked == task));
                if let Some(at) = at {
                    results[at] = Some(moved);
                }
            }
            Ok(Wait::Interrupted) => stopped = Some(Instant::now()),
            Ok(Wait::TimedOut) => {
                tracing::warn!(
                    endpoint,
                    "another host reported no end of a stopped task's pages"
                );
                return Ok(results);
            }
            Err(error) => {
                tracing::warn!(endpoint, %error, "a host moving pages was lost");
                return Ok(results);
            }
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::sync::mpsc;

    use storage::protocol::{ClientMessage, Event, Key, Response, ServerMessage, Welcome};

    use super::*;

    /// A cancelled or timed-out remote transfer must never report the pool task ended before the
    /// remote Storage Server reports `TaskEnded` (or disconnects), preserving A5 across hosts.
    #[test]
    fn a_cancelled_remote_transfer_waits_for_remote_end_past_limit() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let (got_cancel_tx, got_cancel_rx) = mpsc::channel();
        let (release_end_tx, release_end_rx) = mpsc::channel();

        let peer = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut conn = service::Connection::new(stream).unwrap();
            let hello: ClientMessage = conn.recv(Duration::from_secs(5)).unwrap().unwrap();
            assert!(matches!(hello, ClientMessage::Hello(_)));
            conn.send(&ServerMessage::Welcome(Welcome::Accepted))
                .unwrap();

            let copy_msg: ClientMessage = conn.recv(Duration::from_secs(5)).unwrap().unwrap();
            let copy_id = match copy_msg {
                ClientMessage::Request {
                    id,
                    request: Request::Submit { .. },
                } => id,
                other => panic!("expected Submit, got {other:?}"),
            };
            conn.send(&ServerMessage::Response {
                id: copy_id,
                response: Response::Submitted { task: 7 },
            })
            .unwrap();

            // Receive the Cancel request after `limit` expires, but hold off `TaskEnded` until
            // the test signals that multiple `limit` periods have elapsed.
            let cancel_msg: ClientMessage = conn.recv(Duration::from_secs(5)).unwrap().unwrap();
            let cancel_id = match cancel_msg {
                ClientMessage::Request {
                    id,
                    request: Request::Cancel { tasks, .. },
                } => {
                    assert_eq!(tasks, vec![7]);
                    id
                }
                other => panic!("expected Cancel, got {other:?}"),
            };
            let _ = got_cancel_tx.send(());

            // Deliberately wait before responding or sending TaskEnded.
            release_end_rx.recv().unwrap();
            conn.send(&ServerMessage::Response {
                id: cancel_id,
                response: Response::Cancelled { tasks: 1 },
            })
            .unwrap();
            conn.send(&ServerMessage::Event(Event::TaskEnded {
                task: 7,
                bytes: 0,
                status: TaskStatus::Cancelled,
            }))
            .unwrap();
        });

        let (_stop, cancel_fd) = Stop::new().unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        let endpoint_clone = endpoint.clone();
        let worker = std::thread::spawn(move || {
            let span = Span {
                source: Region::Tensor {
                    key: Key([1; 32]),
                    at: None,
                },
                source_offset: 0,
                destination: Region::Tensor {
                    key: Key([2; 32]),
                    at: None,
                },
                destination_offset: 0,
                bytes: 64,
                rows: 1,
                source_pitch: 64,
                destination_pitch: 64,
            };
            let result = transfer(
                &endpoint_clone,
                ("test".into(), 1),
                vec![(span, Here::Neither)],
                None,
                &cancel_fd,
                Duration::from_millis(80),
            );
            let _ = done_tx.send(result);
        });

        // Wait until `transfer` timed out on the first `limit` and sent `Cancel`.
        got_cancel_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        // Wait more than 3x `limit` while the remote task is still live: `transfer` must NOT
        // return early.
        assert!(
            done_rx.recv_timeout(Duration::from_millis(300)).is_err(),
            "transfer returned before remote TaskEnded (A5 violation)"
        );

        // Once the remote server actually ends the task, `transfer` completes cleanly.
        release_end_tx.send(()).unwrap();
        let result = done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(!result.unwrap());
        worker.join().unwrap();
        peer.join().unwrap();
    }

    /// When a peer Storage Server disconnects mid-transfer, `transfer` returns an error rather
    /// than hanging forever.
    #[test]
    fn a_remote_transfer_ends_when_the_peer_disconnects() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();

        let peer = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut conn = service::Connection::new(stream).unwrap();
            let _hello: ClientMessage = conn.recv(Duration::from_secs(5)).unwrap().unwrap();
            conn.send(&ServerMessage::Welcome(Welcome::Accepted))
                .unwrap();
            let copy_msg: ClientMessage = conn.recv(Duration::from_secs(5)).unwrap().unwrap();
            let copy_id = match copy_msg {
                ClientMessage::Request { id, .. } => id,
                other => panic!("expected Submit, got {other:?}"),
            };
            conn.send(&ServerMessage::Response {
                id: copy_id,
                response: Response::Submitted { task: 9 },
            })
            .unwrap();
            // Simulate peer server crash/disconnect.
            drop(conn);
        });

        let (_stop, cancel_fd) = Stop::new().unwrap();
        let span = Span {
            source: Region::Tensor {
                key: Key([3; 32]),
                at: None,
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: Key([4; 32]),
                at: None,
            },
            destination_offset: 0,
            bytes: 64,
            rows: 1,
            source_pitch: 64,
            destination_pitch: 64,
        };
        let result = transfer(
            &endpoint,
            ("test".into(), 1),
            vec![(span, Here::Neither)],
            None,
            &cancel_fd,
            Duration::from_millis(100),
        );
        assert!(result.is_err());
        peer.join().unwrap();
    }
}
