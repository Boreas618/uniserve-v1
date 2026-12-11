//! The buffer pools' conversations with other hosts' Storage Servers: the
//! hosts of the ranks of another host that a transfer or a crossing writes
//! into.
//!
//! Every call to another host blocks until it responds, so each conversation
//! runs on a helper thread of its own, never on the server's main loop, and
//! reports to the main loop through notices ([`Notifier`]). Each connection
//! fails a call once the protocol's bound of its request passes without an
//! response (`storage::protocol::Request::remote_deadline`). A helper that waits
//! for another host's task blocks on that connection, and on the pipe its main
//! loop stops a cancellable task through (`Stop`), until the task's end.
//!
//! A transfer into a rank of another host, or a crossing into a main process there, runs on
//! that host's Transfer Server: the helper submits it there as a head of the deployment, its
//! sources on this host named as regions of another host ([`Region::Remote`]) at the address the
//! connection leaves this host from, and waits for its end, which it reports. The main loop's
//! stop cancels it there. The pages of a put or a prefetch that lie in such a rank's part of a
//! host region are moved by that host's connector: the helper asks it there as a head of the
//! deployment, one task per part ([`Request::Pages`]), and reports each part's results.
//!
//! Only the other host's report ends a part it accepted (A5): that host sees its Transfer
//! Server or connector report the end, or their process exit. Neither a cancellation, nor a
//! bound passing, nor the connection failing does: a cancelled transfer still copies the chunks
//! it has in flight, a connector's task cannot be cancelled at all, and a failed connection only
//! keeps this host from hearing. A part whose connection failed once it may have started is lost
//! ([`Heard::Lost`]): the main loop fails its task in the pool, which keeps every block the task
//! holds for as long as no end is heard, since that host may still read or write them.
//!
//! [`Request::Pages`]: storage::protocol::Request::Pages

use std::io;
use std::os::fd::{AsFd as _, OwnedFd};
use std::time::{Duration, Instant};

use hlse::kv::Transport;
use storage::client::Wait;
use storage::protocol::{Priority, Region, Request, Response, Role, Span, TaskStatus};
use storage::{Client, Error, Result};

use super::Pages;
use super::polling::{Notice, Notifier};
use crate::Secrets;

/// Which end of a span that runs on another host is storage of this host, which that host
/// reaches as a region of another host ([`Region::Remote`]) at the address the connection leaves
/// this host from, over the transport stated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Here {
    /// Neither: both lie on the running host or on a host the span names.
    Neither,
    /// The source, which the running host READs.
    Source(Transport),
}

/// What a helper heard of a part of a pool task that runs on another host.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Heard<T> {
    /// The other host reported the part's end, or the part never started there (that host could
    /// not be asked, or refused it): what it did.
    Ended(T),
    /// The connection to the other host failed while the part may run there: nothing more is
    /// heard of it, and that host may still copy it.
    Lost,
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
/// this host, whose server listens on `port`. The connection proves the deployment's peer
/// secret, as `secrets` states it. Notices the main loop of its end ([`Notice::TaskEnded`]) or
/// its loss ([`Notice::PartsLost`]). Its stop (`cancel`, [`Stop`]) cancels it there, as does
/// `limit` passing, and the helper goes on waiting for its end.
///
/// # Errors
///
/// Fails when the helper thread cannot be started.
pub(super) fn transfer_at(
    (notifier, secrets): (Notifier, Secrets),
    number: u64,
    endpoint: String,
    session: (String, u64),
    (spans, priority): (Vec<(Span, Here)>, Priority),
    port: Option<u16>,
    (cancel, limit): (OwnedFd, Duration),
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("remote-transfer".into())
        .spawn(move || {
            let notice = match transfer(
                &endpoint,
                (session, &secrets),
                spans,
                priority,
                port,
                (&cancel, limit),
            ) {
                Heard::Ended(ok) => Notice::TaskEnded { number, ok },
                Heard::Lost => Notice::PartsLost { number, parts: 1 },
            };
            notifier.send(notice);
        })?;
    Ok(())
}

/// Runs a transfer at another host's Storage Server ([`transfer_at`]): once that server reported
/// its end, whether it copied every span; or that the task is lost: the connection failed while
/// it may run there, or that host's Transfer Server did not see its copies end
/// ([`TaskStatus::Lost`]). Nothing of it runs there before it is submitted, so a failure until
/// then ends it as having copied nothing.
fn transfer(
    endpoint: &str,
    ((deployment, epoch), secrets): ((String, u64), &Secrets),
    spans: Vec<(Span, Here)>,
    priority: Priority,
    port: Option<u16>,
    (cancel, limit): (&OwnedFd, Duration),
) -> Heard<bool> {
    let Some(secret) = secrets.get(&deployment) else {
        tracing::warn!(
            endpoint,
            deployment,
            "a transfer into a rank of another host cannot be submitted: no peer secret of the deployment was stated"
        );
        return Heard::Ended(false);
    };
    let role = Role::Head {
        deployment,
        epoch,
        generation: 0,
        claim: None,
    };
    let connected = Client::connect_remote(endpoint, role, &secret).and_then(|client| {
        let spans = reached(&client, spans, port)?;
        Ok((client, spans))
    });
    let (mut client, spans) = match connected {
        Ok(connected) => connected,
        Err(error) => {
            tracing::warn!(endpoint, %error, "a transfer into a rank of another host cannot be submitted");
            return Heard::Ended(false);
        }
    };
    let submission = Request::Submit {
        spans,
        priority,
        update: 0,
    };
    let answered = client
        .submit(&submission, &[])
        .and_then(|id| answer(&mut client, endpoint, id, cancel, limit));
    let (task, stopped) = match answered {
        Ok(Ok(accepted)) => accepted,
        // That host refused the task, which therefore never runs.
        Ok(Err(refusal)) => {
            tracing::warn!(
                endpoint,
                refusal,
                "another host refused a transfer into a rank of its own"
            );
            return Heard::Ended(false);
        }
        // The submission may have reached that host, which then runs the task.
        Err(error) => {
            tracing::warn!(endpoint, %error, "the connection to another host failed while it took a transfer; the transfer's blocks stay held");
            return Heard::Lost;
        }
    };
    match ended(&mut client, endpoint, task, (cancel, stopped), limit) {
        Ok(TaskStatus::Complete) => Heard::Ended(true),
        Ok(TaskStatus::Lost { message }) => {
            tracing::warn!(
                endpoint,
                task,
                message,
                "another host's Transfer Server did not see a transfer's copies end; the transfer's blocks stay held"
            );
            Heard::Lost
        }
        Ok(TaskStatus::Cancelled | TaskStatus::Failed { .. }) => Heard::Ended(false),
        Err(error) => {
            tracing::warn!(endpoint, task, %error, "the connection to another host failed before a transfer's end; the transfer's blocks stay held");
            Heard::Lost
        }
    }
}

/// Waits for another host's answer to the submission `id` of a transfer for as long as
/// `client`'s connection stands: the protocol's bound on the response passing answers nothing,
/// since that host may have taken the task and run it. Returns the task that host runs, with
/// whether the helper was stopped (`cancel`) meanwhile, so that the task is cancelled once its
/// number is known; or that host's refusal.
///
/// # Errors
///
/// Fails when the connection fails, or that host answers out of protocol.
fn answer(
    client: &mut Client,
    endpoint: &str,
    id: u64,
    cancel: &OwnedFd,
    limit: Duration,
) -> Result<std::result::Result<(u64, bool), String>> {
    let mut stopped = false;
    loop {
        let interrupt = (!stopped).then(|| cancel.as_fd());
        match client.wait_response(id, interrupt, Some(Instant::now() + limit))? {
            Wait::Done((Response::Submitted { task }, _)) => return Ok(Ok((task, stopped))),
            Wait::Done((Response::Error { kind, message }, _)) => {
                return Ok(Err(format!("{kind:?}: {message}")));
            }
            Wait::Done((other, _)) => {
                return Err(Error::Protocol(format!(
                    "{other:?} answers a transfer's submission"
                )));
            }
            Wait::Interrupted => stopped = true,
            Wait::TimedOut => tracing::warn!(
                endpoint,
                limit_s = limit.as_secs(),
                "another host has not answered a transfer's submission; still waiting, since it may run the transfer"
            ),
        }
    }
}

/// `spans` as the host that runs them reaches them: each end its [`Here`] names, storage of this
/// host, as a region of another host at the address `client`'s connection leaves this host from
/// and the port this server listens on (`port`).
fn reached(client: &Client, spans: Vec<(Span, Here)>, port: Option<u16>) -> Result<Vec<Span>> {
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
            if let (Here::Source(transport), Some(here)) = (end, &here) {
                span.source = remote(span.source, here, transport);
            }
            span
        })
        .collect();
    Ok(spans)
}

/// Waits for the end of the task `task` that `client`'s connection submitted, as that host
/// reports it (`TaskEnded`), and returns how it ended. Once stopped (`cancel`, or `stopped`
/// already) or once `limit` passes, it cancels the task there, without blocking on the
/// response's bound, and keeps waiting: a cancelled task ends only once the chunks it has in
/// flight completed, which that host reports.
///
/// # Errors
///
/// Fails when the connection fails, after which nothing more is heard of the task.
fn ended(
    client: &mut Client,
    endpoint: &str,
    task: u64,
    (cancel, stopped): (&OwnedFd, bool),
    limit: Duration,
) -> Result<TaskStatus> {
    let cancellation = Request::Cancel {
        tasks: vec![task],
        update: None,
    };
    let mut cancelled: Option<u64> = None;
    if stopped {
        cancelled = Some(client.submit(&cancellation, &[])?);
    }
    loop {
        let interrupt = cancelled.is_none().then(|| cancel.as_fd());
        match client.wait_task(task, interrupt, Some(Instant::now() + limit))? {
            Wait::Done((_, status)) => {
                if let Some(id) = cancelled {
                    let _ = client.take(id);
                }
                return Ok(status);
            }
            Wait::Interrupted => {
                if cancelled.is_none() {
                    cancelled = Some(client.submit(&cancellation, &[])?);
                }
            }
            Wait::TimedOut => {
                if let Some(id) = cancelled {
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
                    cancelled = Some(client.submit(&cancellation, &[])?);
                }
            }
        }
    }
}

/// The pages of a put (`upload`) or a prefetch of the pool task `number` of
/// `session` that lie in parts of a host region on the host whose Storage
/// Server listens at `endpoint`, each part named by its region and index:
/// that host's connector moves them, asked there as a head of the
/// deployment's epoch, one task per part. Notices the main loop of the parts
/// lost ([`Notice::PartsLost`]), then of the results of the others
/// ([`Notice::PagesMoved`]). A connector's task cannot be cancelled, so the
/// helper waits for every part's results for as long as its connection stands.
///
/// # Errors
///
/// Fails when the helper thread cannot be started.
pub(super) fn pages_at(
    (notifier, secrets): (Notifier, Secrets),
    number: u64,
    endpoint: String,
    (session, upload): ((String, u64), bool),
    parts: Vec<(String, u32, Pages)>,
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("remote-pages".into())
        .spawn(move || {
            let heard = pages_there(&endpoint, (session, &secrets), upload, &parts);
            let mut lost = 0;
            let mut moved_parts = Vec::with_capacity(parts.len());
            for ((.., (_, keys)), heard) in parts.into_iter().zip(heard) {
                match heard {
                    Heard::Ended(moved) => moved_parts.push((keys, moved)),
                    Heard::Lost => lost += 1,
                }
            }
            if lost > 0 {
                notifier.send(Notice::PartsLost {
                    number,
                    parts: lost,
                });
            }
            if !moved_parts.is_empty() {
                notifier.send(Notice::PagesMoved {
                    number,
                    parts: moved_parts,
                });
            }
        })?;
    Ok(())
}

/// Has the connector of another host's Storage Server move pages ([`pages_at`]). Returns per
/// part what was heard of it: the results its connector reported; none for a part that host
/// could not be asked for or refused, which moved nothing; or that the connection failed while
/// its pages may move there.
fn pages_there(
    endpoint: &str,
    ((deployment, epoch), secrets): ((String, u64), &Secrets),
    upload: bool,
    parts: &[(String, u32, Pages)],
) -> Vec<Heard<Vec<bool>>> {
    let Some(secret) = secrets.get(&deployment) else {
        tracing::warn!(
            endpoint,
            deployment,
            "pages of a rank of another host cannot be asked: no peer secret of the deployment was stated"
        );
        return parts.iter().map(|_| Heard::Ended(Vec::new())).collect();
    };
    let role = Role::Head {
        deployment,
        epoch,
        generation: 0,
        claim: None,
    };
    let mut client = match Client::connect_remote(endpoint, role, &secret) {
        Ok(client) => client,
        Err(error) => {
            tracing::warn!(endpoint, %error, "pages of a rank of another host cannot be asked");
            return parts.iter().map(|_| Heard::Ended(Vec::new())).collect();
        }
    };

    // Per part, what was heard of it so far; `None` while its connector's task runs.
    let mut heard: Vec<Option<Heard<Vec<bool>>>> = Vec::with_capacity(parts.len());
    // The connector's tasks that run, each with the index of its part.
    let mut running: Vec<(u64, usize)> = Vec::new();
    for (index, (region, part, (pages, _))) in parts.iter().enumerate() {
        match client.pages(region.clone(), *part, pages.clone(), upload) {
            Ok(task) => {
                running.push((task, index));
                heard.push(None);
            }
            Err(error @ Error::Server { .. }) => {
                tracing::warn!(endpoint, region, part, %error, "another host's connector refused pages");
                heard.push(Some(Heard::Ended(Vec::new())));
            }
            // The request may have reached that host, whose connector then moves the pages.
            Err(error) => {
                tracing::warn!(endpoint, region, part, %error, "the connection to another host failed while it took pages; their blocks stay held");
                heard.push(Some(Heard::Lost));
            }
        }
    }

    while !running.is_empty() {
        let tasks: Vec<u64> = running.iter().map(|(task, _)| *task).collect();
        match client.wait_pages(&tasks, None, None) {
            Ok(Wait::Done((task, moved))) => {
                if let Some(at) = running.iter().position(|(asked, _)| *asked == task) {
                    let (_, index) = running.swap_remove(at);
                    heard[index] = Some(Heard::Ended(moved));
                }
            }
            // A wait with neither an interrupt nor a deadline ends only with an event.
            Ok(Wait::Interrupted | Wait::TimedOut) => {}
            Err(error) => {
                tracing::warn!(endpoint, %error, "the connection to another host failed before its connector reported pages; their blocks stay held");
                break;
            }
        }
    }
    // The parts whose tasks still run are lost with the connection.
    heard
        .into_iter()
        .map(|heard| heard.unwrap_or(Heard::Lost))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::sync::mpsc;

    use storage::protocol::{
        ClientMessage, ErrorKind, Event, Key, PeerSecret, Response, ServerMessage, Welcome,
    };

    use super::*;

    /// How long a test lets a helper run to show that it has not returned.
    const WHILE: Duration = Duration::from_millis(300);

    /// The peer secret of the deployment `test` the helpers' connections prove.
    const SECRET: PeerSecret = PeerSecret([3; 32]);

    /// The nonce the scripted server challenges a connection with.
    const NONCE: [u8; 32] = [5; 32];

    /// The secrets a helper finds its deployment's in.
    fn secrets() -> Secrets {
        Secrets::of(vec![("test".into(), SECRET)])
    }

    /// Another host's Storage Server as a helper reaches it: accepts the helper's connection on
    /// `listener`, challenges its hello, and welcomes it once it proved the deployment's peer
    /// secret.
    fn accept(listener: &TcpListener) -> service::Connection {
        let (stream, _) = listener.accept().unwrap();
        let mut connection = service::Connection::new(stream).unwrap();
        let ClientMessage::Hello(hello) = connection.recv(Duration::from_secs(5)).unwrap().unwrap()
        else {
            panic!("the helper said no hello");
        };
        connection
            .send(&ServerMessage::Challenge { nonce: NONCE })
            .unwrap();
        let ClientMessage::Proof(proof) = connection.recv(Duration::from_secs(5)).unwrap().unwrap()
        else {
            panic!("the helper answered the challenge with no proof");
        };
        assert!(
            proof.matches(&hello.proof(&SECRET, &NONCE).unwrap()),
            "the helper proved another secret"
        );
        connection
            .send(&ServerMessage::Welcome(Welcome::Accepted))
            .unwrap();
        connection
    }

    /// The next request the helper sent on `connection`, with its number.
    fn request(connection: &mut service::Connection) -> (u64, Request) {
        match connection.recv(Duration::from_secs(5)).unwrap().unwrap() {
            ClientMessage::Request { id, request } => (id, request),
            other => panic!("expected a request, got {other:?}"),
        }
    }

    fn respond(connection: &mut service::Connection, id: u64, response: Response) {
        connection
            .send(&ServerMessage::Response { id, response })
            .unwrap();
    }

    fn span(source: u8, destination: u8) -> Span {
        Span {
            source: Region::Tensor {
                key: Key([source; 32]),
                at: None,
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: Key([destination; 32]),
                at: None,
            },
            destination_offset: 0,
            bytes: 64,
            rows: 1,
            source_pitch: 64,
            destination_pitch: 64,
        }
    }

    /// A part of a host region's pages: its region, its index and one page.
    fn part(index: u32) -> (String, u32, Pages) {
        (
            "host".into(),
            index,
            (vec![(Key([index as u8; 32]), 0)], vec![0]),
        )
    }

    /// A cancelled or timed-out remote transfer is never reported ended before the remote
    /// Storage Server reports `TaskEnded`, however long that takes (A5 across hosts).
    #[test]
    fn a_cancelled_remote_transfer_waits_for_remote_end_past_limit() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let (got_cancel_tx, got_cancel_rx) = mpsc::channel();
        let (release_end_tx, release_end_rx) = mpsc::channel();

        let peer = std::thread::spawn(move || {
            let mut connection = accept(&listener);
            let (copy, submitted) = request(&mut connection);
            assert!(matches!(submitted, Request::Submit { .. }));
            respond(&mut connection, copy, Response::Submitted { task: 7 });

            // The Cancel arrives once `limit` passed; `TaskEnded` waits for the test's word.
            let (cancel, cancelled) = request(&mut connection);
            assert!(matches!(cancelled, Request::Cancel { tasks, .. } if tasks == vec![7]));
            let _ = got_cancel_tx.send(());
            release_end_rx.recv().unwrap();
            respond(&mut connection, cancel, Response::Cancelled { tasks: 1 });
            connection
                .send(&ServerMessage::Event(Event::TaskEnded {
                    task: 7,
                    bytes: 0,
                    status: TaskStatus::Cancelled,
                }))
                .unwrap();
        });

        let (_stop, cancel_fd) = Stop::new().unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let heard = transfer(
                &endpoint,
                (("test".into(), 1), &secrets()),
                vec![(span(1, 2), Here::Neither)],
                Priority::Request,
                None,
                (&cancel_fd, Duration::from_millis(80)),
            );
            let _ = done_tx.send(heard);
        });

        got_cancel_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        // Several limits pass while the remote task is still live: the helper does not return.
        assert!(
            done_rx.recv_timeout(WHILE).is_err(),
            "the transfer returned before the remote TaskEnded"
        );

        // Once the remote server ends the task, its end is what the helper reports.
        release_end_tx.send(()).unwrap();
        let heard = done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(heard, Heard::Ended(false));
        worker.join().unwrap();
        peer.join().unwrap();
    }

    /// A peer Storage Server that disconnects mid-transfer never reported the transfer's end,
    /// whose Transfer Server may still write: the transfer is lost, not ended.
    #[test]
    fn a_transfer_whose_peer_disconnects_mid_copy_is_lost_not_ended() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();

        let peer = std::thread::spawn(move || {
            let mut connection = accept(&listener);
            let (copy, _) = request(&mut connection);
            respond(&mut connection, copy, Response::Submitted { task: 9 });
            drop(connection);
        });

        let (_stop, cancel_fd) = Stop::new().unwrap();
        let heard = transfer(
            &endpoint,
            (("test".into(), 1), &secrets()),
            vec![(span(3, 4), Here::Neither)],
            Priority::Request,
            None,
            (&cancel_fd, Duration::from_millis(100)),
        );
        assert_eq!(heard, Heard::Lost);
        peer.join().unwrap();
    }

    /// A peer that took the `Submit` and answers it only past the protocol's response bound
    /// (`storage::protocol::RESPONSE`) may run the task all along: the helper waits for the
    /// answer however late, cancels the task as soon as its number is known when it was stopped
    /// meanwhile, and reports the task's end only once the peer reports it.
    #[test]
    fn a_transfer_answered_past_the_response_bound_is_cancelled_and_waited_for() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let (submitted_tx, submitted_rx) = mpsc::channel();
        let (answer_tx, answer_rx) = mpsc::channel::<()>();

        let peer = std::thread::spawn(move || {
            let mut connection = accept(&listener);
            let (copy, submitted) = request(&mut connection);
            assert!(matches!(submitted, Request::Submit { .. }));
            submitted_tx.send(()).unwrap();
            // Nothing reaches the peer while its answer is late: no task number is known.
            let early = connection.recv::<ClientMessage>(storage::protocol::RESPONSE);
            assert!(matches!(early, Ok(None)), "{early:?}");
            answer_rx.recv().unwrap();
            respond(&mut connection, copy, Response::Submitted { task: 5 });

            // The helper, stopped meanwhile, cancels the task once its number is known.
            let (cancel, cancelled) = request(&mut connection);
            assert!(matches!(cancelled, Request::Cancel { tasks, .. } if tasks == vec![5]));
            respond(&mut connection, cancel, Response::Cancelled { tasks: 1 });
            let ended = Event::TaskEnded {
                task: 5,
                bytes: 0,
                status: TaskStatus::Cancelled,
            };
            connection.send(&ServerMessage::Event(ended)).unwrap();
        });

        let (stop, cancel_fd) = Stop::new().unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let heard = transfer(
                &endpoint,
                (("test".into(), 1), &secrets()),
                vec![(span(5, 6), Here::Neither)],
                Priority::Request,
                None,
                // The limit lies far beyond the test: only the peer's answers end the waits.
                (&cancel_fd, Duration::from_secs(600)),
            );
            let _ = done_tx.send(heard);
        });

        submitted_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        stop.stop();
        let late = storage::protocol::RESPONSE + Duration::from_millis(500);
        assert!(
            done_rx.recv_timeout(late).is_err(),
            "the transfer returned before the peer answered its submission"
        );
        answer_tx.send(()).unwrap();
        let heard = done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(heard, Heard::Ended(false));
        worker.join().unwrap();
        peer.join().unwrap();
    }

    /// A peer whose Transfer Server did not see the transfer's copies end reports it lost: it may
    /// still copy, and the helper reports the transfer lost, not ended.
    #[test]
    fn a_transfer_the_peer_reports_lost_is_lost() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();

        let peer = std::thread::spawn(move || {
            let mut connection = accept(&listener);
            let (copy, _) = request(&mut connection);
            respond(&mut connection, copy, Response::Submitted { task: 8 });
            let lost = Event::TaskEnded {
                task: 8,
                bytes: 0,
                status: TaskStatus::Lost {
                    message: "a READ was not seen to end".into(),
                },
            };
            connection.send(&ServerMessage::Event(lost)).unwrap();
            // The connection stays until the helper heard the report.
            let _ = connection.recv::<ClientMessage>(Duration::from_secs(5));
        });

        let (_stop, cancel_fd) = Stop::new().unwrap();
        let heard = transfer(
            &endpoint,
            (("test".into(), 1), &secrets()),
            vec![(span(7, 8), Here::Neither)],
            Priority::Request,
            None,
            (&cancel_fd, Duration::from_secs(600)),
        );
        assert_eq!(heard, Heard::Lost);
        peer.join().unwrap();
    }

    /// A transfer the other host refuses never runs there: it ends as failed.
    #[test]
    fn a_transfer_the_other_host_refuses_ends_as_failed() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();

        let peer = std::thread::spawn(move || {
            let mut connection = accept(&listener);
            let (copy, _) = request(&mut connection);
            let refusal = Response::Error {
                kind: ErrorKind::Invalid,
                message: "no such tensor".into(),
            };
            respond(&mut connection, copy, refusal);
        });

        let (_stop, cancel_fd) = Stop::new().unwrap();
        let heard = transfer(
            &endpoint,
            (("test".into(), 1), &secrets()),
            vec![(span(5, 6), Here::Neither)],
            Priority::Warming,
            None,
            (&cancel_fd, Duration::from_millis(100)),
        );
        assert_eq!(heard, Heard::Ended(false));
        peer.join().unwrap();
    }

    /// A streaming follow transfer submitted to a peer host forwards `Priority::Warming` on its
    /// `Request::Submit` so the peer's Transfer Server paces it beneath active decode transfers.
    #[test]
    fn a_follow_transfer_forwards_warming_priority_to_peer_host() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();

        let peer = std::thread::spawn(move || {
            let mut connection = accept(&listener);
            let (copy, submitted) = request(&mut connection);
            assert!(
                matches!(
                    submitted,
                    Request::Submit {
                        priority: Priority::Warming,
                        ..
                    }
                ),
                "expected Priority::Warming on remote follow submit, got {submitted:?}"
            );
            respond(&mut connection, copy, Response::Submitted { task: 11 });
            connection
                .send(&ServerMessage::Event(Event::TaskEnded {
                    task: 11,
                    bytes: 4096,
                    status: TaskStatus::Complete,
                }))
                .unwrap();
        });

        let (_stop, cancel_fd) = Stop::new().unwrap();
        let heard = transfer(
            &endpoint,
            (("test".into(), 1), &secrets()),
            vec![(span(5, 6), Here::Neither)],
            Priority::Warming,
            None,
            (&cancel_fd, Duration::from_secs(5)),
        );
        assert_eq!(heard, Heard::Ended(true));
        peer.join().unwrap();
    }

    /// The pages another host's connector moves are waited for until it reports them, however
    /// long that takes, since its task cannot be cancelled; a part it refused moved nothing.
    #[test]
    fn pages_are_waited_for_until_the_other_host_reports_them() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let (report_tx, report_rx) = mpsc::channel::<()>();

        let peer = std::thread::spawn(move || {
            let mut connection = accept(&listener);
            let (refused, _) = request(&mut connection);
            let refusal = Response::Error {
                kind: ErrorKind::Invalid,
                message: "no such part".into(),
            };
            respond(&mut connection, refused, refusal);
            let (asked, pages) = request(&mut connection);
            assert!(matches!(pages, Request::Pages { part: 1, .. }));
            respond(&mut connection, asked, Response::Submitted { task: 3 });

            report_rx.recv().unwrap();
            let moved = Event::PagesMoved {
                task: 3,
                results: vec![true],
            };
            connection.send(&ServerMessage::Event(moved)).unwrap();
        });

        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let heard = pages_there(
                &endpoint,
                (("test".into(), 1), &secrets()),
                false,
                &[part(0), part(1)],
            );
            let _ = done_tx.send(heard);
        });

        assert!(
            done_rx.recv_timeout(WHILE).is_err(),
            "the pages were given up before the other host reported them"
        );
        report_tx.send(()).unwrap();
        let heard = done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(heard, [Heard::Ended(Vec::new()), Heard::Ended(vec![true])]);
        worker.join().unwrap();
        peer.join().unwrap();
    }

    /// A peer that disconnects before its connector reported the pages may still move them: the
    /// part is lost, not ended.
    #[test]
    fn pages_whose_peer_disconnects_before_their_report_are_lost() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();

        let peer = std::thread::spawn(move || {
            let mut connection = accept(&listener);
            let (asked, _) = request(&mut connection);
            respond(&mut connection, asked, Response::Submitted { task: 4 });
            drop(connection);
        });

        let heard = pages_there(
            &endpoint,
            (("test".into(), 1), &secrets()),
            true,
            &[part(0)],
        );
        assert_eq!(heard, [Heard::Lost]);
        peer.join().unwrap();
    }
}
