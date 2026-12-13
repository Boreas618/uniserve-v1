//! The storage server's integration tests' helper executable.
//!
//! A test's server runs its children from this executable, which
//! serves the `storage-server` command itself ([`storage_server::command`]): the processes are
//! the real ones. A test also starts the client processes its server follows from it, each a
//! process of its own because the server follows clients by their processes:
//!
//! - `writer`: a worker that puts an exclusive tensor and holds write access to it until it is
//!   killed;
//! - `engine`: an engine that opens a session, attaches an owner, closes its connection and stays
//!   until its standard input reaches its end.
//!
//! A client says it is ready by writing one byte to its standard output, a pipe its test reads.
//!
//! A test of no GPU runs its server's Transfer Server as a stand-in from this executable
//! (`stand-in-transfer`, [`stand_in_transfer`]): it creates the "device storage" the server asks
//! for as host memory, in whole multiples of [`GRANULARITY`] bytes as a GPU allocates in whole
//! multiples of its allocation granularity, and reports the size it made. It copies nothing.

use std::io::{Read as _, Write as _};
use std::os::fd::{AsFd as _, FromRawFd as _, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use ::storage::client::Wait;
use ::storage::protocol::{Claim, Event, Key, Location, Role, Scope, Sharing, TensorRecord};
use ::storage::runtime::{Completion, GroupId, Open, OwnerId, Request, RequestId};
use ::storage::{Client, Interest, QueuePair};
use clap::Parser as _;

/// The bytes the stand-in Transfer Server allocates in whole multiples of.
const GRANULARITY: u64 = 10;

/// The helper's command line: the `storage-server` command, or a client.
#[derive(Debug, clap::Parser)]
struct Helper {
    /// The level every target logs at.
    #[arg(long, global = true)]
    log_level: Option<tracing::level_filters::LevelFilter>,
    #[command(subcommand)]
    role: HelperRole,
}

#[derive(Debug, clap::Subcommand)]
enum HelperRole {
    /// The `storage-server` command, under the name a server runs its children by
    /// (`storage_server::command::program`), as `hlse storage-server` does.
    #[command(name = "storage-server")]
    Server {
        #[command(subcommand)]
        command: storage_server::command::Command,
    },
    /// A worker of `scope` (deployment `model`) under `claim` that puts the exclusive tensor
    /// `key`, `bytes` bytes each `fill`, and holds write access until it is killed.
    Writer {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        group: String,
        #[arg(long)]
        rank: u32,
        /// The claim, as hexadecimal.
        #[arg(long)]
        claim: String,
        /// The tensor's key, as hexadecimal.
        #[arg(long)]
        key: String,
        #[arg(long)]
        bytes: u64,
        #[arg(long)]
        fill: u8,
    },
    /// The server's Transfer Server, as the stand-in a test of no GPU runs: the server starts it
    /// with the entry it starts its children with (`child --channel FD`).
    #[command(name = "stand-in-transfer")]
    StandInTransfer {
        /// Optional GPU UUIDs (hex) for which the stand-in reports [`GRANULARITY`] in
        /// `Request::Measured.granularities`.
        #[arg(long)]
        gpu: Vec<String>,
        /// Optional Unix socket path to hand off the raw `Role::Transfer` channel fd to a test
        /// driver after consuming the initial launch frame.
        #[arg(long)]
        handoff: Option<PathBuf>,
        #[command(subcommand)]
        entry: ChildEntry,
    },
    /// An engine of epoch `epoch` of deployment `model` that opens, under `claim`, the session
    /// `open` states (its MessagePack, as hexadecimal), attaches owner 1 to group 0 through its
    /// first scheduler's queue pair, closes its connection and stays until its standard input
    /// ends.
    Engine {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        epoch: u64,
        /// The claim, as hexadecimal.
        #[arg(long)]
        claim: String,
        #[arg(long)]
        open: String,
    },
}

/// The entry a server starts a child with.
#[derive(Debug, clap::Subcommand)]
enum ChildEntry {
    /// A child on the channel the server made for it at this descriptor.
    Child {
        #[arg(long)]
        channel: RawFd,
    },
}

/// How long a client waits for the server's completion before it fails.
const PATIENCE: Duration = Duration::from_secs(30);

fn main() -> anyhow::Result<()> {
    let helper = Helper::parse();
    match helper.role {
        HelperRole::Server { command } => storage_server::command::run(
            storage_server::command::Args { command },
            &service::logging::Levels::new(helper.log_level),
        ),
        HelperRole::Writer {
            socket,
            group,
            rank,
            claim,
            key,
            bytes,
            fill,
        } => writer(
            &socket,
            Scope {
                deployment: "model".into(),
                group,
                rank,
            },
            &claim,
            &key,
            (bytes, fill),
        ),
        HelperRole::Engine {
            socket,
            epoch,
            claim,
            open,
        } => engine(&socket, epoch, &claim, &open),
        HelperRole::StandInTransfer {
            gpu,
            handoff,
            entry: ChildEntry::Child { channel },
        } => {
            // SAFETY: the server that started this process made the channel and placed it at
            // this descriptor for it; nothing else in this process owns the descriptor.
            let channel = unsafe { OwnedFd::from_raw_fd(channel) };
            if let Some(socket) = handoff {
                return handoff_transfer_channel(channel, &socket);
            }
            let gpus: Vec<[u8; 16]> = gpu
                .iter()
                .map(|hex| {
                    let bytes = unhex(hex)?;
                    bytes
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("GPU UUID must be 16 bytes"))
                })
                .collect::<anyhow::Result<_>>()?;
            stand_in_transfer(channel, gpus)
        }
    }
}

/// The first message a server sends its child, the launch, which the stand-in reads past: it
/// creates storage and states nothing a launch configures.
struct Launch;

impl service::Message for Launch {
    fn encode(&self) -> std::io::Result<Vec<u8>> {
        Ok(Vec::new())
    }

    fn decode(_payload: &[u8]) -> std::io::Result<Self> {
        Ok(Self)
    }
}

/// Consumes the server's initial launch frame on `channel` and passes the raw `Role::Transfer`
/// socket fd over `socket` so a test can drive the Transfer Server protocol directly.
fn handoff_transfer_channel(channel: OwnedFd, socket: &std::path::Path) -> anyhow::Result<()> {
    let mut connection = service::Connection::new(UnixStream::from(channel))?;
    connection
        .recv::<Launch>(Duration::MAX)?
        .ok_or_else(|| anyhow::anyhow!("the server closed the channel before the launch"))?;
    let mut peer = service::Connection::new(UnixStream::connect(socket)?)?;
    peer.send_with(&Launch, &[connection.as_fd()])?;
    // Keep this child process alive until the test closes `peer` so the server does not observe
    // premature child exit while the test drives the handed-off channel.
    let _ = peer.recv::<Launch>(Duration::MAX);
    Ok(())
}

/// The stand-in Transfer Server on `channel`, until the server closes the channel: says hello as
/// the Transfer Server, answers each [`Event::Allocate`] with a memfd of the size asked for
/// rounded up to [`GRANULARITY`], reporting that size, and copies each task's moves between the
/// allocations the server gave it, all of which are host memory here, reporting each task
/// complete once its bytes were copied.
fn stand_in_transfer(channel: OwnedFd, gpus: Vec<[u8; 16]>) -> anyhow::Result<()> {
    use ::storage::protocol::{Allocation, Request as ServerRequest, TaskStatus};

    let mut connection = service::Connection::new(UnixStream::from(channel))?;
    connection
        .recv::<Launch>(Duration::MAX)?
        .ok_or_else(|| anyhow::anyhow!("the server closed the channel before the launch"))?;
    let mut client = Client::on_connection(connection, Role::Transfer)?;
    // The stand-in's links: host memory to host memory, plus host<->device and device<->device
    // for every simulated GPU passed via `--gpu`, so CPU-only tests can exercise device-arena
    // handoff planning and byte-exact 2D copies through the stand-in's memfds without a GPU.
    let mut links = vec![::storage::protocol::LinkBandwidth {
        link: ::storage::protocol::Link {
            source: ::storage::protocol::LinkEnd::Host,
            destination: ::storage::protocol::LinkEnd::Host,
        },
        bytes_per_second: 1 << 30,
    }];
    for &gpu in &gpus {
        links.push(::storage::protocol::LinkBandwidth {
            link: ::storage::protocol::Link {
                source: ::storage::protocol::LinkEnd::Host,
                destination: ::storage::protocol::LinkEnd::Device { gpu },
            },
            bytes_per_second: 1 << 30,
        });
        links.push(::storage::protocol::LinkBandwidth {
            link: ::storage::protocol::Link {
                source: ::storage::protocol::LinkEnd::Device { gpu },
                destination: ::storage::protocol::LinkEnd::Host,
            },
            bytes_per_second: 1 << 30,
        });
        for &other in &gpus {
            links.push(::storage::protocol::LinkBandwidth {
                link: ::storage::protocol::Link {
                    source: ::storage::protocol::LinkEnd::Device { gpu },
                    destination: ::storage::protocol::LinkEnd::Device { gpu: other },
                },
                bytes_per_second: 1 << 30,
            });
        }
    }
    let measured = ServerRequest::Measured {
        bandwidths: ::storage::protocol::Bandwidths {
            links,
            ..::storage::protocol::Bandwidths::default()
        },
        contexts: Vec::new(),
        platform: None,
        granularities: gpus.into_iter().map(|uuid| (uuid, GRANULARITY)).collect(),
    };
    client.submit(&measured, &[])?;
    let mut allocations: std::collections::BTreeMap<Allocation, OwnedFd> =
        std::collections::BTreeMap::new();
    loop {
        let (event, descriptors) = match client.wait_next_event(None, None) {
            Ok(Wait::Done(event)) => event,
            Ok(Wait::Interrupted | Wait::TimedOut) => continue,
            // The server closed the channel: the stand-in ends with it.
            Err(_) => return Ok(()),
        };
        match event {
            Event::Allocate { request, bytes, .. } => {
                let made = bytes.div_ceil(GRANULARITY) * GRANULARITY;
                let storage =
                    rustix::fs::memfd_create("stand-in-device", rustix::fs::MemfdFlags::CLOEXEC)?;
                rustix::fs::ftruncate(&storage, made)?;
                let report = ServerRequest::Allocated {
                    request,
                    bytes: made,
                    fabric: None,
                    failure: None,
                };
                client.submit(&report, &[storage.as_fd()])?;
            }
            Event::AllocateBatch {
                request, storages, ..
            } => {
                let mut entries = Vec::with_capacity(storages.len());
                let mut fds = Vec::with_capacity(storages.len());
                for (storage_id, bytes) in storages {
                    let made = bytes.div_ceil(GRANULARITY) * GRANULARITY;
                    let fd = rustix::fs::memfd_create(
                        "stand-in-device",
                        rustix::fs::MemfdFlags::CLOEXEC,
                    )?;
                    rustix::fs::ftruncate(&fd, made)?;
                    entries.push((storage_id, made, None));
                    fds.push(fd);
                }
                let borrowed: Vec<_> = fds.iter().map(|fd| fd.as_fd()).collect();
                let report = ServerRequest::AllocatedBatch {
                    request,
                    storages: entries,
                    failure: None,
                };
                client.submit(&report, &borrowed)?;
            }
            Event::Allocation { allocation, .. } => {
                if let Some(descriptor) = descriptors.into_iter().next() {
                    allocations.insert(allocation, descriptor);
                }
            }
            Event::AllocationReleased { allocation } => {
                allocations.remove(&allocation);
            }
            Event::Task { task, moves, .. } => {
                let mut copied = 0;
                let mut status = TaskStatus::Complete;
                for copy in &moves {
                    let (Some(source), Some(destination)) = (
                        allocations.get(&copy.source),
                        allocations.get(&copy.destination),
                    ) else {
                        status = TaskStatus::Failed {
                            failure: ::storage::protocol::TaskFailure::Copy,
                            message: "the stand-in was not given an allocation".into(),
                        };
                        break;
                    };
                    // Each row of the move, at its pitches.
                    let mut row = vec![0_u8; usize::try_from(copy.bytes)?];
                    for index in 0..copy.rows {
                        let from = copy.source_offset + index * copy.source_pitch;
                        let to = copy.destination_offset + index * copy.destination_pitch;
                        rustix::io::pread(source, &mut row, from)?;
                        rustix::io::pwrite(destination, &row, to)?;
                        copied += copy.bytes;
                    }
                }
                let report = ServerRequest::Copied {
                    task,
                    bytes: copied,
                    status: Some(status),
                };
                client.submit(&report, &[])?;
            }
            Event::StoragesReleased { storages } => {
                for storage in &storages {
                    allocations.remove(&Allocation::Storage { storage: *storage });
                }
                client.submit(&ServerRequest::Released { storages }, &[])?;
            }
            _ => {}
        }
    }
}

/// The bytes of `text`, hexadecimal.
fn unhex(text: &str) -> anyhow::Result<Vec<u8>> {
    anyhow::ensure!(
        text.len().is_multiple_of(2),
        "{text} is no hexadecimal byte string"
    );
    (0..text.len())
        .step_by(2)
        .map(|at| Ok(u8::from_str_radix(&text[at..at + 2], 16)?))
        .collect()
}

/// The claim whose token `text` states, hexadecimal.
fn claim_of(text: &str) -> anyhow::Result<Claim> {
    let token = unhex(text)?
        .try_into()
        .map_err(|_| anyhow::anyhow!("a claim is 16 bytes"))?;
    Ok(Claim(token))
}

/// Says the client is ready: one byte on standard output.
fn ready() -> anyhow::Result<()> {
    let mut out = std::io::stdout().lock();
    out.write_all(&[1])?;
    out.flush()?;
    Ok(())
}

fn writer(
    socket: &std::path::Path,
    scope: Scope,
    claim: &str,
    key: &str,
    (bytes, fill): (u64, u8),
) -> anyhow::Result<()> {
    let claim = claim_of(claim)?;
    let key = Key(unhex(key)?
        .try_into()
        .map_err(|_| anyhow::anyhow!("a key is 32 bytes"))?);
    let mut client = Client::connect(
        socket,
        Role::Worker {
            scope,
            generation: 1,
            claim,
            epoch: 0,
        },
    )?;
    let (storage, _, descriptor) =
        client.allocate(Location::Host { numa_node: None }, bytes, None)?;
    let mut file = std::fs::File::from(descriptor);
    file.write_all(&vec![fill; usize::try_from(bytes)?])?;
    client.put(
        vec![storage],
        vec![TensorRecord {
            key,
            name: "latents".into(),
            storage: 0,
            offset: 0,
            bytes,
            dtype: "uint8".into(),
            shape: vec![bytes],
            strides: vec![1],
            access: Sharing::Private,
        }],
    )?;
    ready()?;
    // Holds the tensor until the server's shoot-down kills the process.
    loop {
        std::thread::park();
    }
}

fn engine(socket: &std::path::Path, epoch: u64, claim: &str, open: &str) -> anyhow::Result<()> {
    let open: Open = ::storage::protocol::decode::<::storage::runtime::Open>(&unhex(open)?)?;
    let mut engine = Client::connect(
        socket,
        Role::Head {
            deployment: "model".into(),
            epoch,
            generation: 0,
            claim: Some(claim_of(claim)?),
        },
    )?;
    let (_, descriptors) = engine.open_pool(open)?;
    let descriptor = descriptors
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("the session has no scheduler"))?;
    let mut pair = QueuePair::open(descriptor, true)?;
    let mut record = Vec::new();
    Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    }
    .encode(RequestId(1), &mut record);
    anyhow::ensure!(pair.submit(&record)?, "the submission queue is full");
    let completion = loop {
        let seen = pair.signals();
        if pair.next_completion(&mut record)? {
            break Completion::decode(&record)?;
        }
        anyhow::ensure!(
            pair.wait(Interest::RECORDS, seen, Some(PATIENCE))?,
            "the attach was not completed"
        );
    };
    anyhow::ensure!(
        matches!(completion, (RequestId(1), Completion::Attached { .. })),
        "the attach completed as {completion:?}"
    );
    // The server has acted on the close once this returns.
    engine.close()?;
    ready()?;
    // Stays, with the queue pair mapped, until the test closes standard input.
    let mut rest = Vec::new();
    std::io::stdin().read_to_end(&mut rest)?;
    drop(pair);
    Ok(())
}
