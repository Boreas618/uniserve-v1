//! Transfers through the server's Transfer Server: copying between the
//! storage the server holds, completion, cancellation, priorities, and a
//! Transfer Server that crashes.
//!
//! The server runs on a thread of the test process; its Transfer Server is
//! the real one, which the server runs as its child from the tests' helper
//! executable (`crate::server::transfer_child`), by a calibration of this host
//! the helper's calibration step wrote (`storage-server calibrate`,
//! [`calibration`]). The host tests calibrate host storage alone, so the
//! Transfer Server copies host storage with the CPU and no GPU is touched. The
//! device tests need the CUDA devices each states ([`device::gpus`]) and
//! calibrate the GPUs the driver shows; run them with `cargo test -p
//! storage-server --test it transfer -- --ignored`.

use std::collections::HashMap;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ::storage::client::Wait;
use ::storage::protocol::{
    ErrorKind, Event, Link, LinkEnd, Priority, Region, Span, TaskFailure, TaskStatus, TaskTotal,
    Throttle,
};
use ::storage::{Claimant, Client, Role, Sharing};
use storage_server::transfer::Calibration;

use crate::server::{
    Running, head, host, key, memfd, publish_whole, scope, server_error, tensor, transfer_child,
    worker,
};

/// Which GPUs the Transfer Server copies on.
#[derive(Clone, Copy)]
pub(crate) enum Gpus {
    /// None: it copies host storage only.
    Hidden,
    /// Those the driver shows.
    Visible,
}

/// The paths a test host's calibration times: its links (on the GPUs the driver shows when
/// `gpus`, else host storage alone), and copies from another host by READ and over the fabric.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Paths {
    pub(crate) gpus: bool,
    pub(crate) reads: bool,
    pub(crate) fabric: bool,
    /// Copies from another host by the Transfer Engine's READs.
    pub(crate) mooncake: bool,
}

impl Paths {
    /// Host storage alone.
    pub(crate) const HOST: Self = Self {
        gpus: false,
        reads: false,
        fabric: false,
        mooncake: false,
    };
}

/// This host's calibration of `paths`, which the tests' helper's calibration step writes once
/// per test process and the server reads as it reads its settings' calibration.
pub(crate) fn calibration(paths: Paths) -> Calibration {
    static CALIBRATED: Mutex<Option<HashMap<Paths, Calibration>>> = Mutex::new(None);

    // One calibration runs at a time, so no other copy disturbs its timing.
    let mut calibrated = CALIBRATED.lock().unwrap();
    let calibrated = calibrated.get_or_insert_with(HashMap::new);
    if let Some(calibration) = calibrated.get(&paths) {
        return calibration.clone();
    }
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("transfer.json");
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_storage-server-helper"));
    command
        .args([
            "--log-level",
            "warn",
            "storage-server",
            "calibrate",
            "--output",
        ])
        .arg(&output);
    if !paths.gpus {
        command.arg("--host-only");
    }
    if paths.reads {
        command.arg("--reads");
    }
    if paths.fabric {
        command.arg("--fabric");
    }
    if paths.mooncake {
        command.arg("--mooncake-reads");
    }
    let status = command.status().unwrap();
    assert!(status.success(), "the calibration step failed: {status}");
    let calibration = Calibration::read(&output).unwrap();
    calibrated.insert(paths, calibration.clone());
    calibration
}

/// A server whose Transfer Server is connected and reported its links.
pub(crate) fn serving(gpus: Gpus) -> Running {
    serving_configured(gpus, |_| {})
}

/// [`serving`], set up by `configure` before it serves (its pools' traces, say).
pub(crate) fn serving_configured(
    gpus: Gpus,
    configure: impl FnOnce(&mut storage_server::Server) + Send + 'static,
) -> Running {
    let paths = Paths {
        gpus: matches!(gpus, Gpus::Visible),
        ..Paths::HOST
    };
    let children = transfer_child(&::storage::ServerSettings::default(), calibration(paths));
    let server = Running::configured_with(configure, Some(children));
    transfer_pid(&server.socket, None);
    server
}

/// The pid of the server's Transfer Server, once one other than
/// `not` is.
pub(crate) fn transfer_pid(socket: &Path, not: Option<i32>) -> i32 {
    let mut operator = Client::connect(socket, Role::Operator).unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(transfer) = operator.list().unwrap().transfer
            && !transfer.links.is_empty()
            && Some(transfer.pid) != not
        {
            return transfer.pid;
        }
        assert!(
            Instant::now() < deadline,
            "no Transfer Server reported its links"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The next transfer event `client` receives, within a minute.
pub(crate) fn transfer_event(client: &mut Client) -> Event {
    let deadline = Instant::now() + Duration::from_secs(60);
    match client.wait_next_event(None, Some(deadline)).unwrap() {
        Wait::Done((event, _)) => event,
        other => panic!("no transfer event arrived: {other:?}"),
    }
}

/// The end of task `task`, skipping its progress.
pub(crate) fn end_of(client: &mut Client, task: u64) -> (u64, TaskStatus) {
    loop {
        match transfer_event(client) {
            Event::TaskEnded {
                task: ended,
                bytes,
                status: end,
            } if ended == task => return (bytes, end),
            Event::TaskProgress { .. } | Event::TaskEnded { .. } => {}
            other => panic!("unexpected event {other:?}"),
        }
    }
}

/// `bytes` bytes without short periods, so that bytes read from a wrong offset, even one a
/// multiple of 256 away, differ from the expected ones; `seed` starts it elsewhere.
pub(crate) fn pattern(bytes: usize, seed: u8) -> Vec<u8> {
    (0..bytes as u64)
        .map(|index| (((index + u64::from(seed)) * 2_654_435_761) >> 16) as u8)
        .collect()
}

pub(crate) fn span(
    source: Region,
    source_offset: u64,
    destination: Region,
    offset: u64,
    bytes: u64,
) -> Span {
    Span {
        source,
        source_offset,
        destination,
        destination_offset: offset,
        bytes,
        rows: 1,
        source_pitch: 0,
        destination_pitch: 0,
    }
}

/// `rows` rows of `bytes` bytes at the pitches, from `source_offset` of
/// `source` to `offset` of `destination`.
pub(crate) fn rows_span(
    (source, source_offset, source_pitch): (Region, u64, u64),
    (destination, offset, destination_pitch): (Region, u64, u64),
    bytes: u64,
    rows: u64,
) -> Span {
    Span {
        rows,
        source_pitch,
        destination_pitch,
        ..span(source, source_offset, destination, offset, bytes)
    }
}

pub(crate) fn tensor_region(byte: u8) -> Region {
    Region::Tensor {
        key: key(byte),
        at: None,
    }
}

/// `region` at the Storage Server of another host listening at `endpoint`, over NIXL.
pub(crate) fn remote_region(endpoint: &str, region: Region) -> Region {
    remote_region_over(endpoint, region, evoserve::kv::Transport::Nixl)
}

/// `region` at the Storage Server of another host listening at `endpoint`, over `transport`.
pub(crate) fn remote_region_over(
    endpoint: &str,
    region: Region,
    transport: evoserve::kv::Transport,
) -> Region {
    Region::Remote {
        endpoint: endpoint.into(),
        region: Box::new(region),
        transport,
    }
}

/// The bytes of `file` from `offset`.
pub(crate) fn read(file: &std::fs::File, offset: u64, bytes: usize) -> Vec<u8> {
    let mut buffer = vec![0; bytes];
    file.read_exact_at(&mut buffer, offset).unwrap();
    buffer
}

#[test]
fn a_transfer_copies_host_regions_and_ends_complete() {
    let server = serving(Gpus::Hidden);
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = worker(&server.socket, scope("text", 0), 1, claim);

    // A read-only source, an exclusive destination and an exclusive scratch
    // tensor, packed in storages of their own.
    let source_bytes = pattern(64, 7);
    let source = memfd(&source_bytes);
    let destination = memfd(&[0; 64]);
    let scratch = memfd(&[0; 64]);
    let source = publish_whole(
        &mut worker,
        vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
        &[(host(64), source.as_fd())],
    )
    .unwrap()
    .remove(0);
    let destination = publish_whole(
        &mut worker,
        vec![tensor(key(2), "cache", 0, 16, Sharing::Private)],
        &[(host(64), destination.as_fd())],
    )
    .unwrap()
    .remove(0);
    publish_whole(
        &mut worker,
        vec![tensor(key(3), "scratch", 0, 0, Sharing::Private)],
        &[(host(64), scratch.as_fd())],
    )
    .unwrap();

    // Offsets count from the tensor's first byte: the destination tensor
    // starts at byte 16 of its storage. The scratch's bytes 32..48 then go
    // back into the destination's last bytes.
    let task = worker
        .copy(
            vec![
                span(tensor_region(1), 8, tensor_region(2), 0, 24),
                span(tensor_region(1), 0, tensor_region(3), 32, 16),
            ],
            Priority::Warming,
            1,
        )
        .unwrap();
    assert_eq!(end_of(&mut worker, task), (40, TaskStatus::Complete));
    let scratch_task = worker
        .copy(
            vec![span(tensor_region(3), 32, tensor_region(2), 32, 16)],
            Priority::Background,
            1,
        )
        .unwrap();
    assert_eq!(
        end_of(&mut worker, scratch_task),
        (16, TaskStatus::Complete)
    );

    let copied = read(&destination, 0, 64);
    assert_eq!(&copied[..16], &[0; 16]);
    assert_eq!(&copied[16..40], &source_bytes[8..32]);
    assert_eq!(&copied[40..48], &[0; 8]);
    assert_eq!(&copied[48..64], &source_bytes[..16]);
    // The source is read-only content, which no copy changes.
    assert_eq!(read(&source, 0, 64), source_bytes);

    // The listing names the host link the Transfer Server reported, and no
    // GPU context, since it sees no GPU.
    let listing = head.list().unwrap();
    let transfer = listing.transfer.expect("the Transfer Server is listed");
    let host_link = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    assert!(
        transfer
            .links
            .iter()
            .any(|measured| measured.link == host_link && measured.bytes_per_second > 0)
    );
    assert!(transfer.contexts.is_empty());
    assert!(transfer.tasks.is_empty());

    // The deployment's quota read counts what its ended tasks copied, by
    // priority, highest first.
    let transfers = head.usage(Vec::new()).unwrap().tasks;
    assert_eq!(
        transfers,
        vec![
            TaskTotal {
                priority: Priority::Warming,
                bytes: 40,
                copied: 40,
            },
            TaskTotal {
                priority: Priority::Background,
                bytes: 16,
                copied: 16,
            },
        ]
    );
}

/// A request's load overtakes a promotion's copies on their link.
#[test]
fn a_request_transfer_overtakes_a_promotion_on_its_link() {
    let server = serving(Gpus::Hidden);
    let Slow {
        mut worker,
        destination,
        bytes,
        ..
    } = slow(&server, 256 << 20);

    let promotion = worker
        .copy(
            vec![span(tensor_region(1), 0, tensor_region(2), 0, bytes - 4096)],
            Priority::Promotion,
            1,
        )
        .unwrap();
    let request = worker
        .copy(
            vec![span(
                tensor_region(1),
                0,
                tensor_region(2),
                bytes - 4096,
                4096,
            )],
            Priority::Request,
            1,
        )
        .unwrap();

    let mut ended = Vec::new();
    while ended.len() < 2 {
        if let Event::TaskEnded {
            task, status: end, ..
        } = transfer_event(&mut worker)
        {
            assert_eq!(end, TaskStatus::Complete);
            ended.push(task);
        }
    }
    assert_eq!(ended, [request, promotion]);
    assert_eq!(read(&destination, bytes - 4096, 4096), pattern(4096, 3));
}

#[test]
fn concurrent_transfers_can_be_collected_in_reverse_order() {
    let server = serving(Gpus::Hidden);
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
    let source_bytes = pattern(64, 13);
    let source = memfd(&source_bytes);
    let destination = memfd(&[0; 64]);
    let destination = publish_whole(
        &mut worker,
        vec![
            tensor(key(1), "source", 0, 0, Sharing::Shared),
            tensor(key(2), "destination", 1, 0, Sharing::Private),
        ],
        &[(host(64), source.as_fd()), (host(64), destination.as_fd())],
    )
    .unwrap()
    .pop()
    .unwrap();
    let tasks: Vec<_> = [0, 32]
        .into_iter()
        .map(|offset| {
            worker
                .copy(
                    vec![span(tensor_region(1), offset, tensor_region(2), offset, 32)],
                    Priority::Warming,
                    1,
                )
                .unwrap()
        })
        .collect();

    let deadline = Instant::now() + Duration::from_secs(60);
    for task in tasks.into_iter().rev() {
        let completed = worker.wait_task(task, None, Some(deadline)).unwrap();
        assert_eq!(
            completed,
            ::storage::client::Wait::Done((32, TaskStatus::Complete))
        );
    }
    assert_eq!(read(&destination, 0, 64), source_bytes);
}

#[test]
fn a_span_of_rows_copies_each_row_at_its_pitches() {
    let server = serving(Gpus::Hidden);
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
    let source_bytes = pattern(64, 3);
    let source = memfd(&source_bytes);
    let destination = memfd(&[0; 64]);
    let destination = publish_whole(
        &mut worker,
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "weights receiving", 1, 0, Sharing::Private),
        ],
        &[(host(64), source.as_fd()), (host(64), destination.as_fd())],
    )
    .unwrap()
    .pop()
    .unwrap();

    // Four rows of four bytes, 16 bytes apart in the source from byte 2,
    // 8 bytes apart in the destination from byte 0: a column of a matrix
    // of 16-byte rows gathered into a matrix of 8-byte rows.
    let task = worker
        .copy(
            vec![rows_span(
                (tensor_region(1), 2, 16),
                (tensor_region(2), 0, 8),
                4,
                4,
            )],
            Priority::Background,
            1,
        )
        .unwrap();
    assert_eq!(end_of(&mut worker, task), (16, TaskStatus::Complete));
    let copied = read(&destination, 0, 64);
    for row in 0..4 {
        let target = row * 8;
        let source = 2 + row * 16;
        assert_eq!(
            &copied[target..target + 4],
            &source_bytes[source..source + 4]
        );
        assert_eq!(&copied[target + 4..target + 8], &[0; 4]);
    }
    assert_eq!(&copied[32..], &[0; 32]);
}

#[test]
fn a_transfer_is_refused_whole_unless_every_span_fits_storage_of_its_deployment() {
    let server = serving(Gpus::Hidden);
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
    let source = memfd(&pattern(32, 1));
    let destination = memfd(&[0; 32]);
    let destination = publish_whole(
        &mut worker,
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "latents", 1, 0, Sharing::Private),
        ],
        &[(host(32), source.as_fd()), (host(32), destination.as_fd())],
    )
    .unwrap()
    .pop()
    .unwrap();
    let mut other_head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "other".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();

    let refused = [
        // A read-only tensor is never written.
        vec![span(tensor_region(2), 0, tensor_region(1), 0, 8)],
        // The destination's storage ends at 32 bytes.
        vec![span(tensor_region(1), 0, tensor_region(2), 30, 8)],
        // An unknown tensor.
        vec![span(tensor_region(9), 0, tensor_region(2), 0, 8)],
        // Rows overlap when a pitch is shorter than a row.
        vec![rows_span(
            (tensor_region(1), 0, 4),
            (tensor_region(2), 0, 8),
            8,
            2,
        )],
        // The last of four rows 8 bytes apart reaches past byte 32.
        vec![rows_span(
            (tensor_region(1), 0, 8),
            (tensor_region(2), 4, 8),
            8,
            4,
        )],
        // A good span does not carry a bad one.
        vec![
            span(tensor_region(1), 0, tensor_region(2), 0, 8),
            span(tensor_region(1), 0, tensor_region(2), 0, 0),
        ],
        // A copy to another host's storage starts here: its source is this host's.
        vec![span(
            remote_region("10.0.0.3:7000", tensor_region(1)),
            0,
            remote_region("10.0.0.2:7000", tensor_region(2)),
            0,
            8,
        )],
        // Another host's region is one of its tensors or host regions' parts.
        vec![span(
            remote_region(
                "10.0.0.2:7000",
                remote_region("10.0.0.3:7000", tensor_region(1)),
            ),
            0,
            tensor_region(2),
            0,
            8,
        )],
    ];
    for spans in refused {
        let result = worker.copy(spans, Priority::Background, 1);
        assert_eq!(server_error(result), ErrorKind::Invalid);
    }
    // Another deployment's head names none of this deployment's storage.
    let result = other_head.copy(
        vec![span(tensor_region(1), 0, tensor_region(2), 0, 8)],
        Priority::Background,
        1,
    );
    assert_eq!(server_error(result), ErrorKind::Invalid);
    // A worker does not throttle links: the head of the executing epoch
    // does.
    let result = worker.throttle(vec![], Throttle::Halve);
    assert_eq!(server_error(result), ErrorKind::Invalid);
    // A refused transfer copied nothing.
    assert_eq!(read(&destination, 0, 32), [0; 32]);

    // A server that runs no Transfer Server refuses transfers as
    // unavailable.
    let bare = Running::with_children(None);
    let claim = crate::server::head(&bare.socket)
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = crate::server::worker(&bare.socket, scope("text", 0), 1, claim);
    publish_whole(
        &mut worker,
        vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
        &[(host(32), source.as_fd())],
    )
    .unwrap();
    let result = worker.copy(
        vec![span(tensor_region(1), 0, tensor_region(1), 0, 8)],
        Priority::Background,
        1,
    );
    assert_eq!(server_error(result), ErrorKind::Unavailable);
}

/// A head, a worker, and a source and a destination tensor of `bytes`
/// each, for transfers slow enough to observe: the host link is halved to
/// its floor ([`Throttle::FLOOR`]).
pub(crate) struct Slow {
    pub(crate) head: Client,
    pub(crate) worker: Client,
    pub(crate) source: std::fs::File,
    pub(crate) destination: std::fs::File,
    pub(crate) bytes: u64,
}

pub(crate) fn slow(server: &Running, bytes: u64) -> Slow {
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
    let source = memfd(&pattern(bytes as usize, 3));
    let destination = memfd(&vec![0; bytes as usize]);
    let mut created = publish_whole(
        &mut worker,
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "cache", 1, 0, Sharing::Private),
        ],
        &[
            (host(bytes), source.as_fd()),
            (host(bytes), destination.as_fd()),
        ],
    )
    .unwrap();
    let destination = created.pop().unwrap();
    let source = created.pop().unwrap();
    let link = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    for _ in 0..Throttle::halvings_to_floor() {
        head.throttle(vec![link.clone()], Throttle::Halve).unwrap();
    }
    Slow {
        head,
        worker,
        source,
        destination,
        bytes,
    }
}

#[test]
fn a_promotion_transfer_overtakes_background_transfers_on_its_link() {
    let server = serving(Gpus::Hidden);
    let Slow {
        mut worker,
        destination,
        bytes,
        ..
    } = slow(&server, 256 << 20);

    let background = worker
        .copy(
            vec![span(tensor_region(1), 0, tensor_region(2), 0, bytes - 4096)],
            Priority::Background,
            1,
        )
        .unwrap();
    let promotion = worker
        .copy(
            vec![span(
                tensor_region(1),
                0,
                tensor_region(2),
                bytes - 4096,
                4096,
            )],
            Priority::Promotion,
            1,
        )
        .unwrap();

    let mut ended = Vec::new();
    while ended.len() < 2 {
        if let Event::TaskEnded {
            task, status: end, ..
        } = transfer_event(&mut worker)
        {
            assert_eq!(end, TaskStatus::Complete);
            ended.push(task);
        }
    }
    assert_eq!(ended, [promotion, background]);
    assert_eq!(read(&destination, bytes - 4096, 4096), pattern(4096, 3));
}

/// The host link's bandwidth as the Transfer Server of the server `head` reaches reports it.
fn host_bandwidth(head: &mut Client) -> f64 {
    let host = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    let transfer = head.list().unwrap().transfer.unwrap();
    let measured = transfer.links.iter().find(|measured| measured.link == host);
    measured.unwrap().bytes_per_second as f64
}

/// A head that names no link halves the links its deployment's tasks copy
/// over: a task that lasts a second at the floor's share of the host link, a
/// sixty-fourth of that at its whole budget, still runs half a second after
/// the halvings. A restoration that names no link restores every link a
/// halving reduced: once its budget grew back ([`Throttle::restoration`]), the
/// next such task ends within that half second.
#[test]
fn a_throttle_without_links_takes_the_deployments_tasks_links() {
    let server = serving(Gpus::Hidden);
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
    // A second at the floor.
    let bytes = (host_bandwidth(&mut head) * Throttle::FLOOR) as u64;
    let source = memfd(&pattern(bytes as usize, 3));
    let destination = memfd(&vec![0; bytes as usize]);
    let mut created = publish_whole(
        &mut worker,
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "cache", 1, 0, Sharing::Private),
        ],
        &[
            (host(bytes), source.as_fd()),
            (host(bytes), destination.as_fd()),
        ],
    )
    .unwrap();
    let destination = created.pop().unwrap();
    let source = created.pop().unwrap();
    let copy = |worker: &mut Client, update: u64| {
        worker
            .copy(
                vec![span(tensor_region(1), 0, tensor_region(2), 0, bytes)],
                Priority::Background,
                update,
            )
            .unwrap()
    };
    let window = Duration::from_millis(500);

    let task = copy(&mut worker, 1);
    for _ in 0..Throttle::halvings_to_floor() {
        head.throttle(Vec::new(), Throttle::Halve).unwrap();
    }
    let halved = worker
        .wait_task(task, None, Some(Instant::now() + window))
        .unwrap();
    assert_eq!(
        halved,
        Wait::TimedOut,
        "a task over a halved link ended within {window:?}"
    );
    head.throttle(Vec::new(), Throttle::Restore).unwrap();
    assert_eq!(end_of(&mut worker, task), (bytes, TaskStatus::Complete));
    assert_eq!(
        read(&destination, 0, bytes as usize),
        read(&source, 0, bytes as usize)
    );

    // The budget grows back by its policy's rate; no event marks it whole.
    std::thread::sleep(Throttle::restoration());
    let started = Instant::now();
    let task = copy(&mut worker, 2);
    assert_eq!(end_of(&mut worker, task), (bytes, TaskStatus::Complete));
    assert!(
        started.elapsed() < window,
        "a task over a restored link took {:?}",
        started.elapsed()
    );
}

#[test]
fn a_cancelled_transfer_ends_cancelled_and_stops_copying() {
    let server = serving(Gpus::Hidden);
    let Slow {
        mut head,
        mut worker,
        destination,
        bytes,
        ..
    } = slow(&server, 256 << 20);

    let task = worker
        .copy(
            vec![span(tensor_region(1), 0, tensor_region(2), 0, bytes)],
            Priority::Warming,
            7,
        )
        .unwrap();
    // The task reports its progress while it copies.
    match transfer_event(&mut worker) {
        Event::TaskProgress {
            task: running,
            bytes: copied,
        } => assert!(running == task && copied < bytes),
        other => panic!("unexpected event {other:?}"),
    }
    // The head cancels the update's tasks, the worker's among them.
    assert_eq!(head.cancel(vec![], Some(7)).unwrap(), 1);
    let (copied, end) = end_of(&mut worker, task);
    assert_eq!(end, TaskStatus::Cancelled);
    assert!(copied < bytes);

    // Once it ended, it writes nothing: a task queued on its link after its
    // end, at its priority, ends after any chunk the link still ran, and its
    // last bytes are still unwritten then.
    let after = worker
        .copy(
            vec![span(tensor_region(1), 0, tensor_region(2), 0, 4096)],
            Priority::Warming,
            8,
        )
        .unwrap();
    assert_eq!(end_of(&mut worker, after), (4096, TaskStatus::Complete));
    assert_eq!(read(&destination, bytes - 4096, 4096), [0; 4096]);
    assert!(
        head.list()
            .unwrap()
            .transfer
            .is_some_and(|transfer| transfer.tasks.is_empty())
    );
}

#[test]
fn a_crashed_transfer_server_fails_its_tasks_once_it_exited_and_the_server_starts_another() {
    let server = serving(Gpus::Hidden);
    let Slow {
        mut worker,
        source,
        destination,
        bytes,
        ..
    } = slow(&server, 256 << 20);
    let task = worker
        .copy(
            vec![span(tensor_region(1), 0, tensor_region(2), 0, bytes)],
            Priority::Background,
            1,
        )
        .unwrap();
    assert!(matches!(
        transfer_event(&mut worker),
        Event::TaskProgress { .. }
    ));

    let crashed = transfer_pid(&server.socket, None);
    // SAFETY: SIGKILL to the Transfer Server this test's server started.
    assert_eq!(unsafe { libc::kill(crashed, libc::SIGKILL) }, 0);
    let (_, end) = end_of(&mut worker, task);
    assert!(
        matches!(
            &end,
            TaskStatus::Failed {
                failure: TaskFailure::Ended,
                ..
            }
        ),
        "{end:?}"
    );
    // The task ends only once the process that copied it has exited and been reaped, so no
    // copy of it is in flight when its submitter learns its end; and before the server starts
    // another Transfer Server (it waits seconds before a restart).
    // SAFETY: a signal 0 to a process id this test read, which checks only that it exists.
    let alive = unsafe { libc::kill(crashed, 0) } == 0;
    assert!(
        !alive,
        "the Transfer Server {crashed} still exists when its task ended"
    );
    let mut operator = Client::connect(&server.socket, Role::Operator).unwrap();
    assert!(operator.list().unwrap().transfer.is_none());

    // The server starts another, which copies again at a full budget.
    let restarted = transfer_pid(&server.socket, Some(crashed));
    assert_ne!(restarted, crashed);
    let task = worker
        .copy(
            vec![span(tensor_region(1), 0, tensor_region(2), 0, bytes)],
            Priority::Background,
            2,
        )
        .unwrap();
    assert_eq!(end_of(&mut worker, task), (bytes, TaskStatus::Complete));
    assert_eq!(
        read(&destination, 0, bytes as usize),
        read(&source, 0, bytes as usize)
    );
}

/// An offload of an epoch's weights that the host cannot hold is refused
/// whole under the host rule: nothing moves, and the GPU's quota still
/// reserves the weights.
#[test]
fn an_offload_the_host_cannot_hold_is_refused_and_moves_nothing() {
    use crate::server::{
        device, epoch_worker, publish_whole, quota_of, reserved, stand_in_transfer,
    };

    // A server that leaves the host's whole storage to other processes, so the host holds no
    // host copy, and whose Transfer Server is the stand-in that creates device storage.
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: u64::MAX,
            ..::storage::ServerSettings::default()
        },
        connector: None,
    };
    let server = Running::with_settings_and_children(settings, Some(stand_in_transfer()));
    transfer_pid(&server.socket, None);
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let bytes = 200;
    let storage = memfd(&[1; 4]);
    publish_whole(
        &mut first,
        vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
        &[(device(bytes, None), storage.as_fd())],
    )
    .unwrap();

    match head.offload(1) {
        Err(::storage::Error::Server {
            kind: ErrorKind::Resource,
            message,
        }) => assert!(message.contains("the host can hold"), "{message}"),
        other => panic!("expected a refusal under the host rule, got {other:?}"),
    }
    assert_eq!(
        reserved(&quota_of(&mut head), ::storage::Item::Weights, &[1]),
        bytes
    );
}

/// GPU tests: device storage the test process allocates and retains at the
/// server, as a worker does.
pub(crate) mod device {
    use std::os::fd::AsFd;
    use std::time::{Duration, Instant};

    use ::storage::protocol::{
        ErrorKind, Event, Link, LinkEnd, Location, Priority, Region, StorageRecord, TaskFailure,
        TaskStatus, Throttle,
    };
    use ::storage::{Claimant, Sharing};
    use platform::{
        CopyBatch, DeviceAllocation, DeviceId, HandleType, Nvml, PeerMapping, PinnedBuffer,
        Protection, ShareableHandle, SourceOrder, Stream,
    };

    use super::{Gpus, Paths, calibration, end_of, pattern, read, serving, span, tensor_region};
    use crate::server::{
        Running, epoch_worker, head, host, key, memfd, publish_whole, scope, tensor,
        transfer_child, worker,
    };

    /// The derivation of `key(9)` at `target`, two rows of `ROW` bytes from read-only `key(1)`
    /// at `source`, 1 KiB apart there and packed in the derived tensor: its record and its span.
    fn derivation(
        source: Location,
        target: Location,
    ) -> (::storage::TensorRecord, Vec<::storage::protocol::Span>) {
        const ROW: u64 = 256;
        let mut derived = tensor(key(9), "derived", 0, 0, Sharing::Shared);
        derived.bytes = 2 * ROW;
        let rows = super::rows_span(
            (
                Region::Tensor {
                    key: key(1),
                    at: Some(source),
                },
                0,
                1024,
            ),
            (
                Region::Tensor {
                    key: key(9),
                    at: Some(target),
                },
                0,
                ROW,
            ),
            ROW,
            2,
        );
        (derived, vec![rows])
    }

    /// The bytes of `key`'s copy at `at`, as `worker` maps it read-only, and its access.
    pub(crate) fn mapped(
        worker: &mut ::storage::Client,
        key: ::storage::Key,
        at: Location,
    ) -> (Vec<u8>, Sharing) {
        let (found, descriptors) = worker
            .get(vec![key], ::storage::Mode::Read, vec![at])
            .unwrap();
        let [tensor] = &found.tensors[..] else {
            panic!("one copy of {key:?} at {at:?}: {found:?}")
        };
        let storage = &found.storages[tensor.storage as usize];
        let Location::Device { gpu } = storage.location else {
            panic!("a derived tensor lies in device storage")
        };
        let devices: Vec<DeviceId> = (0..DeviceId::count().unwrap()).map(DeviceId).collect();
        let mapping = PeerMapping::import_retained(
            device_of(gpu),
            &descriptors[tensor.storage as usize],
            usize::try_from(storage.bytes).unwrap(),
            &devices,
            Protection::ReadWrite,
        )
        .unwrap();
        let bytes = device_bytes(&mapping);
        let start = usize::try_from(tensor.offset).unwrap();
        let end = start + usize::try_from(tensor.bytes).unwrap();
        (bytes[start..end].to_vec(), tensor.access)
    }

    /// A worker derives a read-only tensor on one GPU from strided rows of a read-only tensor
    /// its epoch retains on another (the same GPU on a host with one): the tensor lies in
    /// storage of its own once every copy landed, holds the rows, and maps read-only like any
    /// published tensor. The key with a copy there already, and a source the worker's epoch
    /// does not retain, are refused.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_derived_tensor_holds_its_rows_once_its_copies_landed() {
        let server = serving(Gpus::Visible);
        let [first] = gpus::<1>();
        let last = DeviceId(DeviceId::count().unwrap() - 1);
        let granularity = DeviceAllocation::granularity(first).unwrap();
        let contents = pattern(granularity, 3);
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let _source = publish_device_whole(
            &mut worker,
            vec![tensor(key(1), "source", 0, 0, Sharing::Shared)],
            &[(record(first, granularity), &contents)],
        );
        let (source, target) = (
            Location::Device {
                gpu: first.uuid().unwrap().0,
            },
            Location::Device {
                gpu: last.uuid().unwrap().0,
            },
        );

        let (derived, spans) = derivation(source, target);
        let bytes = worker
            .derive(target, derived.clone(), spans.clone())
            .unwrap();
        assert!(bytes >= derived.bytes, "{bytes}");
        let (held, access) = mapped(&mut worker, key(9), target);
        assert_eq!(access, Sharing::Shared);
        assert_eq!(held, [&contents[..256], &contents[1024..1280]].concat());

        // The key has a copy at the location now.
        match worker.derive(target, derived.clone(), spans) {
            Err(::storage::Error::Server {
                kind: ErrorKind::Invalid,
                message,
            }) => {
                assert!(message.contains("exists"), "{message}")
            }
            other => panic!("a second derivation of the key was not refused: {other:?}"),
        }
        // A source no epoch retains.
        let mut elsewhere = derived;
        elsewhere.key = key(8);
        let (_, mut unretained) = derivation(source, target);
        unretained[0].source = Region::Tensor {
            key: key(7),
            at: Some(source),
        };
        unretained[0].destination = Region::Tensor {
            key: key(8),
            at: Some(target),
        };
        match worker.derive(target, elsewhere, unretained) {
            Err(::storage::Error::Server {
                kind: ErrorKind::Invalid,
                message,
            }) => {
                assert!(message.contains("source"), "{message}")
            }
            other => panic!("a derivation from an unretained source was not refused: {other:?}"),
        }
    }

    /// A server whose settings name no transfer calibration copies within each of its GPUs:
    /// a worker derives a tensor on the GPU its source lies on.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_server_without_a_calibration_derives_within_a_gpu() {
        let settings = ::storage::Settings::default();
        assert_eq!(settings.server.transfer_calibration, None);
        let server = Running::with_children(Some(
            storage_server::Children::of(crate::server::helper(), crate::server::NODE, &settings)
                .unwrap(),
        ));
        let [gpu] = gpus::<1>();
        let granularity = DeviceAllocation::granularity(gpu).unwrap();
        let contents = pattern(granularity, 11);
        let mut head = head(&server.socket);
        // Its Transfer Server, the allocator of its device storage, connects and lists the GPU's
        // link to itself.
        let uuid = gpu.uuid().unwrap().0;
        let deadline = Instant::now() + Duration::from_secs(60);
        while !head.list().unwrap().transfer.is_some_and(|transfer| {
            transfer.links.iter().any(|listed| {
                listed.link.source == LinkEnd::Device { gpu: uuid }
                    && listed.link.destination == LinkEnd::Device { gpu: uuid }
            })
        }) {
            assert!(
                Instant::now() < deadline,
                "no Transfer Server listed {gpu}'s link to itself"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let _source = publish_device_whole(
            &mut worker,
            vec![tensor(key(1), "source", 0, 0, Sharing::Shared)],
            &[(record(gpu, granularity), &contents)],
        );
        let here = Location::Device {
            gpu: gpu.uuid().unwrap().0,
        };
        let (derived, spans) = derivation(here, here);
        worker.derive(here, derived, spans).unwrap();
        let (held, _) = mapped(&mut worker, key(9), here);
        assert_eq!(held, [&contents[..256], &contents[1024..1280]].concat());
    }

    /// The first `N` GPUs the driver shows, which the case states it requires.
    pub(crate) fn gpus<const N: usize>() -> [DeviceId; N] {
        let count = DeviceId::count().unwrap();
        assert!(
            usize::try_from(count).unwrap() >= N,
            "the case requires {N} CUDA devices; the driver shows {count}"
        );
        std::array::from_fn(|index| DeviceId(i32::try_from(index).unwrap()))
    }

    /// A storage the server created for a test's put ([`publish_device`]), as the test reads and
    /// writes it: the memfd of host storage, or this process's mapping of device storage.
    pub(crate) enum Created {
        Host(std::fs::File),
        Device(PeerMapping),
    }

    impl Created {
        /// The memfd of host storage.
        pub(crate) fn host(&self) -> &std::fs::File {
            match self {
                Self::Host(file) => file,
                Self::Device(_) => panic!("the storage is device storage"),
            }
        }

        /// The mapping of device storage.
        pub(crate) fn device(&self) -> &PeerMapping {
            match self {
                Self::Device(mapping) => mapping,
                Self::Host(_) => panic!("the storage is host storage"),
            }
        }
    }

    /// The CUDA device of the GPU `gpu`.
    fn device_of(gpu: [u8; 16]) -> DeviceId {
        (0..DeviceId::count().unwrap())
            .map(DeviceId)
            .find(|device| device.uuid().unwrap().0 == gpu)
            .expect("the driver shows the GPU")
    }

    /// Has `client` put `tensors` in storages the server creates for it, one for each of
    /// `storages`: at the location its record states, of at least its bytes, for its segment,
    /// holding the contents beside it. Device storage is the server's Transfer Server's; this
    /// process maps the descriptor the server grants, as a worker does, and writes the contents
    /// through it. Each tensor's storage indexes `storages`. Returns the storages the server
    /// created, in order.
    pub(crate) fn publish_device(
        client: &mut ::storage::Client,
        tensors: Vec<::storage::TensorRecord>,
        storages: &[(StorageRecord, &[u8])],
    ) -> Vec<Created> {
        let devices: Vec<DeviceId> = (0..DeviceId::count().unwrap()).map(DeviceId).collect();
        let mut numbers = Vec::with_capacity(storages.len());
        let mut created = Vec::with_capacity(storages.len());
        for (record, contents) in storages {
            let (number, granted, descriptor) = client
                .allocate(record.location, record.bytes, record.segment)
                .unwrap();
            numbers.push(number);
            match record.location {
                Location::Host { .. } => {
                    rustix::io::pwrite(&descriptor, contents, 0).unwrap();
                    created.push(Created::Host(std::fs::File::from(descriptor)));
                }
                Location::Device { gpu } => {
                    let device = device_of(gpu);
                    let bytes = usize::try_from(granted.bytes).unwrap();
                    let mapping = PeerMapping::import_retained(
                        device,
                        &descriptor,
                        bytes,
                        &devices,
                        Protection::ReadWrite,
                    )
                    .unwrap();
                    upload(&mapping, contents);
                    created.push(Created::Device(mapping));
                }
            }
        }
        client.put(numbers, tensors).unwrap();
        created
    }

    /// [`publish_device`] of tensors that each take the rest of their storage from their offset:
    /// a copy reaches its tensor's own bytes alone.
    pub(crate) fn publish_device_whole(
        client: &mut ::storage::Client,
        tensors: Vec<::storage::TensorRecord>,
        storages: &[(StorageRecord, &[u8])],
    ) -> Vec<Created> {
        let tensors = crate::server::wholes(tensors, |storage| storages[storage].0.bytes);
        publish_device(client, tensors, storages)
    }

    /// Writes `contents` at the start of `mapping`.
    pub(crate) fn upload(mapping: &PeerMapping, contents: &[u8]) {
        if contents.is_empty() {
            return;
        }
        let mut staging = PinnedBuffer::new(mapping.device(), contents.len()).unwrap();
        // SAFETY: a pinned buffer this test owns, written before any copy.
        let host = unsafe { staging.as_mut_slice() };
        host[..contents.len()].copy_from_slice(contents);
        let stream = Stream::new(mapping.device()).unwrap();
        let mut batch = CopyBatch::new(SourceOrder::Stream);
        batch.push(mapping.address(), staging.address(), contents.len());
        // SAFETY: both ranges hold `contents.len()` bytes; the stream drains.
        unsafe { batch.submit(&stream) }.unwrap();
        stream.synchronize().unwrap();
    }

    /// A device allocation this process creates and holds, of `contents.len()` bytes on
    /// `device`, holding `contents`: storage of another host's worker, which no server holds.
    pub(crate) fn own_storage(device: DeviceId, contents: &[u8]) -> DeviceAllocation {
        let devices: Vec<DeviceId> = (0..DeviceId::count().unwrap()).map(DeviceId).collect();
        let allocation = DeviceAllocation::retainable(device, contents.len(), &devices).unwrap();
        let mut staging = PinnedBuffer::new(device, contents.len()).unwrap();
        // SAFETY: a pinned buffer this test owns, written before any copy.
        let host = unsafe { staging.as_mut_slice() };
        host[..contents.len()].copy_from_slice(contents);
        let stream = Stream::new(device).unwrap();
        let mut batch = CopyBatch::new(SourceOrder::Stream);
        batch.push(allocation.address(), staging.address(), contents.len());
        // SAFETY: both ranges hold `contents.len()` bytes; the stream drains.
        unsafe { batch.submit(&stream) }.unwrap();
        stream.synchronize().unwrap();
        allocation
    }

    /// The bytes of the device storage `mapping` maps.
    pub(crate) fn device_bytes(mapping: &PeerMapping) -> Vec<u8> {
        let staging = PinnedBuffer::new(mapping.device(), mapping.len()).unwrap();
        let stream = Stream::new(mapping.device()).unwrap();
        let mut batch = CopyBatch::new(SourceOrder::Stream);
        batch.push(staging.address(), mapping.address(), mapping.len());
        // SAFETY: both ranges hold the mapping's bytes; the stream drains.
        unsafe { batch.submit(&stream) }.unwrap();
        stream.synchronize().unwrap();
        // SAFETY: the copy into the buffer completed.
        let host = unsafe { staging.as_slice() };
        host[..mapping.len()].to_vec()
    }

    /// The request of device storage of `bytes` on `device`, as a put's storage states it.
    pub(crate) fn record(device: DeviceId, bytes: usize) -> StorageRecord {
        StorageRecord {
            location: Location::Device {
                gpu: device.uuid().unwrap().0,
            },
            bytes: bytes as u64,
            segment: None,
            fabric: None,
        }
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_manifest_stages_borrowed_device_regions_through_host_storage() {
        use ::storage::manifest::Span as LogicalSpan;
        use ::storage::manifest::{
            Binding, Chunk, Encoding, Epoch, Field, Logical, Manifest, Rank, Request, Segment,
            Storage, StorageLayout,
        };

        let server = serving(Gpus::Visible);
        let [device] = gpus::<1>();
        let gpu = device.uuid().unwrap().0;
        let granularity = DeviceAllocation::granularity(device).unwrap();
        let contents = pattern(granularity, 7);
        let zeros = vec![0; granularity];
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let created = publish_device_whole(
            &mut worker,
            vec![
                tensor(key(1), "source", 0, 0, Sharing::Shared),
                tensor(key(2), "staging", 1, 0, Sharing::Private),
                tensor(key(3), "destination", 2, 0, Sharing::Private),
            ],
            &[
                (record(device, granularity), &contents),
                (host(granularity as u64), &zeros),
                (record(device, granularity), &zeros),
            ],
        );
        let (source, staging, destination) =
            (created[0].device(), created[1].host(), created[2].device());
        let layout = StorageLayout {
            bytes: 256,
            fields: vec![Field {
                tensor: "cache".into(),
                source: "cache".into(),
                dtype: "uint8".into(),
                element: 1,
                offset: 0,
                shape: vec![256],
                strides: vec![1],
                encoding: Encoding::Affine,
                logical: Logical {
                    shape: vec![256],
                    dims: vec!["token".into()],
                    units: vec![1],
                    segments: vec![vec![Segment {
                        span: LogicalSpan {
                            start: 0,
                            count: 256,
                            step: 1,
                        },
                        local: 0,
                    }]],
                },
            }],
        };
        let storage = |id, storage_offset, binding| Storage {
            layout: layout.clone(),
            chunks: vec![Chunk {
                offset: 0,
                length: 256,
                key: key(id),
                storage_offset,
                binding,
            }],
        };
        let device_source = storage(1, 64, Binding::Rank);
        let host_staging = storage(
            2,
            512,
            Binding::Local {
                at: Location::Host { numa_node: None },
            },
        );
        let device_target = storage(3, 1024, Binding::Rank);
        for (from, into) in [
            (device_source, host_staging.clone()),
            (host_staging, device_target),
        ] {
            let request = Request {
                source: Epoch {
                    ranks: vec![Rank {
                        gpu: Some(gpu),
                        storages: vec![from],
                    }],
                },
                target: Epoch {
                    ranks: vec![Rank {
                        gpu: Some(gpu),
                        storages: vec![into],
                    }],
                },
                gpus: vec![gpu],
                links: head.list().unwrap().transfer.unwrap().links,
            };
            let manifest = Manifest::compute(&request).unwrap();
            let spans = manifest
                .bind(&request, &request.source)
                .spans()
                .collect::<::storage::manifest::Result<Vec<_>>>()
                .unwrap();
            let task = worker.copy(spans, Priority::Background, 1).unwrap();
            assert_eq!(end_of(&mut worker, task), (256, TaskStatus::Complete));
            assert_eq!(read(staging, 512, 256), contents[64..320]);
        }
        let received = device_bytes(destination);
        assert_eq!(received[1024..1280], contents[64..320]);
        assert!(
            received[..1024]
                .iter()
                .chain(&received[1280..])
                .all(|byte| *byte == 0)
        );
        assert_eq!(device_bytes(source), contents);
    }

    /// The context bytes the Transfer Server of the server on `socket`
    /// states on `gpu`, as its host's calibration states them.
    fn measured_context(socket: &std::path::Path, gpu: [u8; 16]) -> u64 {
        let mut operator = ::storage::Client::connect(socket, ::storage::Role::Operator).unwrap();
        operator
            .list()
            .unwrap()
            .transfer
            .and_then(|transfer| {
                transfer
                    .contexts
                    .iter()
                    .find(|context| context.gpu == gpu)
                    .map(|context| context.bytes)
            })
            .expect("the Transfer Server states its context on the GPU")
    }

    /// The Transfer Server's context as the deployment's quota of `gpu`
    /// reserves it, if it does.
    fn reserved_context(client: &mut ::storage::Client, gpu: [u8; 16]) -> Option<u64> {
        let quotas = client.usage(vec![gpu]).unwrap().quotas;
        quotas
            .iter()
            .flat_map(|quota| &quota.reservations)
            .find(|entry| entry.item == ::storage::Item::TransferContext)
            .map(|entry| entry.bytes)
    }

    /// Whether NVML lists the Transfer Server `pid` on `device`: whether it
    /// holds a context there.
    fn holds_context(nvml: &Nvml, device: DeviceId, pid: i32) -> bool {
        nvml.lists_process(device.uuid().unwrap(), pid as u32)
            .unwrap()
    }

    /// Wait, at most ten seconds, until the Transfer Server `pid` holds no
    /// context on `device`, and the quota `client` reads reserves none.
    fn await_release(nvml: &Nvml, client: &mut ::storage::Client, device: DeviceId, pid: i32) {
        let gpu = device.uuid().unwrap().0;
        let deadline = Instant::now() + Duration::from_secs(10);
        while holds_context(nvml, device, pid) || reserved_context(client, gpu).is_some() {
            assert!(
                Instant::now() < deadline,
                "the Transfer Server still holds or reserves its context on {device}: \
                 NVML lists it there: {}, the quota reserves: {:?}",
                holds_context(nvml, device, pid),
                reserved_context(client, gpu)
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// The Transfer Server holds a GPU's CUDA context only while a task
    /// needs the GPU: none once it started; while a task copies into the
    /// GPU, the context, reserved in the deployment's quota of the GPU at the
    /// bytes its calibration states; once the task ended, neither the context (NVML
    /// lists the process on the GPU no more) nor its reservation. A following
    /// task on the GPU retains it again. Explicit sessions keep it between
    /// tasks until their last owner closes or disconnects.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_gpu_releases_transfer_contexts_after_tasks_and_sessions_end() {
        let server = serving(Gpus::Visible);
        let pid = super::transfer_pid(&server.socket, None);
        let nvml = Nvml::init().unwrap();
        let [first] = gpus::<1>();
        let gpu = first.uuid().unwrap().0;
        let context = measured_context(&server.socket, gpu);
        assert!(context > 0);
        assert!(!holds_context(&nvml, first, pid));

        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
        let bytes = 1 << 30;
        let source_bytes = pattern(bytes, 17);
        let created = publish_device_whole(
            &mut worker,
            vec![
                tensor(key(1), "offloaded", 0, 0, Sharing::Shared),
                tensor(key(2), "cache", 1, 0, Sharing::Private),
            ],
            &[
                (host(bytes as u64), &source_bytes),
                (record(first, bytes), &[]),
            ],
        );
        let destination = created[1].device();
        // The Transfer Server held the GPU's context to create the device storage: it lets the
        // context go, and its reservation, once the creation ended.
        await_release(&nvml, &mut head, first, pid);
        assert_eq!(reserved_context(&mut head, gpu), None);
        // The quota states the bandwidth from host storage to the GPU the
        // Transfer Server reported.
        let quotas = head.usage(vec![gpu]).unwrap().quotas;
        assert!(!quotas.is_empty());
        assert!(
            quotas.iter().all(|quota| quota
                .host_link_bytes_per_second
                .is_some_and(|bandwidth| bandwidth > 0)),
            "{quotas:?}"
        );

        // The host link into the GPU at its floor, so that the task lasts
        // long enough to observe.
        let link = Link {
            source: LinkEnd::Host,
            destination: LinkEnd::Device { gpu },
        };
        for _ in 0..Throttle::halvings_to_floor() {
            head.throttle(vec![link.clone()], Throttle::Halve).unwrap();
        }
        let task = worker
            .copy(
                vec![span(tensor_region(1), 0, tensor_region(2), 0, bytes as u64)],
                Priority::Background,
                1,
            )
            .unwrap();
        loop {
            match super::transfer_event(&mut worker) {
                Event::TaskProgress { task: running, .. } if running == task => break,
                Event::TaskEnded { status: end, .. } => panic!("the task ended at once: {end:?}"),
                _ => {}
            }
        }
        assert_eq!(reserved_context(&mut head, gpu), Some(context));
        assert!(holds_context(&nvml, first, pid));
        assert_eq!(
            end_of(&mut worker, task),
            (bytes as u64, TaskStatus::Complete)
        );
        await_release(&nvml, &mut head, first, pid);
        assert_eq!(device_bytes(destination), source_bytes);

        // Two independent operations share the context, without creating
        // or reservation it until a task actually uses the GPU.
        let session = worker.open_session(vec![gpu]).unwrap();
        let other_session = head.open_session(vec![gpu]).unwrap();
        assert_eq!(reserved_context(&mut head, gpu), None);
        let tail: u64 = 2 << 20;
        let task = worker
            .copy(
                vec![span(tensor_region(1), 0, tensor_region(2), 0, tail)],
                Priority::Background,
                2,
            )
            .unwrap();
        assert_eq!(end_of(&mut worker, task), (tail, TaskStatus::Complete));
        assert_eq!(reserved_context(&mut head, gpu), Some(context));
        assert!(holds_context(&nvml, first, pid));
        worker.close_session(session).unwrap();
        assert_eq!(reserved_context(&mut head, gpu), Some(context));
        head.close_session(other_session).unwrap();
        await_release(&nvml, &mut head, first, pid);

        // Connection closure also retires its session, after task holds.
        worker.open_session(vec![gpu]).unwrap();
        let task = worker
            .copy(
                vec![span(tensor_region(1), 0, tensor_region(2), 0, tail)],
                Priority::Warming,
                3,
            )
            .unwrap();
        assert_eq!(end_of(&mut worker, task), (tail, TaskStatus::Complete));
        assert_eq!(reserved_context(&mut head, gpu), Some(context));
        drop(worker);
        await_release(&nvml, &mut head, first, pid);
    }

    /// A GPU whose quota has no room for the Transfer Server's
    /// context refuses the context: a task that needs the GPU fails, naming
    /// the quota, and the context is neither reserved nor retained, so the
    /// quota stays within its quota.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_quota_without_room_for_the_context_fails_the_task_that_needs_the_gpu() {
        let server = serving(Gpus::Visible);
        let pid = super::transfer_pid(&server.socket, None);
        let nvml = Nvml::init().unwrap();
        let [first] = gpus::<1>();
        let gpu = first.uuid().unwrap().0;
        let context = measured_context(&server.socket, gpu);

        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
        let granularity = DeviceAllocation::granularity(first).unwrap();
        let zeros = vec![0; granularity];
        let created = publish_device_whole(
            &mut worker,
            vec![
                tensor(key(1), "offloaded", 0, 0, Sharing::Shared),
                tensor(key(2), "cache", 1, 0, Sharing::Private),
            ],
            &[
                (host(granularity as u64), &pattern(granularity, 5)),
                (record(first, granularity), &zeros),
            ],
        );
        let destination = created[1].device();
        // The Transfer Server held the GPU's context to create the device storage: it lets the
        // context go, and its reservation, once the creation ended.
        await_release(&nvml, &mut head, first, pid);
        // The deployment's quota leaves room for half the context.
        let quota = granularity as u64 + 4096 + context / 2;
        let total = 1 << 40;
        worker
            .reserve(
                gpu,
                total,
                Some(quota),
                vec![(::storage::Item::Process, 4096)],
            )
            .unwrap();

        let task = worker
            .copy(
                vec![span(tensor_region(1), 0, tensor_region(2), 0, 4096)],
                Priority::Background,
                1,
            )
            .unwrap();
        match end_of(&mut worker, task) {
            (
                0,
                TaskStatus::Failed {
                    failure: TaskFailure::Copy,
                    message,
                },
            ) => assert!(
                message.contains("quota") && message.contains("limit"),
                "{message}"
            ),
            other => panic!("a task without room for the context ended {other:?}"),
        }
        let quotas = head.usage(vec![gpu]).unwrap().quotas;
        let stated = &quotas[0];
        assert!(
            stated
                .reservations
                .iter()
                .all(|reservation| reservation.item != ::storage::Item::TransferContext)
        );
        assert!(stated.usage() <= quota);
        assert!(!holds_context(&nvml, first, pid));
        assert_eq!(device_bytes(destination), zeros);
    }

    /// A worker that gives its device storage back finds the storage's memory free on its GPU
    /// once its release is responded, as a KV cache's give-back before a wake requires: the
    /// Transfer Server that created the storage holds a creating handle of it where the GPU makes
    /// fabric-exportable storage, and the server responds to the release only once that handle
    /// is released too. Many storages of 8 GiB in all are given back at once, as a sleeping
    /// engine gives back its cache's segments, so that a release which went on after the
    /// response is seen.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_released_storage_has_left_its_gpu_when_the_release_is_responded() {
        /// The storages given back together, each `PARTS` allocation granularities long: 8 GiB
        /// of the 2 MiB granularity of a GB200.
        const STORAGES: usize = 256;
        const PARTS: u64 = 16;

        let server = serving(Gpus::Visible);
        let nvml = Nvml::init().unwrap();
        let [first] = gpus::<1>();
        let gpu = first.uuid().unwrap().0;

        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
        let bytes = DeviceAllocation::granularity(first).unwrap() as u64 * PARTS;

        // The worker creates the storages through the server and retains them by a tensor each;
        // it maps none of them, so the server's retention and the Transfer Server's creating
        // handles alone hold their memory.
        let mut numbers = Vec::with_capacity(STORAGES);
        let mut tensors = Vec::with_capacity(STORAGES);
        for index in 0..STORAGES {
            let location = Location::Device { gpu };
            let (number, _, descriptor) = worker.allocate(location, bytes, None).unwrap();
            drop(descriptor);
            numbers.push(number);

            let mut name = [0_u8; 32];
            name[..8].copy_from_slice(&(index as u64).to_le_bytes());
            let storage = u32::try_from(index).unwrap();
            tensors.push(tensor(
                ::storage::Key(name),
                "cache",
                storage,
                0,
                Sharing::Private,
            ));
        }
        let tensors = crate::server::wholes(tensors, |_| bytes);
        worker.put(numbers, tensors).unwrap();

        let held = nvml.memory_info(first).unwrap().free;
        let released = worker.retain(Vec::new(), Vec::new()).unwrap();
        let free = nvml.memory_info(first).unwrap().free;

        assert_eq!(released, STORAGES as u64);
        // Nothing else allocates on the GPU meanwhile, so its free memory grew by at least what
        // the worker gave back.
        let given_back = bytes * STORAGES as u64;
        assert!(
            free >= held + given_back,
            "{given_back} bytes were given back, but the GPU's free memory grew by {} bytes \
             by the release's response",
            free.saturating_sub(held)
        );
    }

    /// The weights reserved on `gpu` in `head`'s quota of it: each entry's
    /// epochs and bytes, sorted.
    fn weights_on(head: &mut ::storage::Client, gpu: [u8; 16]) -> Vec<(Vec<u64>, u64)> {
        let quotas = head.usage(vec![gpu]).unwrap().quotas;
        let mut weights: Vec<(Vec<u64>, u64)> = quotas
            .iter()
            .flat_map(|quota| &quota.reservations)
            .filter(|entry| entry.item == ::storage::Item::Weights)
            .map(|entry| (entry.epochs.clone(), entry.bytes))
            .collect();
        weights.sort();
        weights
    }

    /// The weights an epoch alone retains move to host storage and back
    /// through the Transfer Server, bytes intact: the offload leaves them in
    /// host storage and the GPU's quota without them, while the weights its
    /// successor maps stay on the GPU; the restore returns them to the GPU
    /// they left and to its quota.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_epochs_own_weights_move_to_host_storage_and_back() {
        let server = serving(Gpus::Visible);
        let [first] = gpus::<1>();
        let gpu = first.uuid().unwrap().0;
        let granularity = DeviceAllocation::granularity(first).unwrap();
        let size = granularity as u64;
        let own_bytes = pattern(granularity, 7);
        let shared_bytes = pattern(granularity, 13);

        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        head.publish(vec![1]).unwrap();
        let mut previous = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let created = publish_device_whole(
            &mut previous,
            vec![
                tensor(key(1), "own", 0, 0, Sharing::Shared),
                tensor(key(2), "shared", 1, 0, Sharing::Shared),
            ],
            &[
                (record(first, granularity), &own_bytes),
                (record(first, granularity), &shared_bytes),
            ],
        );
        head.claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut successor = epoch_worker(&server.socket, scope("text", 0), 2, claim);
        successor
            .get(vec![key(2)], ::storage::Mode::Read, Vec::new())
            .unwrap();
        // The previous epoch's processes exited: the server alone holds its
        // storage.
        drop(previous);
        drop(created);
        assert_eq!(
            weights_on(&mut head, gpu),
            [(vec![1], size), (vec![1, 2], size)]
        );

        // The bytes of epoch 1's own weights wherever they lie, copied into
        // host storage of the successor's: a copy retains nothing.
        let copy = memfd(&vec![0; granularity]);
        let copy = publish_whole(
            &mut successor,
            vec![tensor(key(3), "copy", 0, 0, Sharing::Private)],
            &[(host(size), copy.as_fd())],
        )
        .unwrap()
        .remove(0);
        let mut update = 0;
        let mut own_weights = |successor: &mut ::storage::Client| {
            update += 1;
            let task = successor
                .copy(
                    vec![span(tensor_region(1), 0, tensor_region(3), 0, size)],
                    Priority::Background,
                    update,
                )
                .unwrap();
            assert_eq!(end_of(successor, task), (size, TaskStatus::Complete));
            read(&copy, 0, granularity)
        };
        let location = |head: &mut ::storage::Client| {
            let listing = head.list().unwrap();
            let listed = listing.tensors.iter().find(|listed| listed.key == key(1));
            listed.unwrap().location
        };

        assert_eq!(head.offload(1).unwrap(), (1, size));
        assert_eq!(weights_on(&mut head, gpu), [(vec![1, 2], size)]);
        assert!(matches!(location(&mut head), Location::Host { .. }));
        assert_eq!(own_weights(&mut successor), own_bytes);

        assert_eq!(head.restore(1).unwrap(), (1, size));
        assert_eq!(
            weights_on(&mut head, gpu),
            [(vec![1], size), (vec![1, 2], size)]
        );
        assert_eq!(location(&mut head), Location::Device { gpu });
        assert_eq!(own_weights(&mut successor), own_bytes);
    }

    /// Whether `transfer`'s listing names `link` with a bandwidth.
    fn lists(transfer: &::storage::protocol::TransferListing, link: &Link) -> bool {
        transfer
            .links
            .iter()
            .any(|measured| measured.link == *link && measured.bytes_per_second > 0)
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_transfer_copies_within_a_gpu_and_with_the_host() {
        let server = serving(Gpus::Visible);
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);

        let [first] = gpus::<1>();
        let granularity = DeviceAllocation::granularity(first).unwrap();
        let half = granularity / 2;
        let source_bytes = pattern(granularity, 11);
        let host_source_bytes = pattern(half, 29);
        let created = publish_device_whole(
            &mut worker,
            vec![
                tensor(key(1), "weights", 0, 0, Sharing::Shared),
                tensor(key(2), "cache", 1, 0, Sharing::Private),
                tensor(key(3), "staged", 2, 0, Sharing::Shared),
                tensor(key(4), "offloaded", 3, 0, Sharing::Private),
            ],
            &[
                (record(first, granularity), &source_bytes),
                (record(first, granularity), &vec![0; granularity]),
                (host(half as u64), &host_source_bytes),
                (host(half as u64), &vec![0; half]),
            ],
        );
        let (local, host_destination) = (created[1].device(), created[3].host());
        let spans = vec![
            // Within the GPU, host to GPU, and GPU to host.
            span(
                tensor_region(1),
                0,
                tensor_region(2),
                half as u64,
                half as u64,
            ),
            span(tensor_region(3), 0, tensor_region(2), 0, half as u64),
            span(
                tensor_region(1),
                half as u64,
                tensor_region(4),
                0,
                half as u64,
            ),
        ];
        let bytes: u64 = spans.iter().map(|span| span.bytes).sum();
        let task = worker.copy(spans, Priority::Promotion, 1).unwrap();
        assert_eq!(end_of(&mut worker, task), (bytes, TaskStatus::Complete));

        let copied = device_bytes(local);
        assert_eq!(&copied[..half], &host_source_bytes[..]);
        assert_eq!(&copied[half..], &source_bytes[..half]);
        assert_eq!(read(host_destination, 0, half), &source_bytes[half..]);

        // The listing names the GPU's calibrated links and the device storage
        // of the Transfer Server's context on each GPU.
        let transfer = head.list().unwrap().transfer.unwrap();
        let gpu = LinkEnd::Device {
            gpu: first.uuid().unwrap().0,
        };
        for (source, destination) in [
            (gpu.clone(), gpu.clone()),
            (LinkEnd::Host, gpu.clone()),
            (gpu.clone(), LinkEnd::Host),
        ] {
            let link = Link {
                source,
                destination,
            };
            assert!(lists(&transfer, &link), "{link:?} is not listed");
        }
        let shown = usize::try_from(DeviceId::count().unwrap()).unwrap();
        assert_eq!(transfer.contexts.len(), shown);
        assert!(transfer.contexts.iter().all(|context| context.bytes > 0));
    }

    #[test]
    #[ignore = "requires two CUDA devices whose copy engines address each other"]
    fn a_transfer_copies_between_gpus() {
        let server = serving(Gpus::Visible);
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);

        let [first, second] = gpus::<2>();
        let granularity = DeviceAllocation::granularity(first).unwrap();
        let source_bytes = pattern(granularity, 11);
        let created = publish_device_whole(
            &mut worker,
            vec![
                tensor(key(1), "weights", 0, 0, Sharing::Shared),
                tensor(key(5), "peer", 1, 0, Sharing::Private),
            ],
            &[
                (record(first, granularity), &source_bytes),
                (record(second, granularity), &[]),
            ],
        );
        let peer = created[1].device();
        let task = worker
            .copy(
                vec![span(
                    tensor_region(1),
                    0,
                    tensor_region(5),
                    0,
                    granularity as u64,
                )],
                Priority::Promotion,
                1,
            )
            .unwrap();
        assert_eq!(
            end_of(&mut worker, task),
            (granularity as u64, TaskStatus::Complete)
        );
        assert_eq!(device_bytes(peer), source_bytes);

        let transfer = head.list().unwrap().transfer.unwrap();
        let link = Link {
            source: LinkEnd::Device {
                gpu: first.uuid().unwrap().0,
            },
            destination: LinkEnd::Device {
                gpu: second.uuid().unwrap().0,
            },
        };
        assert!(lists(&transfer, &link), "{link:?} is not listed");
    }

    #[test]
    #[ignore = "requires two CUDA devices whose allocations export fabric handles (IMEX)"]
    fn a_fabric_region_is_copied_by_the_handle_its_creator_exported() {
        let [first, last] = gpus::<2>();
        assert_eq!(HandleType::probe(first).unwrap(), HandleType::Fabric);
        let paths = Paths {
            gpus: true,
            fabric: true,
            ..Paths::HOST
        };
        let children = transfer_child(&::storage::ServerSettings::default(), calibration(paths));
        let server = Running::with_children(Some(children));
        super::transfer_pid(&server.socket, None);
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);

        // The destination lies on a GPU other than the source's, which
        // imports the handle, as a GPU of another host of the fabric would.
        let granularity = DeviceAllocation::granularity(first).unwrap();
        let created = publish_device_whole(
            &mut worker,
            vec![tensor(key(2), "cache", 0, 0, Sharing::Private)],
            &[(record(last, granularity), &[])],
        );
        let destination = created[0].device();

        // The source is storage this process created and holds, as the
        // creating worker of another host does; it names it by the fabric
        // handle it exports, which the server never holds.
        let source_bytes = pattern(granularity, 41);
        let source = own_storage(first, &source_bytes);
        let Some(ShareableHandle::Fabric(handle)) = source.export().unwrap() else {
            panic!("the allocation exports no fabric handle");
        };
        let region = Region::Fabric {
            handle: ::storage::protocol::FabricHandle(handle),
            gpu: first.uuid().unwrap().0,
            bytes: granularity as u64,
            offset: 0,
        };
        let half = granularity as u64 / 2;
        let task = worker
            .copy(
                vec![
                    span(region.clone(), half, tensor_region(2), 0, half),
                    span(region, 0, tensor_region(2), half, half),
                ],
                Priority::Background,
                1,
            )
            .unwrap();
        assert_eq!(
            end_of(&mut worker, task),
            (granularity as u64, TaskStatus::Complete)
        );
        let copied = device_bytes(destination);
        assert_eq!(&copied[..granularity / 2], &source_bytes[granularity / 2..]);
        assert_eq!(&copied[granularity / 2..], &source_bytes[..granularity / 2]);
    }
}
