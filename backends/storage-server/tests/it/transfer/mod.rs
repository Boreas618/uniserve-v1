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
            && !transfer.bandwidths.links.is_empty()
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
    remote_region_over(endpoint, region, hlse::kv::Transport::Nixl)
}

/// `region` at the Storage Server of another host listening at `endpoint`, over `transport`.
pub(crate) fn remote_region_over(
    endpoint: &str,
    region: Region,
    transport: hlse::kv::Transport,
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

/// Once its Transfer Server reported its links, the server times one task through it, which a
/// listing states as a task's fixed cost; the task has ended.
#[test]
fn the_server_times_a_tasks_fixed_cost() {
    let server = serving(Gpus::Hidden);
    let mut operator = Client::connect(&server.socket, Role::Operator).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let cost = loop {
        let listing = operator.list().unwrap();
        if let Some(cost) = listing.transfer.and_then(|transfer| transfer.task_ns) {
            break cost;
        }
        assert!(Instant::now() < deadline, "the server timed no task");
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(cost > 0 && cost < 1_000_000_000, "{cost} ns");
    assert!(operator.list().unwrap().transfer.unwrap().tasks.is_empty());
}

/// A calibration record of an earlier format, which states no format and no end, is measured
/// again when a server's children are made from settings that name it, as `serve` makes them:
/// the record is then of the current format and was measured with the paths and method the
/// stale record states (host storage alone, two samples of one MiB). A record of the current
/// format is read as it is.
#[test]
fn a_calibration_of_an_earlier_format_is_measured_again() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("transfer.json");
    let stale = serde_json::json!({
        "method": { "sample_bytes": 1 << 20, "samples": 2 },
        "gpus": [],
        "links": [{
            "link": { "source": "host", "destination": "host" },
            "cost": { "bytes_per_second": 1000, "overhead_ns": 1 },
        }],
        "remote": [],
    });
    std::fs::write(&path, stale.to_string()).unwrap();
    assert!(Calibration::read(&path).is_err());

    let mut settings = ::storage::Settings::default();
    settings.server.transfer_calibration = Some(path.clone());
    storage_server::Children::of(
        crate::server::helper(),
        crate::server::NODE,
        &settings,
        None,
        None,
    )
    .unwrap();
    let measured = Calibration::read(&path).unwrap();
    assert_eq!(
        measured.format,
        storage_server::transfer::calibration::FORMAT
    );
    assert!(measured.gpus.is_empty() && measured.ends.is_empty());
    assert_eq!(
        (measured.method.sample_bytes, measured.method.samples),
        (1 << 20, 2)
    );
    let host = Link {
        source: LinkEnd::Host,
        destination: LinkEnd::Host,
    };
    assert_ne!(measured.link(&host).unwrap().bytes_per_second, 1000);

    // The current record stands: making the children again leaves it as it is.
    let written = std::fs::read(&path).unwrap();
    storage_server::Children::of(
        crate::server::helper(),
        crate::server::NODE,
        &settings,
        None,
        None,
    )
    .unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), written);
}

#[test]
fn a_server_remeasures_an_unreadable_pool_before_serving_transfers() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("transfer.json");
    let mut settings = ::storage::Settings::default();
    settings.server.transfer_calibration = Some(path.clone());

    // An older record uses the same format number but names the host bandwidth pool differently.
    let mut measured = calibration(Paths::HOST);
    measured.method.sample_bytes = 1 << 20;
    measured.method.samples = 2;
    let mut cached = serde_json::to_value(&measured).unwrap();
    cached["pools"] = serde_json::json!([{
        "pool": { "kind": { "kind": "grace", "numa_node": 0 }, "links": [] },
        "bytes_per_second": 1000
    }]);
    std::fs::write(&path, cached.to_string()).unwrap();

    let children = storage_server::Children::of(
        crate::server::helper(),
        crate::server::NODE,
        &settings,
        None,
        None,
    )
    .unwrap();
    let server = Running::with_children(Some(children));
    transfer_pid(&server.socket, None);
    let recorded = Calibration::read(&path).unwrap();
    assert_eq!(recorded.method.samples, measured.method.samples);
    assert_eq!(recorded.method.sample_bytes, measured.method.sample_bytes);
    assert!(recorded.pools.is_empty());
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
            .bandwidths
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
    let measured = transfer
        .bandwidths
        .links
        .iter()
        .find(|measured| measured.link == host);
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
            host_reserve_gib: Some(u64::MAX),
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
        reserved(&quota_of(&mut head), ::storage::StorageTag::Weights, &[1]),
        bytes
    );
}

pub(crate) mod device;

/// One request derives tensors on two GPUs of the host, as a host's ranks' weights are derived
/// in one task: each tensor lies on its GPU once every copy landed, holding the bytes its spans
/// copied, and counts on that GPU's quota alone. A request one GPU's quota refuses for one of its
/// tensors publishes neither, and leaves no storage on either GPU.
#[test]
fn a_derivation_across_gpus_publishes_every_tensor_on_its_gpu_or_none() {
    use crate::server::{GPU, device, epoch_worker, publish_whole};

    const OTHER: [u8; 16] = [0x5b; 16];
    let (near, far) = (
        ::storage::Location::Device { gpu: GPU },
        ::storage::Location::Device { gpu: OTHER },
    );
    let usage = |client: &mut Client, gpu: [u8; 16]| {
        client
            .usage(vec![gpu])
            .unwrap()
            .quotas
            .first()
            .map_or(0, ::storage::Quota::usage)
    };

    let server = crate::server::with_stand_in_gpus(&[GPU, OTHER]);
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let contents: Vec<u8> = (0..200_u8).collect();
    let source = memfd(&contents);
    publish_whole(
        &mut worker,
        vec![tensor(key(1), "source", 0, 0, Sharing::Shared)],
        &[(device(200, None), source.as_fd())],
    )
    .unwrap();
    let before = usage(&mut head, GPU);

    // The source's first half to a tensor beside it, its second half to a tensor on the other
    // GPU, in the round after.
    let derived = |byte: u8| {
        let mut derived = tensor(key(byte), "derived", 0, 0, Sharing::Shared);
        derived.bytes = 100;
        derived
    };
    let source_region = Region::Tensor {
        key: key(1),
        at: Some(near),
    };
    let into = |byte: u8, at| Region::Tensor {
        key: key(byte),
        at: Some(at),
    };
    let spans = vec![
        span(source_region.clone(), 0, into(9, near), 0, 100),
        span(source_region.clone(), 100, into(10, far), 0, 100),
    ];
    let bytes = worker
        .derive(
            vec![(near, derived(9)), (far, derived(10))],
            spans,
            ::storage::protocol::Rounds(vec![1]),
        )
        .unwrap();
    assert_eq!(bytes, 200);
    for (byte, at, half) in [(9, near, &contents[..100]), (10, far, &contents[100..])] {
        let (found, descriptors) = worker
            .get(vec![key(byte)], ::storage::Mode::Read, vec![at])
            .unwrap();
        let [held] = &found.tensors[..] else {
            panic!("one copy of {byte} at {at:?}: {found:?}")
        };
        assert_eq!(found.storages[held.storage as usize].location, at);
        let bytes = crate::server::contents(descriptors.into_iter().next().unwrap());
        assert_eq!(&bytes[..100], half);
    }
    assert_eq!(usage(&mut head, GPU), before + 100);
    assert_eq!(usage(&mut head, OTHER), 100);

    // The other GPU's quota leaves room for neither tensor of the next request.
    worker.reserve(OTHER, 1000, Some(150), Vec::new()).unwrap();
    let refused = worker.derive(
        vec![(near, derived(11)), (far, derived(12))],
        vec![
            span(source_region.clone(), 0, into(11, near), 0, 100),
            span(source_region, 100, into(12, far), 0, 100),
        ],
        ::storage::protocol::Rounds::default(),
    );
    assert_eq!(server_error(refused), ErrorKind::Quota);
    for (byte, at) in [(11, near), (12, far)] {
        let (found, _) = worker
            .get(vec![key(byte)], ::storage::Mode::Read, vec![at])
            .unwrap();
        assert!(found.tensors.is_empty(), "{found:?}");
    }
    assert_eq!(usage(&mut head, GPU), before + 100);
    assert_eq!(usage(&mut head, OTHER), 100);
}
