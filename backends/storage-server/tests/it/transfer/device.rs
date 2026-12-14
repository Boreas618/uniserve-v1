//! GPU tests: device storage the test process allocates and retains at the
//! server, as a worker does.

use std::os::fd::AsFd;
use std::time::{Duration, Instant};

use ::storage::protocol::{
    ErrorKind, Event, Link, LinkEnd, Location, Priority, Region, Rounds, StorageRecord, TaskStatus,
    Throttle,
};
use ::storage::{Claimant, Sharing};
use platform::{
    Background, DeviceAllocation, DeviceId, HandleType, Nvml, PeerMapping, Protection,
    ShareableHandle, Stream,
};

use super::{Gpus, Paths, calibration, end_of, pattern, read, serving, span, tensor_region};
use crate::server::{
    Running, epoch_worker, head, host, key, memfd, publish_whole, scope, tensor, transfer_child,
    worker,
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
    background: &Background,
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
        background,
        device_of(gpu),
        &descriptors[tensor.storage as usize],
        usize::try_from(storage.bytes).unwrap(),
        &devices,
        Protection::ReadWrite,
    )
    .unwrap();
    let bytes = device_bytes(background, &mapping);
    let start = usize::try_from(tensor.offset).unwrap();
    let end = start + usize::try_from(tensor.bytes).unwrap();
    (bytes[start..end].to_vec(), tensor.access)
}

/// A worker derives a read-only tensor on one GPU from strided rows of a read-only tensor
/// its epoch retains on another (the same GPU on a host with one): the tensor lies in
/// storage of its own once every copy landed, holds the rows, and maps read-only like any
/// published tensor. Two tensors derived in one request, one per round, each hold their rows.
/// The key with a copy there already, and a source the worker's epoch does not retain, are
/// refused, and a request with such a key publishes none of its tensors.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_derived_tensor_holds_its_rows_once_its_copies_landed() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = serving(Gpus::Visible);
        let [first] = gpus::<1>();
        let last = DeviceId(DeviceId::count().unwrap() - 1);
        let granularity = DeviceAllocation::granularity(background, first).unwrap();
        let contents = pattern(granularity, 3);
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let _source = publish_device_whole(
            background,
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
            .derive(
                vec![(target, derived.clone())],
                spans.clone(),
                Rounds::default(),
            )
            .unwrap();
        assert!(bytes >= derived.bytes, "{bytes}");
        let (held, access) = mapped(background, &mut worker, key(9), target);
        assert_eq!(access, Sharing::Shared);
        assert_eq!(held, [&contents[..256], &contents[1024..1280]].concat());

        // Two more tensors of the same rows, the second's copy in the round after the first's.
        let renamed = |number: u8| {
            let mut tensor = derived.clone();
            tensor.key = key(number);
            let mut spans = spans.clone();
            spans[0].destination = Region::Tensor {
                key: key(number),
                at: Some(target),
            };
            (tensor, spans)
        };
        let ((first, mut both), (second, later)) = (renamed(10), renamed(11));
        both.extend(later);
        let bytes = worker
            .derive(
                vec![(target, first), (target, second)],
                both,
                Rounds(vec![1]),
            )
            .unwrap();
        assert!(bytes >= 2 * derived.bytes, "{bytes}");
        for number in [10, 11] {
            let (held, _) = mapped(background, &mut worker, key(number), target);
            assert_eq!(held, [&contents[..256], &contents[1024..1280]].concat());
        }

        // A request beside a key with a copy there already publishes neither tensor.
        let (fresh, mut fresh_spans) = renamed(12);
        fresh_spans.extend(spans.clone());
        assert!(
            worker
                .derive(
                    vec![(target, fresh), (target, derived.clone())],
                    fresh_spans,
                    Rounds::default()
                )
                .is_err()
        );
        let (found, _) = worker
            .get(vec![key(12)], ::storage::Mode::Read, vec![target])
            .unwrap();
        assert!(found.tensors.is_empty(), "{found:?}");

        // The key has a copy at the location now.
        match worker.derive(vec![(target, derived.clone())], spans, Rounds::default()) {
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
        match worker.derive(vec![(target, elsewhere)], unretained, Rounds::default()) {
            Err(::storage::Error::Server {
                kind: ErrorKind::Invalid,
                message,
            }) => {
                assert!(message.contains("source"), "{message}")
            }
            other => panic!("a derivation from an unretained source was not refused: {other:?}"),
        }
    });
}

/// A server whose settings name no transfer calibration and that keeps no record of the host
/// measures the host when it starts and copies within each of its GPUs by it: a worker derives
/// a tensor on the GPU its source lies on.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_server_without_a_calibration_derives_within_a_gpu() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let settings = ::storage::Settings::default();
        assert_eq!(settings.server.transfer_calibration, None);
        let server = Running::with_children(Some(
            storage_server::Children::of(
                crate::server::helper(),
                crate::server::NODE,
                &settings,
                None,
                None,
            )
            .unwrap(),
        ));
        let [gpu] = gpus::<1>();
        let granularity = DeviceAllocation::granularity(background, gpu).unwrap();
        let contents = pattern(granularity, 11);
        let mut head = head(&server.socket);
        // Its Transfer Server, the allocator of its device storage, connects and lists the GPU's
        // link to itself.
        let uuid = gpu.uuid().unwrap().0;
        let deadline = Instant::now() + Duration::from_secs(60);
        while !head.list().unwrap().transfer.is_some_and(|transfer| {
            transfer.bandwidths.links.iter().any(|listed| {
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
            background,
            &mut worker,
            vec![tensor(key(1), "source", 0, 0, Sharing::Shared)],
            &[(record(gpu, granularity), &contents)],
        );
        let here = Location::Device {
            gpu: gpu.uuid().unwrap().0,
        };
        let (derived, spans) = derivation(here, here);
        worker
            .derive(vec![(here, derived)], spans, Rounds::default())
            .unwrap();
        let (held, _) = mapped(background, &mut worker, key(9), here);
        assert_eq!(held, [&contents[..256], &contents[1024..1280]].concat());
    });
}

/// A server whose settings name no calibration uses the host's own record, recorded when its
/// paths are quiet: a context another process holds on the GPU does no work there, so it keeps
/// nothing from being written, and the Transfer Server copies by the record, which its listing
/// states. The start after reads the record as it is.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_server_naming_no_calibration_records_the_host_beside_an_idle_context() {
    use storage_server::transfer::Calibration;
    use storage_server::transfer::calibration::{FORMAT, quiet};

    let directory = tempfile::tempdir().unwrap();
    let record = directory.path().join("hlse/transfer-calibration.json");
    let settings = ::storage::Settings::default();
    assert_eq!(settings.server.transfer_calibration, None);
    let [device] = gpus::<1>();
    let uuid = device.uuid().unwrap();
    let gpu = LinkEnd::Device { gpu: uuid.0 };
    let children = |record: &std::path::Path| {
        storage_server::Children::of(
            crate::server::helper(),
            crate::server::NODE,
            &settings,
            Some(record),
            None,
        )
        .unwrap()
    };

    // This process holds a context on the GPU and runs nothing there.
    let held = platform::PrimaryContext::retain(device).unwrap();
    // `quiet::Window` for `Side::Before` counts the first NVML utilization sample taken after it
    // opens, whose lookback period (up to `SAMPLE_PERIOD_LIMIT`) can still cover a preceding GPU
    // test in the same suite. Wait until NVML reports a fresh post-retain sample at 0% so the
    // test's idle-GPU precondition holds before `children` measures the host.
    let nvml = platform::Nvml::init().unwrap();
    let quiet_since = std::time::SystemTime::now();
    let quiet_deadline = Instant::now() + quiet::SAMPLE_PERIOD_LIMIT * 4;
    while Instant::now() < quiet_deadline {
        let samples = nvml.utilization_samples(uuid, quiet_since).unwrap();
        if samples.len() >= 2 && samples.last().is_some_and(|sample| sample.percent == 0) {
            break;
        }
        std::thread::sleep(quiet::WINDOW / 10);
    }
    drop(nvml);
    let measuring = children(&record);
    let measured = Calibration::read(&record).unwrap();
    assert_eq!(measured.format, FORMAT);
    let server = Running::with_children(Some(measuring));
    let mut operator =
        ::storage::Client::connect(&server.socket, ::storage::Role::Operator).unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    let transfer = loop {
        if let Some(transfer) = operator.list().unwrap().transfer
            && !transfer.bandwidths.links.is_empty()
        {
            break transfer;
        }
        assert!(
            Instant::now() < deadline,
            "no Transfer Server stated its links"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    for (source, destination) in [(&gpu, &gpu), (&LinkEnd::Host, &gpu), (&gpu, &LinkEnd::Host)] {
        let link = ::storage::protocol::Link {
            source: source.clone(),
            destination: destination.clone(),
        };
        let stated = transfer
            .bandwidths
            .links
            .iter()
            .find(|listed| listed.link == link)
            .map(|listed| listed.bytes_per_second);
        assert_eq!(
            stated,
            measured.link(&link).map(|cost| cost.bytes_per_second)
        );
    }
    drop(server);
    drop(held);

    // The start after reads the record as it is.
    let written = std::fs::read(&record).unwrap();
    children(&record);
    assert_eq!(std::fs::read(&record).unwrap(), written);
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
    background: &Background,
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
                    background,
                    device,
                    &descriptor,
                    bytes,
                    &devices,
                    Protection::ReadWrite,
                )
                .unwrap();
                upload(background, &mapping, contents);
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
    background: &Background,
    client: &mut ::storage::Client,
    tensors: Vec<::storage::TensorRecord>,
    storages: &[(StorageRecord, &[u8])],
) -> Vec<Created> {
    let tensors = crate::server::wholes(tensors, |storage| storages[storage].0.bytes);
    publish_device(background, client, tensors, storages)
}

/// Writes `contents` at the start of `mapping`.
pub(crate) fn upload(background: &Background, mapping: &PeerMapping, contents: &[u8]) {
    if contents.is_empty() {
        return;
    }
    let stream = Stream::with_least_priority(mapping.device()).unwrap();
    // SAFETY: the mapping holds `contents.len()` bytes and outlives the wait below.
    let to = unsafe { lease_of(mapping, contents.len()) };
    platform::copy_from_host(background, &to, contents, &stream)
        .unwrap()
        .wait()
        .unwrap();
}

/// A lease of the first `bytes` of `owner`'s memory, as the owner states its range, of a lender
/// that keeps nothing.
///
/// # Safety
///
/// The caller keeps `owner` alive until the copies over the lease completed.
unsafe fn lease_of<'a, O: ?Sized>(owner: &'a O, bytes: usize) -> platform::Lease
where
    platform::DeviceRange: From<&'a O>,
{
    let range = platform::DeviceRange::from(owner).slice(0, bytes).unwrap();
    // SAFETY: forwarded from the caller.
    unsafe { platform::Lease::new(std::sync::Arc::new(()), range) }
}

/// A device allocation this process creates and holds, of `contents.len()` bytes on
/// `device`, holding `contents`: storage of another host's worker, which no server holds.
pub(crate) fn own_storage(
    background: &Background,
    device: DeviceId,
    contents: &[u8],
) -> DeviceAllocation {
    let devices: Vec<DeviceId> = (0..DeviceId::count().unwrap()).map(DeviceId).collect();
    let allocation =
        DeviceAllocation::retainable(background, device, contents.len(), &devices).unwrap();
    let stream = Stream::with_least_priority(device).unwrap();
    // SAFETY: the allocation holds `contents.len()` bytes and outlives the wait below.
    let to = unsafe { lease_of(&allocation, contents.len()) };
    platform::copy_from_host(background, &to, contents, &stream)
        .unwrap()
        .wait()
        .unwrap();
    allocation
}

/// The bytes of the device storage `mapping` maps.
pub(crate) fn device_bytes(background: &Background, mapping: &PeerMapping) -> Vec<u8> {
    let stream = Stream::with_least_priority(mapping.device()).unwrap();
    // SAFETY: the mapping holds its bytes for the call, which returns once the copy ended.
    let from = unsafe { lease_of(mapping, mapping.len()) };
    let mut bytes = vec![0_u8; mapping.len()];
    platform::copy_to_host(background, &mut bytes, &from, &stream).unwrap();
    bytes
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
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_manifest_stages_borrowed_device_regions_through_host_storage() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use ::storage::manifest::IndexRange as LogicalSpan;
        use ::storage::manifest::{
            Binding, Chunk, Encoding, Epoch, Field, Logical, Manifest, Rank, Request, Segment,
            Storage, StorageLayout,
        };

        let server = serving(Gpus::Visible);
        let [device] = gpus::<1>();
        let gpu = device.uuid().unwrap().0;
        let granularity = DeviceAllocation::granularity(background, device).unwrap();
        let contents = pattern(granularity, 7);
        let zeros = vec![0; granularity];
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let created = publish_device_whole(
            background,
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
            let transfer = head.list().unwrap().transfer.unwrap();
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
                bandwidths: ::storage::protocol::Bandwidths {
                    links: transfer.bandwidths.links.clone(),
                    ends: transfer.bandwidths.ends.clone(),
                    ..::storage::protocol::Bandwidths::default()
                },
                task_ns: transfer.task_ns.unwrap_or(0),
            };
            let manifest = Manifest::compute(&request).unwrap();
            let spans = manifest
                .bind(&request, &request.source)
                .spans()
                .map(|spanned| spanned.map(|(_, span)| span))
                .collect::<::storage::manifest::Result<Vec<_>>>()
                .unwrap();
            let task = worker.copy(spans, Priority::Background, 1).unwrap();
            assert_eq!(end_of(&mut worker, task), (256, TaskStatus::Complete));
            assert_eq!(read(staging, 512, 256), contents[64..320]);
        }
        let received = device_bytes(background, destination);
        assert_eq!(received[1024..1280], contents[64..320]);
        assert!(
            received[..1024]
                .iter()
                .chain(&received[1280..])
                .all(|byte| *byte == 0)
        );
        assert_eq!(device_bytes(background, source), contents);
    });
}

/// A redistribution over four GPUs through the Transfer Server, by a manifest computed from
/// the links and ends the server's calibration states: a matrix of 16 GiB whole on GPU 0
/// becomes four row quarters, one on each GPU (GPU 0's egress carries three quarters), and
/// the same matrix as halves held twice over (GPUs 0 and 2 the first, GPUs 1 and 3 the
/// second) becomes the same quarters (GPUs 1 and 2 each receive a quarter from two sources).
/// Each completes; its measured time is reported beside the manifest's makespan, after one
/// unmeasured run, with sessions holding the GPUs' contexts throughout, beside the fixed
/// cost of one task (a 4 KiB copy from its submission to its reported end).
#[test]
#[ignore = "[hw:gpu4] requires four CUDA devices"]
fn a_four_gpu_redistribution_runs_against_its_planned_makespan() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use ::storage::manifest::IndexRange as LogicalSpan;
        use ::storage::manifest::{
            Binding, Chunk, Encoding, Epoch, Field, Logical, Manifest, Rank, Request, Segment,
            Storage, StorageLayout,
        };

        // Rows of one MiB: the manifest cuts blocks at rows.
        const COLUMNS: u64 = 1 << 20;
        const ROWS: u64 = 16 << 10;
        let server = serving(Gpus::Visible);
        let devices = gpus::<4>();
        let uuids: Vec<[u8; 16]> = devices
            .iter()
            .map(|device| device.uuid().unwrap().0)
            .collect();
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        // The server times a task's fixed cost once its Transfer Server reported its links.
        let deadline = Instant::now() + Duration::from_secs(10);
        let transfer = loop {
            let transfer = head.list().unwrap().transfer.unwrap();
            if transfer.task_ns.is_some() {
                break transfer;
            }
            assert!(Instant::now() < deadline, "the server timed no task");
            std::thread::sleep(Duration::from_millis(10));
        };
        eprintln!(
            "the server timed a task's fixed cost: {:.3} ms",
            transfer.task_ns.unwrap() as f64 / 1e6
        );
        for uuid in &uuids {
            let end = LinkEnd::Device { gpu: *uuid };
            let stated = transfer
                .bandwidths
                .ends
                .iter()
                .find(|measured| measured.end == end);
            eprintln!("calibrated end {}: {stated:?}", platform::DeviceUuid(*uuid));
            assert!(stated.is_some(), "the calibration states each GPU's ends");
        }

        // A storage of rows `first..first + count` of the matrix, retained under `key`: the
        // sources read-only, the targets written.
        let rows = |key: ::storage::Key, first: u64, count: u64| Storage {
            layout: StorageLayout {
                bytes: count * COLUMNS,
                fields: vec![Field {
                    tensor: "w".into(),
                    source: "model".into(),
                    dtype: "uint8".into(),
                    element: 1,
                    offset: 0,
                    shape: vec![count, COLUMNS],
                    strides: vec![COLUMNS, 1],
                    encoding: Encoding::Affine,
                    logical: Logical {
                        shape: vec![ROWS, COLUMNS],
                        dims: vec!["row".into(), "column".into()],
                        units: vec![1, 0],
                        segments: vec![
                            vec![Segment {
                                span: LogicalSpan::range(first, count),
                                local: 0,
                            }],
                            vec![Segment {
                                span: LogicalSpan::range(0, COLUMNS),
                                local: 0,
                            }],
                        ],
                    },
                }],
            },
            chunks: vec![Chunk {
                offset: 0,
                length: count * COLUMNS,
                key,
                storage_offset: 0,
                binding: Binding::Rank,
            }],
        };
        let quarter = ROWS / 4;
        let mut next_key = 10_u8;
        let mut retain = |worker: &mut ::storage::Client,
                          device: usize,
                          first: u64,
                          count: u64,
                          access: Sharing| {
            next_key += 1;
            let id = key(next_key);
            publish_device_whole(
                background,
                worker,
                vec![tensor(id, &format!("w{next_key}"), 0, 0, access)],
                &[(record(devices[device], (count * COLUMNS) as usize), &[])],
            );
            (Some(uuids[device]), vec![rows(id, first, count)])
        };
        let session = worker.open_session(uuids.clone()).unwrap();
        let fan_out = vec![retain(&mut worker, 0, 0, ROWS, Sharing::Shared)];
        let replicas = vec![
            retain(&mut worker, 0, 0, ROWS / 2, Sharing::Shared),
            retain(&mut worker, 1, ROWS / 2, ROWS / 2, Sharing::Shared),
            retain(&mut worker, 2, 0, ROWS / 2, Sharing::Shared),
            retain(&mut worker, 3, ROWS / 2, ROWS / 2, Sharing::Shared),
        ];
        let targets: Vec<(Option<[u8; 16]>, Vec<Storage>)> = (0..4)
            .map(|index| {
                retain(
                    &mut worker,
                    index,
                    index as u64 * quarter,
                    quarter,
                    Sharing::Private,
                )
            })
            .collect();
        let epoch = |ranks: Vec<(Option<[u8; 16]>, Vec<Storage>)>| Epoch {
            ranks: ranks
                .into_iter()
                .map(|(gpu, storages)| Rank { gpu, storages })
                .collect(),
        };

        // The fixed cost of one task, from its submission to the end the server reports: a
        // task of one 4 KiB span from GPU 0 into GPU 1, whose copy itself takes nanoseconds.
        let tiny = ::storage::protocol::Span {
            source: Region::Tensor {
                key: fan_out[0].1[0].chunks[0].key,
                at: Some(Location::Device { gpu: uuids[0] }),
            },
            source_offset: 0,
            destination: Region::Tensor {
                key: targets[1].1[0].chunks[0].key,
                at: Some(Location::Device { gpu: uuids[1] }),
            },
            destination_offset: 0,
            bytes: 4096,
            rows: 1,
            source_pitch: 0,
            destination_pitch: 0,
        };
        let mut fixed = Vec::new();
        for run in 0..21 {
            let started = Instant::now();
            let task = worker
                .copy(vec![tiny.clone()], Priority::Background, 1)
                .unwrap();
            assert_eq!(end_of(&mut worker, task), (4096, TaskStatus::Complete));
            if run > 0 {
                fixed.push(started.elapsed().as_secs_f64() * 1e3);
            }
        }
        fixed.sort_by(f64::total_cmp);
        eprintln!(
            "one task's fixed cost: least {:.3} ms, median {:.3} ms, most {:.3} ms",
            fixed[0],
            fixed[fixed.len() / 2],
            fixed[fixed.len() - 1]
        );

        // A task's time against its bytes, through the Transfer Server: one link (GPU 0 into
        // GPU 1), and two disjoint links in one task (GPU 0 into GPU 1, GPU 2 into GPU 3, each
        // moving the size), so that a fixed cost per task shows as the line's intercept and a
        // fixed cost per link as the two-link task's excess over the one-link task's.
        let span =
            |from: usize, key: ::storage::Key, into: usize, bytes: u64| ::storage::protocol::Span {
                source: Region::Tensor {
                    key,
                    at: Some(Location::Device { gpu: uuids[from] }),
                },
                source_offset: 0,
                destination: Region::Tensor {
                    key: targets[into].1[0].chunks[0].key,
                    at: Some(Location::Device { gpu: uuids[into] }),
                },
                destination_offset: 0,
                bytes,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            };
        let (on_zero, on_two) = (
            fan_out[0].1[0].chunks[0].key,
            replicas[2].1[0].chunks[0].key,
        );
        for mib in [16_u64, 64, 256, 1024, 4096] {
            let bytes = mib << 20;
            for (links, spans) in [
                (1, vec![span(0, on_zero, 1, bytes)]),
                (
                    2,
                    vec![span(0, on_zero, 1, bytes), span(2, on_two, 3, bytes)],
                ),
            ] {
                let mut least = f64::INFINITY;
                for _ in 0..5 {
                    let started = Instant::now();
                    let task = worker.copy(spans.clone(), Priority::Background, 1).unwrap();
                    assert_eq!(
                        end_of(&mut worker, task),
                        (bytes * links, TaskStatus::Complete)
                    );
                    least = least.min(started.elapsed().as_secs_f64());
                }
                eprintln!(
                    "sweep: {links} link(s), {mib} MiB each: {:.3} ms",
                    least * 1e3
                );
            }
        }

        for (name, source) in [
            ("fan-out from GPU 0", fan_out),
            ("two replicas of halves", replicas),
        ] {
            let request = Request {
                source: epoch(source),
                target: epoch(targets.clone()),
                gpus: uuids.clone(),
                bandwidths: ::storage::protocol::Bandwidths {
                    links: transfer.bandwidths.links.clone(),
                    ends: transfer.bandwidths.ends.clone(),
                    ..::storage::protocol::Bandwidths::default()
                },
                task_ns: transfer.task_ns.unwrap_or(0),
            };
            let manifest = Manifest::compute(&request).unwrap();
            assert!(manifest.missing.is_empty());
            let spans = manifest
                .bind(&request, &request.source)
                .spans()
                .map(|spanned| spanned.map(|(_, span)| span))
                .collect::<::storage::manifest::Result<Vec<_>>>()
                .unwrap();
            let bytes = manifest.copied_bytes();
            for load in &manifest.links {
                eprintln!(
                    "{name}: link {:?} -> {:?}: {} bytes, {:.3} ms at its bandwidth",
                    load.source,
                    load.target,
                    load.bytes,
                    load.seconds * 1e3
                );
            }
            let mut measured = Vec::new();
            for run in 0..4 {
                let started = Instant::now();
                let task = worker.copy(spans.clone(), Priority::Background, 1).unwrap();
                assert_eq!(end_of(&mut worker, task), (bytes, TaskStatus::Complete));
                // The first run is unmeasured.
                if run > 0 {
                    measured.push(started.elapsed().as_secs_f64());
                }
            }
            eprintln!(
                "{name}: {} spans, {bytes} bytes, planned makespan {:.3} ms, measured {:?} ms",
                spans.len(),
                manifest.makespan * 1e3,
                measured
                    .iter()
                    .map(|seconds| seconds * 1e3)
                    .collect::<Vec<_>>()
            );
            // Each link's spans alone, so that a run slower than its plan shows whether a link
            // falls short of its calibrated rate by itself or only beside the others.
            let gpu_of = |region: &Region| match region {
                Region::Tensor {
                    at: Some(Location::Device { gpu }),
                    ..
                } => *gpu,
                other => panic!("a span names device storage, not {other:?}"),
            };
            let mut by_link: std::collections::BTreeMap<([u8; 16], [u8; 16]), Vec<_>> =
                std::collections::BTreeMap::new();
            for span in &spans {
                by_link
                    .entry((gpu_of(&span.source), gpu_of(&span.destination)))
                    .or_default()
                    .push(span.clone());
            }
            for ((from, into), alone) in by_link {
                let bytes: u64 = alone.iter().map(::storage::protocol::Span::copied).sum();
                let mut least = f64::INFINITY;
                for _ in 0..3 {
                    let started = Instant::now();
                    let task = worker.copy(alone.clone(), Priority::Background, 1).unwrap();
                    assert_eq!(end_of(&mut worker, task), (bytes, TaskStatus::Complete));
                    least = least.min(started.elapsed().as_secs_f64());
                }
                let rate = transfer
                    .bandwidths
                    .links
                    .iter()
                    .find(|measured| {
                        measured.link.source == LinkEnd::Device { gpu: from }
                            && measured.link.destination == LinkEnd::Device { gpu: into }
                    })
                    .map_or(0, |measured| measured.bytes_per_second);
                eprintln!(
                    "{name}: alone {} -> {}: {bytes} bytes in {:.3} ms, {:.3} ms at its bandwidth",
                    platform::DeviceUuid(from),
                    platform::DeviceUuid(into),
                    least * 1e3,
                    bytes as f64 / rate as f64 * 1e3
                );
            }
        }
        worker.close_session(session).unwrap();
    });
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
        .find(|entry| entry.tag == ::storage::StorageTag::TransferContext)
        .map(|entry| entry.bytes)
}

/// Whether NVML lists the Transfer Server `pid` on `device`: whether it
/// holds a context there.
fn holds_context(nvml: &Nvml, device: DeviceId, pid: i32) -> bool {
    nvml.lists_process(device.uuid().unwrap(), pid as u32)
        .unwrap()
}

/// Wait, at most ten seconds, until the Transfer Server `pid` holds its
/// context on `device` and the quota `client` reads settles a non-zero
/// `StorageTag::TransferContext` reservation, returning the settled bytes.
fn await_context(nvml: &Nvml, client: &mut ::storage::Client, device: DeviceId, pid: i32) -> u64 {
    let gpu = device.uuid().unwrap().0;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if holds_context(nvml, device, pid)
            && let Some(bytes) = reserved_context(client, gpu)
            && bytes > 0
        {
            return bytes;
        }
        assert!(
            Instant::now() < deadline,
            "the Transfer Server does not hold and reserve its context on {device}: \
             NVML lists it there: {}, the quota reserves: {:?}",
            holds_context(nvml, device, pid),
            reserved_context(client, gpu)
        );
        std::thread::sleep(Duration::from_millis(10));
    }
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

/// The Transfer Server keeps a GPU's CUDA context resident while live device resources or
/// explicit sessions exist on that GPU (avoiding per-RPC teardown/re-retain thrashing), and
/// releases it immediately once all resources and sessions on the GPU end.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_gpu_releases_transfer_contexts_after_tasks_and_sessions_end() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = serving(Gpus::Visible);
        let pid = super::transfer_pid(&server.socket, None);
        let nvml = Nvml::init().unwrap();
        let [first] = gpus::<1>();
        let gpu = first.uuid().unwrap().0;
        assert!(measured_context(&server.socket, gpu) > 0);
        assert!(!holds_context(&nvml, first, pid));

        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);
        let bytes = 1 << 30;
        let source_bytes = pattern(bytes, 17);
        let created = publish_device_whole(
            background,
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
        let copy_context = reserved_context(&mut head, gpu)
            .expect("TransferContext reservation must be settled while copy runs");
        assert!(copy_context > 0);
        assert!(holds_context(&nvml, first, pid));
        assert_eq!(
            end_of(&mut worker, task),
            (bytes as u64, TaskStatus::Complete)
        );
        // Live given allocation on `first` keeps the Transfer Server context warm across sequential
        // copies without tearing down and re-retaining between tasks.
        assert_eq!(reserved_context(&mut head, gpu), Some(copy_context));
        assert!(holds_context(&nvml, first, pid));
        assert_eq!(device_bytes(background, destination), source_bytes);

        // An operation's session also keeps the context resident alongside live allocations.
        let session = worker.open_session(vec![gpu]).unwrap();
        let other_session = head.open_session(vec![gpu]).unwrap();
        let session_context = await_context(&nvml, &mut head, first, pid);
        let tail: u64 = 2 << 20;
        let task = worker
            .copy(
                vec![span(tensor_region(1), 0, tensor_region(2), 0, tail)],
                Priority::Background,
                2,
            )
            .unwrap();
        assert_eq!(end_of(&mut worker, task), (tail, TaskStatus::Complete));
        assert_eq!(reserved_context(&mut head, gpu), Some(session_context));
        assert!(holds_context(&nvml, first, pid));
        worker.close_session(session).unwrap();
        assert_eq!(reserved_context(&mut head, gpu), Some(session_context));
        head.close_session(other_session).unwrap();

        // Closing the worker and releasing the last deployment storage drops all resource ownership
        // on `first`, immediately releasing the Transfer Server's context and settling its quota to 0.
        drop(created);
        drop(worker);
        head.unclaim(0, vec![scope("text", 0)]).unwrap();
        await_release(&nvml, &mut head, first, pid);
        assert_eq!(reserved_context(&mut head, gpu), None);
    });
}

/// When the Transfer Server retains a GPU's CUDA context inside a measurement window
/// (`WindowBegin` / `WindowEnd`) and a deployment's quota has less headroom than the
/// driver-measured context size, `WindowEnd` settles the observed context unconditionally:
/// `DeviceStorage` books the available quota headroom, `ReclaimQueue` records the exact
/// residual `overrun` and sends `Event::Reclaim` to the deployment's engine head while
/// reported quota usage includes the physical overrun (`quota + overrun`) so the ledger
/// matches NVML, the copy proceeds, and closing the session releases the context, clears the
/// overrun, drops usage back within `quota`, and delivers `Event::LiftReclaim`.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_quota_without_room_for_the_context_records_an_overrun_and_reclaims_until_released() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = serving(Gpus::Visible);
        let pid = super::transfer_pid(&server.socket, None);
        let nvml = Nvml::init().unwrap();
        let [first] = gpus::<1>();
        let gpu = first.uuid().unwrap().0;
        let context = measured_context(&server.socket, gpu);
        assert!(context > 0);

        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut engine_head = ::storage::Client::connect(
            &server.socket,
            ::storage::Role::Head {
                deployment: "model".to_owned(),
                epoch: 1,
                generation: 1,
                claim: Some(claim),
            },
        )
        .unwrap();
        let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let granularity = DeviceAllocation::granularity(background, first).unwrap();
        let source_bytes = pattern(granularity, 5);
        let zeros = vec![0; granularity];
        let created = publish_device_whole(
            background,
            &mut worker,
            vec![
                tensor(key(1), "offloaded", 0, 0, Sharing::Shared),
                tensor(key(2), "cache", 1, 0, Sharing::Private),
            ],
            &[
                (host(granularity as u64), &source_bytes),
                (record(first, granularity), &zeros),
            ],
        );
        let destination = created[1].device();
        // The deployment's quota leaves room for only half the calibrated context size. If the
        // Transfer Server still holds a resident context from fabric-backed storage creation, the
        // tight quota reservation triggers explicit pressure release so `worker.reserve` succeeds.
        let headroom = context / 2;
        let quota = granularity as u64 + 4096 + headroom;
        let total = 1 << 40;
        worker
            .reserve(
                gpu,
                total,
                Some(quota),
                vec![(::storage::StorageTag::Process, 4096)],
            )
            .unwrap();

        // Open a session so the Transfer Server retains and holds the context past `WindowEnd`,
        // allowing inspection of the capped quota booking and standing overrun demand.
        let session = worker.open_session(vec![gpu]).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let overrun = match engine_head.wait_next_event(None, Some(deadline)).unwrap() {
            ::storage::client::Wait::Done((Event::Reclaim { gpu: ev_gpu, bytes }, _)) => {
                assert_eq!(ev_gpu, gpu);
                assert!(bytes > 0, "expected positive overrun reclaim demand");
                bytes
            }
            other => {
                panic!("expected Event::Reclaim on engine head for context overrun, got {other:?}")
            }
        };
        assert!(holds_context(&nvml, first, pid));
        let quotas = head.usage(vec![gpu]).unwrap().quotas;
        let stated = &quotas[0];
        // Reported usage includes the physical driver-measured overrun so the ledger matches NVML.
        assert_eq!(stated.usage(), quota + overrun);
        assert_eq!(reserved_context(&mut head, gpu), Some(headroom + overrun));

        // The copy completes cleanly while the session holds the context.
        let task = worker
            .copy(
                vec![span(tensor_region(1), 0, tensor_region(2), 0, 4096)],
                Priority::Background,
                1,
            )
            .unwrap();
        assert_eq!(end_of(&mut worker, task), (4096, TaskStatus::Complete));
        assert_eq!(
            &device_bytes(background, destination)[..4096],
            &source_bytes[..4096]
        );

        // Closing the session drops the context, clears the overrun, and lifts the reclaim demand.
        worker.close_session(session).unwrap();
        await_release(&nvml, &mut head, first, pid);
        let lift_deadline = Instant::now() + Duration::from_secs(10);
        match engine_head
            .wait_next_event(None, Some(lift_deadline))
            .unwrap()
        {
            ::storage::client::Wait::Done((Event::LiftReclaim { gpu: lift_gpu }, _)) => {
                assert_eq!(lift_gpu, gpu);
            }
            other => panic!("expected Event::LiftReclaim after context release, got {other:?}"),
        }
        let quotas = head.usage(vec![gpu]).unwrap().quotas;
        let stated = &quotas[0];
        assert!(
            stated
                .reservations
                .iter()
                .all(|reservation| reservation.tag != ::storage::StorageTag::TransferContext)
        );
        assert_eq!(stated.usage(), granularity as u64 + 4096);
        assert!(!holds_context(&nvml, first, pid));
    });
}

/// A worker that gives its device storage back finds the storage's memory free on its GPU
/// once its release is responded, as a KV cache's give-back before a wake requires: the
/// Transfer Server that created the storage holds a creating handle of it where the GPU makes
/// fabric-exportable storage, and the server responds to the release only once that handle
/// is released too. Many storages of 8 GiB in all are given back at once, as a sleeping
/// engine gives back its cache's segments, so that a release which went on after the
/// response is seen.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_released_storage_has_left_its_gpu_when_the_release_is_responded() {
    platform::background::run(platform::Admission::Immediate, |background| {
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
        let bytes = DeviceAllocation::granularity(background, first).unwrap() as u64 * PARTS;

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
    });
}

/// The weights reserved on `gpu` in `head`'s quota of it: each entry's
/// epochs and bytes, sorted.
fn weights_on(head: &mut ::storage::Client, gpu: [u8; 16]) -> Vec<(Vec<u64>, u64)> {
    let quotas = head.usage(vec![gpu]).unwrap().quotas;
    let mut weights: Vec<(Vec<u64>, u64)> = quotas
        .iter()
        .flat_map(|quota| &quota.reservations)
        .filter(|entry| entry.tag == ::storage::StorageTag::Weights)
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
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_epochs_own_weights_move_to_host_storage_and_back() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = serving(Gpus::Visible);
        let [first] = gpus::<1>();
        let gpu = first.uuid().unwrap().0;
        let granularity = DeviceAllocation::granularity(background, first).unwrap();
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
            background,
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
    });
}

/// Whether `transfer`'s listing names `link` with a bandwidth.
fn lists(transfer: &::storage::protocol::TransferListing, link: &Link) -> bool {
    transfer
        .bandwidths
        .links
        .iter()
        .any(|measured| measured.link == *link && measured.bytes_per_second > 0)
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_transfer_copies_within_a_gpu_and_with_the_host() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = serving(Gpus::Visible);
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);

        let [first] = gpus::<1>();
        let granularity = DeviceAllocation::granularity(background, first).unwrap();
        let half = granularity / 2;
        let source_bytes = pattern(granularity, 11);
        let host_source_bytes = pattern(half, 29);
        let created = publish_device_whole(
            background,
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

        let copied = device_bytes(background, local);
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
    });
}

#[test]
#[ignore = "[hw:gpu4] requires two CUDA devices whose copy engines address each other"]
fn a_transfer_copies_between_gpus() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = serving(Gpus::Visible);
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = worker(&server.socket, scope("text", 0), 1, claim);

        let [first, second] = gpus::<2>();
        let granularity = DeviceAllocation::granularity(background, first).unwrap();
        let source_bytes = pattern(granularity, 11);
        let created = publish_device_whole(
            background,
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
        assert_eq!(device_bytes(background, peer), source_bytes);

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
    });
}

#[test]
#[ignore = "[hw:gpu4] requires two CUDA devices whose allocations export fabric handles (IMEX)"]
fn a_fabric_region_is_copied_by_the_handle_its_creator_exported() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let [first, last] = gpus::<2>();
        assert_eq!(
            HandleType::probe(background, first).unwrap(),
            HandleType::Fabric
        );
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
        let granularity = DeviceAllocation::granularity(background, first).unwrap();
        let created = publish_device_whole(
            background,
            &mut worker,
            vec![tensor(key(2), "cache", 0, 0, Sharing::Private)],
            &[(record(last, granularity), &[])],
        );
        let destination = created[0].device();

        // The source is storage this process created and holds, as the
        // creating worker of another host does; it names it by the fabric
        // handle it exports, which the server never holds.
        let source_bytes = pattern(granularity, 41);
        let source = own_storage(background, first, &source_bytes);
        let Some(ShareableHandle::Fabric(handle)) = source.export(background).unwrap() else {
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
        let copied = device_bytes(background, destination);
        assert_eq!(&copied[..granularity / 2], &source_bytes[granularity / 2..]);
        assert_eq!(&copied[granularity / 2..], &source_bytes[..granularity / 2]);
    });
}
