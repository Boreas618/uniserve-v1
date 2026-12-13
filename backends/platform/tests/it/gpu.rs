//! Behavior against a real driver. These tests need a CUDA device and use a
//! few megabytes of storage on device 0; run them with
//! `cargo test -p platform --test it -- --ignored --test-threads=1`.

use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::{Arc, Barrier, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread;

use platform::nccl::{Communicator, Fill, ReduceOp, Reservation, SymmetricHeap, UniqueId};
use platform::{
    Capture, CaptureMode, CaptureStatus, Cluster, CopyBatch, CudaEvent, Device, DeviceAllocation,
    DeviceAttribute, DeviceId, DeviceRange, DualMapping, Error, Event, EventFlags,
    FunctionAttribute, HandleType, LaunchConfig, Lease, Lender, Library, Nvml, PeerMapping,
    PhysicalAllocation, PinnedBuffer, Pitched, PitchedBatch, Point, PrimaryContext, Protection,
    SegmentKind, ShareableHandle, Stream, WaitValue, fence, reclaim, resume,
};

use crate::{Kept, at, locked};
use platform::Background;

pub(crate) const DEVICE: DeviceId = DeviceId(0);

/// Serializes the tests of this binary.
///
/// Some tests hold a stream in a host function to observe the work queued
/// behind it (see [`block`]). While a stream is held, a driver call that waits
/// for all of the context's queued work (`cuMemFree`, `cuMemFreeHost`) cannot
/// return, and it keeps driver locks that every other call needs, including
/// the calls the holding test makes before it releases the stream. No other
/// test may use the driver meanwhile, so every test takes this lock first.
static DRIVER: Mutex<()> = Mutex::new(());

pub(crate) fn exclusive_driver() -> MutexGuard<'static, ()> {
    DRIVER.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn read(buffer: &PinnedBuffer) -> Vec<u8> {
    // SAFETY: callers synchronize the stream that wrote the buffer first.
    unsafe { buffer.as_slice() }.to_vec()
}

/// Blocks `stream` in a host function until the returned sender is used.
///
/// Until then the caller must not release device or pinned storage: the
/// release would wait on the held stream (see [`DRIVER`]). Releases queued
/// earlier are flushed first for the same reason.
fn block(background: &Background, stream: &Stream) -> mpsc::Sender<()> {
    reclaim::flush(background).unwrap();
    let (release, released) = mpsc::channel::<()>();
    stream
        .launch_host_fn(move || {
            let _ = released.recv();
        })
        .unwrap();
    release
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn device_queries_report_the_device() {
    let _driver = exclusive_driver();
    assert!(DeviceId::count().unwrap() > DEVICE.0);
    assert!(
        DEVICE
            .attribute(DeviceAttribute::MultiprocessorCount)
            .unwrap()
            > 0
    );
    assert!(DEVICE.uuid().unwrap().to_string().starts_with("GPU-"));

    let storage = DEVICE.memory_info().unwrap();
    assert!(storage.free <= storage.total && storage.total > 0);
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn fills_and_copies_round_trip_through_device_storage() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let first = DeviceAllocation::linear(background, DEVICE, 4096).unwrap();
        let second = DeviceAllocation::linear(background, DEVICE, 4096).unwrap();
        let mut host = PinnedBuffer::new(background, DEVICE, 4096).unwrap();

        // SAFETY: every range lies inside the allocations above, which outlive the
        // synchronization at the end of each block.
        unsafe {
            platform::fill_u32(&at(&first, 0, 4096), 0xa5a5_a5a5, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&first, 16, 8), 7, &stream)
                .map(drop)
                .unwrap();
            platform::copy(&at(&second, 0, 4096), &at(&first, 0, 4096), &stream)
                .map(drop)
                .unwrap();
            platform::copy(&locked(&host, 0, 4096), &at(&second, 0, 4096), &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize().unwrap();

        let bytes = read(&host);
        assert!(bytes[..16].iter().all(|byte| *byte == 0xa5));
        assert!(bytes[16..24].iter().all(|byte| *byte == 7));
        assert!(bytes[24..].iter().all(|byte| *byte == 0xa5));

        let pattern: Vec<u8> = (0..4096).map(|index| (index % 251) as u8).collect();
        // SAFETY: no copy is pending on the buffer.
        unsafe { host.as_mut_slice() }.copy_from_slice(&pattern);
        // SAFETY: every range lies inside `first` or `host`, which outlive the
        // synchronization below.
        unsafe {
            platform::copy(&at(&first, 0, 4096), &locked(&host, 0, 4096), &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&locked(&host, 0, 4096), 0, &stream)
                .map(drop)
                .unwrap();
            platform::copy(&locked(&host, 0, 4096), &at(&first, 0, 4096), &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(read(&host), pattern);
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn operations_need_no_current_context_on_the_calling_thread() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let device = Arc::new(DeviceAllocation::linear(background, DEVICE, 256).unwrap());
        let host = Arc::new(PinnedBuffer::new(background, DEVICE, 256).unwrap());
        let event = CudaEvent::new(EventFlags::default());

        // A fresh thread has no current CUDA context.
        thread::scope(|scope| {
            background
                .spawn_scoped(thread::Builder::new(), scope, |_background| {
                    let mut batch = CopyBatch::new();
                    batch.push(host.lease(), device.lease()).unwrap();
                    let filled = platform::fill_u8(&device.lease(), 3, &stream).unwrap();
                    let copied = batch.submit(&stream).unwrap();
                    drop((filled, copied));
                    event.record(&stream).unwrap();
                    event.synchronize().unwrap();
                    stream.synchronize().unwrap();
                })
                .unwrap();
        });

        assert!(read(&host).iter().all(|byte| *byte == 3));
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn pageable_batches_read_host_sources_before_returning() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let device = Arc::new(DeviceAllocation::linear(background, DEVICE, 64).unwrap());
        let readback = Arc::new(PinnedBuffer::new(background, DEVICE, 64).unwrap());

        // Hold the stream so that the copy cannot run before the source changes.
        let release = block(background, &stream);
        let mut source: Vec<u8> = (0..64).collect();
        let copied =
            platform::copy_from_host(background, &device.lease(), &source, &stream).unwrap();
        source.fill(0xff);

        let mut back = CopyBatch::new();
        back.push(readback.lease(), device.lease()).unwrap();
        let returned = back.submit(&stream).unwrap();
        release.send(()).unwrap();
        drop((copied, returned));
        stream.synchronize().unwrap();

        assert_eq!(read(&readback), (0..64).collect::<Vec<u8>>());
    })
}

/// A copy from page-locked memory reads its source after the call returned, in stream order. The
/// owner lets go of the source right after the submission: the copy's lease keeps the buffer
/// until the device passed the copy, so the bytes that land are the buffer's, and the buffer is
/// freed only after that.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_page_locked_source_its_owner_dropped_lands_its_bytes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let device = Arc::new(DeviceAllocation::linear(background, DEVICE, 4096).unwrap());
        let readback = Arc::new(PinnedBuffer::new(background, DEVICE, 4096).unwrap());
        let pattern: Vec<u8> = (0..4096).map(|byte| (byte * 7 % 251) as u8).collect();

        let mut source = PinnedBuffer::new(background, DEVICE, 4096).unwrap();
        // SAFETY: no copy reads or writes the buffer yet.
        unsafe { source.as_mut_slice() }.copy_from_slice(&pattern);
        let source = Arc::new(source);
        let alive = Arc::downgrade(&source);

        // Hold the stream so that the copy runs only after the owner let go of the source.
        let release = block(background, &stream);
        let mut batch = CopyBatch::new();
        batch.push(device.lease(), source.lease()).unwrap();
        let copied = batch.submit(&stream).unwrap();
        drop((batch, source));
        assert!(
            alive.upgrade().is_some(),
            "the submitted copy keeps its source"
        );
        drop(copied);
        release.send(()).unwrap();
        stream.synchronize().unwrap();

        let mut back = CopyBatch::new();
        back.push(readback.lease(), device.lease()).unwrap();
        back.submit(&stream).unwrap().wait().unwrap();
        assert_eq!(read(&readback), pattern);

        reclaim::flush(background).unwrap();
        assert!(
            alive.upgrade().is_none(),
            "the source is let go once the device passed the copy"
        );
    })
}

/// One batch holds copies between device memory, which go through the batched call, and copies
/// with a page-locked end, which go one call each: every entry lands.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_batch_of_device_and_page_locked_copies_lands_every_entry() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let first = Arc::new(DeviceAllocation::linear(background, DEVICE, 256).unwrap());
        let second = Arc::new(DeviceAllocation::linear(background, DEVICE, 256).unwrap());
        let mut staged = PinnedBuffer::new(background, DEVICE, 256).unwrap();
        // SAFETY: no copy reads or writes the buffer yet.
        unsafe { staged.as_mut_slice() }.fill(6);
        let staged = Arc::new(staged);
        let readback = Arc::new(PinnedBuffer::new(background, DEVICE, 512).unwrap());

        platform::fill_u8(&first.lease(), 4, &stream)
            .unwrap()
            .wait()
            .unwrap();

        // Half of `second` from `first`, the other half from the page-locked buffer.
        let mut batch = CopyBatch::new();
        batch
            .push(
                second.lease().slice(0, 128).unwrap(),
                first.lease().slice(0, 128).unwrap(),
            )
            .unwrap();
        batch
            .push(
                second.lease().slice(128, 128).unwrap(),
                staged.lease().slice(0, 128).unwrap(),
            )
            .unwrap();
        batch.submit(&stream).unwrap().wait().unwrap();

        let mut back = CopyBatch::new();
        back.push(readback.lease().slice(0, 256).unwrap(), second.lease())
            .unwrap();
        back.push(readback.lease().slice(256, 256).unwrap(), first.lease())
            .unwrap();
        back.submit(&stream).unwrap().wait().unwrap();

        let bytes = read(&readback);
        assert!(bytes[..128].iter().all(|&byte| byte == 4));
        assert!(bytes[128..256].iter().all(|&byte| byte == 6));
        assert!(bytes[256..].iter().all(|&byte| byte == 4));
    })
}

/// A copy to pageable memory returns with the bytes there, and a copy from pageable memory has
/// read them when it returns: a round trip through device memory gives the bytes back.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn pageable_copies_round_trip_through_device_memory() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let device = Arc::new(DeviceAllocation::linear(background, DEVICE, 1000).unwrap());
        let mut source: Vec<u8> = (0..1000).map(|byte| (byte % 253) as u8).collect();
        let expected = source.clone();

        let copied =
            platform::copy_from_host(background, &device.lease(), &source, &stream).unwrap();
        source.fill(0);
        let mut back = vec![0_u8; 1000];
        platform::copy_to_host(background, &mut back, &device.lease(), &stream).unwrap();
        drop(copied);
        assert_eq!(back, expected);

        let short = device.lease().slice(0, 999).unwrap();
        assert!(matches!(
            platform::copy_to_host(background, &mut back, &short, &stream),
            Err(Error::InvalidArgument(_))
        ));
    })
}

/// Copies from pageable memory take rows of a pageable host buffer as the block tables wrote
/// theirs (whole rows of tens of kilobytes, scattered over a table), and the buffer is freed,
/// its pages unmapped, before the stream reaches the copies: what the device copies is still
/// what the rows held when each call returned, and the device reads no host page after it.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn pageable_batches_copy_rows_of_a_freed_buffer() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const ROW: usize = 61_680;
        // 640 rows, 39.5 MB: above glibc's largest mmap threshold, so every round's buffer is a
        // mapping of its own, which dropping it unmaps.
        const ROWS: usize = 640;
        const ROUNDS: usize = 64;

        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let device = Arc::new(DeviceAllocation::linear(background, DEVICE, ROW * ROWS).unwrap());
        let readback = Arc::new(PinnedBuffer::new(background, DEVICE, ROW * ROWS).unwrap());
        let whole = device.lease();

        let mut expected = vec![0_u8; ROW * ROWS];
        for round in 0..ROUNDS {
            let source: Vec<u8> = (0..ROW * ROWS)
                .map(|byte| (byte / ROW + round * 7 + byte) as u8)
                .collect();
            // Every fifteenth row from a different start each round, as a step touches the rows of
            // the requests it placed pages for: 43 rows, 2.6 MB, which the driver stages while the
            // stream is held (a payload of 13 MB waits for the stream instead).
            let rows: Vec<usize> = (round % 15..ROWS).step_by(15).collect();

            let release = block(background, &stream);
            let mut copies = Vec::new();
            for &row in &rows {
                let to = whole.slice((row * ROW) as u64, ROW as u64).unwrap();
                let from = &source[row * ROW..][..ROW];
                copies.push(platform::copy_from_host(background, &to, from, &stream).unwrap());
                expected[row * ROW..(row + 1) * ROW].copy_from_slice(from);
            }
            // The pageable source was read before each call returned, so it may be freed now.
            drop(source);
            release.send(()).unwrap();
            stream.synchronize().unwrap();
            drop(copies);
        }

        let mut back = CopyBatch::new();
        back.push(readback.lease(), device.lease()).unwrap();
        back.submit(&stream).unwrap().wait().unwrap();
        assert!(
            read(&readback) == expected,
            "the copied rows differ from the rows submitted"
        );
    })
}

/// One stream tells another that work is done by writing a 32-bit flag the
/// other waits on, and nothing on the host polls or synchronizes in between: the
/// reading stream's copy observes the fill only because the wait held it until
/// the writer's write landed, and the two conditions exercised release on the
/// value they name.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_wait_on_a_written_flag_orders_one_stream_behind_another() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let writing = Stream::with_least_priority(DEVICE).unwrap();
        let reading = Stream::with_least_priority(DEVICE).unwrap();
        let data = DeviceAllocation::linear(background, DEVICE, 4096).unwrap();
        let flag = DeviceAllocation::linear(background, DEVICE, 4).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 4096).unwrap();
        // SAFETY: `flag` outlives every wait and write over the lease: the test synchronizes both
        // streams before it ends.
        let flag_word = unsafe { at(&flag, 0, 4) };

        // The flag starts at zero before either side of the handoff is queued, so
        // the wait below cannot be satisfied by whatever the allocation happened to
        // contain.
        // SAFETY: the flag lies inside `flag`, which outlives the synchronization.
        unsafe { platform::fill_u32(&at(&flag, 0, 4), 0, &writing).map(drop) }.unwrap();
        writing.synchronize().unwrap();

        // The reader queues its wait before the writer queues anything, so a pass
        // says the wait did the ordering rather than the order of submission.
        // SAFETY: every range lies inside an allocation that outlives the
        // synchronization below.
        unsafe {
            reading
                .wait_value32(&flag_word, 1, WaitValue::Equal)
                .map(drop)
                .unwrap();
            platform::copy(&locked(&host, 0, 4096), &at(&data, 0, 4096), &reading)
                .map(drop)
                .unwrap();
            platform::fill_u32(&at(&data, 0, 4096), 0x5a5a_5a5a, &writing)
                .map(drop)
                .unwrap();
            writing.write_value32(&flag_word, 1).map(drop).unwrap();
        }
        reading.synchronize().unwrap();

        assert!(
            read(&host).iter().all(|byte| *byte == 0x5a),
            "the reader observed the fill because the flag ordered it"
        );

        // The flag reads back as written, so the wait released on the value it
        // names rather than on something else.
        // SAFETY: the copy reads inside `flag`, and the host buffer holds four bytes.
        unsafe { platform::copy(&locked(&host, 0, 4), &at(&flag, 0, 4), &reading).map(drop) }
            .unwrap();
        reading.synchronize().unwrap();
        assert_eq!(u32::from_ne_bytes(read(&host)[..4].try_into().unwrap()), 1);

        // The bit-test condition holds while no bit of the value is set and
        // releases once one is: an event recorded behind the wait says whether the
        // stream got past it, so the wait is observed without a host block. The
        // flag holds values without the named bit until the host has looked: the
        // writer's second write, which has another bit, is complete before the
        // event is queried, and only a later write sets the named bit.
        let passed = CudaEvent::new(EventFlags::default());
        // SAFETY: the flag lies inside `flag`, which outlives this block.
        unsafe { platform::fill_u32(&at(&flag, 0, 4), 0, &writing).map(drop) }.unwrap();
        writing.synchronize().unwrap();
        // SAFETY: the wait names the same flag the writer just wrote.
        reading
            .wait_value32(&flag_word, 2, WaitValue::AnyBitSet)
            .map(drop)
            .unwrap();
        passed.record(&reading).unwrap();
        writing.write_value32(&flag_word, 1).map(drop).unwrap();
        writing.synchronize().unwrap();
        assert!(
            !passed.query().unwrap(),
            "a flag without the named bit leaves the wait outstanding"
        );

        // SAFETY: as above, and the write is ordered behind nothing the reader
        // needs beyond the flag itself.
        unsafe { platform::fill_u32(&at(&flag, 0, 4), 2, &writing).map(drop) }.unwrap();
        writing.write_value32(&flag_word, 2).map(drop).unwrap();
        reading.synchronize().unwrap();
        assert!(
            passed.query().unwrap(),
            "the wait releases once the flag has the named bit"
        );
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn events_order_streams_and_measure_time() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let producer = Stream::with_least_priority(DEVICE).unwrap();
        let consumer = producer.fork().unwrap();
        let device = DeviceAllocation::linear(background, DEVICE, 1024).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 1024).unwrap();
        let start = CudaEvent::new(EventFlags {
            timing: true,
            ..EventFlags::default()
        });
        let ready = CudaEvent::new(EventFlags {
            timing: true,
            ..EventFlags::default()
        });
        assert!(ready.query().unwrap(), "an unrecorded event is complete");

        let release = block(background, &producer);
        start.record(&producer).unwrap();
        // SAFETY: the ranges outlive the synchronization below.
        unsafe {
            platform::fill_u8(&at(&device, 0, 1024), 9, &producer)
                .map(drop)
                .unwrap()
        };
        ready.record(&producer).unwrap();
        consumer.wait_event(&ready).unwrap();
        // SAFETY: as above.
        unsafe {
            platform::copy(&locked(&host, 0, 1024), &at(&device, 0, 1024), &consumer)
                .map(drop)
                .unwrap()
        };

        // The producer is held behind the host function until the release below,
        // so the event recorded behind it cannot have completed.
        assert!(!ready.query().unwrap());

        release.send(()).unwrap();
        consumer.synchronize().unwrap();
        assert!(ready.query().unwrap());
        assert!(read(&host).iter().all(|byte| *byte == 9));
        assert!(start.elapsed_ms(&ready).unwrap() >= 0.0);
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_shared_stream_handle_outlives_the_handle_it_was_cloned_from() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let created = Stream::with_least_priority(DEVICE).unwrap();
        let shared = created.clone();
        assert_eq!(shared.raw(), created.raw());
        drop(created);

        // The remaining handle still submits to the stream and orders its work.
        let device = DeviceAllocation::linear(background, DEVICE, 1024).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 1024).unwrap();
        // SAFETY: the ranges outlive the synchronization below.
        unsafe {
            platform::fill_u8(&at(&device, 0, 1024), 5, &shared)
                .map(drop)
                .unwrap()
        };
        // SAFETY: as above.
        unsafe {
            platform::copy(&locked(&host, 0, 1024), &at(&device, 0, 1024), &shared)
                .map(drop)
                .unwrap()
        };
        shared.synchronize().unwrap();
        assert!(read(&host).iter().all(|byte| *byte == 5));
    })
}

/// A retainable allocation's descriptor keeps its physical storage alive
/// after the allocation is released, as a Storage Server's does after its
/// creator exits: later mappings of the descriptor read the contents and
/// change their access in place, at an unchanged address.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn retained_storage_outlives_its_creator_and_changes_access_in_place() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let granularity = DeviceAllocation::granularity(background, DEVICE).unwrap();
        let mut host = PinnedBuffer::new(background, DEVICE, 4096).unwrap();
        let pattern: Vec<u8> = (0..4096).map(|index| (index % 239) as u8).collect();
        // SAFETY: no copy is pending on the buffer.
        unsafe { host.as_mut_slice() }.copy_from_slice(&pattern);

        let created = DeviceAllocation::retainable(background, DEVICE, granularity, &[]).unwrap();
        let bytes = created.len();
        // SAFETY: both ranges lie inside their allocations, which outlive the
        // synchronization.
        unsafe {
            platform::copy(&at(&created, 0, 4096), &locked(&host, 0, 4096), &stream)
                .map(drop)
                .unwrap()
        };
        stream.synchronize().unwrap();
        let descriptor = created.export_descriptor(background).unwrap().unwrap();
        assert!(
            DeviceAllocation::exportable(background, DEVICE, granularity, &[])
                .unwrap()
                .export_descriptor(background)
                .unwrap()
                .is_none()
        );
        drop(created);
        reclaim::flush(background).unwrap();

        let retained = PeerMapping::import_retained(
            background,
            DEVICE,
            &descriptor,
            bytes,
            &[],
            Protection::ReadOnly,
        )
        .unwrap();
        // SAFETY: as above; the mapping is read only for the copy.
        unsafe {
            platform::fill_u8(&locked(&host, 0, 4096), 0, &stream)
                .map(drop)
                .unwrap();
            platform::copy(&locked(&host, 0, 4096), &at(&retained, 0, 4096), &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(read(&host), pattern);

        // A second mapping of the descriptor sees writes through the first.
        let again = PeerMapping::import_retained(
            background,
            DEVICE,
            &descriptor,
            bytes,
            &[],
            Protection::ReadOnly,
        )
        .unwrap();

        // Write access is granted in place, at the same address, under a quiet observation.
        let address = retained.address();
        let quiet = platform::quiesce(background, DEVICE).unwrap();
        retained
            .protect(background, &quiet, Protection::ReadWrite)
            .unwrap();
        assert_eq!(retained.address(), address);
        // SAFETY: the write lies inside the now read-write mapping.
        unsafe {
            platform::fill_u8(&at(&retained, 0, 16), 9, &stream)
                .map(drop)
                .unwrap();
            platform::copy(&locked(&host, 0, 4096), &at(&again, 0, 4096), &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let bytes = read(&host);
        assert!(bytes[..16].iter().all(|byte| *byte == 9));
        assert_eq!(&bytes[16..], &pattern[16..]);
        let quiet = platform::quiesce(background, DEVICE).unwrap();
        retained
            .protect(background, &quiet, Protection::ReadOnly)
            .unwrap();
    })
}

/// A quiesce that runs while another thread of the process begins and ends captures on a stream
/// of the same device neither records its point into a capture nor waits on an event recorded in
/// one: every quiesce observes the device, and every capture ends with a graph.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn quiesce_beside_a_capturing_thread_records_no_point_into_the_capture() {
    // Enough rounds that, without the exclusion, a quiesce reads a stream as not capturing and
    // records into the capture that begins on it next.
    const ROUNDS: usize = 500;

    let _driver = exclusive_driver();
    platform::background::run(platform::Admission::Immediate, |background| {
        let captured = Stream::with_least_priority(DEVICE).unwrap();
        let serving = Stream::with_least_priority(DEVICE).unwrap();
        let device = DeviceAllocation::linear(background, DEVICE, 256).unwrap();
        let start = Arc::new(Barrier::new(2));

        let capturer = {
            let start = Arc::clone(&start);
            crate::spawn_background(move |background| {
                start.wait();
                for _ in 0..ROUNDS {
                    let capture =
                        Capture::begin(background, &captured, CaptureMode::Relaxed).unwrap();
                    capture.end().unwrap();
                }
            })
        };

        start.wait();
        // SAFETY: the range lies inside the allocation, which outlives the stream's work.
        let whole = unsafe { at(&device, 0, 256) };
        for _ in 0..ROUNDS {
            platform::fill_u8(&whole, 0, &serving).map(drop).unwrap();
            platform::quiesce(background, DEVICE).unwrap();
        }
        capturer.join().unwrap();
    });
}

/// Multi-granularity single `cuMemCreate`/`cuMemMap` allocations (`4 * granularity`) must pass
/// `cuMemSetAccess` intact on both initial grant and subsequent `protect` transitions without
/// sub-slicing a single mapping (`cuda.h`: `cuMemSetAccess` requires whole mapped allocations).
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn multi_granularity_vmm_mappings_grant_and_reprotect_whole_spans() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let granularity = DeviceAllocation::granularity(background, DEVICE).unwrap();
        let bytes = 4 * granularity;
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let exportable = DeviceAllocation::exportable(background, DEVICE, bytes, &[]).unwrap();
        let retainable = DeviceAllocation::retainable(background, DEVICE, bytes, &[]).unwrap();
        assert_eq!(exportable.len(), bytes);
        assert_eq!(retainable.len(), bytes);

        let host = PinnedBuffer::new(background, DEVICE, 64).unwrap();
        let tail_offset = bytes - 64;
        // SAFETY: both device ranges and `host` remain mapped until `stream.synchronize()` completes.
        unsafe {
            platform::fill_u8(&at(&exportable, 0, 64), 0x3c, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&exportable, tail_offset, 64), 0xa5, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&retainable, tail_offset, 64), 0x5a, &stream)
                .map(drop)
                .unwrap();
            platform::copy(
                &locked(&host, 0, 64),
                &at(&exportable, tail_offset, 64),
                &stream,
            )
            .map(drop)
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(read(&host), vec![0xa5; 64]);

        let quiet = platform::quiesce(background, DEVICE).unwrap();
        exportable
            .protect(background, &quiet, Protection::ReadOnly)
            .unwrap();
        retainable
            .protect(background, &quiet, Protection::ReadOnly)
            .unwrap();
        // SAFETY: reading from a read-only protected allocation into `host`.
        unsafe {
            platform::copy(
                &locked(&host, 0, 64),
                &at(&retainable, tail_offset, 64),
                &stream,
            )
            .map(drop)
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(read(&host), vec![0x5a; 64]);

        let quiet = platform::quiesce(background, DEVICE).unwrap();
        exportable
            .protect(background, &quiet, Protection::ReadWrite)
            .unwrap();
        retainable
            .protect(background, &quiet, Protection::ReadWrite)
            .unwrap();
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn exportable_storage_maps_through_imports_and_aliases() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let granularity = DeviceAllocation::granularity(background, DEVICE).unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let first = DeviceAllocation::exportable(background, DEVICE, granularity / 2, &[]).unwrap();
        let second = DeviceAllocation::exportable(background, DEVICE, granularity, &[]).unwrap();
        assert_eq!(first.len(), granularity);
        assert_eq!(
            first.handle_type(),
            Some(HandleType::probe(background, DEVICE).unwrap())
        );
        let host = PinnedBuffer::new(background, DEVICE, 2 * granularity).unwrap();

        // SAFETY: the ranges outlive the synchronization below.
        unsafe {
            platform::fill_u8(&at(&first, 0, granularity), 1, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&second, 0, granularity), 2, &stream)
                .map(drop)
                .unwrap();
        }

        let exported = first
            .export(background)
            .unwrap()
            .expect("exportable storage exports");
        let imported = PeerMapping::import(background, DEVICE, &exported, first.len()).unwrap();
        let alias = PeerMapping::alias(background, &[&first, &second]).unwrap();
        assert_eq!(alias.len(), 2 * granularity);

        // SAFETY: as above.
        unsafe {
            platform::copy(
                &locked(&host, 0, granularity),
                &at(&imported, 0, granularity),
                &stream,
            )
            .map(drop)
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert!(read(&host)[..granularity].iter().all(|byte| *byte == 1));

        // Writes through the alias land in the aliased allocations.
        // SAFETY: as above.
        unsafe {
            platform::fill_u8(&at(&alias, granularity, 16), 5, &stream)
                .map(drop)
                .unwrap();
            platform::copy(
                &locked(&host, 0, 2 * granularity),
                &at(&alias, 0, 2 * granularity),
                &stream,
            )
            .map(drop)
            .unwrap();
        }
        stream.synchronize().unwrap();
        let bytes = read(&host);
        assert!(bytes[..granularity].iter().all(|byte| *byte == 1));
        assert!(
            bytes[granularity..granularity + 16]
                .iter()
                .all(|byte| *byte == 5)
        );
        assert!(bytes[granularity + 16..].iter().all(|byte| *byte == 2));

        // Mappings keep their own references: they outlive the allocations.
        drop((first, second));
        // SAFETY: as above.
        unsafe {
            platform::copy(&locked(&host, 0, 16), &at(&alias, 0, 16), &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert!(read(&host)[..16].iter().all(|byte| *byte == 1));

        assert!(linear_cannot_export(background));
        drop((imported, alias, host));
        reclaim::flush(background).unwrap();
    })
}

fn linear_cannot_export(background: &Background) -> bool {
    let linear = DeviceAllocation::linear(background, DEVICE, 256).unwrap();
    linear.export(background).unwrap().is_none()
        && matches!(
            PeerMapping::alias(background, &[&linear]),
            Err(Error::InvalidArgument(_))
        )
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn capturing_streams_report_capture_and_reject_storage_operations() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let device = DeviceAllocation::linear(background, DEVICE, 256).unwrap();
        assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);

        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
        assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Active);

        // SAFETY: the ranges lie inside the allocation, which outlives the capture.
        let (whole, head, tail) = unsafe {
            (
                at(&device, 0, 256),
                at(&device, 0, 64),
                at(&device, 128, 64),
            )
        };
        let mut batch = CopyBatch::new();
        batch.push(head.clone(), tail.clone()).unwrap();
        assert!(matches!(
            batch.submit(&stream),
            Err(Error::Capturing { .. })
        ));
        assert!(matches!(
            stream.launch_host_fn(|| {}),
            Err(Error::Capturing { .. })
        ));
        // An eager fill or copy is refused; a recording, whose leases a keeper keeps, records them.
        assert!(matches!(
            platform::fill_u8(&whole, 0, &stream),
            Err(Error::Capturing { .. })
        ));
        assert!(matches!(
            platform::copy(&head, &tail, &stream),
            Err(Error::Capturing { .. })
        ));
        let mut kept = Kept::default();
        let mut recording = platform::CopyRecorder::new(&stream, &mut kept).unwrap();
        recording.fill_u8(&whole, 0).unwrap();
        recording.copy(&head, &tail).unwrap();
        assert_eq!(kept.0.len(), 3, "the keeper holds every lease recorded");

        // Ending the capture leaves the stream usable; the work this test only
        // checks is accepted is discarded with the graph.
        drop(capture);
        assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);
    })
}

/// A graph executable instantiated from a captured graph runs its captured
/// work on a stream that did not capture it, after the graph is destroyed.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn graph_executables_launch_on_another_stream() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let source = Stream::with_least_priority(DEVICE).unwrap();
        let device = DeviceAllocation::linear(background, DEVICE, 256).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 256).unwrap();

        // The captured work fills the allocation with 7.
        let capture = Capture::begin(background, &source, CaptureMode::Relaxed).unwrap();
        let mut kept = Kept::default();
        // SAFETY: the fill lies inside the allocation, which outlives every launch.
        let filled = unsafe { at(&device, 0, 256) };
        platform::CopyRecorder::new(&source, &mut kept)
            .unwrap()
            .fill_u8(&filled, 7)
            .unwrap();
        let launched = capture.end().unwrap().instantiate(background).unwrap();

        let stream = Stream::with_least_priority(DEVICE).unwrap();
        // SAFETY: the ranges lie inside the allocation and the pinned buffer; the
        // stream orders the clearing fill, the launch and the read back.
        unsafe {
            platform::fill_u8(&at(&device, 0, 256), 0, &stream)
                .map(drop)
                .unwrap();
            launched.launch(&stream).unwrap();
            platform::copy(&locked(&host, 0, 256), &at(&device, 0, 256), &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(read(&host), vec![7; 256]);
    })
}

/// Work captured on one stream from one point forms two branches of the graph, which an edge
/// between their points orders: here a point of the branch captured second precedes a point of
/// the branch captured first, so the first branch's copy reads the second branch's fill on every
/// launch.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn an_edge_orders_a_branch_captured_later_before_one_captured_earlier() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let device = DeviceAllocation::linear(background, DEVICE, 256).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 64).unwrap();

        // SAFETY: every range lies inside the allocation and the pinned buffer, which outlive the
        // launches' synchronization below.
        let (written, copied, host_lease) = unsafe {
            (
                at(&device, 0, 64),
                at(&device, 128, 64),
                locked(&host, 0, 64),
            )
        };
        let mut kept = Kept::default();

        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
        let mut recording = platform::CopyRecorder::new(&stream, &mut kept).unwrap();
        recording.fill_u8(&written, 1).unwrap();
        let fork = fence(&stream, &[]).unwrap();

        // The branch captured first copies the written bytes, behind its gate.
        resume(&stream, &[fork]).unwrap();
        let gate = fence(&stream, &[]).unwrap();
        recording.copy(&copied, &written).unwrap();
        let first = fence(&stream, &[]).unwrap();

        // The branch captured second fills them again, and precedes the first branch's gate.
        resume(&stream, &[fork]).unwrap();
        recording.fill_u8(&written, 2).unwrap();
        let second = fence(&stream, &[]).unwrap();
        second.precede(&gate).unwrap();

        // The capture goes on behind both branches.
        resume(&stream, &[first, second]).unwrap();
        recording.copy(&host_lease, &copied).unwrap();
        let graph = capture.end().unwrap().instantiate(background).unwrap();

        for _ in 0..16 {
            graph.launch(&stream).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(read(&host), vec![2; 64]);
        }
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device and NVML"]
fn nvml_attributes_device_storage_to_this_process() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let _allocation = DeviceAllocation::linear(background, DEVICE, 1 << 20).unwrap();
        let nvml = Nvml::init().unwrap();

        let storage = nvml.memory_info(DEVICE).unwrap();
        assert!(storage.used <= storage.total);
        match nvml.process_storage(DEVICE) {
            Ok(bytes) => assert!(bytes >= 1 << 20),
            // NVML lists host PIDs; a container without the host PID namespace
            // cannot find itself.
            Err(Error::ProcessNotFound { pid, .. }) => assert_eq!(pid, std::process::id()),
            Err(error) => panic!("{error}"),
        }
    })
}

/// A segment created within its reserved length maps that many bytes from its start, which the
/// device writes and reads while the segment before it keeps its own bytes; released, it is
/// created again at another size. A size of no whole granularity, past the reserved length, or
/// of a segment already mapped is refused.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_segment_created_within_its_length_maps_that_many_bytes_and_again_at_another_size() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let granularity = PhysicalAllocation::granularity(background, DEVICE).unwrap();
        let mut segmented = DualMapping::reserve(
            background,
            DEVICE,
            &[
                (granularity, SegmentKind::ReadWrite),
                (4 * granularity, SegmentKind::ReadWrite),
            ],
            &[],
        )
        .unwrap();
        let _first = segmented.create_segment(background, 0).unwrap();

        assert!(
            segmented
                .create_segment_within(background, 1, 5 * granularity)
                .is_err()
        );
        assert!(
            segmented
                .create_segment_within(background, 1, granularity + 1)
                .is_err()
        );
        assert!(segmented.create_segment_within(background, 1, 0).is_err());
        assert!(!segmented.is_mapped(1));

        // One granularity mapped: written there and read back, the segment before untouched.
        segmented
            .create_segment_within(background, 1, granularity)
            .unwrap();
        assert!(segmented.is_mapped(1));
        assert!(
            segmented
                .create_segment_within(background, 1, granularity)
                .is_err()
        );
        let host = PinnedBuffer::new(background, DEVICE, 8).unwrap();
        // SAFETY: both fills lie in mapped segments, and the copies read 8 mapped bytes into the
        // pinned buffer, which outlives the stream's synchronization.
        unsafe {
            platform::fill_u8(&at(&segmented, 0, granularity), 3, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&segmented, granularity, granularity), 9, &stream)
                .map(drop)
                .unwrap();
            platform::copy(
                &locked(&host, 0, 8),
                &at(&segmented, 2 * granularity - 8, 8),
                &stream,
            )
            .map(drop)
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(read(&host), [9; 8]);
        // SAFETY: as above, the last bytes of the first segment.
        unsafe {
            platform::copy(
                &locked(&host, 0, 8),
                &at(&segmented, granularity - 8, 8),
                &stream,
            )
            .map(drop)
        }
        .unwrap();
        let fence = platform::StreamFence::synchronize_stream(background, &stream).unwrap();
        assert_eq!(read(&host), [3; 8]);

        // Released and created again at three granularities, whose last bytes the device reaches.
        segmented
            .release_segment(background, &fence, 1)
            .unwrap()
            .into_detached();
        assert!(!segmented.is_mapped(1));
        segmented
            .create_segment_within(background, 1, 3 * granularity)
            .unwrap();
        // SAFETY: the fill and the copy lie in the three granularities just mapped.
        let last = unsafe { at(&segmented, 4 * granularity - 8, 8) };
        // SAFETY: as above, and the pinned buffer holds the 8 bytes the copy writes.
        unsafe {
            platform::fill_u8(&last, 5, &stream).map(drop).unwrap();
            platform::copy(&locked(&host, 0, 8), &last, &stream)
                .map(drop)
                .unwrap();
        }
        let fence = platform::StreamFence::synchronize_stream(background, &stream).unwrap();
        assert_eq!(read(&host), [5; 8]);
        segmented
            .release_segment(background, &fence, 1)
            .unwrap()
            .into_detached();
    })
}

/// Rows of a pitched fill may each lie in a mapped segment while the range
/// they span holds a segment given back: the driver refuses such a fill,
/// and fills of one row each succeed. Cache planes given back in part
/// reset their units column by column for this reason.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_pitched_fill_across_a_released_segment_is_refused() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
        // Two columns of two segments each, column-major.
        let mut segmented = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite); 4],
            &[],
        )
        .unwrap();
        let _descriptors: Vec<_> = (0..4)
            .map(|index| segmented.create_segment(background, index).unwrap())
            .collect();
        let unexposed = platform::StreamFence::unexposed(DEVICE);
        segmented
            .release_segment(background, &unexposed, 1)
            .unwrap()
            .into_detached();
        segmented
            .release_segment(background, &unexposed, 3)
            .unwrap()
            .into_detached();
        let pitch = 2 * granularity;
        // SAFETY: each row lies inside a mapped segment.
        let spanning = unsafe {
            platform::fill_rows_u32(
                &at(&segmented, 0, pitch + granularity / 2),
                pitch,
                (granularity / 2) / 4,
                2,
                7,
                &stream,
            )
            .map(drop)
        };
        let per_row: Vec<_> = (0..2)
            .map(|column| {
                // SAFETY: the row lies inside column `column`'s mapped segment.
                unsafe {
                    platform::fill_rows_u32(
                        &at(&segmented, column * pitch, granularity / 2),
                        pitch,
                        (granularity / 2) / 4,
                        1,
                        7,
                        &stream,
                    )
                    .map(drop)
                }
            })
            .collect();
        stream.synchronize().unwrap();
        println!("a pitched fill across a released segment: {spanning:?}");
        assert!(per_row.iter().all(Result::is_ok), "{per_row:?}");
        assert!(
            spanning.is_err(),
            "the driver filled rows across a released segment"
        );
    })
}

/// A pitched copy with a page-locked host end lands each row of each layer
/// at its pitch: two layers of three rows of 48 bytes, the source rows 64
/// bytes apart with layers four rows apart, written into a device buffer at a
/// pitch of 80 bytes with layers three rows apart, and read back.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn pitched_copies_with_a_host_end_land_every_row_at_its_pitch() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const WIDTH: usize = 48;
        const ROWS: usize = 3;
        const LAYERS: usize = 2;
        const SOURCE_PITCH: usize = 64;
        const SOURCE_LAYER: usize = 4;
        const DESTINATION_PITCH: usize = 80;

        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let mut source =
            PinnedBuffer::new(background, DEVICE, SOURCE_PITCH * SOURCE_LAYER * LAYERS).unwrap();
        let device =
            DeviceAllocation::linear(background, DEVICE, DESTINATION_PITCH * ROWS * LAYERS)
                .unwrap();
        let readback =
            PinnedBuffer::new(background, DEVICE, DESTINATION_PITCH * ROWS * LAYERS).unwrap();

        // Byte `x` of row `y` of layer `z` holds `z * 100 + y * 10 + x % 10`; the
        // padding between rows holds 0xff, which must not be copied.
        // SAFETY: nothing else reads or writes the buffer yet.
        let bytes = unsafe { source.as_mut_slice() };
        bytes.fill(0xff);
        for z in 0..LAYERS {
            for y in 0..ROWS {
                let row = (z * SOURCE_LAYER + y) * SOURCE_PITCH;
                for x in 0..WIDTH {
                    bytes[row + x] = (z * 100 + y * 10 + x % 10) as u8;
                }
            }
        }

        let source = Arc::new(source);
        let device = Arc::new(device);
        let mut batch = PitchedBatch::new();
        batch
            .push(Pitched {
                destination: device.lease(),
                destination_pitch: DESTINATION_PITCH,
                destination_layer: ROWS,
                source: source.lease(),
                source_pitch: SOURCE_PITCH,
                source_layer: SOURCE_LAYER,
                width: WIDTH,
                height: ROWS,
                depth: LAYERS,
            })
            .unwrap();
        // SAFETY: every range outlives the synchronization below.
        unsafe {
            platform::fill_u8(
                &at(&*device, 0, DESTINATION_PITCH * ROWS * LAYERS),
                0,
                &stream,
            )
            .map(drop)
            .unwrap();
            batch.submit(&stream).map(drop).unwrap();
            platform::copy(
                &locked(&readback, 0, DESTINATION_PITCH * ROWS * LAYERS),
                &at(&*device, 0, DESTINATION_PITCH * ROWS * LAYERS),
                &stream,
            )
            .map(drop)
            .unwrap();
        }
        stream.synchronize().unwrap();

        let copied = read(&readback);
        for z in 0..LAYERS {
            for y in 0..ROWS {
                let row = (z * ROWS + y) * DESTINATION_PITCH;
                for x in 0..WIDTH {
                    assert_eq!(copied[row + x], (z * 100 + y * 10 + x % 10) as u8);
                }
                assert!(
                    copied[row + WIDTH..row + DESTINATION_PITCH]
                        .iter()
                        .all(|&byte| byte == 0),
                    "bytes past row {y} of layer {z} were written"
                );
            }
        }
    })
}

/// A pitched copy whose rows lie in mapped segments while the range they
/// span holds a segment given back, as a strided copy of one cache unit
/// across the columns of planes given back in part: the driver refuses
/// it, and one contiguous copy per row, each inside its segment, is
/// served.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_pitched_copy_across_a_released_segment_is_refused() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
        // Two columns of two segments each, column-major.
        let mut segmented = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite); 4],
            &[],
        )
        .unwrap();
        let _descriptors: Vec<_> = (0..4)
            .map(|index| segmented.create_segment(background, index).unwrap())
            .collect();
        let unexposed = platform::StreamFence::unexposed(DEVICE);
        segmented
            .release_segment(background, &unexposed, 1)
            .unwrap()
            .into_detached();
        segmented
            .release_segment(background, &unexposed, 3)
            .unwrap()
            .into_detached();
        let pitch = 2 * granularity;
        let width = granularity / 2;
        let target = DeviceAllocation::linear(background, DEVICE, 2 * width).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 2 * width).unwrap();
        // Both rows of the source as one pitched copy, which spans the released
        // segment between them, and as one contiguous copy per row, each inside a
        // mapped segment.
        // SAFETY: the leases are the target's and the reserved range's, which outlive the
        // synchronization below; the rows copied lie inside mapped segments.
        let (target_lease, source_lease) = unsafe {
            (
                at(&target, 0, 2 * width),
                at(&segmented, 0, 4 * granularity),
            )
        };
        let mut spanning = PitchedBatch::new();
        spanning
            .push(Pitched {
                destination: target_lease.clone(),
                destination_pitch: width,
                destination_layer: 2,
                source: source_lease.clone(),
                source_pitch: pitch,
                source_layer: 2,
                width,
                height: 2,
                depth: 1,
            })
            .unwrap();
        let mut bounded = CopyBatch::new();
        for row in 0..2 {
            bounded
                .push(
                    target_lease
                        .slice((row * width) as u64, width as u64)
                        .unwrap(),
                    source_lease
                        .slice((row * pitch) as u64, width as u64)
                        .unwrap(),
                )
                .unwrap();
        }
        // SAFETY: each row lies inside a mapped segment, the target and the
        // host buffer outlive the synchronization below.
        let (refused, copied) = unsafe {
            for column in 0..2_u8 {
                platform::fill_u8(
                    &at(&segmented, usize::from(column) * pitch, width),
                    column + 1,
                    &stream,
                )
                .map(drop)
                .unwrap();
            }
            let refused = spanning.submit(&stream).map(drop);
            let copied = bounded.submit(&stream).and_then(|_| {
                platform::copy(
                    &locked(&host, 0, 2 * width),
                    &at(&target, 0, 2 * width),
                    &stream,
                )
                .map(drop)
            });
            (refused, copied)
        };
        stream.synchronize().unwrap();
        println!("a pitched copy across a released segment: {refused:?}");
        assert!(
            refused.is_err(),
            "the driver copied rows across a released segment"
        );
        copied.unwrap();
        let bytes = read(&host);
        assert!(bytes[..width].iter().all(|&byte| byte == 1));
        assert!(bytes[width..].iter().all(|&byte| byte == 2));
    })
}

/// A segment a mapping creates is mapped from its descriptor, as another
/// process maps it, and its creating handle stays with the mapping until
/// the segment is released: NVML attributes the storage to this process
/// meanwhile, as `created_bytes` counts it for capacity planning, which
/// reserves it apart from the process's own, and to no process once released.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device and NVML"]
fn a_created_segment_is_counted_as_created_until_it_is_released() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let nvml = Nvml::init().unwrap();
        let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
        let bytes = (1_usize << 30).div_ceil(granularity) * granularity;
        let mut segmented =
            DualMapping::reserve(background, DEVICE, &[(bytes, SegmentKind::ReadWrite)], &[])
                .unwrap();
        // Both NVML readings are taken with every queued release made, so what
        // separates them is this test's own segment and not an earlier test's
        // storage still waiting for the reclaimer.
        reclaim::flush(background).unwrap();
        let before = match nvml.process_storage(DEVICE) {
            Ok(before) => before,
            // NVML lists host PIDs; a container without the host PID namespace
            // cannot find itself.
            Err(Error::ProcessNotFound { .. }) => return,
            Err(error) => panic!("{error}"),
        };
        let created_before = platform::created_bytes(DEVICE);
        let _descriptor = segmented.create_segment(background, 0).unwrap();
        assert_eq!(
            platform::created_bytes(DEVICE),
            created_before + bytes as u64
        );
        let held = nvml.process_storage(DEVICE).unwrap();
        assert!(
            held >= before + bytes as u64 / 2,
            "NVML attributes the held creation to no process: {before} -> {held} bytes"
        );
        // What the process holds of its own leaves the created segment out.
        assert!(held - platform::created_bytes(DEVICE) < before + bytes as u64 / 2);

        let unexposed = platform::StreamFence::unexposed(DEVICE);
        segmented
            .release_segment(background, &unexposed, 0)
            .unwrap()
            .into_detached();
        // `release` unmaps the segment at once and queues the creating handle for
        // the reclaimer; both `created_bytes` and NVML drop the storage once
        // `cuMemRelease` completes when the queue has been drained.
        reclaim::flush(background).unwrap();
        assert_eq!(platform::created_bytes(DEVICE), created_before);
        let released = nvml.process_storage(DEVICE).unwrap();
        assert!(
            released < before + bytes as u64 / 2,
            "NVML attributes the released segment to this process: {before} -> {released} bytes"
        );
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device and NCCL"]
fn single_rank_communicators_run_collectives() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let data = DeviceAllocation::linear(background, DEVICE, 16).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 16).unwrap();
        let id = UniqueId::new().unwrap();
        let mut communicator = Communicator::init(background, DEVICE, 1, 0, None, &id).unwrap();
        assert_eq!((communicator.rank(), communicator.size()), (0, 1));

        // SAFETY: the buffers outlive the synchronization below.
        unsafe {
            platform::fill_u32(&at(&data, 0, 16), 41, &stream)
                .map(drop)
                .unwrap()
        };
        // SAFETY: `data` outlives the synchronization below, which the collectives precede.
        let (words, short) = unsafe { (at(&data, 0, 16), at(&data, 0, 8)) };
        communicator
            .all_reduce(
                &stream,
                &words,
                &words,
                4,
                platform::DataType::Int32,
                ReduceOp::Min,
            )
            .unwrap();
        communicator
            .broadcast(&stream, &words, &words, 4, platform::DataType::Int32, 0)
            .unwrap();
        // A collective whose leases cannot hold the elements it asks for fails before any NCCL call
        // is made.
        let refused = communicator
            .all_reduce(
                &stream,
                &short,
                &words,
                4,
                platform::DataType::Int32,
                ReduceOp::Min,
            )
            .unwrap_err();
        assert!(
            matches!(refused, Error::InvalidArgument { .. }),
            "{refused:?}"
        );
        // SAFETY: the buffer outlives the synchronization below.
        unsafe {
            platform::copy(&locked(&host, 0, 16), &at(&data, 0, 16), &stream)
                .map(drop)
                .unwrap()
        };
        stream.synchronize().unwrap();
        let words: Vec<u32> = read(&host)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_ne_bytes(*word))
            .collect();
        assert_eq!(words, [41; 4]);

        communicator.try_destroy(background).unwrap();
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_released_segment_is_mapped_again_at_its_address() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
        let mut segmented = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite); 3],
            &[],
        )
        .unwrap();
        let address = segmented.kernel_address();
        let descriptors: Vec<_> = (0..3)
            .map(|index| segmented.create_segment(background, index).unwrap())
            .collect();
        let host = PinnedBuffer::new(background, DEVICE, 3 * granularity).unwrap();
        // SAFETY: every range lies inside a mapped segment, which outlives the
        // synchronization.
        unsafe {
            for index in 0..3 {
                platform::fill_u8(
                    &at(&segmented, index * granularity, granularity),
                    index as u8 + 1,
                    &stream,
                )
                .map(drop)
                .unwrap();
            }
        }
        stream.synchronize().unwrap();

        // Another mapping maps the same storage from the segments' descriptors.
        let mut other = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite); 3],
            &[],
        )
        .unwrap();
        for (index, descriptor) in descriptors.iter().enumerate() {
            other
                .import_segments(background, &[(index, descriptor)])
                .unwrap();
        }
        // SAFETY: as above.
        unsafe {
            platform::copy(
                &locked(&host, 0, 3 * granularity),
                &at(&other, 0, 3 * granularity),
                &stream,
            )
            .map(drop)
            .unwrap()
        };
        let fence = platform::StreamFence::synchronize_stream(background, &stream).unwrap();
        let bytes = read(&host);
        for index in 0..3 {
            assert!(
                bytes[index * granularity..(index + 1) * granularity]
                    .iter()
                    .all(|byte| *byte == index as u8 + 1)
            );
        }

        // The last segment leaves both mappings; a new one takes its place at
        // the same addresses, and the others keep their bytes.
        segmented
            .release_segment(background, &fence, 2)
            .unwrap()
            .into_detached();
        other
            .release_segment(background, &fence, 2)
            .unwrap()
            .into_detached();
        assert!(!segmented.is_mapped(2) && segmented.is_mapped(1));
        drop(descriptors);
        let _fresh = segmented.create_segment(background, 2).unwrap();
        assert_eq!(segmented.kernel_address(), address);
        // SAFETY: as above.
        unsafe {
            platform::fill_u8(&at(&segmented, 2 * granularity, granularity), 9, &stream)
                .map(drop)
                .unwrap();
            platform::copy(
                &locked(&host, 0, 3 * granularity),
                &at(&segmented, 0, 3 * granularity),
                &stream,
            )
            .map(drop)
            .unwrap();
        }
        stream.synchronize().unwrap();
        let bytes = read(&host);
        assert!(bytes[..granularity].iter().all(|byte| *byte == 1));
        assert!(
            bytes[granularity..2 * granularity]
                .iter()
                .all(|byte| *byte == 2)
        );
        assert!(bytes[2 * granularity..].iter().all(|byte| *byte == 9));
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_captured_graph_reads_remapped_storage_without_changing_shared_bytes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
        let bytes = 2 * granularity;
        let mut active = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite); 2],
            &[],
        )
        .unwrap();
        let original0 = active.create_segment(background, 0).unwrap();
        let original1 = active.create_segment(background, 1).unwrap();
        let creator = active.allocation(0).unwrap();
        let fabric = active.fabric_handle(0);
        let mut shared = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite); 2],
            &[],
        )
        .unwrap();
        shared
            .import_segments(background, &[(0, &original0), (1, &original1)])
            .unwrap();
        let mut source = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite); 2],
            &[],
        )
        .unwrap();
        let descriptors: Vec<_> = (0..2)
            .map(|index| source.create_segment(background, index).unwrap())
            .collect();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, bytes).unwrap();
        // SAFETY: every fill lies in a live allocation; synchronization precedes
        // capture and the remapping.
        unsafe {
            platform::fill_u8(&at(&active, 0, bytes), 7, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&source, 0, granularity), 13, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&source, granularity, granularity), 17, &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
        let mut kept = Kept::default();
        // SAFETY: the copy borrows allocations that outlive the executable.
        let (into, from) = unsafe { (locked(&host, 0, bytes), at(&active, 0, bytes)) };
        platform::CopyRecorder::new(&stream, &mut kept)
            .unwrap()
            .copy(&into, &from)
            .unwrap();
        let read_back = capture.end().unwrap().instantiate(background).unwrap();
        read_back.launch(&stream).unwrap();
        let fence = platform::StreamFence::synchronize_stream(background, &stream).unwrap();
        assert_eq!(read(&host), vec![7; bytes]);

        active
            .release_segments(background, &fence, &[0, 1])
            .unwrap()
            .into_detached();
        active
            .import_segments(background, &[(0, &descriptors[0]), (1, &descriptors[1])])
            .unwrap();
        read_back.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let observed = read(&host);
        assert_eq!(&observed[..granularity], vec![13; granularity]);
        assert_eq!(&observed[granularity..], vec![17; granularity]);

        // The predecessor's alias still reads the original immutable bytes.
        // SAFETY: both copy ranges remain mapped through the synchronization.
        unsafe {
            platform::copy(&locked(&host, 0, bytes), &at(&shared, 0, bytes), &stream)
                .map(drop)
                .unwrap()
        };
        stream.synchronize().unwrap();
        assert_eq!(read(&host), vec![7; bytes]);

        // A retained creating handle keeps a remote fabric export usable even
        // after its original virtual reservation points at different weights.
        if let Some(handle) = fabric {
            let imported = PeerMapping::import(
                background,
                DEVICE,
                &ShareableHandle::Fabric(handle),
                granularity,
            )
            .unwrap();
            // SAFETY: both allocations stay alive until the copy completes.
            unsafe {
                platform::copy(
                    &locked(&host, 0, granularity),
                    &at(&imported, 0, granularity),
                    &stream,
                )
                .map(drop)
                .unwrap()
            };
            stream.synchronize().unwrap();
            assert_eq!(&read(&host)[..granularity], vec![7; granularity]);
        }
        drop(creator);
    })
}

/// The kernels of the launch, capture and rebind tests (`fixtures/kernels.ptx`).
const KERNELS: &[u8] = include_bytes!("fixtures/kernels.ptx");

/// The cluster kernel of the launch test (`fixtures/cluster.ptx`), for a
/// device that launches clusters.
const CLUSTER_KERNELS: &[u8] = include_bytes!("fixtures/cluster.ptx");

/// The source of the binary-image tests' kernel (`fixtures/add_constant.cu`).
const ADD_CONSTANT: &str = include_str!("fixtures/add_constant.cu");

/// The source of the multicast window's peer kernels (`fixtures/peer_reduce.cu`).
const PEER_REDUCE: &str = include_str!("fixtures/peer_reduce.cu");

/// The words of `buffer`, read after the writing stream was synchronized.
fn words(buffer: &PinnedBuffer) -> Vec<u32> {
    let bytes = read(buffer);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// A library of [`KERNELS`] on `device`.
fn kernels(background: &Background, device: &Device) -> Library {
    Library::load(background, device, KERNELS).unwrap()
}

/// Candidate NVRTC shared-library names probed in order so tests do not break across CUDA major
/// upgrades (unversioned symlink first, then CUDA 13 and CUDA 12 sonames).
const NVRTC_CANDIDATES: &[&str] = &["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"];

/// `nvrtcResult`'s `NVRTC_SUCCESS`.
const NVRTC_SUCCESS: c_int = 0;

/// Loads NVRTC from the first available candidate library name on the dynamic loader's search path.
fn load_nvrtc() -> libloading::Library {
    let mut errors = Vec::with_capacity(NVRTC_CANDIDATES.len());
    for &soname in NVRTC_CANDIDATES {
        // SAFETY: loading NVRTC runs only its own initializers.
        match unsafe { libloading::Library::new(soname) } {
            Ok(library) => return library,
            Err(error) => errors.push(format!("{soname}: {error}")),
        }
    }
    panic!("NVRTC could not be loaded from any candidate ({errors:?})");
}

/// [`ADD_CONSTANT`] compiled by NVRTC into a cubin for `device`'s compute
/// capability: a binary image, NUL bytes included.
fn add_constant_cubin(device: &Device) -> Vec<u8> {
    cubin(device, ADD_CONSTANT, c"add_constant.cu")
}

/// CUDA `source` compiled by NVRTC into a cubin for `device`'s compute
/// capability.
fn cubin(device: &Device, source: &str, name: &std::ffi::CStr) -> Vec<u8> {
    type Program = *mut c_void;
    type Create = unsafe extern "C" fn(
        *mut Program,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int;
    type Compile = unsafe extern "C" fn(Program, c_int, *const *const c_char) -> c_int;
    type Size = unsafe extern "C" fn(Program, *mut usize) -> c_int;
    type Read = unsafe extern "C" fn(Program, *mut c_char) -> c_int;
    type Destroy = unsafe extern "C" fn(*mut Program) -> c_int;

    let nvrtc = load_nvrtc();
    // SAFETY: each signature is the `nvrtc.h` prototype of the symbol.
    let (create, compile, log_size, log, cubin_size, cubin, destroy) = unsafe {
        (
            *nvrtc.get::<Create>(b"nvrtcCreateProgram").unwrap(),
            *nvrtc.get::<Compile>(b"nvrtcCompileProgram").unwrap(),
            *nvrtc.get::<Size>(b"nvrtcGetProgramLogSize").unwrap(),
            *nvrtc.get::<Read>(b"nvrtcGetProgramLog").unwrap(),
            *nvrtc.get::<Size>(b"nvrtcGetCUBINSize").unwrap(),
            *nvrtc.get::<Read>(b"nvrtcGetCUBIN").unwrap(),
            *nvrtc.get::<Destroy>(b"nvrtcDestroyProgram").unwrap(),
        )
    };

    let source = CString::new(source).unwrap();
    let (major, minor) = device.architecture();
    let architecture = CString::new(format!("--gpu-architecture=sm_{major}{minor}")).unwrap();
    let options = [architecture.as_ptr()];
    let mut program: Program = std::ptr::null_mut();
    // SAFETY: the source and name are NUL-terminated and outlive the call; no
    // headers are given; NVRTC writes the program handle.
    let created = unsafe {
        create(
            &mut program,
            source.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    assert_eq!(created, NVRTC_SUCCESS, "nvrtcCreateProgram");

    // SAFETY: the program is live and the option array holds one C string.
    let compiled = unsafe { compile(program, 1, options.as_ptr()) };
    let mut size = 0;
    // SAFETY: NVRTC writes the log's size, NUL included.
    assert_eq!(unsafe { log_size(program, &mut size) }, NVRTC_SUCCESS);
    let mut text = vec![0u8; size.max(1)];
    // SAFETY: the buffer holds the log's size.
    let logged = unsafe { log(program, text.as_mut_ptr().cast()) };
    assert_eq!(logged, NVRTC_SUCCESS);
    assert_eq!(
        compiled,
        NVRTC_SUCCESS,
        "NVRTC refused {architecture:?}: {}",
        String::from_utf8_lossy(&text)
    );

    // SAFETY: NVRTC writes the cubin's size, then the cubin into a buffer of it.
    assert_eq!(unsafe { cubin_size(program, &mut size) }, NVRTC_SUCCESS);
    let mut image = vec![0u8; size];
    // SAFETY: the buffer holds the cubin's size.
    let read = unsafe { cubin(program, image.as_mut_ptr().cast()) };
    assert_eq!(read, NVRTC_SUCCESS);
    // SAFETY: the program is NVRTC's and destroyed once.
    unsafe { destroy(&mut program) };
    image
}

/// A binary library image (a cubin, compiled for the device it loads on)
/// contains NUL bytes, which the driver reads by the image's own headers; it
/// loads and its kernel runs.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn libraries_load_a_binary_image_and_launch_its_kernel() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = Device::new(DEVICE).unwrap();
        assert!(matches!(
            Library::load(background, &device, &[]),
            Err(Error::InvalidArgument(_))
        ));

        let library = Library::load(background, &device, &add_constant_cubin(&device)).unwrap();
        let add_constant = library.kernel("add_constant").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let storage = DeviceAllocation::linear(background, DEVICE, 32).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 32).unwrap();

        // SAFETY: the fill and the copy lie inside the allocation; the launch's
        // parameters are the kernel's, and the value they point at outlives it.
        unsafe { platform::fill_u32(&at(&storage, 0, 32), 1, &stream).map(drop) }.unwrap();
        let mut out = storage.address();
        let mut value = 2u32;
        let mut parameters: [*mut c_void; 2] = [(&raw mut out).cast(), (&raw mut value).cast()];
        // SAFETY: `parameters` matches `add_constant(u64, u32)` and `storage`
        // outlives the synchronization below.
        unsafe {
            add_constant.launch_ex(
                &stream,
                &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                &mut parameters,
            )
        }
        .unwrap();
        // SAFETY: the copy reads the allocation into the pinned buffer of the same
        // size.
        unsafe { platform::copy(&locked(&host, 0, 32), &at(&storage, 0, 32), &stream).map(drop) }
            .unwrap();
        stream.synchronize().unwrap();

        assert_eq!(words(&host), vec![3; 8]);
    })
}

/// One launch carries a three-dimensional grid and block, the dynamic
/// shared-memory size its program asks for, a thread-block cluster with its
/// scheduling policy, programmatic dependent launch and cooperative launch;
/// the kernel sees each of them.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn launch_ex_carries_the_grid_shared_memory_and_launch_attributes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = Device::new(DEVICE).unwrap();
        let library = kernels(background, &device);
        let report = library.kernel("report").unwrap();
        // Above 48 KiB a launch needs the function's attribute raised first.
        report
            .set_attribute(
                background,
                FunctionAttribute::MaxDynamicSharedMemory,
                64 << 10,
            )
            .unwrap();

        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let blocks = 8;
        let storage =
            DeviceAllocation::linear(background, DEVICE, 7 * 4 * blocks as usize).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 7 * 4 * blocks as usize).unwrap();
        let mut out = storage.address();
        let mut parameters: [*mut c_void; 1] = [(&raw mut out).cast()];

        let config = LaunchConfig {
            grid: [2, 2, 2],
            block: [2, 1, 1],
            shared_memory: 64 << 10,
            ..LaunchConfig::default()
        };
        // SAFETY: the allocation holds one seven-word record per block; the
        // parameter matches `report(u64)` and outlives the launch and sync.
        unsafe {
            platform::fill_u8(&at(&storage, 0, 7 * 4 * blocks as usize), 0xff, &stream)
                .map(drop)
                .unwrap();
            report.launch_ex(&stream, &config, &mut parameters).unwrap();
            platform::copy(
                &locked(&host, 0, 7 * 4 * blocks as usize),
                &at(&storage, 0, 7 * 4 * blocks as usize),
                &stream,
            )
            .map(drop)
        }
        .unwrap();
        stream.synchronize().unwrap();

        let observed = words(&host);
        for block in 0..blocks as u32 {
            let record = &observed[block as usize * 7..][..7];
            let (x, y, z) = (block % 2, block / 2 % 2, block / 4);
            assert_eq!(
                record,
                [x, y, z, 0, 0, 0, 64 << 10],
                "block {block} reports its launch"
            );
        }

        // Programmatic dependent launch and cooperative launch are attributes of
        // the same launch call; a single block executes each.
        for config in [
            LaunchConfig {
                grid: [1, 1, 1],
                block: [1, 1, 1],
                pdl: true,
                ..LaunchConfig::default()
            },
            LaunchConfig {
                grid: [1, 1, 1],
                block: [1, 1, 1],
                cooperative: true,
                ..LaunchConfig::default()
            },
        ] {
            // SAFETY: as above; the record at the allocation's start is inside it
            // and `parameters` matches `report(u64)`.
            unsafe {
                platform::fill_u8(&at(&storage, 0, 28), 0xff, &stream)
                    .map(drop)
                    .unwrap();
                report.launch_ex(&stream, &config, &mut parameters).unwrap();
                platform::copy(&locked(&host, 0, 28), &at(&storage, 0, 28), &stream)
                    .map(drop)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(words(&host)[..7], [0, 0, 0, 0, 0, 0, 0], "{config:?}");
        }

        // A cluster is one launch attribute more, on a device that launches
        // clusters. The kernel reads the cluster's own registers, so a launch that
        // dropped the attribute cannot pass: without it every block is a cluster
        // of one.
        if DEVICE.attribute(DeviceAttribute::ClusterLaunch).unwrap() != 0 {
            let clustered = Library::load(background, &device, CLUSTER_KERNELS).unwrap();
            let cluster = clustered.kernel("report_cluster").unwrap();
            let config = LaunchConfig {
                grid: [2, 2, 1],
                block: [1, 1, 1],
                cluster: Some(Cluster::new([2, 1, 1])),
                ..LaunchConfig::default()
            };
            // The launch writes one record of eight words per block of its grid,
            // and only that many: the pinned buffer still holds the earlier
            // section's records beyond them.
            let records = 4 * 8 * 4;
            // SAFETY: four records of eight words lie in the allocation and
            // `parameters` matches `report_cluster(u64)`.
            unsafe {
                platform::fill_u8(&at(&storage, 0, records), 0xff, &stream)
                    .map(drop)
                    .unwrap();
                cluster
                    .launch_ex(&stream, &config, &mut parameters)
                    .unwrap();
                platform::copy(
                    &locked(&host, 0, records),
                    &at(&storage, 0, records),
                    &stream,
                )
                .map(drop)
                .unwrap();
            }
            stream.synchronize().unwrap();
            let observed = words(&host);
            let written = &observed[..records / 4];
            for (block, record) in written.as_chunks::<8>().0.iter().enumerate() {
                let block = block as u32;
                let (x, y) = (block % 2, block / 2);
                // The grid's block, the block's place inside its cluster (two
                // blocks wide, so the cluster-local x is the grid x modulo two),
                // its rank inside the cluster, the cluster's own dimensions, and
                // the thread's x index.
                assert_eq!(
                    *record,
                    [x, y, x, 0, x, 2, 1, 0],
                    "block {block} of a clustered launch"
                );
            }
        }
    })
}

/// Recapture rebuilds a graph from a new capture, so a program whose node
/// count changed gets a new executable; the previous one keeps replaying what
/// it captured.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn recapture_builds_an_executable_of_the_new_capture() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = Device::new(DEVICE).unwrap();
        let library = kernels(background, &device);
        let write = library.kernel("write").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let storage = DeviceAllocation::linear(background, DEVICE, 32).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 32).unwrap();
        let mut out = storage.address();

        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
        let mut one = 1u32;
        let mut parameters: [*mut c_void; 2] = [(&raw mut out).cast(), (&raw mut one).cast()];
        // SAFETY: `parameters` matches `write(u64, u32)` and `storage` outlives
        // every replay of the captured graph.
        unsafe {
            write.launch_ex(
                &stream,
                &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                &mut parameters,
            )
        }
        .unwrap();
        let before = capture.end().unwrap();
        let before_exec = before.instantiate(background).unwrap();
        assert_eq!(before.node_count(background).unwrap(), 1);

        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
        let mut two = 2u32;
        let mut three = 3u32;
        for value in [&mut two, &mut three] {
            let mut parameters: [*mut c_void; 2] =
                [(&raw mut out).cast(), (&raw mut *value).cast()];
            // SAFETY: `parameters` matches `write(u64, u32)` and `storage` outlives
            // every replay of the captured graph.
            unsafe {
                write.launch_ex(
                    &stream,
                    &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                    &mut parameters,
                )
            }
            .unwrap();
        }
        let after = capture.end().unwrap();
        assert_eq!(after.node_count(background).unwrap(), 2);
        let after_exec = after.instantiate(background).unwrap();

        before_exec.launch(&stream).unwrap();
        after_exec.launch(&stream).unwrap();
        // SAFETY: the copy reads the allocation into the pinned buffer.
        unsafe { platform::copy(&locked(&host, 0, 32), &at(&storage, 0, 32), &stream).map(drop) }
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            words(&host),
            vec![3; 8],
            "the recaptured executable ran, and the earlier one still replays"
        );
    })
}

/// `write` compiled from another source: it stores its value plus 100, the same
/// parameters taken, as a kernel compiled again from an edited source is.
const EDITED_WRITE: &str = ".version 8.0
.target sm_50
.address_size 64

.visible .entry write(.param .u64 out, .param .u32 value)
{
    .reg .u64 %rd<3>;
    .reg .u32 %r<4>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [value];
    add.u32 %r3, %r1, 100;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd2, %rd1, %rd2;
    st.global.u32 [%rd2], %r3;
    ret;
}
";

/// A copy of a template whose kernel node launches another function of the
/// same parameters computes that function over the node's own grid and
/// arguments, with the block the copy states, while the template's executable,
/// instantiated before the copy was made, keeps launching what it captured.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_copy_of_a_template_launches_another_function_at_its_kernel_nodes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = Device::new(DEVICE).unwrap();
        let library = kernels(background, &device);
        let write = library.kernel("write").unwrap();
        let edited = Library::load(background, &device, EDITED_WRITE.as_bytes()).unwrap();
        let edited_write = edited.kernel("write").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let storage = DeviceAllocation::linear(background, DEVICE, 64).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 64).unwrap();
        let mut out = storage.address();

        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
        let mut five = 5u32;
        let mut parameters: [*mut c_void; 2] = [(&raw mut out).cast(), (&raw mut five).cast()];
        // SAFETY: `parameters` matches `write(u64, u32)` and `storage` outlives
        // every replay of the captured graph.
        unsafe {
            write.launch_ex(
                &stream,
                &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                &mut parameters,
            )
        }
        .unwrap();
        let captured = capture.end().unwrap();
        let kept = captured.instantiate(background).unwrap();

        // The copy's node launches the edited function over sixteen threads.
        let retarget = platform::Retarget {
            function: &edited_write,
            block: [16, 1, 1],
            shared_memory: 0,
        };
        let (copy, replaced) = captured
            .with_functions(background, &[(&write, retarget)])
            .unwrap();
        assert_eq!(replaced, 1);
        let copied = copy.instantiate(background).unwrap();

        let launched = |exec: &platform::GraphExec| {
            // SAFETY: the fill and the copy address the allocation and the pinned buffer.
            unsafe { platform::fill_u32(&at(&storage, 0, 64), 0, &stream).map(drop) }.unwrap();
            exec.launch(&stream).unwrap();
            // SAFETY: the copy reads the allocation into the pinned buffer.
            unsafe {
                platform::copy(&locked(&host, 0, 64), &at(&storage, 0, 64), &stream).map(drop)
            }
            .unwrap();
            stream.synchronize().unwrap();
            words(&host)
        };
        assert_eq!(
            launched(&copied),
            vec![105; 16],
            "the copy runs the edited function"
        );
        let mut captured_words = vec![5; 8];
        captured_words.extend([0; 8]);
        assert_eq!(
            launched(&kept),
            captured_words,
            "the kept executable runs what it captured"
        );
    })
}

/// An executable takes a new capture of its own topology in place: its next
/// launch runs the new capture's arguments, with no instantiation.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn an_executable_takes_a_capture_of_its_topology_in_place() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = Device::new(DEVICE).unwrap();
        let library = kernels(background, &device);
        let write = library.kernel("write").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let storage = DeviceAllocation::linear(background, DEVICE, 32).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 32).unwrap();
        let mut out = storage.address();

        let mut captured = |value: u32| {
            let mut value = value;
            let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
            let mut parameters: [*mut c_void; 2] = [(&raw mut out).cast(), (&raw mut value).cast()];
            // SAFETY: `parameters` matches `write(u64, u32)` and `storage` outlives
            // every replay of the captured graph.
            unsafe {
                write.launch_ex(
                    &stream,
                    &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                    &mut parameters,
                )
            }
            .unwrap();
            capture.end().unwrap()
        };
        let first = captured(5);
        let second = captured(9);
        let exec = first.instantiate(background).unwrap();

        exec.update(background, &second).unwrap();
        exec.launch(&stream).unwrap();
        // SAFETY: the copy reads the allocation into the pinned buffer.
        unsafe { platform::copy(&locked(&host, 0, 32), &at(&storage, 0, 32), &stream).map(drop) }
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            words(&host),
            vec![9; 8],
            "the updated executable ran the new capture"
        );
    })
}

/// What an executable costs as the graph it runs grows: the host time of its
/// instantiation (`cuGraphInstantiate`), of an update of an executable of the
/// same topology in place (`cuGraphExecUpdate`), and the device memory the
/// instantiation takes, for graphs of 64 to 8192 kernel nodes. Printed as one
/// JSON line per size; the update holds because both graphs are one topology.
#[test]
#[ignore = "[hw:benchmark] requires a CUDA device; a measurement"]
fn instantiation_and_update_costs_by_node_count() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = Device::new(DEVICE).unwrap();
        let library = kernels(background, &device);
        let write = library.kernel("write").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let storage = DeviceAllocation::linear(background, DEVICE, 32).unwrap();
        let mut out = storage.address();

        // A chain of `nodes` launches of the one kernel, each writing `value`.
        let mut captured = |nodes: usize, value: u32| {
            let mut value = value;
            let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
            for _ in 0..nodes {
                let mut parameters: [*mut c_void; 2] =
                    [(&raw mut out).cast(), (&raw mut value).cast()];
                // SAFETY: `parameters` matches `write(u64, u32)` and `storage`
                // outlives every replay of the captured graph.
                unsafe {
                    write.launch_ex(
                        &stream,
                        &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                        &mut parameters,
                    )
                }
                .unwrap();
            }
            capture.end().unwrap()
        };

        for nodes in [64, 256, 1024, 4096, 8192] {
            let first = captured(nodes, 1);
            let second = captured(nodes, 2);
            assert_eq!(first.node_count(background).unwrap(), nodes);
            assert_eq!(second.node_count(background).unwrap(), nodes);

            let free = DEVICE.memory_info().unwrap().free;
            let began = std::time::Instant::now();
            let exec = first.instantiate(background).unwrap();
            let instantiate = began.elapsed();
            let bytes = free.saturating_sub(DEVICE.memory_info().unwrap().free);

            // Verify the initial executable writes `1` before the in-place update replaces it with `2`.
            exec.launch(&stream).unwrap();
            let mut initial = [0u8; 32];
            // SAFETY: `storage` holds 32 bytes and outlives `copy_to_host`'s synchronization.
            platform::copy_to_host(
                background,
                &mut initial,
                &unsafe { at(&storage, 0, 32) },
                &stream,
            )
            .unwrap();
            assert_eq!(
                initial
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word))
                    .collect::<Vec<_>>(),
                vec![1u32; 8],
                "initial {nodes}-node graph must write 1"
            );

            let began = std::time::Instant::now();
            exec.update(background, &second).unwrap();
            let update = began.elapsed();

            exec.launch(&stream).unwrap();
            let mut updated = [0u8; 32];
            // SAFETY: `storage` holds 32 bytes and outlives `copy_to_host`'s synchronization.
            platform::copy_to_host(
                background,
                &mut updated,
                &unsafe { at(&storage, 0, 32) },
                &stream,
            )
            .unwrap();
            assert_eq!(
                updated
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word))
                    .collect::<Vec<_>>(),
                vec![2u32; 8],
                "in-place cuGraphExecUpdate on {nodes}-node graph must write updated value 2"
            );
            println!(
                "{{\"nodes\":{nodes},\"instantiate_us\":{},\"update_us\":{},\"bytes\":{bytes}}}",
                instantiate.as_micros(),
                update.as_micros()
            );
        }
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn the_sticky_error_probe_returns_from_another_thread() {
    let _driver = exclusive_driver();
    let context = PrimaryContext::retain(DEVICE).unwrap();
    // Warm the probe on this thread, where the context is current.
    assert!(context.sticky_error().unwrap().is_none());
    // The control thread probes a device whose context it has never entered.
    let elsewhere = context.clone();
    let poisoned =
        std::thread::spawn(move || elsewhere.sticky_error().map(|error| error.is_some()))
            .join()
            .unwrap()
            .unwrap();
    assert!(
        !poisoned,
        "a healthy context must not read as sticky from a thread that has not entered it"
    );
}

/// One rank of [`two_ranks_exchange_blocks_and_reduce_across_their_group`],
/// run on its own thread as a worker process gives every device one.
///
/// Rank `r` sends block `j` of two `u32` elements as `[100·j + 10·r, + 1]`, so
/// both the block's owner and the sender are visible in what each rank reads
/// back after the exchange.
fn two_rank_half(background: &Background, rank: i32, id: UniqueId) -> Result<(), String> {
    let device = DeviceId(rank);
    let mut group = Communicator::init(background, device, 2, rank, None, &id)
        .map_err(|error| error.to_string())?;
    assert_eq!((group.rank(), group.size()), (rank, 2));

    let stream = Stream::with_least_priority(device).map_err(|error| error.to_string())?;
    let send =
        DeviceAllocation::linear(background, device, 16).map_err(|error| error.to_string())?;
    let recv =
        DeviceAllocation::linear(background, device, 16).map_err(|error| error.to_string())?;
    let host = PinnedBuffer::new(background, device, 16).map_err(|error| error.to_string())?;

    let mut pattern = [[0u8; 4]; 4];
    for (element, chunk) in pattern.iter_mut().enumerate() {
        let value = 100 * (element / 2) as u32 + 10 * rank as u32 + (element % 2) as u32;
        *chunk = value.to_ne_bytes();
    }
    // SAFETY: the host array is live and the stream is synchronized below.
    unsafe {
        platform::copy_from_host(
            background,
            &at(&send, 0, 16),
            pattern.as_flattened(),
            &stream,
        )
        .map(drop)
        .map_err(|error| error.to_string())?;
        platform::fill_u32(&at(&recv, 0, 16), 0, &stream)
            .map(drop)
            .map_err(|error| error.to_string())?;
    }

    // The group is reached through a shared reference, as a worker's ranks reach it.
    // SAFETY: both allocations outlive the synchronization below, which the collectives precede.
    let (send_range, recv_range) = unsafe { (at(&send, 0, 16), at(&recv, 0, 16)) };
    group
        .all_to_all(
            &stream,
            &send_range,
            &recv_range,
            2,
            platform::DataType::Uint32,
        )
        .map_err(|error| error.to_string())?;
    // Sum the exchanged window across the group, in place.
    group
        .all_reduce(
            &stream,
            &recv_range,
            &recv_range,
            4,
            platform::DataType::Uint32,
            ReduceOp::Sum,
        )
        .map_err(|error| error.to_string())?;
    // SAFETY: the copy fills the pinned buffer and the stream is synchronized.
    unsafe { platform::copy(&locked(&host, 0, 16), &at(&recv, 0, 16), &stream).map(drop) }
        .map_err(|error| error.to_string())?;
    stream.synchronize().map_err(|error| error.to_string())?;

    // Rank r read `[100·r, 100·r + 1, 100·r + 10, 100·r + 11]`; summed over
    // two ranks that is the same on both, and wrong block order, a wrong
    // per-peer count or a single rank's data all give a different line.
    let words: Vec<u32> = read(&host)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_ne_bytes(*word))
        .collect();
    assert_eq!(words, [100, 102, 120, 122], "rank {rank}");

    group
        .try_destroy(background)
        .map_err(|error| error.to_string())
}

/// Two ranks in one process, one thread per device: the shape the
/// workers of one process run a world's groups in, and the only test here that would catch a
/// collective's per-peer count being confused with a buffer's element count.
#[test]
#[ignore = "[hw:gpu4] requires two CUDA devices and NCCL"]
fn two_ranks_exchange_blocks_and_reduce_across_their_group() {
    let _driver = exclusive_driver();
    let devices = DeviceId::count().unwrap();
    assert!(
        devices >= 2,
        "the exchange needs two CUDA devices, and {devices} are visible"
    );
    let id = UniqueId::new().unwrap();
    let ranks: Vec<_> = (0..2)
        .map(|rank| crate::spawn_background(move |background| two_rank_half(background, rank, id)))
        .collect();
    for (rank, handle) in ranks.into_iter().enumerate() {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => panic!("rank {rank}: {error}"),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

/// Converts an `f32` value (exact representable BF16 inputs) to its BF16 bit pattern.
fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let round = 0x7fff + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn local_all_reduce_rank(
    background: &Background,
    rank: i32,
    size: i32,
    id: UniqueId,
) -> Result<(), String> {
    let device = DeviceId(rank);
    let mut comm =
        Communicator::init_local(background, device, size, rank, &id).map_err(|e| e.to_string())?;
    let stream = Stream::with_least_priority(device).map_err(|e| e.to_string())?;

    const HIDDEN: usize = 5120;
    const MAX_ELEMS: usize = 768 * HIDDEN;
    let max_f32_bytes = MAX_ELEMS * 4;
    let max_bf16_bytes = MAX_ELEMS * 2;

    let d_src_f32 =
        DeviceAllocation::linear(background, device, max_f32_bytes).map_err(|e| e.to_string())?;
    let d_dst_f32 =
        DeviceAllocation::linear(background, device, max_f32_bytes).map_err(|e| e.to_string())?;
    let d_bf16 =
        DeviceAllocation::linear(background, device, max_bf16_bytes).map_err(|e| e.to_string())?;
    let h_f32 = PinnedBuffer::new(background, device, max_f32_bytes).map_err(|e| e.to_string())?;
    let h_bf16 =
        PinnedBuffer::new(background, device, max_bf16_bytes).map_err(|e| e.to_string())?;

    let rank_sum: f32 = (0..size).map(|r| (r + 1) as f32 * 0.25).sum();

    // 1. Mixed-size eager `ncclAllReduce` sequence spanning small and multi-megabyte messages
    //    without resetting communicator state between calls; tests both out-of-place (F32) and
    //    in-place (BF16) reductions.
    for &rows in &[4usize, 16, 64, 128, 192, 512, 768, 32, 4] {
        let count = rows * HIDDEN;
        let f32_bytes = count * 4;
        let bf16_bytes = count * 2;

        let mut host_f32 = vec![0u8; f32_bytes];
        let mut host_bf16 = vec![0u8; bf16_bytes];
        for i in 0..count {
            let v = (rank + 1) as f32 * 0.25 + (i % 11) as f32 * 0.125;
            host_f32[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
            host_bf16[i * 2..(i + 1) * 2].copy_from_slice(&f32_to_bf16_bits(v).to_ne_bytes());
        }
        // SAFETY: source slices stay alive through stream synchronization below.
        unsafe {
            platform::copy_from_host(
                background,
                &at(&d_src_f32, 0, f32_bytes),
                &host_f32,
                &stream,
            )
            .map(drop)
            .map_err(|e| e.to_string())?;
            platform::copy_from_host(background, &at(&d_bf16, 0, bf16_bytes), &host_bf16, &stream)
                .map(drop)
                .map_err(|e| e.to_string())?;
            platform::fill_u8(&at(&d_dst_f32, 0, f32_bytes), 0, &stream)
                .map(drop)
                .map_err(|e| e.to_string())?;
        }

        // SAFETY: the allocations outlive the synchronization below, which the collectives
        // precede.
        let (src_f32, dst_f32, buf_bf16) = unsafe {
            (
                at(&d_src_f32, 0, f32_bytes),
                at(&d_dst_f32, 0, f32_bytes),
                at(&d_bf16, 0, bf16_bytes),
            )
        };

        comm.all_reduce(
            &stream,
            &src_f32,
            &dst_f32,
            count,
            platform::DataType::Float32,
            ReduceOp::Sum,
        )
        .map_err(|e| e.to_string())?;
        comm.all_reduce(
            &stream,
            &buf_bf16,
            &buf_bf16,
            count,
            platform::DataType::Bfloat16,
            ReduceOp::Sum,
        )
        .map_err(|e| e.to_string())?;

        // SAFETY: pinned buffers are synchronized below before reading.
        unsafe {
            platform::copy(
                &locked(&h_f32, 0, f32_bytes),
                &at(&d_dst_f32, 0, f32_bytes),
                &stream,
            )
            .map(drop)
            .map_err(|e| e.to_string())?;
            platform::copy(
                &locked(&h_bf16, 0, bf16_bytes),
                &at(&d_bf16, 0, bf16_bytes),
                &stream,
            )
            .map(drop)
            .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        // SAFETY: stream has been synchronized.
        let got_f32 = unsafe { &h_f32.as_slice()[..f32_bytes] };
        // SAFETY: stream has been synchronized.
        let got_bf16 = unsafe { &h_bf16.as_slice()[..bf16_bytes] };
        for i in 0..count {
            let expected = rank_sum + (size as f32) * ((i % 11) as f32 * 0.125);
            let f_val = f32::from_ne_bytes(got_f32[i * 4..(i + 1) * 4].try_into().unwrap());
            let b_val = bf16_bits_to_f32(u16::from_ne_bytes(
                got_bf16[i * 2..(i + 1) * 2].try_into().unwrap(),
            ));
            if (f_val - expected).abs() > 0.0 || (b_val - expected).abs() > 0.0 {
                return Err(format!(
                    "rank {rank} rows={rows} idx={i}: expected={expected} f32={f_val} bf16={b_val}"
                ));
            }
        }
    }

    // 2. Non-Sum reduction (`ReduceOp::Max`) with an unaligned element count on the same
    //    communicator.
    {
        let fallback_vals = [(rank + 1) as f32, (rank + 10) as f32, (rank + 20) as f32];
        let fallback_bytes: Vec<u8> = fallback_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        // SAFETY: host slice lives until synchronization.
        unsafe {
            platform::copy_from_host(background, &at(&d_src_f32, 0, 12), &fallback_bytes, &stream)
                .map(drop)
                .map_err(|e| e.to_string())?;
        }
        // SAFETY: as above.
        let (range, dst) = unsafe { (at(&d_src_f32, 0, 12), at(&d_dst_f32, 0, 12)) };
        comm.all_reduce(
            &stream,
            &range,
            &dst,
            3,
            platform::DataType::Float32,
            ReduceOp::Max,
        )
        .map_err(|e| e.to_string())?;
        // SAFETY: pinned buffer synchronized below.
        unsafe {
            platform::copy(&locked(&h_f32, 0, 12), &at(&d_dst_f32, 0, 12), &stream)
                .map(drop)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        // SAFETY: stream synchronized.
        let got = unsafe { &h_f32.as_slice()[..12] };
        let expected = [size as f32, (size + 9) as f32, (size + 19) as f32];
        for (i, &exp) in expected.iter().enumerate() {
            let v = f32::from_ne_bytes(got[i * 4..(i + 1) * 4].try_into().unwrap());
            if v != exp {
                return Err(format!(
                    "fallback Max rank {rank} idx={i}: got {v} != {exp}"
                ));
            }
        }
    }

    // 3. CUDA graph capture & multi-replay interleaving medium (64*5120) and large (512*5120)
    //    `ncclAllReduce` launches.
    {
        let c1 = 64 * HIDDEN;
        let c2 = 512 * HIDDEN;
        let b1 = c1 * 4;
        let b2 = c2 * 4;
        let mut init_buf = vec![0u8; b2];
        for i in 0..c2 {
            let v = (rank + 1) as f32 * 0.25 + (i % 7) as f32 * 0.125;
            init_buf[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
        }
        // SAFETY: host slice lives until sync below.
        unsafe {
            platform::copy_from_host(background, &at(&d_src_f32, 0, b2), &init_buf, &stream)
                .map(drop)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        let capture =
            Capture::begin(background, &stream, CaptureMode::Relaxed).map_err(|e| e.to_string())?;
        // SAFETY: the allocations outlive every replay of the graph, each synchronized below.
        let (s1, r1, s2, r2) = unsafe {
            (
                at(&d_src_f32, 0, b1),
                at(&d_dst_f32, 0, b1),
                at(&d_src_f32, 0, b2),
                at(&d_dst_f32, 0, b2),
            )
        };
        for _ in 0..40 {
            comm.all_reduce(
                &stream,
                &s1,
                &r1,
                c1,
                platform::DataType::Float32,
                ReduceOp::Sum,
            )
            .map_err(|e| e.to_string())?;
            comm.all_reduce(
                &stream,
                &s2,
                &r2,
                c2,
                platform::DataType::Float32,
                ReduceOp::Sum,
            )
            .map_err(|e| e.to_string())?;
        }
        let graph = capture.end().map_err(|e| e.to_string())?;
        let exec = graph.instantiate(background).map_err(|e| e.to_string())?;

        for replay in 0..2 {
            exec.launch(&stream).map_err(|e| e.to_string())?;
            // SAFETY: pinned buffer synchronized below.
            unsafe {
                platform::copy(&locked(&h_f32, 0, b2), &at(&d_dst_f32, 0, b2), &stream).map(drop)
            }
            .map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            // SAFETY: stream synchronized.
            let got = unsafe { &h_f32.as_slice()[..b2] };
            for i in 0..c2 {
                let expected = rank_sum + (size as f32) * ((i % 7) as f32 * 0.125);
                let v = f32::from_ne_bytes(got[i * 4..(i + 1) * 4].try_into().unwrap());
                if (v - expected).abs() > 0.0 {
                    return Err(format!(
                        "graph replay {replay} rank {rank} idx={i}: got {v} != {expected}"
                    ));
                }
            }
        }
        drop(exec);
        drop(graph);
    }

    comm.try_destroy(background).map_err(|e| e.to_string())
}

/// Local multi-GPU communicator (`Communicator::init_local`) verifying exact
/// mixed-size FP32/BF16 `ncclAllReduce` (eager, non-Sum/unaligned, and 80-call CUDA graph replay)
/// on up to 4 GPUs.
#[test]
#[ignore = "[hw:gpu4] requires at least two CUDA devices and NCCL"]
fn local_communicator_reduces_mixed_sizes_eager_and_captured() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let devices = DeviceId::count().unwrap();
        assert!(
            devices >= 2,
            "local communicator test needs at least 2 CUDA devices, got {devices}"
        );
        let size = devices.min(4);
        let id = UniqueId::new().unwrap();
        let ranks: Vec<_> = (0..size)
            .map(|rank| {
                crate::spawn_background(move |background| {
                    local_all_reduce_rank(background, rank, size, id)
                })
            })
            .collect();
        for (rank, handle) in ranks.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => panic!("rank {rank}: {error}"),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        reclaim::flush(background).unwrap();
    })
}

/// The ranks of a local communicator over the devices of the host, at most
/// four, each run by `rank` on a thread of its own with the communicator's
/// unique id and a barrier of all of them.
fn on_local_ranks(
    background: &Background,
    rank: fn(&Background, i32, i32, UniqueId, &Barrier) -> Result<(), String>,
) {
    let _driver = exclusive_driver();
    let devices = DeviceId::count().unwrap();
    assert!(
        devices >= 2,
        "a local communicator test needs at least 2 CUDA devices, got {devices}"
    );
    let size = devices.min(4);
    let id = UniqueId::new().unwrap();
    let barrier = Arc::new(Barrier::new(size as usize));
    let ranks: Vec<_> = (0..size)
        .map(|index| {
            let barrier = Arc::clone(&barrier);
            crate::spawn_background(move |background| rank(background, index, size, id, &barrier))
        })
        .collect();
    for (index, handle) in ranks.into_iter().enumerate() {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => panic!("rank {index}: {error}"),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
    reclaim::flush(background).unwrap();
}

/// A local communicator over `size` devices and the heap of symmetric buffers
/// it has, which a host of NVSwitch-connected Blackwell devices always has.
fn local_heap(
    background: &Background,
    rank: i32,
    size: i32,
    id: UniqueId,
) -> Result<(Communicator, SymmetricHeap), String> {
    let comm = Communicator::init_local(background, DeviceId(rank), size, rank, &id)
        .map_err(|e| e.to_string())?;
    let heap = comm
        .symmetric()
        .ok_or("the communicator has no symmetric heap on this host")?;
    Ok((comm, heap))
}

/// A zero-filled buffer of `bytes` with 4 KiB of local memory: what the peer
/// kernels below address.
const fn zeroed(bytes: usize) -> Reservation {
    Reservation {
        bytes,
        local_bytes: 4096,
        fill: Fill::Zero,
    }
}

/// Copies the `bytes` bytes at device address `address`, which lie in `lease`, into host memory
/// through `stream`.
fn download(
    background: &Background,
    lease: &Lease,
    address: u64,
    bytes: usize,
    stream: &Stream,
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; bytes];
    let from = lease
        .narrow(address, bytes as u64)
        .map_err(|e| e.to_string())?;
    platform::copy_to_host(background, &mut out, &from, stream).map_err(|e| e.to_string())?;
    Ok(out)
}

/// Launches `function` as one grid of `blocks` blocks of `threads` threads over
/// `parameters`, each a pointer to a value of the kernel's signature.
fn launch(
    function: &platform::Function,
    stream: &Stream,
    (blocks, threads): (u32, u32),
    parameters: &mut [*mut c_void],
) -> Result<(), String> {
    // SAFETY: each caller passes the parameters of the kernel's signature, over
    // memory that stays mapped until its stream is synchronized.
    unsafe {
        function.launch_ex(
            stream,
            &LaunchConfig::new([blocks, 1, 1], [threads, 1, 1]),
            parameters,
        )
    }
    .map_err(|e| e.to_string())
}

fn peer_store_rank(
    background: &Background,
    rank: i32,
    size: i32,
    id: UniqueId,
    barrier: &Barrier,
) -> Result<(), String> {
    const OFFSET: u64 = 1 << 20;

    let (mut comm, heap) = local_heap(background, rank, size, id)?;
    let window = heap
        .reserve(background, "peer-store", zeroed(2 << 20))
        .map_err(|e| e.to_string())?;
    let ranks = size as usize;
    if window.ranks != ranks || window.unicast != window.peers + rank as u64 * window.bytes as u64 {
        return Err(format!(
            "rank {rank}'s window states {} ranks and its memory at {:#x} of peers {:#x}",
            window.ranks, window.unicast, window.peers
        ));
    }

    let device = Device::new(DeviceId(rank)).map_err(|e| e.to_string())?;
    let library = Library::load(
        background,
        &device,
        &cubin(&device, PEER_REDUCE, c"peer_reduce.cu"),
    )
    .map_err(|e| e.to_string())?;
    let store = library
        .kernel("store_to_peers")
        .map_err(|e| e.to_string())?;
    let stream = Stream::with_least_priority(DeviceId(rank)).map_err(|e| e.to_string())?;

    let marker = |from: u64| 0x5eed_0000_0000_0000 | (from << 8) | 0xa5;
    let (mut peers, mut bytes, mut offset) = (window.peers, window.bytes as u64, OFFSET);
    let (mut own, mut count, mut value) = (rank as u32, size as u32, marker(rank as u64));
    launch(
        &store,
        &stream,
        (1, 32),
        &mut [
            (&raw mut peers).cast(),
            (&raw mut bytes).cast(),
            (&raw mut offset).cast(),
            (&raw mut own).cast(),
            (&raw mut count).cast(),
            (&raw mut value).cast(),
        ],
    )?;
    stream.synchronize().map_err(|e| e.to_string())?;
    // Every rank's stores into this rank's memory completed.
    barrier.wait();

    let host =
        PinnedBuffer::new(background, DeviceId(rank), ranks * 8).map_err(|e| e.to_string())?;
    // SAFETY: the copy reads `ranks` words of this rank's lent memory into the
    // pinned buffer of that size, synchronized below.
    unsafe {
        platform::copy(
            &locked(&host, 0, ranks * 8),
            &window
                .peers_lease
                .narrow(window.unicast + OFFSET, (ranks * 8) as u64)
                .map_err(|e| e.to_string())?,
            &stream,
        )
        .map(drop)
    }
    .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let got: Vec<u64> = read(&host)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| u64::from_le_bytes(*word))
        .collect();
    let expected: Vec<u64> = (0..ranks as u64).map(marker).collect();
    if got != expected {
        return Err(format!("rank {rank} holds {got:#x?}, not {expected:#x?}"));
    }

    // The window's leases go before the communicator, whose destruction refuses while one is held.
    drop(window);
    barrier.wait();
    comm.try_destroy(background).map_err(|e| e.to_string())
}

/// A symmetric buffer maps every rank's memory side by side at `peers`, this
/// rank's own at `unicast`, and a kernel of each rank stores into every peer's
/// memory through it.
#[test]
#[ignore = "[hw:gpu4] requires at least two NVSwitch-connected CUDA devices and NCCL"]
fn every_rank_stores_into_every_peer_through_a_symmetric_buffer() {
    platform::background::run(platform::Admission::Immediate, |background| {
        on_local_ranks(background, peer_store_rank);
    })
}

/// Bits of the element type of the two-shot sum (FP32) as host bytes.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn two_shot_rank(
    background: &Background,
    rank: i32,
    size: i32,
    id: UniqueId,
    barrier: &Barrier,
) -> Result<(), String> {
    /// Bytes of each of the kernel's three slots in every rank's memory.
    const SLOT_BYTES: u64 = 1 << 20;
    const MAX_COUNT: usize = 65_536;
    /// Every launch takes the same grid, as the kernel's call counter requires.
    const GRID: (u32, u32) = (8, 256);

    let (mut comm, heap) = local_heap(background, rank, size, id)?;
    let window = heap
        .reserve(background, "two-shot", zeroed(3 * SLOT_BYTES as usize))
        .map_err(|e| e.to_string())?;
    let ranks = size as usize;
    let device = Device::new(DeviceId(rank)).map_err(|e| e.to_string())?;
    let library = Library::load(
        background,
        &device,
        &cubin(&device, PEER_REDUCE, c"peer_reduce.cu"),
    )
    .map_err(|e| e.to_string())?;
    let sum = library.kernel("two_shot_sum").map_err(|e| e.to_string())?;
    let stream = Stream::with_least_priority(DeviceId(rank)).map_err(|e| e.to_string())?;
    let x = DeviceAllocation::linear(background, DeviceId(rank), MAX_COUNT * 4)
        .map_err(|e| e.to_string())?;
    let host =
        PinnedBuffer::new(background, DeviceId(rank), MAX_COUNT * 4).map_err(|e| e.to_string())?;

    // Integer elements, zeros among them, so every order of the sum is exact.
    let input = |from: usize, i: usize| ((i + from) % 5) as f32 - 2.0;
    let total = |i: usize| (0..ranks).map(|from| input(from, i)).sum::<f32>();

    let issue = |count: usize| -> Result<(), String> {
        let (mut x, mut peers, mut multicast) = (x.address(), window.peers, window.multicast);
        let (mut bytes, mut slot_bytes, mut state) =
            (window.bytes as u64, SLOT_BYTES, window.local);
        let (mut own, mut members, mut count) = (rank as u32, size as u32, count as u64);
        launch(
            &sum,
            &stream,
            GRID,
            &mut [
                (&raw mut x).cast(),
                (&raw mut peers).cast(),
                (&raw mut multicast).cast(),
                (&raw mut bytes).cast(),
                (&raw mut slot_bytes).cast(),
                (&raw mut state).cast(),
                (&raw mut own).cast(),
                (&raw mut members).cast(),
                (&raw mut count).cast(),
            ],
        )
    };
    let upload = |count: usize| -> Result<Vec<u8>, String> {
        let values: Vec<f32> = (0..count).map(|i| input(rank as usize, i)).collect();
        let bytes = f32_bytes(&values);
        // SAFETY: `x` outlives the synchronization the caller makes before it drops.
        let lease = unsafe { at(&x, 0, bytes.len()) };
        platform::copy_from_host(background, &lease, &bytes, &stream)
            .map(drop)
            .map_err(|e| e.to_string())?;
        Ok(bytes)
    };
    let check = |count: usize, scale: f32, label: &str| -> Result<(), String> {
        // SAFETY: the copy lies inside both allocations and is synchronized
        // below.
        unsafe {
            platform::copy(&locked(&host, 0, count * 4), &at(&x, 0, count * 4), &stream).map(drop)
        }
        .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        let got = read(&host);
        for (i, word) in got[..count * 4].as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_ne_bytes(*word);
            let expected = scale * total(i);
            if value != expected {
                return Err(format!(
                    "rank {rank} {label} count {count} element {i}: {value} != {expected}"
                ));
            }
        }
        Ok(())
    };

    // Seven eager calls rotate through the three slots twice, with counts a
    // multiple of the ranks and not, one element, and the largest.
    for count in [4096, 1000, 1, MAX_COUNT, 4096, 777, 33] {
        let _bytes = upload(count)?;
        issue(count)?;
        check(count, 1.0, "eager")?;
    }

    // Three captured calls in place: the sum, then `ranks` times it, then
    // `ranks²` times it; each replay continues the slots' rotation.
    let count = 12_288;
    let capture =
        Capture::begin(background, &stream, CaptureMode::Relaxed).map_err(|e| e.to_string())?;
    for _ in 0..3 {
        issue(count)?;
    }
    let graph = capture.end().map_err(|e| e.to_string())?;
    let exec = graph.instantiate(background).map_err(|e| e.to_string())?;
    let scale = (ranks * ranks) as f32;
    for _ in 0..2 {
        let _bytes = upload(count)?;
        exec.launch(&stream).map_err(|e| e.to_string())?;
        check(count, scale, "replayed")?;
    }
    drop(exec);
    drop(graph);

    // The window's leases go before the communicator, whose destruction refuses while one is held.
    drop(window);
    barrier.wait();
    comm.try_destroy(background).map_err(|e| e.to_string())
}

/// A barrier-free two-shot sum (the Lamport protocol: every rank stores its part
/// of a shard straight into the memory of the rank that reduces it, through the
/// buffer's `peers`, and that rank broadcasts the shard's sum through
/// `multicast`) reduces exactly across eager calls and replays of a captured
/// graph.
#[test]
#[ignore = "[hw:gpu4] requires at least two NVSwitch-connected CUDA devices and NCCL"]
fn a_barrier_free_two_shot_sum_reduces_through_a_symmetric_buffer() {
    platform::background::run(platform::Admission::Immediate, |background| {
        on_local_ranks(background, two_shot_rank);
    })
}

/// A lease held by issued work stays with its owner until the device ran everything queued on the
/// stream before the work was dropped: a launch's memory stays leased while the launch may still
/// run, however soon the host call that issued it returned.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_lease_returned_behind_a_stream_is_held_until_the_stream_passes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let side = Stream::with_least_priority(DEVICE).unwrap();
        let flag = DeviceAllocation::linear(background, DEVICE, 4).unwrap();
        // SAFETY: the flag lies inside `flag`, which outlives the synchronizations below.
        let flag_word = unsafe { at(&flag, 0, 4) };
        platform::fill_u32(&flag_word, 0, &stream)
            .map(drop)
            .unwrap();
        stream.synchronize().unwrap();

        // The stream waits for the flag: what a launch still running is to the lease.
        stream
            .wait_value32(&flag_word, 1, WaitValue::Equal)
            .map(drop)
            .unwrap();
        let lender = platform::Lender::new();
        // SAFETY: the range is the flag's, which the test keeps for as long as the lease exists.
        let lease = unsafe { lender.lease(DeviceRange::from(&flag)) };
        let mut issued = Event::recording(&stream);
        issued.hold(lease);
        drop(issued);

        // Synchronize deterministically with the single reclaimer thread via FIFO sentinel releases
        // (each triggering a non-blocking `poll_parked` pass) rather than sleeping on wall-clock time.
        for _ in 0..4 {
            let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
            reclaim::defer(move |_background| {
                let _ = done_tx.send(());
                Ok(())
            });
            done_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("reclaimer processed sentinel");
            assert_eq!(
                lender.leases(),
                1,
                "the lease is held while the stream waits"
            );
        }

        side.write_value32(&flag_word, 1).unwrap().wait().unwrap();
        stream.synchronize().unwrap();
        reclaim::flush(background).unwrap();
        assert_eq!(
            lender.leases(),
            0,
            "the lease returns once the stream passed"
        );
    })
}

fn filled_buffers_rank(
    background: &Background,
    rank: i32,
    size: i32,
    id: UniqueId,
    barrier: &Barrier,
) -> Result<(), String> {
    /// The byte of every rank's memory the multicast stores land at.
    const OFFSET: u64 = 4096;

    let (mut comm, heap) = local_heap(background, rank, size, id)?;
    let ranks = size as usize;
    let halves = Reservation {
        bytes: 3 << 20,
        local_bytes: 256,
        fill: Fill::Bits16(0x8000),
    };
    let words = Reservation {
        bytes: 1 << 20,
        local_bytes: 0,
        fill: Fill::Bits32(0x8000_0000),
    };

    // Every rank reserves both names at once; each name is one buffer, the
    // same on a second reservation, of the reservation's bytes in whole
    // granules.
    let half = heap
        .reserve(background, "halves", halves)
        .map_err(|e| e.to_string())?;
    let word = heap
        .reserve(background, "words", words)
        .map_err(|e| e.to_string())?;
    let again = heap
        .reserve(background, "halves", halves)
        .map_err(|e| e.to_string())?;
    let found = heap.reserved("halves", halves);
    let same = |a: &platform::SymmetricWindow, b: &platform::SymmetricWindow| {
        a.unicast == b.unicast
            && a.multicast == b.multicast
            && a.peers == b.peers
            && a.rank == b.rank
            && a.ranks == b.ranks
            && a.bytes == b.bytes
            && a.local == b.local
            && a.local_bytes == b.local_bytes
    };
    if !same(&again, &half)
        || !found.as_ref().is_some_and(|w| same(w, &half))
        || half.unicast == word.unicast
    {
        return Err(format!(
            "rank {rank}: `halves` is {half:?}, then {again:?}, found {found:?}; `words` is {word:?}"
        ));
    }
    let extent = heap.extent(halves.bytes).map_err(|e| e.to_string())?;
    if half.bytes != extent
        || extent < halves.bytes
        || half.ranks != ranks
        || half.rank != rank as usize
    {
        return Err(format!(
            "rank {rank}: `halves` maps {half:?} for an extent of {extent}"
        ));
    }
    if word.local != 0 || word.local_bytes != 0 || half.local_bytes != 256 {
        return Err(format!("rank {rank}: local memory {half:?} and {word:?}"));
    }

    // A reservation of a made name that states another buffer (a generation whose kernel
    // resized it) is a buffer of its own, of its own extent, and the first stays as it was.
    let resized = Reservation {
        bytes: 5 << 20,
        ..halves
    };
    let wider = heap
        .reserve(background, "halves", resized)
        .map_err(|e| e.to_string())?;
    let first = heap.reserved("halves", halves);
    if wider.unicast == half.unicast
        || wider.bytes != heap.extent(resized.bytes).map_err(|e| e.to_string())?
        || !first.as_ref().is_some_and(|w| same(w, &half))
    {
        return Err(format!(
            "rank {rank}: `halves` resized is {wider:?} beside {half:?}, found {first:?}"
        ));
    }
    drop((wider, first));

    // The fill is visible in every rank's memory through `peers`, from its
    // first and last words, and the local memory is zeroed.
    let stream = Stream::with_least_priority(DeviceId(rank)).map_err(|e| e.to_string())?;
    for peer in 0..ranks as u64 {
        for (window, pattern) in [
            (&half, [0x00, 0x80, 0x00, 0x80]),
            (&word, [0x00, 0x00, 0x00, 0x80]),
        ] {
            let base = window.peers + peer * window.bytes as u64;
            for at in [base, base + window.bytes as u64 - 64] {
                let got = download(background, &window.peers_lease, at, 64, &stream)?;
                if got.as_chunks::<4>().0.iter().any(|bytes| *bytes != pattern) {
                    return Err(format!(
                        "rank {rank} reads {got:x?} of rank {peer} at {at:#x}"
                    ));
                }
            }
        }
    }
    let local = download(
        background,
        &half.local_lease,
        half.local,
        half.local_bytes,
        &stream,
    )?;
    if local.iter().any(|&byte| byte != 0) {
        return Err(format!("rank {rank}'s local memory holds {local:x?}"));
    }
    // Every rank read the fill before any rank stores over it.
    barrier.wait();

    // A store through `multicast` lands in every rank's memory.
    let device = Device::new(DeviceId(rank)).map_err(|e| e.to_string())?;
    let library = Library::load(
        background,
        &device,
        &cubin(&device, PEER_REDUCE, c"peer_reduce.cu"),
    )
    .map_err(|e| e.to_string())?;
    let store = library
        .kernel("store_through_multicast")
        .map_err(|e| e.to_string())?;
    let marker = |from: u64| 0x0dd5_0000_0000_0000 | (from << 8) | 0x3c;
    let (mut multicast, mut offset) = (word.multicast, OFFSET);
    let (mut own, mut value) = (rank as u32, marker(rank as u64));
    launch(
        &store,
        &stream,
        (1, 32),
        &mut [
            (&raw mut multicast).cast(),
            (&raw mut offset).cast(),
            (&raw mut own).cast(),
            (&raw mut value).cast(),
        ],
    )?;
    stream.synchronize().map_err(|e| e.to_string())?;
    // Every rank's store reached every rank's memory.
    barrier.wait();

    let got: Vec<u64> = download(
        background,
        &word.peers_lease,
        word.unicast + OFFSET,
        ranks * 8,
        &stream,
    )?
    .as_chunks::<8>()
    .0
    .iter()
    .map(|bytes| u64::from_le_bytes(*bytes))
    .collect();
    let expected: Vec<u64> = (0..ranks as u64).map(marker).collect();
    if got != expected {
        return Err(format!("rank {rank} holds {got:#x?}, not {expected:#x?}"));
    }

    drop((half, word, again, found));
    barrier.wait();
    comm.try_destroy(background).map_err(|e| e.to_string())
}

/// Every rank reserves the same named buffers: each name is made once, filled
/// with its reservation's pattern in every rank's memory, its local memory
/// zeroed, and a store through its multicast mapping lands in every rank's
/// memory; a reservation of a made name that states another buffer makes one of its own beside
/// it.
#[test]
#[ignore = "[hw:gpu4] requires at least two NVSwitch-connected CUDA devices and NCCL"]
fn every_rank_reaches_one_filled_buffer_per_name() {
    platform::background::run(platform::Admission::Immediate, |background| {
        on_local_ranks(background, filled_buffers_rank);
    })
}

/// Unfinished device work that is dropped returns the leases of its memory only once the device
/// passed the point recorded behind it: until then the owner stays leased, whatever the dropping
/// thread does next.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_dropped_pending_parks_its_leases_until_its_point_is_passed() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let held = Stream::with_least_priority(DEVICE).unwrap();
        let writing = Stream::with_least_priority(DEVICE).unwrap();
        let flag = DeviceAllocation::linear(background, DEVICE, 4).unwrap();
        // SAFETY: the flag lies inside `flag`, which outlives every use of it below.
        let flag_word = unsafe { at(&flag, 0, 4) };

        // The held stream runs nothing past its wait until the flag is written.
        platform::fill_u32(&flag_word, 0, &held).map(drop).unwrap();
        held.synchronize().unwrap();
        held.wait_value32(&flag_word, 1, WaitValue::Equal)
            .map(drop)
            .unwrap();

        // Work that uses leased memory, its point recorded behind the wait, is dropped unfinished.
        let lender = Lender::new();
        // SAFETY: the lender's owner, the test, keeps `flag` mapped until the lender is idle.
        let lease = unsafe { lender.lease(DeviceRange::from(&flag)) };
        let point = Point::record(&held).unwrap();
        drop(Event::pending((), vec![lease], vec![point]));

        // Synchronize deterministically with the single reclaimer thread across multiple non-blocking
        // poll passes and confirm both that the stream is still blocked and that the lease stays held.
        let probe = Point::record(&held).unwrap();
        for _ in 0..4 {
            let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
            reclaim::defer(move |_background| {
                let _ = done_tx.send(());
                Ok(())
            });
            done_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("reclaimer processed sentinel");
            assert_eq!(
                lender.leases(),
                1,
                "a lease returned before its point was passed"
            );
        }
        assert!(
            probe.poll().unwrap().is_err(),
            "held stream must still be waiting on flag_word"
        );

        // Once the device passed it, the reclaimer returns the lease.
        writing
            .write_value32(&flag_word, 1)
            .unwrap()
            .wait()
            .unwrap();
        held.synchronize().unwrap();
        assert!(lender.idle(background).unwrap(), "the lease never returned");
    })
}

/// Runs the fabric MNNVL symmetric heap verification for one `(rank, size, device_id)` using
/// `Communicator::init` (which initializes the `CU_MEM_HANDLE_TYPE_FABRIC` arena across processes
/// and hosts): verifies two carved buffers (offset 0 and non-zero offset), `peers` direct NVLink
/// stores, `multicast` stores, `two_shot_sum` reduction, a resized reservation beside the first, and clean
/// teardown.
fn verify_fabric_rank(
    background: &Background,
    device_id: i32,
    rank: i32,
    size: i32,
    id: UniqueId,
) -> Result<(), String> {
    const OFFSET: u64 = 1 << 20;
    const SLOT_BYTES: u64 = 1 << 20;
    const COUNT: usize = 4096;
    const GRID: (u32, u32) = (8, 256);

    let mut comm = Communicator::init(
        background,
        DeviceId(device_id),
        size,
        rank,
        Some(64 << 20),
        &id,
    )
    .map_err(|e| format!("init: {e}"))?;
    let heap = comm
        .symmetric()
        .ok_or("Communicator::init produced no fabric SymmetricHeap on MNNVL host")?;

    // Reserve two distinct buffers to exercise both offset 0 and non-zero `cuMemMap` offset.
    let first = heap
        .reserve(background, "fabric-peer-store", zeroed(2 << 20))
        .map_err(|e| format!("reserve first: {e}"))?;
    let second = heap
        .reserve(
            background,
            "fabric-two-shot",
            zeroed(3 * SLOT_BYTES as usize),
        )
        .map_err(|e| format!("reserve second: {e}"))?;
    // Another reservation of a carved name is a buffer of its own, carved beside the first.
    let resized = heap
        .reserve(background, "fabric-peer-store", zeroed(4 << 20))
        .map_err(|e| format!("reserve resized: {e}"))?;
    if resized.unicast == first.unicast || resized.bytes < 4 << 20 {
        return Err(format!(
            "rank {rank}: the resized buffer is {resized:?} beside {first:?}"
        ));
    }
    drop(resized);
    let ranks = size as usize;
    if first.ranks != ranks || first.unicast != first.peers + rank as u64 * first.bytes as u64 {
        return Err(format!("rank {rank} first window layout mismatch"));
    }
    if second.ranks != ranks || second.unicast != second.peers + rank as u64 * second.bytes as u64 {
        return Err(format!("rank {rank} second window layout mismatch"));
    }

    let device = Device::new(DeviceId(device_id)).map_err(|e| e.to_string())?;
    let library = Library::load(
        background,
        &device,
        &cubin(&device, PEER_REDUCE, c"peer_reduce.cu"),
    )
    .map_err(|e| e.to_string())?;
    let stream = Stream::with_least_priority(DeviceId(device_id)).map_err(|e| e.to_string())?;

    // Helper: cross-process/cross-rank barrier via NCCL all_reduce.
    let nccl_barrier = || -> Result<(), String> {
        let scratch = Arc::new(
            DeviceAllocation::linear(background, DeviceId(device_id), 8)
                .map_err(|e| e.to_string())?,
        );
        let lease = scratch.lease();
        comm.all_reduce(
            &stream,
            &lease,
            &lease,
            1,
            platform::DataType::Uint64,
            ReduceOp::Sum,
        )
        .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())
    };

    // 1. Direct `peers` stores into every rank's memory in `first` (offset 0).
    let store_peers = library
        .kernel("store_to_peers")
        .map_err(|e| e.to_string())?;
    let marker = |from: u64| 0x5eed_0000_0000_0000 | (from << 8) | 0xa5;
    let (mut peers, mut bytes, mut offset) = (first.peers, first.bytes as u64, OFFSET);
    let (mut own, mut count_u32, mut val) = (rank as u32, size as u32, marker(rank as u64));
    launch(
        &store_peers,
        &stream,
        (1, 32),
        &mut [
            (&raw mut peers).cast(),
            (&raw mut bytes).cast(),
            (&raw mut offset).cast(),
            (&raw mut own).cast(),
            (&raw mut count_u32).cast(),
            (&raw mut val).cast(),
        ],
    )?;
    nccl_barrier()?;
    let got: Vec<u64> = download(
        background,
        &first.peers_lease,
        first.unicast + OFFSET,
        ranks * 8,
        &stream,
    )?
    .as_chunks::<8>()
    .0
    .iter()
    .map(|w| u64::from_le_bytes(*w))
    .collect();
    let expected: Vec<u64> = (0..ranks as u64).map(marker).collect();
    if got != expected {
        return Err(format!(
            "rank {rank} peer store got {got:#x?}, want {expected:#x?}"
        ));
    }

    // 2. Multicast store through `second` (carved at non-zero offset!).
    let store_mc = library
        .kernel("store_through_multicast")
        .map_err(|e| e.to_string())?;
    let mc_marker = |from: u64| 0x0dd5_0000_0000_0000 | (from << 8) | 0x3c;
    let (mut mc, mut mc_off) = (second.multicast, OFFSET);
    let (mut own2, mut mc_val) = (rank as u32, mc_marker(rank as u64));
    launch(
        &store_mc,
        &stream,
        (1, 32),
        &mut [
            (&raw mut mc).cast(),
            (&raw mut mc_off).cast(),
            (&raw mut own2).cast(),
            (&raw mut mc_val).cast(),
        ],
    )?;
    nccl_barrier()?;
    let got_mc: Vec<u64> = download(
        background,
        &second.peers_lease,
        second.unicast + OFFSET,
        ranks * 8,
        &stream,
    )?
    .as_chunks::<8>()
    .0
    .iter()
    .map(|w| u64::from_le_bytes(*w))
    .collect();
    let expected_mc: Vec<u64> = (0..ranks as u64).map(mc_marker).collect();
    if got_mc != expected_mc {
        return Err(format!(
            "rank {rank} multicast store got {got_mc:#x?}, want {expected_mc:#x?}"
        ));
    }

    // 3. Full two-shot multicast + peer reduction (`two_shot_sum`) on a third carved buffer!
    let third = heap
        .reserve(background, "fabric-reduce", zeroed(3 * SLOT_BYTES as usize))
        .map_err(|e| format!("reserve third: {e}"))?;
    let sum = library.kernel("two_shot_sum").map_err(|e| e.to_string())?;
    let x = DeviceAllocation::linear(background, DeviceId(device_id), COUNT * 4)
        .map_err(|e| e.to_string())?;
    let input = |from: usize, i: usize| ((i + from) % 5) as f32 - 2.0;
    let total = |i: usize| (0..ranks).map(|from| input(from, i)).sum::<f32>();
    let in_bytes = f32_bytes(
        &(0..COUNT)
            .map(|i| input(rank as usize, i))
            .collect::<Vec<_>>(),
    );
    // SAFETY: `x` holds `COUNT * 4` bytes.
    let _issued = platform::copy_from_host(
        background,
        &unsafe { at(&x, 0, COUNT * 4) },
        &in_bytes,
        &stream,
    )
    .map_err(|e| e.to_string())?;
    nccl_barrier()?;
    let (mut x_addr, mut p_addr, mut m_addr) = (x.address(), third.peers, third.multicast);
    let (mut b_u64, mut slot_u64, mut state_addr) = (third.bytes as u64, SLOT_BYTES, third.local);
    let (mut own3, mut mem3, mut cnt_u64) = (rank as u32, size as u32, COUNT as u64);
    launch(
        &sum,
        &stream,
        GRID,
        &mut [
            (&raw mut x_addr).cast(),
            (&raw mut p_addr).cast(),
            (&raw mut m_addr).cast(),
            (&raw mut b_u64).cast(),
            (&raw mut slot_u64).cast(),
            (&raw mut state_addr).cast(),
            (&raw mut own3).cast(),
            (&raw mut mem3).cast(),
            (&raw mut cnt_u64).cast(),
        ],
    )?;
    stream.synchronize().map_err(|e| e.to_string())?;
    // SAFETY: `x` outlives the copy, which `download` waits for.
    let whole = unsafe { at(&x, 0, COUNT * 4) };
    let out_bytes = download(background, &whole, x.address(), COUNT * 4, &stream)?;
    let out_f32: Vec<f32> = out_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_ne_bytes(*w))
        .collect();
    let expected_f32: Vec<f32> = (0..COUNT).map(total).collect();
    if out_f32 != expected_f32 {
        return Err(format!(
            "rank {rank} two_shot_sum mismatch: first={:?} want={:?}",
            &out_f32[..4],
            &expected_f32[..4]
        ));
    }

    drop((first, second, third));
    nccl_barrier()?;
    comm.try_destroy(background).map_err(|e| e.to_string())
}

#[test]
#[ignore = "[hw:gpu4] requires at least two MNNVL fabric-capable CUDA devices and NCCL"]
fn fabric_communicator_carves_multicast_and_peer_buffers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let devices = DeviceId::count().unwrap();
        assert!(
            devices >= 2,
            "fabric test needs >= 2 CUDA devices, got {devices}"
        );
        let size = devices.min(2);
        let id = UniqueId::new().unwrap();
        let ranks: Vec<_> = (0..size)
            .map(|rank| {
                crate::spawn_background(move |background| {
                    verify_fabric_rank(background, rank, rank, size, id)
                })
            })
            .collect();
        for (rank, handle) in ranks.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => panic!("rank {rank}: {err}"),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        reclaim::flush(background).unwrap();
    })
}

/// Waits without sleeping until `path` contains a 256-character hex `UniqueId`, using Linux
/// `inotify` + `poll` on `path`'s parent directory with a hard `timeout`.
fn wait_for_hex_id_file(path: &str, timeout: std::time::Duration) -> String {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    let try_read = || {
        std::fs::read_to_string(path)
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| s.len() == 256)
    };
    if let Some(hex) = try_read() {
        return hex;
    }

    let parent = Path::new(path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent_c = CString::new(parent.as_os_str().as_bytes()).unwrap();
    // SAFETY: `inotify_init1` takes flags only and returns a fresh fd or -1.
    let raw_fd = unsafe { libc::inotify_init1(libc::IN_CLOEXEC | libc::IN_NONBLOCK) };
    assert!(
        raw_fd >= 0,
        "inotify_init1 failed: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: `raw_fd` is a freshly opened valid descriptor owned exclusively here.
    let inotify = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    // SAFETY: `inotify` is a valid inotify fd and `parent_c` is NUL-terminated.
    let wd = unsafe {
        libc::inotify_add_watch(
            inotify.as_raw_fd(),
            parent_c.as_ptr(),
            libc::IN_MOVED_TO | libc::IN_CLOSE_WRITE | libc::IN_CREATE,
        )
    };
    assert!(
        wd >= 0,
        "inotify_add_watch failed on {}: {}",
        parent.display(),
        std::io::Error::last_os_error()
    );

    let deadline = std::time::Instant::now() + timeout;
    let mut buf = [0u8; 4096];
    loop {
        if let Some(hex) = try_read() {
            return hex;
        }
        let now = std::time::Instant::now();
        assert!(now < deadline, "timed out waiting for {path}");
        let remaining_ms = deadline
            .saturating_duration_since(now)
            .as_millis()
            .clamp(1, i32::MAX as u128) as i32;
        let mut pfd = libc::pollfd {
            fd: inotify.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` points to one valid `pollfd` for the live `inotify` descriptor.
        let ready = unsafe { libc::poll(&mut pfd, 1, remaining_ms) };
        if ready > 0 {
            // Drain pending inotify records so the descriptor stays edge-clean.
            // SAFETY: `buf` is writable for `buf.len()` bytes and `inotify` is `O_NONBLOCK`.
            while unsafe { libc::read(inotify.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) } > 0
            {
            }
        }
    }
}

#[test]
#[ignore = "[hw:helper] child helper invoked by fabric_communicator_works_across_processes"]
fn fabric_communicator_child_worker() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let Ok(rank_raw) = std::env::var("HLSE_FABRIC_TEST_RANK") else {
            return;
        };
        let rank: i32 = rank_raw.parse().unwrap();
        let size: i32 = std::env::var("HLSE_FABRIC_TEST_SIZE")
            .expect("missing HLSE_FABRIC_TEST_SIZE")
            .parse()
            .unwrap();
        let dev: i32 = std::env::var("HLSE_FABRIC_TEST_DEV")
            .expect("missing HLSE_FABRIC_TEST_DEV")
            .parse()
            .unwrap();
        let id = if let Ok(path) = std::env::var("HLSE_FABRIC_TEST_ID_FILE") {
            if rank == 0 {
                let id = UniqueId::new().unwrap();
                let hex: String = id.0.iter().map(|b| format!("{b:02x}")).collect();
                let tmp = format!("{path}.tmp");
                std::fs::write(&tmp, hex).unwrap();
                std::fs::rename(&tmp, &path).unwrap();
                id
            } else {
                let hex = wait_for_hex_id_file(&path, std::time::Duration::from_secs(20));
                let mut raw = [0_u8; 128];
                for (i, chunk) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
                    let s = std::str::from_utf8(chunk).unwrap();
                    raw[i] = u8::from_str_radix(s, 16).unwrap();
                }
                UniqueId(raw)
            }
        } else {
            let hex = std::env::var("HLSE_FABRIC_TEST_ID").expect("missing HLSE_FABRIC_TEST_ID");
            let mut raw = [0_u8; 128];
            for (i, chunk) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
                let s = std::str::from_utf8(chunk).unwrap();
                raw[i] = u8::from_str_radix(s, 16).unwrap();
            }
            UniqueId(raw)
        };
        verify_fabric_rank(background, dev, rank, size, id).unwrap();
        reclaim::flush(background).unwrap();
    })
}

#[test]
#[ignore = "[hw:gpu4] requires two MNNVL fabric-capable CUDA devices and NCCL"]
fn fabric_communicator_works_across_processes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let id = UniqueId::new().unwrap();
        let hex: String = id.0.iter().map(|b| format!("{b:02x}")).collect();
        let exe = std::env::current_exe().unwrap();
        let mut child = std::process::Command::new(exe)
            .args([
                "--exact",
                "gpu::fabric_communicator_child_worker",
                "--ignored",
                "--nocapture",
            ])
            .env("HLSE_FABRIC_TEST_ID", &hex)
            .env("HLSE_FABRIC_TEST_RANK", "1")
            .env("HLSE_FABRIC_TEST_SIZE", "2")
            .env("HLSE_FABRIC_TEST_DEV", "1")
            .spawn()
            .unwrap();
        let parent_res = verify_fabric_rank(background, 0, 0, 2, id);
        let status = child.wait().unwrap();
        reclaim::flush(background).unwrap();
        parent_res.unwrap();
        assert!(status.success(), "child rank 1 process failed: {status}");
    })
}

/// Exercises the exact multi-node multi-GPU-per-process topology (e.g. 4+4 across two trays):
/// parent process drives two local ranks (0 and 1 on GPUs 0 and 1) concurrently while a child
/// process drives remote rank 2 on GPU 2, verifying `local_gather`, mixed local/remote physical
/// fabric handles, direct NVLink `peers`, `multimem` broadcast, `two_shot_sum`, and clean teardown.
#[test]
#[ignore = "[hw:gpu4] requires three MNNVL fabric-capable CUDA devices and NCCL"]
fn fabric_communicator_mixes_local_and_remote_ranks() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let devices = DeviceId::count().unwrap();
        assert!(
            devices >= 3,
            "mixed fabric test needs >= 3 CUDA devices, got {devices}"
        );
        let id = UniqueId::new().unwrap();
        let hex: String = id.0.iter().map(|b| format!("{b:02x}")).collect();
        let exe = std::env::current_exe().unwrap();
        let mut child = std::process::Command::new(exe)
            .args([
                "--exact",
                "gpu::fabric_communicator_child_worker",
                "--ignored",
                "--nocapture",
            ])
            .env("HLSE_FABRIC_TEST_ID", &hex)
            .env("HLSE_FABRIC_TEST_RANK", "2")
            .env("HLSE_FABRIC_TEST_SIZE", "3")
            .env("HLSE_FABRIC_TEST_DEV", "2")
            .spawn()
            .unwrap();
        let t0 =
            crate::spawn_background(move |background| verify_fabric_rank(background, 0, 0, 3, id));
        let t1 =
            crate::spawn_background(move |background| verify_fabric_rank(background, 1, 1, 3, id));
        let r0 = t0.join().unwrap();
        let r1 = t1.join().unwrap();
        let status = child.wait().unwrap();
        reclaim::flush(background).unwrap();
        r0.unwrap();
        r1.unwrap();
        assert!(status.success(), "child rank 2 process failed: {status}");
    })
}
