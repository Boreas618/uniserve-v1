//! CUPTI's recording of graph launches across a remapping of the storage a graph addresses.

use std::ffi::c_void;

use platform::cupti::activity::{StreamActivity, take};
use platform::{
    Capture, CaptureMode, Device, DeviceId, DualMapping, HandleType, LaunchConfig, Library,
    PinnedBuffer, SegmentKind, Stream,
};

use crate::{at, locked};

use crate::gpu::exclusive_driver;

/// The device the tests run on.
const DEVICE: DeviceId = DeviceId(0);

/// The `write(u64 out, u32 value)` kernel of the GPU tests (`fixtures/kernels.ptx`).
const KERNELS: &[u8] = include_bytes!("fixtures/kernels.ptx");

/// The words of `buffer`, read after the writing stream was synchronized.
fn words(buffer: &PinnedBuffer) -> Vec<u32> {
    // SAFETY: the stream that wrote the buffer was synchronized.
    let bytes = unsafe { buffer.as_slice() };
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// An executable instantiated while CUPTI records each graph launch whole (the always-on
/// counters' mode) replays correctly after the storage it writes is unmapped and mapped again
/// over other memory, without being instantiated again: only an executable CUPTI instruments
/// node by node needs a fresh instantiation after a remapping.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device and CUPTI 13.4.92 or later"]
fn a_graph_traced_whole_replays_after_its_storage_is_remapped() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = Device::new(DEVICE).unwrap();
        let library = Library::load(background, &device, KERNELS).unwrap();
        let write = library.kernel("write").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let recording = StreamActivity::start([("device", &stream)], true).unwrap();

        let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
        let mut storage = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite)],
            &[],
        )
        .unwrap();
        let _first = storage.create_segment(background, 0).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 32).unwrap();

        // One kernel node writing 7 to the first eight words of the storage.
        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
        let mut out = storage.kernel_address();
        let mut seven = 7u32;
        let mut parameters: [*mut c_void; 2] = [(&raw mut out).cast(), (&raw mut seven).cast()];
        // SAFETY: `parameters` matches `write(u64, u32)`; the storage stays reserved for every
        // replay below.
        unsafe {
            write.launch_ex(
                &stream,
                &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                &mut parameters,
            )
        }
        .unwrap();
        let executable = capture.end().unwrap().instantiate(background).unwrap();
        executable.launch(&stream).unwrap();
        let fence = platform::StreamFence::synchronize_stream(background, &stream).unwrap();

        // The range now maps other memory; the executable is replayed as it is.
        let mut source = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::ReadWrite)],
            &[],
        )
        .unwrap();
        let other = source.create_segment(background, 0).unwrap();
        storage
            .release_segment(background, &fence, 0)
            .unwrap()
            .into_detached();
        storage.import_segments(background, &[(0, &other)]).unwrap();
        for _ in 0..4 {
            executable.launch(&stream).unwrap();
        }
        // SAFETY: the copy reads the remapped storage into the pinned buffer of its size.
        unsafe { platform::copy(&locked(&host, 0, 32), &at(&storage, 0, 32), &stream).map(drop) }
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(words(&host), vec![7; 8]);

        // The launches were recorded: CUPTI delivered them without dropping any.
        drop(recording);
        assert_eq!(take().dropped_records, 0);
    })
}
