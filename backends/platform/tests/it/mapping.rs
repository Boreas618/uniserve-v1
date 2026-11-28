//! What it costs to move device memory between address ranges by changing which physical
//! allocation backs an address, against moving it by copying its bytes.
//!
//! A frame is one physical allocation of the driver's granularity (2 MiB on Hopper and
//! Blackwell), created once and kept by its POSIX descriptor, as a Storage Server keeps the
//! storage it retains. Mapping a frame into a reserved range is the driver's `cuMemImportFrom
//! ShareableHandle`, `cuMemMap` and `cuMemSetAccess` behind [`SegmentedMapping::import`];
//! unmapping it is `cuMemUnmap` and `cuMemRelease` of the mapped reference behind
//! [`SegmentedMapping::release`]. The figures print as JSON lines.

use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use platform::{DeviceAllocation, Event, EventFlags, HandleType, SegmentedMapping, Stream};

use crate::at;

use crate::gpu::{DEVICE, exclusive_driver};

/// Frames the measurement maps and unmaps: 1 GiB at the 2 MiB granularity.
const FRAMES: usize = 512;

/// Bytes of one request's recurrent state of Qwen3.6-35B-A3B on one GPU: 30 layers, each a
/// 2 MiB state matrix and a 48 KiB convolution window.
const STATE_BYTES: usize = 30 * ((2 << 20) + (48 << 10));

fn timing() -> Event {
    Event::new(EventFlags {
        timing: true,
        ..EventFlags::default()
    })
}

/// The median and the 99th percentile of `samples`, in microseconds.
fn percentiles(samples: &mut [Duration]) -> (f64, f64) {
    samples.sort_unstable();
    let at = |fraction: f64| {
        let index = ((samples.len() - 1) as f64 * fraction).round() as usize;
        samples[index].as_secs_f64() * 1e6
    };

    (at(0.5), at(0.99))
}

/// Device milliseconds of `rounds` memsets over `buffer`, the device's work while the host
/// maps frames or not.
fn busy(stream: &Stream, buffer: &DeviceAllocation, rounds: usize) -> f32 {
    let (start, end) = (timing(), timing());
    start.record(stream).unwrap();
    for round in 0..rounds {
        // SAFETY: the memset lies inside `buffer`, which outlives the synchronization below.
        unsafe {
            platform::fill_u8(&at(buffer.address(), buffer.len()), round as u8, stream).map(drop)
        }
        .unwrap();
    }
    end.record(stream).unwrap();
    stream.synchronize().unwrap();

    start.elapsed_ms(&end).unwrap()
}

/// Maps and unmaps frames one at a time and in batches, copies a recurrent state and one frame
/// device to device, and repeats the frames' mapping while the device is busy with other work
/// to see whether either side waits for the other.
#[test]
#[ignore = "requires a CUDA device; a measurement"]
fn frame_mapping_costs_against_copies() {
    let _driver = exclusive_driver();
    let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
    let lengths = vec![granularity; FRAMES];
    let all: Vec<usize> = (0..FRAMES).collect();

    // The frames, created in a range of their own and kept by their descriptors.
    let mut origin = SegmentedMapping::reserve(DEVICE, &lengths, &[]).unwrap();
    let mut create = Vec::with_capacity(FRAMES);
    let descriptors: Vec<OwnedFd> = all
        .iter()
        .map(|&index| {
            let began = Instant::now();
            let descriptor = origin.create(index).unwrap();
            create.push(began.elapsed());

            descriptor
        })
        .collect();
    origin.release_many(&all).unwrap();

    // One frame at a time into another range, and out again.
    let mut arena = SegmentedMapping::reserve(DEVICE, &lengths, &[]).unwrap();
    let (mut map, mut unmap) = (Vec::with_capacity(FRAMES), Vec::with_capacity(FRAMES));
    for &index in &all {
        let began = Instant::now();
        arena.import(index, &descriptors[index]).unwrap();
        map.push(began.elapsed());
    }
    for &index in &all {
        let began = Instant::now();
        arena.release(index).unwrap();
        unmap.push(began.elapsed());
    }

    // Every frame in one call, and out again in one call.
    let imports: Vec<(usize, &OwnedFd)> = all
        .iter()
        .map(|&index| (index, &descriptors[index]))
        .collect();
    let began = Instant::now();
    arena.import_many(&imports).unwrap();
    let map_many = began.elapsed();
    let began = Instant::now();
    arena.release_many(&all).unwrap();
    let unmap_many = began.elapsed();

    let (create_p50, create_p99) = percentiles(&mut create);
    let (map_p50, map_p99) = percentiles(&mut map);
    let (unmap_p50, unmap_p99) = percentiles(&mut unmap);
    println!(
        "{{\"granularity\":{granularity},\"frames\":{FRAMES},\"create_us_p50\":{create_p50:.1},\
         \"create_us_p99\":{create_p99:.1},\"map_us_p50\":{map_p50:.1},\"map_us_p99\":{map_p99:.1},\
         \"unmap_us_p50\":{unmap_p50:.1},\"unmap_us_p99\":{unmap_p99:.1},\
         \"map_many_us_per_frame\":{:.1},\"unmap_many_us_per_frame\":{:.1}}}",
        map_many.as_secs_f64() * 1e6 / FRAMES as f64,
        unmap_many.as_secs_f64() * 1e6 / FRAMES as f64,
    );

    // A copy of one recurrent state and of one frame, device to device, as a compaction that
    // moves bytes performs it.
    let stream = Stream::new(DEVICE).unwrap();
    let source = DeviceAllocation::linear(DEVICE, STATE_BYTES).unwrap();
    let destination = DeviceAllocation::linear(DEVICE, STATE_BYTES).unwrap();
    for (name, bytes) in [("state", STATE_BYTES), ("frame", granularity)] {
        let (start, end) = (timing(), timing());
        // Warm the copy engine first; time the second copy.
        for timed in [false, true] {
            if timed {
                start.record(&stream).unwrap();
            }
            // SAFETY: both ranges lie inside allocations that outlive the synchronization.
            unsafe {
                platform::copy(
                    &at(destination.address(), bytes),
                    &at(source.address(), bytes),
                    &stream,
                )
                .map(drop)
            }
            .unwrap();
        }
        end.record(&stream).unwrap();
        stream.synchronize().unwrap();
        let ms = start.elapsed_ms(&end).unwrap();
        println!(
            "{{\"copy\":\"{name}\",\"bytes\":{bytes},\"device_us\":{:.1},\"gb_per_s\":{:.0}}}",
            f64::from(ms) * 1e3,
            bytes as f64 / (f64::from(ms) * 1e-3) / 1e9
        );
    }

    // The device busy with memsets over 4 GiB, alone and while another thread maps and unmaps
    // every frame over and over; the host times of those calls show whether they wait for the
    // device's work.
    let buffer = DeviceAllocation::linear(DEVICE, 4 << 30).unwrap();
    let rounds = 400;
    busy(&stream, &buffer, 2);
    let alone = busy(&stream, &buffer, rounds);

    let running = Arc::new(AtomicBool::new(true));
    let started = Arc::new(Barrier::new(2));
    let mapper = {
        let (running, started) = (Arc::clone(&running), Arc::clone(&started));
        thread::spawn(move || {
            let mut arena = SegmentedMapping::reserve(DEVICE, &lengths, &[]).unwrap();
            let (mut map, mut unmap) = (Vec::new(), Vec::new());
            started.wait();
            while running.load(Ordering::Acquire) {
                for (index, descriptor) in descriptors.iter().enumerate() {
                    let began = Instant::now();
                    arena.import(index, descriptor).unwrap();
                    map.push(began.elapsed());
                }
                for index in 0..FRAMES {
                    let began = Instant::now();
                    arena.release(index).unwrap();
                    unmap.push(began.elapsed());
                }
            }

            (map, unmap)
        })
    };
    started.wait();
    let beside = busy(&stream, &buffer, rounds);
    running.store(false, Ordering::Release);
    let (mut map, mut unmap) = mapper.join().unwrap();

    let (map_p50, map_p99) = percentiles(&mut map);
    let (unmap_p50, unmap_p99) = percentiles(&mut unmap);
    println!(
        "{{\"device_busy_ms_alone\":{alone:.2},\"device_busy_ms_beside_mapping\":{beside:.2},\
         \"maps_during\":{},\"map_us_p50_busy\":{map_p50:.1},\"map_us_p99_busy\":{map_p99:.1},\
         \"unmap_us_p50_busy\":{unmap_p50:.1},\"unmap_us_p99_busy\":{unmap_p99:.1}}}",
        map.len()
    );
}
