//! The probe points' stamps: the host's reading of a device's buffer and their pairing into
//! spans, and, on a GPU, a capture's stamps around an attached kernel and an attached function.

use std::sync::Mutex;

use platform::DeviceAllocation;

use super::*;

#[test]
fn a_device_time_converts_through_its_calibration() {
    let clock = Clock {
        gpu: 1_000,
        realtime: 1_700_000_000_000_000_000,
        uncertainty: 3_000,
    };
    assert_eq!(host_time(&clock, 1_250), 1_700_000_000_000_000_250);
    assert_eq!(host_time(&clock, 400), 1_699_999_999_999_999_400);
}

#[test]
fn a_stamp_is_taken_only_with_its_epochs_tag() {
    let packed =
        |marker: u64, epoch: u64, step: u64| marker | ((epoch & TAG_MASK) << 20) | (step << 32);
    let taken = stamp((5, packed(7, 3, 42)), 3).unwrap();
    assert_eq!((taken.time, taken.marker, taken.step), (5, 7, 42));

    // Written two epochs later, or not yet written for this one.
    assert!(stamp((5, packed(7, 5, 42)), 3).is_none());
    assert!(stamp((0, packed(0, TAG_MASK, 0)), 0).is_none());
}

/// Nested instances each pair their own entry and exit, whatever order the stamps arrive in, and
/// a step marker pairs with nothing.
#[test]
fn nested_instances_each_pair_their_own_entry_and_exit() {
    let mut stamps =
        [(15, 3), (9, STEP_BEGIN), (10, 0), (20, 1), (12, 2)].map(|(time, marker)| Stamp {
            time,
            marker,
            step: 4,
        });

    assert_eq!(pairs(&mut stamps), [(0, 10, 20), (1, 12, 15)]);
}

/// A begin stamp opens its step and its end closes it with the instances' stamps between; an
/// instance's stamp of a step whose begin was not read is dropped, and a loss discards the steps
/// open before it, whose ends then close nothing.
#[test]
fn a_step_is_measured_only_from_its_begin_and_never_across_a_loss() {
    let at = |time, marker, step| Read::Stamp(Stamp { time, marker, step });
    let mut steps = BTreeMap::new();

    let ended = end_steps(
        &mut steps,
        &[
            at(1, STEP_BEGIN, 7),
            at(2, 0, 7),
            at(3, 1, 7),
            // Step 8's begin was not read: its instance's stamp is dropped.
            at(4, 0, 8),
            at(5, STEP_END, 7),
            at(6, STEP_BEGIN, 9),
            at(7, 0, 9),
        ],
    );
    assert_eq!(ended.len(), 1);
    let (step, end, open) = &ended[0];
    assert_eq!((*step, *end), (7, 5));
    assert_eq!(open.as_ref().map(Vec::len), Some(3));
    assert!(!steps.contains_key(&8));

    // Step 9 was open when stamps were lost: its end closes nothing measured.
    let ended = end_steps(&mut steps, &[Read::Lost(3), at(9, STEP_END, 9)]);
    assert_eq!(ended, vec![(9, 9, None)]);
    assert!(steps.is_empty());
}

/// The end of a step releases the earlier steps of its stream, whose ends were lost, and leaves
/// another stream's steps for their own ends.
#[test]
fn a_step_s_end_releases_the_earlier_steps_of_its_stream() {
    let entry = |stream, step| Launched {
        stream,
        step,
        batch: u64::from(step),
    };
    let mut launched = VecDeque::from([entry(1, 10), entry(2, 11), entry(1, 12), entry(1, 13)]);

    let (batch, lost) = release(&mut launched, 12).unwrap();
    assert_eq!((batch, lost), (12, vec![10]));
    let left: Vec<(usize, u32)> = launched
        .iter()
        .map(|entry| (entry.stream, entry.step))
        .collect();
    assert_eq!(left, [(2, 11), (1, 13)]);

    // A step no bracket launched names nothing.
    assert!(release(&mut launched, 99).is_none());
}

/// Freeing an earlier stream's cell makes that cell available for reuse instead of leaking up to
/// [`CELLS`] and collapsing later streams onto shared cell 0.
#[test]
fn next_cell_reuses_released_slots_before_falling_back_to_shared_cell() {
    let mut cells = HashMap::new();
    for stream in 1..CELLS {
        let assigned = next_cell(&cells);
        assert_eq!(assigned, stream);
        cells.insert(stream * 10, assigned);
    }
    assert_eq!(next_cell(&cells), 0);

    // Releasing stream 7 frees cell 7 for the next stream.
    cells.remove(&70);
    assert_eq!(next_cell(&cells), 7);
}

/// Retiring superseded generations drops obsolete probe points and turns `recording` back off
/// when no active generation attaches to device functions.
#[test]
fn retiring_superseded_generations_disables_recording_when_active_has_no_points() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let markers =
            Markers::with_calibration_interval(background, Vec::new(), Arc::new(collect), None)
                .expect("empty owned markers");

        markers.place(
            1,
            Arc::new(BTreeSet::from(["toy::Layer::forward".to_owned()])),
        );
        assert!(markers.recording.load(Ordering::Acquire));

        markers.place(2, Arc::default());
        // Generation 1 may still be draining, so recording stays on until gen 1 is retired.
        assert!(markers.recording.load(Ordering::Acquire));

        markers.retire_before(2);
        assert!(
            !markers.recording.load(Ordering::Acquire),
            "recording must drop back to false once active generations place no points"
        );
        assert!(markers.points(2).is_empty());
    });
}

/// Owned [`Markers::new`] instances keep independent probe points and sinks without interfering
/// with sibling slots.
#[test]
fn owned_markers_isolate_points_and_unregister_stream_clears_abandoned_state() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let a = Markers::with_calibration_interval(background, Vec::new(), Arc::new(|_| {}), None)
            .unwrap();
        let b = Markers::with_calibration_interval(background, Vec::new(), Arc::new(|_| {}), None)
            .unwrap();
        a.place(1, Arc::new(BTreeSet::from(["op::a".to_owned()])));
        assert!(a.recording.load(Ordering::Acquire));
        assert!(!b.recording.load(Ordering::Acquire));
        assert!(b.points(1).is_empty());

        // Stream teardown releases the dedicated cell and purges only that stream's unclosed steps.
        let mut cells = HashMap::from([(0x100usize, 1usize), (0x200usize, 2usize)]);
        let mut launched = VecDeque::from([
            Launched {
                stream: 0x100,
                step: 11,
                batch: 7,
            },
            Launched {
                stream: 0x200,
                step: 12,
                batch: 7,
            },
        ]);
        let mut open_steps = BTreeMap::from([
            (
                11u32,
                vec![Stamp {
                    time: 1,
                    marker: STEP_BEGIN,
                    step: 11,
                }],
            ),
            (
                12u32,
                vec![Stamp {
                    time: 2,
                    marker: STEP_BEGIN,
                    step: 12,
                }],
            ),
        ]);

        unregister_stream_state(&mut cells, &mut launched, &mut open_steps, 0x100);
        assert!(!cells.contains_key(&0x100));
        assert_eq!(cells.get(&0x200), Some(&2));
        assert_eq!(next_cell(&cells), 1, "freed cell 1 must be reusable");
        assert_eq!(launched.len(), 1);
        assert_eq!(launched[0].step, 12);
        assert!(!open_steps.contains_key(&11));
        assert!(open_steps.contains_key(&12));
    });
}

/// Calling [`Markers::unregister_stream`] on a device without markers is a safe no-op, while
/// distinct owned [`Markers::new`] instances remain completely independent.
#[test]
fn owned_markers_unregister_stream_is_isolated_and_safe_without_device() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let first =
            Markers::with_calibration_interval(background, Vec::new(), Arc::new(collect), None)
                .expect("first markers succeeds");
        let second =
            Markers::with_calibration_interval(background, Vec::new(), Arc::new(collect), None)
                .expect("second markers succeeds");
        assert!(!Arc::ptr_eq(&first, &second));
        first.unregister_stream(DeviceId(0), 0x100);
    });
}

/// Periodic recalibration is disabled when `calibration_interval` is `None` or `Duration::ZERO`
/// (preventing per-step CUDA calibration storms), while positive intervals refresh stale clocks
/// and a missing initial clock always schedules calibration.
#[test]
fn with_calibration_interval_normalizes_zero_and_enforces_recalibration_policy() {
    use std::time::{Duration, Instant};

    platform::background::run(platform::Admission::Immediate, |background| {
        let sample = Clock {
            gpu: 1_000,
            realtime: 2_000,
            uncertainty: 50,
        };
        let now = Instant::now();
        let old = now
            .checked_sub(Duration::from_secs(61))
            .expect("monotonic instant supports 61s subtraction");

        let disabled =
            Markers::with_calibration_interval(background, Vec::new(), Arc::new(|_| {}), None)
                .expect("None calibration interval constructs");
        assert_eq!(disabled.calibration_interval, None);
        assert!(disabled.should_recalibrate(None));
        assert!(!disabled.should_recalibrate(Some((sample, now))));
        assert!(!disabled.should_recalibrate(Some((sample, old))));

        let zero = Markers::with_calibration_interval(
            background,
            Vec::new(),
            Arc::new(|_| {}),
            Some(Duration::ZERO),
        )
        .expect("zero calibration interval normalizes cleanly");
        assert_eq!(zero.calibration_interval, None);
        assert!(zero.should_recalibrate(None));
        assert!(!zero.should_recalibrate(Some((sample, now))));
        assert!(!zero.should_recalibrate(Some((sample, old))));

        let periodic = Markers::with_calibration_interval(
            background,
            Vec::new(),
            Arc::new(|_| {}),
            Some(Duration::from_secs(60)),
        )
        .expect("positive calibration interval constructs");
        assert_eq!(periodic.calibration_interval, Some(Duration::from_secs(60)));
        assert!(periodic.should_recalibrate(None));
        assert!(!periodic.should_recalibrate(Some((sample, now))));
        assert!(periodic.should_recalibrate(Some((sample, old))));
    });
}

/// Multi-slot device installation reuses existing per-device resources across same-layout and
/// shrunken slots, expands incrementally when a successor slot adds GPUs (e.g. TP4 -> TP8),
/// deduplicates repeated device ids, and preserves already-installed devices across a transient
/// failure on a new device.
#[test]
fn install_missing_reuses_existing_devices_and_expands_incrementally() {
    let devices: RwLock<BTreeMap<DeviceId, Arc<u32>>> = RwLock::new(BTreeMap::new());
    let gate = Mutex::new(());
    let mut allocations = 0u32;

    // Slot 1: TP4 on GPUs 0..4 (with a duplicate DeviceId in the batch to verify deduplication).
    install_missing(
        &devices,
        &gate,
        vec![
            (DeviceId(0), ()),
            (DeviceId(1), ()),
            (DeviceId(2), ()),
            (DeviceId(3), ()),
            (DeviceId(1), ()),
        ],
        |dev, _| {
            allocations += 1;
            Ok(dev.0 as u32 * 100 + allocations)
        },
    )
    .expect("initial TP4 install succeeds");
    assert_eq!(allocations, 4);
    let slot1_ptrs: Vec<Arc<u32>> = (0..4)
        .map(|i| Arc::clone(&devices.read().unwrap()[&DeviceId(i)]))
        .collect();

    // Slot 2: same-layout TP4 on GPUs 0..4 must allocate nothing and preserve existing entries.
    install_missing(
        &devices,
        &gate,
        (0..4).map(|i| (DeviceId(i), ())).collect(),
        |_, _| {
            allocations += 1;
            Err(Error::State("existing device must not be re-allocated"))
        },
    )
    .expect("same-layout second slot reuses installed devices");
    assert_eq!(allocations, 4);

    // Slot 3: shrunken TP2 on GPUs 0..2 reuses 0..2 and leaves 2..4 intact for draining slots.
    install_missing(
        &devices,
        &gate,
        vec![(DeviceId(0), ()), (DeviceId(1), ())],
        |_, _| Err(Error::State("shrunken slot must reuse installed devices")),
    )
    .expect("shrunken slot succeeds");
    assert_eq!(devices.read().unwrap().len(), 4);

    // Slot 4: expansion TP4 -> TP8 fails transiently on GPU 5 after installing GPU 4.
    let err = install_missing(
        &devices,
        &gate,
        (0..8).map(|i| (DeviceId(i), ())).collect(),
        |dev, _| {
            if dev == DeviceId(5) {
                return Err(Error::State("transient allocation failure on GPU 5"));
            }
            allocations += 1;
            Ok(dev.0 as u32 * 100 + allocations)
        },
    )
    .expect_err("transient error on new device must propagate");
    assert!(err.to_string().contains("GPU 5"));
    assert_eq!(
        allocations, 5,
        "only GPU 4 should have been allocated before failure"
    );
    let gpu4_ptr = Arc::clone(&devices.read().unwrap()[&DeviceId(4)]);

    // Retry TP8 expansion: GPUs 0..5 are reused and only GPUs 5..8 are newly allocated.
    install_missing(
        &devices,
        &gate,
        (0..8).map(|i| (DeviceId(i), ())).collect(),
        |dev, _| {
            allocations += 1;
            Ok(dev.0 as u32 * 100 + allocations)
        },
    )
    .expect("retry completes remaining new devices");
    assert_eq!(allocations, 8);
    let table = devices.read().unwrap();
    assert_eq!(table.len(), 8);
    for (i, original) in slot1_ptrs.iter().enumerate() {
        assert!(Arc::ptr_eq(&table[&DeviceId(i as i32)], original));
    }
    assert!(Arc::ptr_eq(&table[&DeviceId(4)], &gpu4_ptr));
}

/// Concurrent `install_missing` calls from overlapping co-resident slots build each device at
/// most once.
#[test]
fn install_missing_serializes_concurrent_slots_without_duplicate_allocations() {
    use std::sync::atomic::AtomicUsize;

    let devices: Arc<RwLock<BTreeMap<DeviceId, Arc<i32>>>> = Arc::new(RwLock::new(BTreeMap::new()));
    let gate = Arc::new(Mutex::new(()));
    let builds = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|scope| {
        for range in [0..4, 2..6] {
            let devices = Arc::clone(&devices);
            let gate = Arc::clone(&gate);
            let builds = Arc::clone(&builds);
            scope.spawn(move || {
                install_missing(
                    &devices,
                    &gate,
                    range.map(|i| (DeviceId(i), ())).collect(),
                    |dev, _| {
                        builds.fetch_add(1, Ordering::Relaxed);
                        Ok(dev.0)
                    },
                )
                .expect("concurrent slot install succeeds");
            });
        }
    });

    assert_eq!(builds.load(Ordering::Relaxed), 6);
    assert_eq!(devices.read().unwrap().len(), 6);
}

/// The spans the device tests' markers passed on.
static SPANS: Mutex<Vec<Closed>> = Mutex::new(Vec::new());

fn collect(closed: Closed) {
    SPANS.lock().unwrap().push(closed);
}

/// The compile jobs of the device tests: the tree's compile environment, a cache in the
/// system's temporary directory, for `device`'s target and model.
fn jobs(device: DeviceId) -> builder::Jobs {
    let tree = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = std::env::temp_dir().join("hlse-markers-tests");
    builder::Jobs::new(
        builder::Cache::new(Vec::new(), root.join("modules")).unwrap(),
        builder::Environment::of(Some(&tree)),
        &proto::config::BuilderConfig::default(),
        root.join("slots"),
        root.join("pins"),
        builder::Target::arch(device.compute_capability().unwrap())
            .unwrap()
            .with_device_limits(
                device.warp_size().unwrap(),
                device.max_shared_memory_per_block_optin().unwrap(),
            ),
        device.name().unwrap(),
    )
    .unwrap()
}

/// The range markers' stamp and clock modules on `device`, compiled as the start compiles
/// them.
fn kernels(background: &Background, device: DeviceId) -> Kernels {
    let jobs = jobs(device);
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../packages/kernels/builtin-kernels/kernels/sequence/range_marker");
    let read = |file: &str| std::fs::read_to_string(directory.join(file)).unwrap();
    let (build, unit) = (read("build.py"), read("range_marker.cu"));
    let sources = ops::compute::Sources::of([
        (
            "builtin-kernels",
            "sequence/range_marker/build.py",
            build.as_str(),
        ),
        (
            "builtin-kernels",
            "sequence/range_marker/range_marker.cu",
            unit.as_str(),
        ),
    ]);
    let source = super::source(&sources).unwrap();
    let load = |function: &'static str| {
        let constants = super::constants(function);
        let request =
            builder::Request::new(jobs.key(&source, &constants).unwrap(), &source, &constants);
        let directory = jobs.ensure(&[request]).unwrap().remove(0);
        let device = platform::Device::new(device).unwrap();
        Arc::new(ops::compute::load(background, &device, &directory).unwrap())
    };
    Kernels {
        stamp: load("stamp"),
        clock: load("clock"),
    }
}

/// The modules a recorded launch table's calls reached, compiled and loaded on `device`: the
/// generation a capture of the recorded forward launches from.
fn installed(
    background: &Background,
    device: DeviceId,
    table: &[ops::LaunchRecord],
) -> ops::Generation {
    let jobs = jobs(device);
    let keys: std::collections::BTreeSet<builder::Key> = table
        .iter()
        .flat_map(|record| record.key.module_keys.iter().cloned())
        .collect();
    let requests: Vec<builder::Request> = keys
        .iter()
        .map(|key| ops::compute::request(key).unwrap())
        .collect();
    let directories = jobs.ensure(&requests).unwrap();
    let platform_device = platform::Device::new(device).unwrap();
    let modules: Vec<(builder::Key, Arc<Image>)> = keys
        .into_iter()
        .zip(directories)
        .map(|(key, directory)| {
            let image = ops::compute::load(background, &platform_device, &directory).unwrap();
            (key, Arc::new(image))
        })
        .collect();
    crate::modules::kernels::meta_generation(1).with_modules(modules)
}

/// A captured forward of generation 1, whose package attached a probe to `elementwise_binary` and
/// to the
/// function `toy::Layer::forward`, carries stamps around every launch of the kernel and around
/// the function, and none around another kernel; every replay hands on one span of each, on the
/// device, within the step, named by the step's batch, though the graph was captured on another
/// stream than the one it replays on. A generation that places no point captures no stamp.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_capture_stamps_the_attached_kernels_and_functions_at_every_replay() {
    use tensor::DType;

    const ROWS: usize = 4;
    const HIDDEN: usize = 64;
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let markers = Markers::with_calibration_interval(
            background,
            vec![(device, kernels(background, device))],
            Arc::new(collect),
            None,
        )
        .unwrap();
        let points: BTreeSet<String> = [
            "kernel::elementwise_binary".to_owned(),
            "toy::Layer::forward".to_owned(),
        ]
        .into();
        markers.place(1, Arc::new(points));
        markers.place(2, Arc::default());

        // The layer: two scalings, entered as a probed function of a module reports itself, each an
        // `elementwise_binary` of the tree's built-in packages.
        let forward = |x: &tensor::Tensor, gain: &tensor::Tensor| -> ops::Result<()> {
            let _packages = ops::packages::enter(crate::runner::graphs::tests::packages());
            let entered = ops::profiler::enter("toy::Layer::forward").unwrap();
            let normed = crate::runner::graphs::tests::scaled(x, gain)?;
            crate::runner::graphs::tests::scaled(&normed, gain)?;
            if let Some(entered) = entered {
                entered.exit().unwrap();
            }
            Ok(())
        };

        // The profile run, over the built-in kernels: its launch table.
        crate::modules::kernels::ensure_base();
        let meta = ops::Context::meta(None);
        meta.set_kernels(Arc::new(crate::modules::kernels::meta_generation(0)));
        meta.record_launches();
        {
            let _guard = meta.enter();
            let weight = |address, dims: &[usize]| ops::meta_at(address, dims, DType::F32).unwrap();
            forward(
                &weight(1 << 40, &[ROWS, HIDDEN]),
                &weight(2 << 40, &[HIDDEN]),
            )
            .unwrap();
        }
        let table = meta.take_launches();
        let generation = Arc::new(installed(background, device, &table));

        // A forward run once carries no stamp, and a generation that places none neither.
        let stream = Stream::with_least_priority(device).unwrap();
        assert!(markers.profiler(&stream, &stream, 1).is_none());

        // The capture, on a stream of its own beside the one the graph replays on.
        let beside = Stream::with_least_priority(device).unwrap();
        let region = Arc::new(DeviceAllocation::linear(background, device, 1 << 20).unwrap());
        let x = Arc::new(DeviceAllocation::linear(background, device, 4 * ROWS * HIDDEN).unwrap());
        let gain = Arc::new(DeviceAllocation::linear(background, device, 4 * HIDDEN).unwrap());
        let on_device = |allocation: &Arc<DeviceAllocation>, dims: &[usize]| {
            ops::retained(&allocation.lease(), dims, DType::F32, &ops::cuda(0)).unwrap()
        };
        let context = ops::Context::new(0, beside.clone(), generation, region.lease());
        context.record_launches();
        let capture =
            platform::Capture::begin(background, &beside, platform::CaptureMode::Relaxed).unwrap();
        assert!(markers.profiler(&beside, &stream, 2).is_none());
        context.set_profiler(markers.profiler(&beside, &stream, 1));
        {
            let _guard = context.enter();
            forward(
                &on_device(&x, &[ROWS, HIDDEN]),
                &on_device(&gain, &[HIDDEN]),
            )
            .unwrap();
        }
        context.set_profiler(None);
        let executable = capture.end().unwrap().instantiate(background).unwrap();

        SPANS.lock().unwrap().clear();
        for batch in [0x5_0000_0007_u64, 0x5_0000_0008] {
            markers
                .bracket(&stream, batch, || executable.launch(&stream))
                .unwrap()
                .unwrap();
        }
        stream.synchronize().unwrap();
        markers.read_device(device);

        let spans = std::mem::take(&mut *SPANS.lock().unwrap());
        let named: Vec<(String, u64, bool)> = spans
            .iter()
            .map(|span| {
                (
                    span.function.name().to_owned(),
                    span.step,
                    span.function.is_kernel(),
                )
            })
            .collect();
        let each = |batch| {
            [
                ("toy::Layer::forward".to_owned(), batch, true),
                ("kernel::elementwise_binary".to_owned(), batch, true),
                ("kernel::elementwise_binary".to_owned(), batch, true),
            ]
        };
        let expected: Vec<(String, u64, bool)> = each(0x5_0000_0007)
            .into_iter()
            .chain(each(0x5_0000_0008))
            .collect();
        assert_eq!(named, expected);

        // The function's span holds both kernels' spans of its step, on the host's clock.
        for step in spans.chunks(3) {
            let (function, kernels) = (&step[0], &step[1..]);
            assert!(
                function.start <= function.end && function.end - function.start < 1_000_000_000
            );
            for kernel in kernels {
                assert!(function.start <= kernel.start && kernel.end <= function.end);
            }
            assert!(function.start.abs_diff(registry::clock::now()) < 60_000_000_000);
        }
        let calibration = markers
            .device(device)
            .ok()
            .and_then(|markers_of| markers_of.clock());
        assert!(calibration.is_some_and(|clock| clock.gpu > 0));
    });
}
