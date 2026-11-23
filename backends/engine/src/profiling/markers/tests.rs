//! The probe points' stamps: the host's reading of a device's buffer and their pairing into
//! spans, and, on a GPU, a capture's stamps around an attached kernel and an attached function.

use std::sync::Mutex;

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

/// A model library class's instance is its class's `forward`; a probed module's function is its
/// own name.
#[test]
fn a_class_is_entered_as_its_forward() {
    assert_eq!(
        function_of("models.qwen3.transformer.TransformerLayer"),
        "models::qwen3::transformer::TransformerLayer::forward"
    );
    assert_eq!(
        function_of("qwen3::model::DecoderLayer::forward"),
        "qwen3::model::DecoderLayer::forward"
    );
}

/// The spans the device tests' markers passed on.
static SPANS: Mutex<Vec<Closed>> = Mutex::new(Vec::new());

fn collect(closed: Closed) {
    SPANS.lock().unwrap().push(closed);
}

/// The compile jobs of the device tests: the tree's compile environment, a cache in the
/// system's temporary directory, for `device`'s target and model.
fn jobs(device: DeviceId) -> compile::Jobs {
    let tree = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = std::env::temp_dir().join("evoserve-markers-tests");
    compile::Jobs::new(
        compile::Cache::new(Vec::new(), root.join("modules")).unwrap(),
        Some(&tree),
        &proto::config::CompileConfig::default(),
        root.join("slots"),
        root.join("pins"),
        compile::Target::arch(device.compute_capability().unwrap()).unwrap(),
        device.name().unwrap(),
    )
    .unwrap()
}

/// The range markers' stamp and clock modules on `device`, compiled as the start compiles
/// them.
fn kernels(device: DeviceId) -> Kernels {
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
            compile::Request::new(jobs.key(&source, &constants).unwrap(), &source, &constants);
        let directory = jobs.ensure(&[request]).unwrap().remove(0);
        let device = platform::Device::new(device).unwrap();
        Arc::new(ops::compute::load(&device, &directory).unwrap())
    };
    Kernels {
        stamp: load("stamp"),
        clock: load("clock"),
    }
}

/// The modules a recorded launch table's calls reached, compiled and loaded on `device`: the
/// generation a capture of the recorded forward launches from.
fn installed(
    device: DeviceId,
    table: &[(std::borrow::Cow<'static, str>, String, String)],
) -> ops::Generation {
    let jobs = jobs(device);
    let keys: std::collections::BTreeSet<compile::Key> = table
        .iter()
        .flat_map(|(_, entry, _)| {
            entry
                .split(' ')
                .skip(2)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .map(|word| compile::Key::parse(&word).unwrap())
        .collect();
    let requests: Vec<compile::Request> = keys
        .iter()
        .map(|key| ops::compute::request(key).unwrap())
        .collect();
    let directories = jobs.ensure(&requests).unwrap();
    let platform_device = platform::Device::new(device).unwrap();
    let modules: Vec<(compile::Key, Arc<Image>)> = keys
        .into_iter()
        .zip(directories)
        .map(|(key, directory)| {
            let image = ops::compute::load(&platform_device, &directory).unwrap();
            (key, Arc::new(image))
        })
        .collect();
    crate::modules::kernels::generation(1).with_modules(modules)
}

/// A captured forward of generation 1, whose package attached a probe to `elementwise_binary` and
/// to the
/// function `toy::Layer::forward`, carries stamps around every launch of the kernel and around
/// the function, and none around another kernel; every replay hands on one span of each, on the
/// device, within the step, named by the step's batch, though the graph was captured on another
/// stream than the one it replays on. A generation that places no point captures no stamp.
#[test]
#[ignore = "requires a GPU"]
fn a_capture_stamps_the_attached_kernels_and_functions_at_every_replay() {
    use tensor::DType;

    const ROWS: usize = 4;
    const HIDDEN: usize = 64;
    let device = DeviceId(0);
    let markers = Markers::install(vec![(device, kernels(device))], collect).unwrap();
    let points: BTreeSet<String> = [
        "kernel::elementwise_binary".to_owned(),
        "toy::Layer::forward".to_owned(),
    ]
    .into();
    markers.place(1, Arc::new(points));
    markers.place(2, Arc::default());

    // The layer: two scalings, entered as a probed function of a module reports itself, each an
    // `elementwise_binary` of the tree's built-in packages.
    let forward = |x: &tensor::Tensor, gain: &tensor::Tensor| -> nn::Result<()> {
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
    meta.record_launches();
    {
        let _guard = meta.enter();
        let weight = |address, dims: &[usize]| {
            ops::retained(address, dims, DType::F32, &ops::meta()).unwrap()
        };
        forward(
            &weight(1 << 40, &[ROWS, HIDDEN]),
            &weight(2 << 40, &[HIDDEN]),
        )
        .unwrap();
    }
    let table: Vec<(std::borrow::Cow<'static, str>, String, String)> = meta
        .take_launches()
        .into_iter()
        .map(|(operator, key, path, ..)| (operator, key, path))
        .collect();
    let generation = Arc::new(installed(device, &table));

    // A forward run once carries no stamp, and a generation that places none neither.
    let stream = Stream::new(device).unwrap();
    assert!(profiler(&stream, &stream, 1).is_none());

    // The capture, on a stream of its own beside the one the graph replays on.
    let beside = Stream::new(device).unwrap();
    let region = DeviceAllocation::linear(device, 1 << 20).unwrap();
    let x = DeviceAllocation::linear(device, 4 * ROWS * HIDDEN).unwrap();
    let gain = DeviceAllocation::linear(device, 4 * HIDDEN).unwrap();
    let on_device = |allocation: &DeviceAllocation, dims: &[usize]| {
        ops::retained(allocation.address(), dims, DType::F32, &ops::cuda(0)).unwrap()
    };
    let context = ops::Context::new(
        0,
        beside.clone(),
        generation,
        platform::DeviceRange::new(DevicePtr::from_address(region.address()), region.len()),
    );
    context.record_launches();
    let capture = platform::Capture::begin(&beside, platform::CaptureMode::Relaxed).unwrap();
    assert!(profiler(&beside, &stream, 2).is_none());
    context.set_profiler(profiler(&beside, &stream, 1));
    {
        let _guard = context.enter();
        forward(
            &on_device(&x, &[ROWS, HIDDEN]),
            &on_device(&gain, &[HIDDEN]),
        )
        .unwrap();
    }
    context.set_profiler(None);
    let executable = capture.end().unwrap().instantiate().unwrap();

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
        assert!(function.start <= function.end && function.end - function.start < 1_000_000_000);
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
}
