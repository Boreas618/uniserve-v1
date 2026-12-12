//! The preparation of a decoded image for Qwen3-VL's tower on a device: the built-in kernels
//! `resize_bicubic` and `patchify` (`packages/kernels/builtin-kernels/src/pixels.rs`), composed as
//! the tower's `encode` composes them (`packages/layers/src/vision`: the frame `[height, width, 3]`
//! viewed channels first, resized to its grid's pixels, normalized and patched into BF16 rows),
//! against the `pixel_values` transformers' Qwen2-VL image processor computes of the same frames
//! (`packages/layers/tests/fixtures/pixels`, written by its `generate.py`).
//!
//! The kernels compute where a served model's `encode` computes them, in an instance of the
//! model's modules ([`instance`]) apart from the one the forward enters for the base's calls
//! of operators ([`device::packages`]), as a served model's instance is apart from the kernels it
//! enters (`PackageModel` in `backends/engine/src/package/mod.rs`). The resize copies its filter
//! tables to the device, a call of the base's strided copy, which computes in the entered
//! instance.
//!
//! The cases cover a kept size, an enlargement, a reduction, axes resized each way and by under
//! a pixel, two normalizations, and the RGB rows the reference converted containers with
//! transparency and with 16-bit samples to; each states the grid and the FP32 normalization
//! constants the reference used, which `qwen3-vl`'s own tests hold its sizing and normalization
//! to.
//!
//! The bound is the BF16 rounding of the reference alone. The resize is the reference's integer
//! arithmetic (its int16 weights, 32-bit sums, half-unit bias and shift), so its 8-bit result is
//! the reference's to the bit; the normalization is the reference's two FP32 operations on the
//! same constants, `(x − mean) / std` with an IEEE subtraction and division, so the FP32 value
//! before the store is the reference's `r`. The store rounds it to nearest even into BF16, whose
//! 8 significant bits give a unit roundoff of 2^-8: `|got − r| ≤ 2^-8 · |r|` for every element.
//!
//! The cases need GPU 0 and compile their modules through the tree's compile environment. They
//! run on a thread `platform::background::run` started, whose capability the module loads,
//! allocations and page-locked copies take. Run them on a GPU host:
//!
//! ```text
//! cargo test -p engine --test it pixels_device -- --ignored --test-threads 1
//! ```

use super::device;

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use engine::runner::buckets::Bucket;
use engine::runner::graphs::{Forward, Graphs};
use engine::worker::Result;
use ops::Argument;
use platform::{Background, DeviceAllocation, Stream};
use tensor::{DType, Tensor};

use device::{DEVICE, Kernels, TestResult};

/// The released Qwen3.6 processor's patching, which every case states.
const PATCH: usize = 16;
const TEMPORAL: usize = 2;
const MERGE: usize = 2;
const CHANNELS: usize = 3;

/// The input bytes the forwards read none of.
const INPUTS: u64 = 256;

/// BF16's unit roundoff: half its spacing relative to a value, with 8 significant bits.
const BF16_ROUNDOFF: f32 = 1.0 / 256.0;

/// The module instance (WebAssembly's term) of the tree's built-in modules the cases' kernels
/// compute in, as a served model's `encode` computes in the model's own instance: apart from the
/// instance the forward enters ([`device::packages`]), where the base's calls of operators from
/// inside those kernels compute.
///
/// A kernel launched in the entered instance itself calls no operator of the base, since the
/// call would resolve in the instance the kernel is computing in, which the base refuses
/// (`backends/engine/src/package/dispatch.rs`).
fn instance() -> Arc<dyn ops::Packages> {
    static INSTANCE: OnceLock<Arc<dyn ops::Packages>> = OnceLock::new();
    Arc::clone(INSTANCE.get_or_init(|| {
        let builtins = registry::tree_builtins().expect("the tree's built-in packages build");
        engine::packages(builtins, None).expect("the built-in packages instantiate")
    }))
}

/// The directory of the fixtures.
fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packages/layers/tests/fixtures/pixels")
}

/// One fixture image and what the reference made of it.
struct Case {
    name: String,
    /// The frame, `[height, width, 3]` 8-bit RGB rows.
    frame: Vec<u8>,
    height: usize,
    width: usize,
    /// The grid's patch rows and columns.
    grid: (usize, usize),
    /// The FP32 bytes of the normalization constants on the 8-bit scale.
    mean: Vec<u8>,
    std: Vec<u8>,
    /// The reference's `pixel_values` of one temporal frame, `[patches, 3, PATCH, PATCH]`.
    expected: Vec<f32>,
}

/// The fixture cases (`cases.txt`).
fn cases() -> Vec<Case> {
    let directory = fixtures();
    let manifest = std::fs::read_to_string(directory.join("cases.txt")).unwrap();
    let constants = |text: &str| -> Vec<u8> {
        text.split(',')
            .flat_map(|word| u32::from_str_radix(word, 16).unwrap().to_le_bytes())
            .collect()
    };
    manifest
        .lines()
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let number = |index: usize| -> usize { fields[index].parse().unwrap() };
            let name = fields[0].to_owned();
            let expected = std::fs::read(directory.join(format!("{name}.out")))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect();
            Case {
                frame: std::fs::read(directory.join(format!("{name}.in"))).unwrap(),
                width: number(1),
                height: number(2),
                grid: (number(6), number(7)),
                mean: constants(fields[10]),
                std: constants(fields[11]),
                expected,
                name,
            }
        })
        .collect()
}

/// Device memory holding `bytes`, and the retained tensor of `dims` and `dtype` over it.
fn upload(
    background: &Background,
    stream: &Stream,
    bytes: &[u8],
    dims: &[usize],
    dtype: DType,
) -> (std::sync::Arc<DeviceAllocation>, Tensor) {
    let allocation = std::sync::Arc::new(
        DeviceAllocation::linear(background, DEVICE, bytes.len().max(1)).unwrap(),
    );

    // The destination is the allocation just made for these bytes.
    let to = allocation.lease().slice(0, bytes.len() as u64).unwrap();
    platform::copy_from_host(background, &to, bytes, stream)
        .unwrap()
        .wait()
        .unwrap();

    let tensor = ops::retained(
        &allocation.lease(),
        dims,
        dtype,
        &ops::cuda(DEVICE.0 as usize),
    )
    .unwrap();
    (allocation, tensor)
}

/// The tensors of one preparation: the frame and the two normalization constants.
struct Operands {
    tensors: Vec<Tensor>,
    _memory: Vec<std::sync::Arc<DeviceAllocation>>,
    grid: (usize, usize),
}

/// A runner of one eager forward: the frame resized and patched as the tower's encode does.
struct Preparation {
    operands: Arc<Operands>,
    graphs: Graphs,
}

impl Forward for Preparation {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn eager_buckets(&self) -> Vec<Bucket> {
        vec![Bucket::step(
            "decode",
            engine::batch::StepMode::DECODE_GREEDY,
            1,
            1,
        )]
    }

    fn forward(&self, _bucket: &Bucket) -> Result<Vec<Tensor>> {
        // The base's calls of operators resolve in the entered instance; the kernels compute in
        // the model's.
        let instance = instance();
        let [frame, mean, std] = &self.operands.tensors[..] else {
            unreachable!("a preparation states three tensors");
        };
        let (rows, columns) = self.operands.grid;

        // The frame's channels first, a view of its interleaved bytes, resized to the grid's
        // pixels.
        let planes = frame.permute((2, 0, 1))?;
        let resized = ops::empty((CHANNELS, rows * PATCH, columns * PATCH), DType::U8)?;
        let [planes_operand, resized_operand] =
            [&planes, &resized].map(|tensor| ops::operand(tensor).unwrap());
        instance.launch(
            "resize_bicubic",
            &[
                Argument::Read(&planes_operand),
                Argument::Write(&resized_operand),
            ],
            None,
        )?;

        let width = CHANNELS * TEMPORAL * PATCH * PATCH;
        let out = ops::empty((rows * columns, width), DType::BF16)?;
        let operands = [&resized, mean, std, &out].map(|tensor| ops::operand(tensor).unwrap());
        let [resized, mean, std, written] = &operands;
        instance.launch(
            "patchify",
            &[
                Argument::Read(resized),
                Argument::Read(mean),
                Argument::Read(std),
                Argument::Integer(PATCH as i128),
                Argument::Integer(MERGE as i128),
                Argument::Integer(TEMPORAL as i128),
                Argument::Write(written),
            ],
            None,
        )?;
        Ok(vec![out])
    }

    fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        columns.fill(0);
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        device::packages()
    }
}

/// The BF16 elements of `tensor`, `elements` of them, read back from the device as FP32.
fn read(background: &Background, stream: &Stream, tensor: &Tensor, elements: usize) -> Vec<f32> {
    let operand = ops::operand(tensor).unwrap();
    let mut bytes = vec![0_u8; elements * 2];
    // The source is the patches' elements.
    let from = operand
        .lease()
        .unwrap()
        .narrow(operand.address(), bytes.len() as u64)
        .unwrap();
    platform::copy_to_host(background, &mut bytes, &from, stream).unwrap();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
        .collect()
}

/// Prepares `case`'s frame on the device and holds every element to the reference within BF16's
/// rounding of it. Returns the largest error relative to the reference's magnitude.
fn compare(background: &Background, case: &Case) -> TestResult<f32> {
    let operands = [
        (
            case.frame.clone(),
            vec![case.height, case.width, CHANNELS],
            DType::U8,
        ),
        (case.mean.clone(), vec![CHANNELS], DType::F32),
        (case.std.clone(), vec![CHANNELS], DType::F32),
    ];

    // The profile run names the modules over meta tensors of the same extents.
    let mut kernels = Kernels::open()?;
    let meta = |dims: &[usize], dtype: DType| ops::meta_tensor(dims.to_vec(), dtype).unwrap();
    let profiled = Preparation {
        operands: Arc::new(Operands {
            tensors: operands
                .iter()
                .map(|(_, dims, dtype)| meta(dims, *dtype))
                .collect(),
            _memory: Vec::new(),
            grid: case.grid,
        }),
        graphs: Graphs::meta(Arc::new(engine::modules::generation(0)), INPUTS),
    };
    profiled.graphs.profile_run(&profiled)?;
    let generation = kernels.generation(background, 1, &profiled.graphs.keys())?;

    let stream = Stream::with_least_priority(DEVICE)?;
    let (memory, tensors): (Vec<_>, Vec<_>) = operands
        .iter()
        .map(|(bytes, dims, dtype)| upload(background, &stream, bytes, dims, *dtype))
        .unzip();
    let region = std::sync::Arc::new(DeviceAllocation::linear(
        background,
        DEVICE,
        profiled.graphs.peak() as usize,
    )?);
    let range = region.lease();
    let runner = Preparation {
        operands: Arc::new(Operands {
            tensors,
            _memory: memory,
            grid: case.grid,
        }),
        graphs: Graphs::new(
            background,
            stream.clone(),
            generation,
            range,
            (0, INPUTS),
            profiled.graphs.input_peak(),
            2,
        )?,
    };
    runner.graphs.profile_run(&runner)?;

    let bucket = Bucket::step("decode", engine::batch::StepMode::DECODE_GREEDY, 1, 1);
    runner.graphs.prepare_inputs(&runner, &bucket, |columns| {
        runner.idle_inputs(&bucket, columns)
    })?;
    let outputs = runner.graphs.eager(&runner, &bucket)?;
    runner.graphs.wait()?;

    let (rows, columns) = case.grid;
    let frame = CHANNELS * PATCH * PATCH;
    let got = read(
        background,
        &stream,
        &outputs[0],
        rows * columns * TEMPORAL * frame,
    );
    assert_eq!(case.expected.len(), rows * columns * frame, "{}", case.name);

    // A row of the reference's is `[channel, y, x]` of one frame; a row of the kernel's is
    // `[channel, frame, y, x]`, the frame repeated.
    let mut largest = 0.0_f32;
    for (patch, want) in case.expected.chunks(frame).enumerate() {
        let row = &got[patch * TEMPORAL * frame..][..TEMPORAL * frame];
        for channel in 0..CHANNELS {
            let plane = PATCH * PATCH;
            let want = &want[channel * plane..][..plane];
            for copy in 0..TEMPORAL {
                let at = (channel * TEMPORAL + copy) * plane;
                for (pixel, (got, want)) in row[at..][..plane].iter().zip(want).enumerate() {
                    let error = (got - want).abs();
                    assert!(
                        error <= BF16_ROUNDOFF * want.abs(),
                        "{}: patch {patch} channel {channel} frame {copy} pixel {pixel}: {got} \
                         for {want}",
                        case.name
                    );
                    if *want != 0.0 {
                        largest = largest.max(error / want.abs());
                    }
                }
            }
        }
    }
    Ok(largest)
}

#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_frame_is_resized_normalized_and_patched_as_the_reference_processor_does() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        for case in cases() {
            let largest = compare(background, &case)?;
            eprintln!(
                "{}: {}x{} to {}x{} patches, largest error {largest:e} of the reference",
                case.name, case.width, case.height, case.grid.1, case.grid.0
            );
        }
        Ok(())
    })
}
