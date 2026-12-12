//! The routed experts' products of the built-in kernel package (`fused_moe`) on a device,
//! against the operator's formula computed on the host in FP32 over the same BF16 or FP16
//! operands.
//!
//! The kernel is the package's (`packages/kernels/builtin-kernels/src/moe.rs`), reached the way
//! the base reaches a package kernel (`ops::Packages`): a profile run names its modules, which
//! the tree's compile environment builds, and an eager forward launches them. Each case is a
//! call a routed layer makes:
//!
//! - the rows an expert group dispatched to a rank (`collective::Dispatched`): two source ranks'
//!   blocks, each with rows past what its rank sent, whose routes name no slot, of which the
//!   rank holds the second half of the slots;
//! - a decode step's own rows with fewer routes than held experts (the per-route products),
//!   whose rows past the step's live count are left to padding.
//!
//! Each runs over BF16 and over FP16 stacks and activations; FP16 takes the per-route products
//! at every step.
//!
//! The bound is the products' own rounding: the gated rows are rounded once to the element type
//! between the two products and the output once, each a relative error of at most its unit
//! roundoff (2^-9 for BF16, 2^-11 for FP16), and every sum is FP32. Two such roundings of terms
//! of either sign bound an element's error by 2% of the largest reference value plus 1e-3 for
//! BF16, and by a quarter of that share for FP16.
//!
//! The cases need GPU 0 and compile their modules through the tree's compile environment; their
//! tensors take a few megabytes. Each runs on a thread `platform::background::run` started, whose
//! capability the module loads, allocations and page-locked copies take. Run them on a GPU host:
//!
//! ```text
//! cargo test --release -p engine --test it routed_device -- --ignored --test-threads 1
//! ```

// The helpers below unwrap, as tests do (`clippy.toml`).

use super::device;

use std::sync::Arc;

use engine::runner::buckets::Bucket;
use engine::runner::graphs::{Forward, Graphs};
use engine::worker::Result;
use ops::Argument;
use platform::{Background, DeviceAllocation, Stream};
use tensor::{DType, Device, Tensor};
use weights::{Layout, Rows, Tiles};

use device::{DEVICE, Kernels, TestResult};

/// The extents of the routed block: features, an expert's width, the block's experts and the
/// routes of a token.
const HIDDEN: usize = 1024;
const WIDTH: usize = 128;
const EXPERTS: usize = 16;
const TOP: usize = 4;

/// A slot no rank holds: the route of a row no rank filled.
const NO_SLOT: u32 = u32::MAX;

/// The input bytes the forwards read none of.
const INPUTS: u64 = 256;

/// A generator of fixed seed (xorshift): uniform values in `[0, 1)`, normals and integers.
struct Draw(u64);

impl Draw {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f32 {
        let (u, v) = (self.uniform(), self.uniform());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }

    fn below(&mut self, below: usize) -> usize {
        ((self.uniform() * below as f64) as usize).min(below - 1)
    }
}

/// `values` rounded to the 16-bit `dtype` (BF16 or FP16), as FP32, and their bytes.
fn rounded(values: &[f32], dtype: DType) -> (Vec<f32>, Vec<u8>) {
    let tensor = Tensor::from_vec(values.to_vec(), values.len(), &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let mut bytes = Vec::new();
    tensor.write_bytes(&mut bytes).unwrap();
    (widened(&bytes, dtype), bytes)
}

/// The FP32 values of the 16-bit `dtype` elements in `bytes`.
fn widened(bytes: &[u8], dtype: DType) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|element| {
            let bits = u16::from_le_bytes(*element);
            match dtype {
                DType::F16 => half::f16::from_bits(bits).to_f32(),
                _ => f32::from_bits(u32::from(bits) << 16),
            }
        })
        .collect()
}

/// The 16-bit bytes of `matrices` row-major `[rows, columns]` matrices in trtllm-gen's
/// `BlockMajorK` arrangement (`Layout::new(Rows::Shuffled { gated }, Tiles::BlockMajorK)`).
fn block_major_k(
    bytes: &[u8],
    (matrices, rows, columns): (usize, usize, usize),
    gated: bool,
) -> Vec<u8> {
    weights::arrange(
        bytes,
        &[matrices, rows, columns],
        2,
        Layout::new(Rows::Shuffled { gated }, Tiles::BlockMajorK),
    )
    .unwrap()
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

/// The little-endian bytes of `values`.
fn bytes_of<T: Copy>(values: &[T], encode: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    values.iter().flat_map(|value| encode(*value)).collect()
}

/// The held experts' stacks and one call of the products over them.
struct Block {
    /// `[held, 2 · width, hidden]` up rows then gate rows of each held expert, as FP32 values of
    /// their rounding to the element type, row-major.
    up_gate: Vec<f32>,
    /// `[held, hidden, width]`, likewise.
    down: Vec<f32>,
    /// The first slot the stacks hold, and how many they hold.
    first: usize,
    held: usize,
}

impl Block {
    fn new(first: usize, held: usize, dtype: DType, draw: &mut Draw) -> (Self, Vec<u8>, Vec<u8>) {
        let scale = 1.0 / (HIDDEN as f32).sqrt();
        let up_gate: Vec<f32> = (0..held * 2 * WIDTH * HIDDEN)
            .map(|_| draw.normal() * scale)
            .collect();
        let down: Vec<f32> = (0..held * HIDDEN * WIDTH)
            .map(|_| draw.normal() / (WIDTH as f32).sqrt())
            .collect();
        let (up_gate, up_gate_bytes) = rounded(&up_gate, dtype);
        let (down, down_bytes) = rounded(&down, dtype);
        let up_gate_bytes = block_major_k(&up_gate_bytes, (held, 2 * WIDTH, HIDDEN), true);
        let down_bytes = block_major_k(&down_bytes, (held, HIDDEN, WIDTH), false);
        (
            Self {
                up_gate,
                down,
                first,
                held,
            },
            up_gate_bytes,
            down_bytes,
        )
    }

    /// The operator's formula for one row: `Σ_k w_k · down_e · silu(gate_e · x) ⊙ (up_e · x)`
    /// over the routes whose slot `e + first` the stacks hold.
    fn row(&self, x: &[f32], ids: &[u32], weights: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; HIDDEN];
        for (&slot, &weight) in ids.iter().zip(weights) {
            let Some(expert) = (slot as usize)
                .checked_sub(self.first)
                .filter(|expert| *expert < self.held)
            else {
                continue;
            };
            let stack = &self.up_gate[expert * 2 * WIDTH * HIDDEN..][..2 * WIDTH * HIDDEN];
            let product = |row: usize| -> f32 {
                stack[row * HIDDEN..][..HIDDEN]
                    .iter()
                    .zip(x)
                    .map(|(w, x)| w * x)
                    .sum()
            };
            let gated: Vec<f32> = (0..WIDTH)
                .map(|column| {
                    let (up, gate) = (product(column), product(WIDTH + column));
                    gate / (1.0 + (-gate).exp()) * up
                })
                .collect();
            let down = &self.down[expert * HIDDEN * WIDTH..][..HIDDEN * WIDTH];
            for (feature, sum) in out.iter_mut().enumerate() {
                let projected: f32 = down[feature * WIDTH..][..WIDTH]
                    .iter()
                    .zip(&gated)
                    .map(|(w, g)| w * g)
                    .sum();
                *sum += weight * projected;
            }
        }
        out
    }
}

/// One call of the products: its rows, routes and live count on the device.
struct Call {
    tensors: Vec<Tensor>,
    _memory: Vec<std::sync::Arc<DeviceAllocation>>,
    rows: usize,
    first: usize,
    /// The element type of the stacks, the activations and the output.
    dtype: DType,
}

/// A runner of one eager forward: the call of `fused_moe` over [`Call`]'s tensors.
struct Products {
    call: Arc<Call>,
    graphs: Graphs,
}

impl Forward for Products {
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
        let [hidden, up_gate, down, ids, weights, live] = &self.call.tensors[..] else {
            unreachable!("a call states six tensors");
        };
        let out = ops::empty((self.call.rows, HIDDEN), self.call.dtype)?;

        let operands = [hidden, up_gate, down, ids, weights, live, &out]
            .map(|tensor| ops::operand(tensor).unwrap());
        let [hidden, up_gate, down, ids, weights, live, written] = &operands;
        let key = match self.call.dtype {
            DType::F16 => "fused_moe/f16",
            _ => "fused_moe/bf16",
        };
        device::packages().launch(
            key,
            &[
                Argument::Read(hidden),
                Argument::Read(up_gate),
                Argument::Read(down),
                Argument::Read(ids),
                Argument::Read(weights),
                Argument::Read(live),
                Argument::Integer(EXPERTS as i128),
                Argument::Integer(self.call.first as i128),
                // `layers::ops::activation::SILU`.
                Argument::Integer(0),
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

/// The products of `rows` rows in the 16-bit `dtype`, read back from the device.
fn read(
    background: &Background,
    stream: &Stream,
    tensor: &Tensor,
    rows: usize,
    dtype: DType,
) -> Vec<f32> {
    let operand = ops::operand(tensor).unwrap();
    let mut bytes = vec![0_u8; rows * HIDDEN * 2];
    // The source is the products' leading rows.
    let from = operand
        .lease()
        .unwrap()
        .narrow(operand.address(), bytes.len() as u64)
        .unwrap();
    platform::copy_to_host(background, &mut bytes, &from, stream).unwrap();
    widened(&bytes, dtype)
}

/// Runs the products of `ids` and `weights` over `hidden`'s rows, `live` of them holding a token,
/// with `block`'s stacks of the element type `dtype`, and checks the live rows against the
/// formula.
fn compare(
    background: &Background,
    (block, up_gate, down): (&Block, &[u8], &[u8]),
    (hidden, ids, weights): (&[f32], &[u32], &[f32]),
    (live, dtype): (usize, DType),
    case: &str,
) -> TestResult {
    let rows = ids.len() / TOP;
    let (hidden, hidden_bytes) = rounded(hidden, dtype);
    let stack = |bytes: &[u8], dims: &[usize]| (bytes.to_vec(), dims.to_vec(), dtype);
    let operands = [
        (hidden_bytes, vec![rows, HIDDEN], dtype),
        stack(up_gate, &[block.held, 2 * WIDTH, HIDDEN]),
        stack(down, &[block.held, HIDDEN, WIDTH]),
        (bytes_of(ids, u32::to_le_bytes), vec![rows, TOP], DType::U32),
        (
            bytes_of(weights, f32::to_le_bytes),
            vec![rows, TOP],
            DType::F32,
        ),
        (
            bytes_of(&[live as u32], u32::to_le_bytes),
            vec![1],
            DType::U32,
        ),
    ];

    // The profile run names the modules over meta tensors of the same extents.
    let mut kernels = Kernels::open()?;
    let meta = |dims: &[usize], dtype: DType| ops::meta_tensor(dims.to_vec(), dtype).unwrap();
    let profiled = Products {
        call: Arc::new(Call {
            tensors: operands
                .iter()
                .map(|(_, dims, dtype)| meta(dims, *dtype))
                .collect(),
            _memory: Vec::new(),
            rows,
            first: block.first,
            dtype,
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
    let runner = Products {
        call: Arc::new(Call {
            tensors,
            _memory: memory,
            rows,
            first: block.first,
            dtype,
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
    let got = read(background, &stream, &outputs[0], live, dtype);

    let expected: Vec<f32> = (0..live)
        .flat_map(|row| {
            block.row(
                &hidden[row * HIDDEN..][..HIDDEN],
                &ids[row * TOP..][..TOP],
                &weights[row * TOP..][..TOP],
            )
        })
        .collect();
    let peak = expected
        .iter()
        .fold(0.0_f32, |peak, value| peak.max(value.abs()));
    // The share of the peak scales with the element type's unit roundoff (2^-9 for BF16).
    let share = match dtype {
        DType::F16 => 0.02 / 4.0,
        _ => 0.02,
    };
    let bound = share * peak + 1e-3;
    for (at, (got, want)) in got.iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() <= bound,
            "{case}: row {} feature {}: {got} for {want} (bound {bound})",
            at / HIDDEN,
            at % HIDDEN
        );
    }
    Ok(())
}

/// Distinct routes of `rows` rows over the block's `EXPERTS` slots, with their weights.
fn routes(rows: usize, draw: &mut Draw) -> (Vec<u32>, Vec<f32>) {
    let mut ids = Vec::with_capacity(rows * TOP);
    for _ in 0..rows {
        let mut picked = Vec::with_capacity(TOP);
        while picked.len() < TOP {
            let slot = draw.below(EXPERTS) as u32;
            if !picked.contains(&slot) {
                picked.push(slot);
            }
        }
        ids.extend(picked);
    }
    let weights = (0..rows * TOP).map(|_| draw.uniform() as f32).collect();
    (ids, weights)
}

/// Two source ranks' blocks of sixteen rows; the first sent twelve, the second fourteen, and
/// the rows after each count route to no slot. This rank holds slots 8..16.
fn dispatched_rows(background: &Background, dtype: DType) -> TestResult {
    const BLOCK_ROWS: usize = 16;
    let mut draw = Draw::new(7);
    let (block, up_gate, down) = Block::new(EXPERTS / 2, EXPERTS / 2, dtype, &mut draw);

    let rows = 2 * BLOCK_ROWS;
    let hidden: Vec<f32> = (0..rows * HIDDEN).map(|_| draw.normal()).collect();
    let (mut ids, weights) = routes(rows, &mut draw);
    for (source, sent) in [(0, 12), (1, 14)] {
        for row in source * BLOCK_ROWS + sent..(source + 1) * BLOCK_ROWS {
            ids[row * TOP..][..TOP].fill(NO_SLOT);
        }
    }

    compare(
        background,
        (&block, &up_gate, &down),
        (&hidden, &ids, &weights),
        (rows, dtype),
        "dispatched rows",
    )
}

/// Three rows of four routes over the sixteen slots a rank holds whole, twelve routes for
/// sixteen experts: the per-route products. Of the bucket's three rows the step holds two.
fn decode_rows(background: &Background, dtype: DType) -> TestResult {
    let mut draw = Draw::new(11);
    let (block, up_gate, down) = Block::new(0, EXPERTS, dtype, &mut draw);

    let rows = 3;
    let hidden: Vec<f32> = (0..rows * HIDDEN).map(|_| draw.normal()).collect();
    let (ids, weights) = routes(rows, &mut draw);
    compare(
        background,
        (&block, &up_gate, &down),
        (&hidden, &ids, &weights),
        (2, dtype),
        "decode rows",
    )
}

#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn the_products_of_dispatched_rows_sum_the_held_experts_routes() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        dispatched_rows(background, DType::BF16)
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn the_products_of_a_decode_step_with_fewer_routes_than_experts_sum_each_route() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        decode_rows(background, DType::BF16)
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn the_fp16_products_of_dispatched_rows_sum_the_held_experts_routes() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        dispatched_rows(background, DType::F16)
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn the_fp16_products_of_a_decode_step_sum_each_route() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        decode_rows(background, DType::F16)
    })
}
