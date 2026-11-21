//! The routed experts' products of the built-in kernel package (`fused_moe`) on a device,
//! against the operator's formula computed on the host in FP32 over the same BF16 operands.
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
//! The bound is the products' own rounding: the gated rows are rounded once to BF16 between the
//! two products and the output once, each a relative error of at most 2^-9, and every sum is
//! FP32. Two such roundings of terms of either sign bound an element's error by 2% of the
//! largest reference value plus 1e-3.
//!
//! The cases need GPU 0 and compile their modules through the tree's compile environment; their
//! tensors take a few megabytes. Run them on a GPU host:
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
use ops::fp4::ValueLayout;
use platform::{DeviceAllocation, DeviceRange, Stream};
use tensor::{DType, Device, Tensor};

use device::{DEVICE, Kernels, TestResult};

/// The extents of the routed block: features, an expert's width, the block's experts and the
/// routes of a token.
const HIDDEN: usize = 1024;
const WIDTH: usize = 128;
const EXPERTS: usize = 16;
const TOP: usize = 4;

/// The rows one MMA tile of the products' epilogue covers, which the `BlockMajorK` arrangement
/// shuffles rows within, and the elements of one contraction block (128 bytes of BF16).
const EPILOGUE_ROWS: u32 = 128;
const BLOCK_K: usize = 64;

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

/// `values` rounded to BF16, as FP32, and their BF16 bytes.
fn bf16(values: &[f32]) -> (Vec<f32>, Vec<u8>) {
    let tensor = Tensor::from_vec(values.to_vec(), values.len(), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let mut bytes = Vec::new();
    tensor.write_bytes(&mut bytes).unwrap();
    let rounded = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
        .collect();
    (rounded, bytes)
}

/// The BF16 bytes of `matrices` row-major `[rows, columns]` matrices in trtllm-gen's
/// `BlockMajorK` arrangement (`checkpoint::Layout::BlockMajorK`): each matrix as
/// `[columns / 64, rows, 64]`, its rows permuted by `layout`.
fn block_major_k(
    bytes: &[u8],
    (matrices, rows, columns): (usize, usize, usize),
    layout: ValueLayout,
) -> Vec<u8> {
    let block = BLOCK_K * 2;
    let matrix = rows * columns * 2;
    let mut arranged = vec![0_u8; bytes.len()];
    for at in 0..matrices {
        let (from, to) = (
            &bytes[at * matrix..][..matrix],
            &mut arranged[at * matrix..][..matrix],
        );
        for row in 0..rows {
            let placed = layout.destination(row as u64, rows as u64) as usize;
            for k in 0..columns / BLOCK_K {
                to[(k * rows + placed) * block..][..block]
                    .copy_from_slice(&from[row * columns * 2 + k * block..][..block]);
            }
        }
    }
    arranged
}

/// Device memory holding `bytes`, and the retained tensor of `dims` and `dtype` over it.
fn upload(
    stream: &Stream,
    bytes: &[u8],
    dims: &[usize],
    dtype: DType,
) -> (DeviceAllocation, Tensor) {
    let allocation = DeviceAllocation::linear(DEVICE, bytes.len().max(1)).unwrap();

    // SAFETY: the destination is the allocation just made for these bytes, the source this
    // slice, and the stream is waited for before the slice goes.
    unsafe {
        platform::memcpy_async(
            allocation.address(),
            bytes.as_ptr() as u64,
            bytes.len(),
            stream,
        )
        .unwrap();
    }
    stream.synchronize().unwrap();

    let tensor = ops::retained(
        allocation.address(),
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
    /// their BF16 rounding, row-major.
    up_gate: Vec<f32>,
    /// `[held, hidden, width]`, likewise.
    down: Vec<f32>,
    /// The first slot the stacks hold, and how many they hold.
    first: usize,
    held: usize,
}

impl Block {
    fn new(first: usize, held: usize, draw: &mut Draw) -> (Self, Vec<u8>, Vec<u8>) {
        let scale = 1.0 / (HIDDEN as f32).sqrt();
        let up_gate: Vec<f32> = (0..held * 2 * WIDTH * HIDDEN)
            .map(|_| draw.normal() * scale)
            .collect();
        let down: Vec<f32> = (0..held * HIDDEN * WIDTH)
            .map(|_| draw.normal() / (WIDTH as f32).sqrt())
            .collect();
        let (up_gate, up_gate_bytes) = bf16(&up_gate);
        let (down, down_bytes) = bf16(&down);
        let gated = ValueLayout::InterleavedShuffled {
            epilogue_tile_m: EPILOGUE_ROWS,
        };
        let projected = ValueLayout::Shuffled {
            epilogue_tile_m: EPILOGUE_ROWS,
        };
        let up_gate_bytes = block_major_k(&up_gate_bytes, (held, 2 * WIDTH, HIDDEN), gated);
        let down_bytes = block_major_k(&down_bytes, (held, HIDDEN, WIDTH), projected);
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
    _memory: Vec<DeviceAllocation>,
    rows: usize,
    first: usize,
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
        vec![Bucket::decode(1, true)]
    }

    fn forward(&self, _bucket: &Bucket) -> Result<Vec<Tensor>> {
        let _packages = ops::packages::enter(device::packages());
        let [hidden, up_gate, down, ids, weights, live] = &self.call.tensors[..] else {
            unreachable!("a call states six tensors");
        };
        let out = ops::empty((self.call.rows, HIDDEN), DType::BF16)?;

        let operands = [hidden, up_gate, down, ids, weights, live, &out]
            .map(|tensor| ops::operand(tensor).unwrap());
        let [hidden, up_gate, down, ids, weights, live, written] = &operands;
        device::packages().launch(
            "fused_moe/bf16",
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
}

/// The BF16 bytes of the products of `rows` rows, read back from the device.
fn read(stream: &Stream, tensor: &Tensor, rows: usize) -> Vec<f32> {
    let operand = ops::operand(tensor).unwrap();
    let mut bytes = vec![0_u8; rows * HIDDEN * 2];
    // SAFETY: the source is the products' leading rows and the destination this vector, which
    // outlives the synchronization.
    unsafe {
        platform::memcpy_async(
            bytes.as_mut_ptr() as u64,
            operand.ptr.address(),
            bytes.len(),
            stream,
        )
        .unwrap();
    }
    stream.synchronize().unwrap();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
        .collect()
}

/// Runs the products of `ids` and `weights` over `hidden`'s rows, `live` of them holding a token,
/// with `block`'s stacks, and checks the live rows against the formula.
fn compare(
    (block, up_gate, down): (&Block, &[u8], &[u8]),
    (hidden, ids, weights): (&[f32], &[u32], &[f32]),
    live: usize,
    case: &str,
) -> TestResult {
    let rows = ids.len() / TOP;
    let (hidden, hidden_bytes) = bf16(hidden);
    let stack = |bytes: &[u8], dims: &[usize]| (bytes.to_vec(), dims.to_vec(), DType::BF16);
    let operands = [
        (hidden_bytes, vec![rows, HIDDEN], DType::BF16),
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
        }),
        graphs: Graphs::meta(Arc::new(engine::modules::generation(0)), INPUTS),
    };
    profiled.graphs.profile_run(&profiled)?;
    let generation = kernels.generation(1, &profiled.graphs.keys())?;

    let stream = Stream::new(DEVICE)?;
    let (memory, tensors): (Vec<_>, Vec<_>) = operands
        .iter()
        .map(|(bytes, dims, dtype)| upload(&stream, bytes, dims, *dtype))
        .unzip();
    let region = DeviceAllocation::linear(DEVICE, profiled.graphs.peak() as usize)?;
    let range = DeviceRange::new(
        platform::DevicePtr::from_address(region.address()),
        region.len(),
    );
    let runner = Products {
        call: Arc::new(Call {
            tensors,
            _memory: memory,
            rows,
            first: block.first,
        }),
        graphs: Graphs::new(
            stream.clone(),
            generation,
            range,
            INPUTS,
            profiled.graphs.input_peak(),
            2,
        )?,
    };
    runner.graphs.profile_run(&runner)?;

    let bucket = Bucket::decode(1, true);
    runner.graphs.prepare_inputs(&runner, &bucket, |columns| {
        runner.idle_inputs(&bucket, columns)
    })?;
    let outputs = runner.graphs.eager(&runner, &bucket)?;
    runner.graphs.wait()?;
    let got = read(&stream, &outputs[0], live);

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
    let bound = 0.02 * peak + 1e-3;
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

#[test]
#[ignore = "requires a GPU"]
fn the_products_of_dispatched_rows_sum_the_held_experts_routes() -> TestResult {
    // Two source ranks' blocks of sixteen rows; the first sent twelve, the second fourteen, and
    // the rows after each count route to no slot. This rank holds slots 8..16.
    const BLOCK_ROWS: usize = 16;
    let mut draw = Draw::new(7);
    let (block, up_gate, down) = Block::new(EXPERTS / 2, EXPERTS / 2, &mut draw);

    let rows = 2 * BLOCK_ROWS;
    let hidden: Vec<f32> = (0..rows * HIDDEN).map(|_| draw.normal()).collect();
    let (mut ids, weights) = routes(rows, &mut draw);
    for (source, sent) in [(0, 12), (1, 14)] {
        for row in source * BLOCK_ROWS + sent..(source + 1) * BLOCK_ROWS {
            ids[row * TOP..][..TOP].fill(NO_SLOT);
        }
    }

    compare(
        (&block, &up_gate, &down),
        (&hidden, &ids, &weights),
        rows,
        "dispatched rows",
    )
}

#[test]
#[ignore = "requires a GPU"]
fn the_products_of_a_decode_step_with_fewer_routes_than_experts_sum_each_route() -> TestResult {
    // Three rows of four routes over the sixteen slots a rank holds whole, twelve routes for
    // sixteen experts: the per-route products. Of the bucket's three rows the step holds two.
    let mut draw = Draw::new(11);
    let (block, up_gate, down) = Block::new(0, EXPERTS, &mut draw);

    let rows = 3;
    let hidden: Vec<f32> = (0..rows * HIDDEN).map(|_| draw.normal()).collect();
    let (ids, weights) = routes(rows, &mut draw);
    compare(
        (&block, &up_gate, &down),
        (&hidden, &ids, &weights),
        2,
        "decode rows",
    )
}
