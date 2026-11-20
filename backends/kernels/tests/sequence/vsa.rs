//! The video sparse attention's row kernels on the device, against the CPU's computation of the
//! same functions: the gated folds bit for bit, the tile preparation within its reduction's bound.
//!
//! Each case calls the operator on device views whose strides are the caller's (rows wider than
//! `heads · width`, tiles longer than `width`), which the kernels compile in or read as launch
//! words, and the CPU function on contiguous copies of the same values.

#![cfg(test)]

use crate::support;

use nn::{D, DType, Device, Tensor};
use ops::vsa::{
    AddGatedTilesArgs, ComposeGatedRowsArgs, PrepareTilesArgs, VsaAddGatedTiles,
    VsaComposeGatedRows, VsaPrepareTiles,
};
use support::Bench;

fn rounded(x: &Tensor, dtype: DType) -> Tensor {
    x.to_dtype(dtype).unwrap().to_dtype(DType::F32).unwrap()
}

fn gated_sum_cpu(fine: &Tensor, compressed: &Tensor, gate: &Tensor, tile: usize) -> Tensor {
    let (rows, heads, width) = fine.dims3().unwrap();
    let tiles = rows / tile;
    let dtype = fine.dtype();
    let per_row = compressed
        .to_dtype(DType::F32)
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .unsqueeze(1)
        .unwrap()
        .broadcast_as((tiles, tile, heads, width))
        .unwrap()
        .reshape((rows, heads, width))
        .unwrap();
    let product = rounded(&(per_row * gate.to_dtype(DType::F32).unwrap()).unwrap(), dtype);
    (fine.to_dtype(DType::F32).unwrap() + product)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

fn compose_gated_rows_cpu(
    fine: &Tensor,
    compressed: &Tensor,
    gate: &Tensor,
    tile: usize,
    rows: std::ops::Range<usize>,
    slots: &[u32],
) -> Tensor {
    let total_rows = fine.dims()[0];
    let members = slots.len();
    let owner_rows = total_rows / members;
    let folded = gated_sum_cpu(fine, compressed, gate, tile);
    let mut blocks: Vec<Option<Tensor>> = vec![None; members];
    for (member, &slot) in slots.iter().enumerate() {
        blocks[slot as usize] = Some(
            folded
                .narrow(0, member * owner_rows + rows.start, rows.len())
                .unwrap(),
        );
    }
    let ordered: Vec<Tensor> = blocks.into_iter().map(Option::unwrap).collect();
    Tensor::stack(&ordered, 0).unwrap()
}

fn prepare_tiles_cpu(
    rows: &[Tensor],
    gains: Option<(&Tensor, &Tensor)>,
    factors: Option<(&Tensor, &Tensor)>,
    sizes: &Tensor,
    tile: usize,
    rotated: usize,
    eps: f32,
) -> Vec<Tensor> {
    let (total_rows, _heads, width) = rows[0].dims3().unwrap();
    let tiles = total_rows / tile;
    let dtype = rows[0].dtype();
    let local = Tensor::arange(0_u32, tile as u32, &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap()
        .broadcast_as((tiles, tile))
        .unwrap();
    let valid = sizes
        .unsqueeze(1)
        .unwrap()
        .broadcast_as((tiles, tile))
        .unwrap();
    let padding = local
        .ge(&valid)
        .unwrap()
        .reshape((total_rows, 1, 1))
        .unwrap()
        .broadcast_as(rows[0].shape())
        .unwrap();

    [
        (&rows[0], gains.map(|(q, _)| q)),
        (&rows[1], gains.map(|(_, k)| k)),
        (&rows[2], None),
    ]
    .into_iter()
    .map(|(tensor, gain)| {
        let x = tensor.to_dtype(DType::F32).unwrap();
        let transformed = match gain {
            Some(gain) => {
                let inv = (x.sqr().unwrap().mean_keepdim(D::Minus1).unwrap() + f64::from(eps))
                    .unwrap()
                    .sqrt()
                    .unwrap()
                    .recip()
                    .unwrap();
                let normalized = rounded(
                    &x.broadcast_mul(&inv)
                        .unwrap()
                        .broadcast_mul(&gain.to_dtype(DType::F32).unwrap())
                        .unwrap(),
                    dtype,
                );
                if let Some((cos, sin)) = factors.filter(|_| rotated > 0) {
                    let half = rotated / 2;
                    let factor = |t: &Tensor| {
                        rounded(&t.to_dtype(DType::F32).unwrap(), dtype)
                            .unsqueeze(1)
                            .unwrap()
                    };
                    let (cos, sin) = (factor(cos), factor(sin));
                    let a = normalized.narrow(2, 0, half).unwrap();
                    let b = normalized.narrow(2, half, half).unwrap();
                    let p = |f: &Tensor, c: &Tensor| rounded(&f.broadcast_mul(c).unwrap(), dtype);
                    let t0 = rounded(&(p(&a, &cos) - p(&b, &sin)).unwrap(), dtype);
                    let t1 = rounded(&(p(&b, &cos) + p(&a, &sin)).unwrap(), dtype);
                    let rest = normalized.narrow(2, rotated, width - rotated).unwrap();
                    Tensor::cat(&[t0, t1, rest], 2).unwrap()
                } else {
                    normalized
                }
            }
            None => x,
        };
        padding
            .where_cond(&transformed.zeros_like().unwrap(), &transformed)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    })
    .collect()
}

/// `count` values of a fixed pattern of deviation about `scale`, distinct per `seed`.
fn pattern(count: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            // xorshift64*, mapped to [-1, 1) and summed twice for a bell-shaped spread.
            let mut draw = || {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
                bits as f32 / (1_u64 << 23) as f32 - 1.0
            };
            (draw() + draw()) * scale
        })
        .collect()
}

/// A CPU tensor of `dims` holding `values`, rounded into `dtype`.
fn host(values: Vec<f32>, dims: &[usize], dtype: DType) -> Tensor {
    Tensor::from_vec(values, dims, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// `dims` values of the pattern `seed`, or the fusion trap's `trap` in every position.
fn drawn(dims: &[usize], scale: f32, dtype: DType, seed: u64, trap: Option<f32>) -> Tensor {
    let count = dims.iter().product();
    let values = match trap {
        Some(value) => vec![value; count],
        None => pattern(count, scale, seed),
    };
    host(values, dims, dtype)
}

/// `values` on the device inside a buffer `extra` elements longer along `axis`, and the view of
/// the values: an operand whose stride on the axes before `axis` is the buffer's.
fn padded(bench: &mut Bench, values: &Tensor, axis: usize, extra: usize) -> (Tensor, Tensor) {
    let mut dims = values.dims().to_vec();
    let length = dims[axis];
    dims[axis] = extra;
    let zeros = Tensor::zeros(dims, values.dtype(), &Device::Cpu).unwrap();
    let buffer = bench.upload(&Tensor::cat(&[values, &zeros], axis).unwrap());
    let view = buffer.narrow(axis, 0, length).unwrap();
    (buffer, view)
}

/// The values of `tensor` as FP32, in row-major order.
fn flat(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// Holds `got` to `expected` bit for bit, naming the first difference.
fn assert_same(label: &str, got: &Tensor, expected: &Tensor) {
    assert_eq!(got.dims(), expected.dims(), "{label}");
    let (got, expected) = (flat(got), flat(expected));
    let differing = got
        .iter()
        .zip(&expected)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    if let Some(position) = got
        .iter()
        .zip(&expected)
        .position(|(left, right)| left.to_bits() != right.to_bits())
    {
        panic!(
            "{label}: {differing} of {} elements differ; first at {position}: {} vs {}",
            got.len(),
            got[position],
            expected[position]
        );
    }
}

/// The fusion trap: BF16 values where the FP32 product `(1 + 2⁻⁴)²` lies halfway between two
/// neighbours and narrows to the even one, and its sum with `1 + 2⁻⁷` is halfway again, so a
/// contracted multiply-add (one rounding) stores another value than the operator's two roundings.
const TRAP_ROW: f32 = 1.0 + 1.0 / 128.0;
const TRAP_FACTOR: f32 = 1.0 + 1.0 / 16.0;

/// `rows + compressed · gate` with the product in FP32 and one rounding: what a contracted
/// multiply-add stores, which a trap case's data must tell apart from the operator's result.
fn fused(rows: &Tensor, product: &Tensor) -> Tensor {
    (rows.to_dtype(DType::F32).unwrap() + product)
        .unwrap()
        .to_dtype(rows.dtype())
        .unwrap()
}

/// One gated fold: the rows' type and extents, the tile rows, the heads the rows' buffer holds
/// (its row stride in heads), the features a compression tile's buffer holds, and whether the
/// values are the fusion trap's.
struct Fold {
    dtype: DType,
    rows: usize,
    heads: usize,
    width: usize,
    tile: usize,
    row_heads: usize,
    tile_width: usize,
    trap: bool,
}

const FOLDS: [Fold; 5] = [
    Fold {
        dtype: DType::BF16,
        rows: 128,
        heads: 4,
        width: 64,
        tile: 64,
        row_heads: 4,
        tile_width: 64,
        trap: false,
    },
    Fold {
        dtype: DType::F16,
        rows: 128,
        heads: 3,
        width: 128,
        tile: 64,
        row_heads: 5,
        tile_width: 160,
        trap: false,
    },
    Fold {
        dtype: DType::F32,
        rows: 64,
        heads: 2,
        width: 32,
        tile: 64,
        row_heads: 2,
        tile_width: 32,
        trap: false,
    },
    Fold {
        dtype: DType::BF16,
        rows: 128,
        heads: 4,
        width: 64,
        tile: 64,
        row_heads: 4,
        tile_width: 64,
        trap: true,
    },
    Fold {
        dtype: DType::BF16,
        rows: 64,
        heads: 2,
        width: 32,
        tile: 64,
        row_heads: 3,
        tile_width: 32,
        trap: true,
    },
];

#[test]
fn vsa_add_gated_tiles_matches_the_cpu() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for (index, case) in FOLDS.iter().enumerate() {
        let label = format!(
            "{:?} {} rows of {}x{}, row stride {} heads, tile stride {}{}",
            case.dtype,
            case.rows,
            case.heads,
            case.width,
            case.row_heads,
            case.tile_width,
            if case.trap { ", the fusion trap" } else { "" }
        );
        let seed = 31 + index as u64 * 3;
        let (row_trap, factor_trap) = if case.trap {
            (Some(TRAP_ROW), Some(TRAP_FACTOR))
        } else {
            (None, None)
        };
        let shape = [case.rows, case.heads, case.width];
        let before = drawn(&shape, 0.25, case.dtype, seed, row_trap);
        let gate = drawn(&shape, 0.5, case.dtype, seed + 1, factor_trap);
        let compressed = drawn(
            &[case.heads, case.rows / case.tile, case.width],
            0.5,
            case.dtype,
            seed + 2,
            factor_trap,
        );

        let expected = gated_sum_cpu(&before, &compressed, &gate, case.tile);
        if case.trap {
            let per_row = compressed
                .to_dtype(DType::F32)
                .unwrap()
                .transpose(0, 1)
                .unwrap()
                .repeat_interleave_rows(case.tile);
            let product = (per_row * gate.to_dtype(DType::F32).unwrap()).unwrap();
            assert_ne!(
                flat(&expected),
                flat(&fused(&before, &product)),
                "{label}: the data cannot tell a fused multiply-add from two roundings"
            );
        }

        let extra = case.row_heads - case.heads;
        let (buffer, output) = padded(&mut bench, &before, 1, extra);
        let (_, gate) = padded(&mut bench, &gate, 1, extra);
        let (_, compressed) = padded(&mut bench, &compressed, 2, case.tile_width - case.width);
        bench.run(|| {
            Ok(ops::call::<VsaAddGatedTiles>(AddGatedTilesArgs {
                output: ops::operand(&output)?,
                compressed: ops::operand(&compressed)?,
                gate: ops::operand(&gate)?,
                tile_rows: case.tile as u32,
            })?)
        });
        let got = bench.download(&buffer).narrow(1, 0, case.heads).unwrap();
        assert_same(&label, &got, &expected);
    }
}

/// Rows `0..count` of each tile broadcast: the `[rows, heads, width]` compression each row reads.
trait RepeatRows {
    fn repeat_interleave_rows(&self, tile: usize) -> Tensor;
}

impl RepeatRows for Tensor {
    /// `self` is `[tiles, heads, width]`; each tile's row repeated `tile` times.
    fn repeat_interleave_rows(&self, tile: usize) -> Tensor {
        let (tiles, heads, width) = self.dims3().unwrap();
        self.unsqueeze(1)
            .unwrap()
            .broadcast_as((tiles, tile, heads, width))
            .unwrap()
            .reshape((tiles * tile, heads, width))
            .unwrap()
    }
}

/// One composition: the rows' type, the members and the rows each owns, the interval, the heads
/// and features, the tile rows, the payload slots, the heads the rows' buffer holds, the features
/// a compression tile's buffer holds, and whether the values are the fusion trap's.
struct Interval {
    dtype: DType,
    owner_rows: usize,
    start: usize,
    count: usize,
    heads: usize,
    width: usize,
    tile: usize,
    slots: &'static [u32],
    row_heads: usize,
    tile_width: usize,
    trap: bool,
}

const INTERVALS: [Interval; 4] = [
    // A permuted slot table and an interval inside the member.
    Interval {
        dtype: DType::BF16,
        owner_rows: 128,
        start: 32,
        count: 64,
        heads: 4,
        width: 64,
        tile: 64,
        slots: &[2, 0, 1],
        row_heads: 4,
        tile_width: 64,
        trap: false,
    },
    // Strided rows and tiles.
    Interval {
        dtype: DType::F16,
        owner_rows: 64,
        start: 16,
        count: 48,
        heads: 3,
        width: 128,
        tile: 64,
        slots: &[0, 1],
        row_heads: 6,
        tile_width: 192,
        trap: false,
    },
    Interval {
        dtype: DType::F32,
        owner_rows: 64,
        start: 0,
        count: 64,
        heads: 2,
        width: 32,
        tile: 64,
        slots: &[0],
        row_heads: 2,
        tile_width: 32,
        trap: false,
    },
    // The fusion trap, on strided rows.
    Interval {
        dtype: DType::BF16,
        owner_rows: 128,
        start: 0,
        count: 128,
        heads: 2,
        width: 64,
        tile: 64,
        slots: &[0, 1],
        row_heads: 3,
        tile_width: 64,
        trap: true,
    },
];

#[test]
fn vsa_compose_gated_rows_matches_the_cpu() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for (index, case) in INTERVALS.iter().enumerate() {
        let members = case.slots.len();
        let rows = members * case.owner_rows;
        let label = format!(
            "{:?} {members} members of {} rows, interval {}..{}, slots {:?}, row stride {} heads, \
             tile stride {}{}",
            case.dtype,
            case.owner_rows,
            case.start,
            case.start + case.count,
            case.slots,
            case.row_heads,
            case.tile_width,
            if case.trap { ", the fusion trap" } else { "" }
        );
        let seed = 37 + index as u64 * 3;
        let (row_trap, factor_trap) = if case.trap {
            (Some(TRAP_ROW), Some(TRAP_FACTOR))
        } else {
            (None, None)
        };
        let shape = [rows, case.heads, case.width];
        let fine = drawn(&shape, 0.25, case.dtype, seed, row_trap);
        let gate = drawn(&shape, 0.5, case.dtype, seed + 1, factor_trap);
        let compressed = drawn(
            &[case.heads, rows / case.tile, case.width],
            0.5,
            case.dtype,
            seed + 2,
            factor_trap,
        );
        let interval = case.start..case.start + case.count;

        let expected = compose_gated_rows_cpu(
            &fine,
            &compressed,
            &gate,
            case.tile,
            interval.clone(),
            case.slots,
        );
        if case.trap {
            let per_row = compressed
                .to_dtype(DType::F32)
                .unwrap()
                .transpose(0, 1)
                .unwrap()
                .repeat_interleave_rows(case.tile);
            let product = (per_row * gate.to_dtype(DType::F32).unwrap()).unwrap();
            let folded = fused(&fine, &product);
            // The trap's interval is every member's whole rows in slot order.
            assert_ne!(
                flat(&expected),
                flat(&folded),
                "{label}: the data cannot tell a fused multiply-add from two roundings"
            );
        }

        let extra = case.row_heads - case.heads;
        let (_, fine) = padded(&mut bench, &fine, 1, extra);
        let (_, gate) = padded(&mut bench, &gate, 1, extra);
        let (_, compressed) = padded(&mut bench, &compressed, 2, case.tile_width - case.width);
        let payload = bench.upload(
            &Tensor::full(
                f32::NAN,
                (members, case.count, case.heads, case.width),
                &Device::Cpu,
            )
            .unwrap()
            .to_dtype(case.dtype)
            .unwrap(),
        );
        bench.run(|| {
            Ok(ops::call::<VsaComposeGatedRows>(ComposeGatedRowsArgs {
                output: ops::operand(&payload)?,
                fine: ops::operand(&fine)?,
                compressed: ops::operand(&compressed)?,
                gate: ops::operand(&gate)?,
                tile_rows: case.tile as u32,
                slots: case.slots.to_vec(),
                owner_rows: case.owner_rows as u64,
                start: case.start as u64,
                count: case.count as u64,
            })?)
        });
        assert_same(&label, &bench.download(&payload), &expected);
    }
}

/// One preparation: the rows' type, the tiles' valid sizes, the heads and features, the rotated
/// features, the tile rows, whether Q and K are normalized, the heads the rows' buffer holds (its
/// row stride, which is the factor tables' too), and whether the factors rotate (`cosine = 0,
/// sine = 1` otherwise, which exchanges each rotated pair).
#[derive(Clone)]
struct Tiles {
    dtype: DType,
    sizes: &'static [u32],
    heads: usize,
    width: usize,
    rotated: usize,
    tile: usize,
    norm: bool,
    row_heads: usize,
    rotating: bool,
}

impl Tiles {
    fn rows(&self) -> usize {
        self.sizes.len() * self.tile
    }
}

/// The variance floor every preparation normalizes with.
const EPSILON: f32 = 1e-5;

/// Heads of 128 features of which 96 rotate, two tiles whose second is partly empty, rows ten
/// heads apart.
const FIXTURE: Tiles = Tiles {
    dtype: DType::F16,
    sizes: &[64, 37],
    heads: 8,
    width: 128,
    rotated: 96,
    tile: 64,
    norm: true,
    row_heads: 10,
    rotating: true,
};
/// A tile with fewer valid rows than a row block.
const SMALL_VALID: Tiles = Tiles {
    dtype: DType::F16,
    sizes: &[5],
    heads: 2,
    width: 128,
    rotated: 96,
    tile: 64,
    norm: true,
    row_heads: 10,
    rotating: true,
};
/// A rotation narrower than the head.
const NARROW_ROTATION: Tiles = Tiles {
    dtype: DType::F16,
    sizes: &[64],
    heads: 4,
    width: 64,
    rotated: 32,
    tile: 64,
    norm: true,
    row_heads: 5,
    rotating: true,
};
/// Only the zeroing and the pooling.
const NO_NORM: Tiles = Tiles {
    dtype: DType::BF16,
    sizes: &[64, 31],
    heads: 4,
    width: 64,
    rotated: 0,
    tile: 64,
    norm: false,
    row_heads: 4,
    rotating: true,
};
/// An empty tile, whose means are zeros.
const EMPTY_TILE: Tiles = Tiles {
    dtype: DType::BF16,
    sizes: &[0, 40],
    heads: 4,
    width: 64,
    rotated: 0,
    tile: 64,
    norm: false,
    row_heads: 4,
    rotating: true,
};

/// `ops::tolerance::unit_roundoff` of a row type.
fn unit_roundoff(dtype: DType) -> f32 {
    match dtype {
        DType::BF16 => 2.0_f32.powi(-8),
        DType::F16 => 2.0_f32.powi(-11),
        _ => 2.0_f32.powi(-24),
    }
}

/// What one preparation stored and pooled on the device, and what the CPU computes from the
/// same values.
struct Prepared {
    /// The device's Q, K and V rows, contiguous `[rows, heads, width]` on the CPU.
    rows: Vec<Tensor>,
    /// The device's pooled means, `[tiles, heads, width]` each.
    pooled: Vec<Tensor>,
    /// The CPU's prepared rows.
    expected: Vec<Tensor>,
    /// The rows as they were drawn.
    original: Vec<Tensor>,
}

fn prepare(bench: &mut Bench, tiles: &Tiles) -> Prepared {
    let (rows, heads, width) = (tiles.rows(), tiles.heads, tiles.width);
    let features = pattern(rows * heads * width, 0.5, 11);
    let scaled = |scale: f32, shift: f32| {
        host(
            features.iter().map(|value| value * scale + shift).collect(),
            &[rows, heads, width],
            tiles.dtype,
        )
    };
    let original = vec![scaled(1.0, 0.0), scaled(0.75, 0.0), scaled(1.0, -0.25)];
    let gains = [
        host(pattern(width, 0.25, 12), &[width], tiles.dtype),
        host(pattern(width, 0.25, 13), &[width], tiles.dtype),
    ];
    let pairs = (tiles.rotated / 2).max(1);
    let angle = |pair: usize| pair as f32 / (pairs - 1).max(1) as f32;
    let factor = |function: fn(f32) -> f32, constant: f32| {
        let row: Vec<f32> = (0..tiles.rotated / 2)
            .map(|pair| {
                if tiles.rotating {
                    function(angle(pair))
                } else {
                    constant
                }
            })
            .collect();
        host(row.repeat(rows), &[rows, tiles.rotated / 2], DType::F32)
    };
    let (cosine, sine) = (factor(f32::cos, 0.0), factor(f32::sin, 1.0));
    let sizes = Tensor::from_vec(tiles.sizes.to_vec(), tiles.sizes.len(), &Device::Cpu).unwrap();

    let normalization = tiles.norm.then_some((&gains[0], &gains[1]));
    let factors = (tiles.rotated > 0).then_some((&cosine, &sine));
    let expected = prepare_tiles_cpu(
        &original,
        normalization,
        factors,
        &sizes,
        tiles.tile,
        tiles.rotated,
        EPSILON,
    );

    // The device rows and the factor tables lie `row_heads · width` elements apart.
    let stride = tiles.row_heads * width;
    let extra = tiles.row_heads - heads;
    let buffers: Vec<(Tensor, Tensor)> = original
        .iter()
        .map(|rows| padded(bench, rows, 1, extra))
        .collect();
    let (_, cosine) = padded(bench, &cosine, 1, stride - tiles.rotated / 2);
    let (_, sine) = padded(bench, &sine, 1, stride - tiles.rotated / 2);
    let gains = [bench.upload(&gains[0]), bench.upload(&gains[1])];
    let device_sizes = bench.upload(&sizes);
    let means: Vec<Tensor> = (0..3)
        .map(|_| {
            bench.upload(
                &Tensor::full(f32::NAN, (tiles.sizes.len(), heads, width), &Device::Cpu).unwrap(),
            )
        })
        .collect();

    bench.run(|| {
        let normalized = |tensor: &Tensor| -> nn::Result<Option<ops::Operand>> {
            Ok(if tiles.norm {
                Some(ops::operand(tensor)?)
            } else {
                None
            })
        };
        Ok(ops::call::<VsaPrepareTiles>(PrepareTilesArgs {
            query: ops::operand(&buffers[0].1)?,
            key: ops::operand(&buffers[1].1)?,
            value: ops::operand(&buffers[2].1)?,
            query_weight: normalized(&gains[0])?,
            key_weight: normalized(&gains[1])?,
            cosine: normalized(&cosine)?,
            sine: normalized(&sine)?,
            sizes: ops::operand(&device_sizes)?,
            pooled_query: ops::operand(&means[0])?,
            pooled_key: ops::operand(&means[1])?,
            pooled_value: ops::operand(&means[2])?,
            tile_rows: tiles.tile as u32,
            rotated: tiles.rotated as u32,
            eps: EPSILON,
        })?)
    });

    Prepared {
        rows: buffers
            .iter()
            .map(|(buffer, _)| {
                bench
                    .download(buffer)
                    .narrow(1, 0, heads)
                    .unwrap()
                    .copy()
                    .unwrap()
            })
            .collect(),
        pooled: means.iter().map(|means| bench.download(means)).collect(),
        expected,
        original,
    }
}

/// Holds one preparation to the CPU: every padding row zero; the valid V rows, and the valid Q
/// and K rows without normalization, as they were; the normalized Q and K rows within the
/// reduction's bound; and each tile's means to the mean of the device's own stored rows.
fn assert_prepared(tiles: &Tiles, prepared: &Prepared) {
    let (heads, width, tile) = (tiles.heads, tiles.width, tiles.tile);
    let valid = |row: usize| (row % tile) < tiles.sizes[row / tile] as usize;
    let names = ["query", "key", "value"];

    // The inverse RMS is an FP32 reduction over the head, associated as each side's tile is laid
    // out; its last bits move a narrowed value by a unit of its terms where the product lies at a
    // rounding boundary. A rotated feature's terms are at most twice the head's largest value.
    let reduction = (tile * width) as f32 * unit_roundoff(DType::F32);
    let rtol = 2.0 * reduction / (1.0 - reduction) + unit_roundoff(tiles.dtype);
    let tiny = match tiles.dtype {
        DType::F16 => 2.0_f32.powi(-24),
        _ => 2.0_f32.powi(-133),
    };

    for (index, name) in names.iter().enumerate() {
        let got = flat(&prepared.rows[index]);
        let original = flat(&prepared.original[index]);
        let expected = flat(&prepared.expected[index]);
        let head = width;
        for (cell, values) in got.chunks(head).enumerate() {
            let row = cell / heads;
            let range = cell * head..(cell + 1) * head;
            if !valid(row) {
                assert!(
                    values.iter().all(|value| *value == 0.0),
                    "{name}: padding row {row} holds non-zero values"
                );
                continue;
            }
            if !tiles.norm || *name == "value" {
                assert_eq!(
                    values, &original[range],
                    "{name}: valid row {row} was written"
                );
                continue;
            }
            let reference = &expected[range];
            let terms = 2.0
                * reference
                    .iter()
                    .fold(0.0_f32, |high, value| high.max(value.abs()));
            for (feature, (got, wanted)) in values.iter().zip(reference).enumerate() {
                assert!(
                    (got - wanted).abs() <= rtol * terms + tiny,
                    "{name}: row {row} head {} feature {feature}: {got} against {wanted}, \
                     beyond rtol {rtol:.3e} of the head's terms {terms}",
                    cell % heads
                );
            }
        }

        // Each tile's mean of the device's stored rows, summed in FP32 over the valid size (at
        // least one), held to the reduction's bound relative to the mean of the magnitudes: a
        // mean of values of both signs may cancel below its terms.
        let pooled = flat(&prepared.pooled[index]);
        assert!(
            pooled.iter().all(|value| !value.is_nan()),
            "{name}: the pooled means hold NaNs"
        );
        let bound = 2.0 * reduction / (1.0 - reduction) + unit_roundoff(DType::F32);
        for (tile_index, size) in tiles.sizes.iter().enumerate() {
            let divisor = (*size).max(1) as f32;
            for position in 0..heads * width {
                let column = (tile_index * tile..(tile_index + 1) * tile)
                    .map(|row| got[row * heads * width + position]);
                let (sum, magnitude) = column
                    .fold((0.0_f32, 0.0_f32), |(sum, magnitude), value| {
                        (sum + value, magnitude + value.abs())
                    });
                let mean = pooled[tile_index * heads * width + position];
                assert!(
                    (mean - sum / divisor).abs() <= bound * magnitude / divisor,
                    "{name}: tile {tile_index} position {position}: mean {mean} against {}",
                    sum / divisor
                );
                if *size == 0 {
                    assert_eq!(mean, 0.0, "{name}: the mean of empty tile {tile_index}");
                }
            }
        }
    }
}

#[test]
fn vsa_prepare_tiles_matches_the_cpu() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for tiles in [FIXTURE, SMALL_VALID, NO_NORM, EMPTY_TILE] {
        let prepared = prepare(&mut bench, &tiles);
        assert_prepared(&tiles, &prepared);
    }

    // A rotation narrower than the head turns its pairs and passes the rest through: with
    // `cosine = 0, sine = 1` the rotated features exchange pairs, and the features past
    // `rotated` come out as they do with other factors.
    let turned = prepare(&mut bench, &NARROW_ROTATION);
    assert_prepared(&NARROW_ROTATION, &turned);
    let exchanging = Tiles {
        rotating: false,
        ..NARROW_ROTATION
    };
    let exchanged = prepare(&mut bench, &exchanging);
    assert_prepared(&exchanging, &exchanged);
    let rotated = NARROW_ROTATION.rotated;
    let tail = |tensor: &Tensor| {
        tensor
            .narrow(2, rotated, NARROW_ROTATION.width - rotated)
            .unwrap()
    };
    let head = |tensor: &Tensor| tensor.narrow(2, 0, rotated).unwrap();
    assert_same(
        "the features past a narrowed rotation",
        &tail(&exchanged.rows[0]),
        &tail(&turned.rows[0]),
    );
    assert_ne!(
        flat(&head(&exchanged.rows[0])),
        flat(&head(&turned.rows[0])),
        "the rotation moved nothing, so the case does not test its coverage"
    );
}
