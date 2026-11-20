#![cfg(test)]

//! The NVFP4 kernels on the device: the encoder against its input, and the packed product
//! against the product of the bytes it is passed, computed on the CPU in FP64.
//!
//! The encoder's bytes are read as the operator documents them (two E2M1 codes a byte, the low
//! nibble first; one E4M3 scale per sixteen elements, relative to the row's factor) and each
//! decoded element is held to half an E2M1 step at its block's scale of the FP32 quotient the
//! encoder rounds. The packed product is held to the bound of a `k`-term FP32 contraction rounded
//! once into the output, `2·γ_k(u_f32) + u_out`, with the output's subnormal unit as the absolute
//! part.

use crate::support;

use nn::{DType, Device, Tensor};
use ops::fp4::{GemmArgs, Nvfp4Gemm, Nvfp4Quantize, QuantizeArgs, ScaleLayout};

/// E2M1's eight magnitudes by the code's low three bits; bit 3 is the sign.
const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Elements one block scale covers.
const BLOCK: usize = 16;

/// The value an output buffer starts as: neither a plausible code nor a plausible scale, so an
/// element the kernel never writes reads as a mismatch.
const UNWRITTEN: u8 = 0xcd;

/// The unit roundoff of FP32 and of BF16, and BF16's subnormal spacing.
const U_F32: f64 = 5.960_464_477_539_063e-8;
const U_BF16: f64 = 3.906_25e-3;
const UNDERFLOW_BF16: f64 = 1.0 / (1_u128 << 127) as f64 / 64.0;

/// `γ_n(u)`, the bound of `n` roundings of unit `u`.
fn gamma(n: usize, unit: f64) -> f64 {
    let terms = n as f64 * unit;
    terms / (1.0 - terms)
}

/// A generator of fixed seed (xorshift): uniform values in `[0, 1)` and their normals.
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

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    /// An integer in `[low, high)`.
    fn below(&mut self, low: u32, high: u32) -> u32 {
        low + (self.uniform() * f64::from(high - low)) as u32
    }
}

/// One E2M1 code's value.
fn e2m1(nibble: u8) -> f64 {
    let magnitude = E2M1[usize::from(nibble & 0x7)];
    if nibble & 0x8 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// One E4M3 byte's value: four exponent bits biased by 7 over three mantissa bits; the NaN bytes
/// decode as NaN, which no comparison passes.
fn e4m3(byte: u8) -> f64 {
    let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((byte >> 3) & 0xf);
    let mantissa = f64::from(byte & 0x7);
    if exponent == 0xf && byte & 0x7 == 0x7 {
        return f64::NAN;
    }
    if exponent == 0 {
        return sign * mantissa * 2.0_f64.powi(-9);
    }
    sign * (1.0 + mantissa / 8.0) * 2.0_f64.powi(exponent - 7)
}

/// The flat offset of block scale `scale` of row `row` of a matrix of `scales` scale columns in
/// `layout`: row major, or the 128x4 swizzle over rows padded to 128 and scale columns to 4.
fn offset(layout: ScaleLayout, row: usize, scale: usize, scales: usize) -> usize {
    match layout {
        ScaleLayout::Linear => row * scales + scale,
        ScaleLayout::Swizzled128X4 => {
            let padded = scales.div_ceil(4) * 4;
            let within = row % 128;
            (row / 128) * (padded * 128)
                + (scale / 4) * 512
                + (within % 32) * 16
                + (within / 32) * 4
                + scale % 4
        }
    }
}

/// The bytes a `[rows, columns]` matrix's scales take in `layout`.
fn scale_bytes(layout: ScaleLayout, rows: usize, columns: usize) -> usize {
    let [rows, scales] = layout.shape(rows as u64, columns as u64);
    (rows * scales) as usize
}

/// A CPU tensor of `bytes` as elements of `dtype` and extents `dims`.
fn raw(bytes: &[u8], dtype: DType, dims: &[usize]) -> Tensor {
    Tensor::from_raw_buffer(bytes, dtype, dims, &Device::Cpu).unwrap()
}

/// The bytes of a CPU tensor.
fn bytes_of(tensor: &Tensor) -> Vec<u8> {
    let mut bytes = Vec::new();
    tensor.write_bytes(&mut bytes).unwrap();
    bytes
}

/// The FP32 values of a CPU tensor.
fn floats(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// What one encode wrote: the packed codes, the block scales in its layout and the rows'
/// factors.
struct Encoded {
    values: Vec<u8>,
    scales: Vec<u8>,
    factors: Vec<f32>,
}

impl Encoded {
    /// Element `[row, column]` of the encoding: its code's value, its block's scale and the row's
    /// factor.
    fn element(
        &self,
        layout: ScaleLayout,
        columns: usize,
        row: usize,
        column: usize,
    ) -> (f64, f64) {
        let byte = self.values[row * columns / 2 + column / 2];
        let code = e2m1(if column.is_multiple_of(2) {
            byte & 0xf
        } else {
            byte >> 4
        });
        let scale = e4m3(self.scales[offset(layout, row, column / BLOCK, columns / BLOCK)]);
        (code, scale * f64::from(self.factors[row]))
    }
}

/// `source` encoded on the device under `global_scale`, its scales in `layout`, into buffers
/// that start as [`UNWRITTEN`]: the encoding and the device tensors it is held in.
fn encode(
    bench: &mut support::Bench,
    source: &Tensor,
    global_scale: f32,
    layout: ScaleLayout,
) -> (Encoded, [Tensor; 3]) {
    let (rows, columns) = (source.dims()[0], source.dims()[1]);
    let [scale_rows, scale_columns] = layout.shape(rows as u64, columns as u64);
    let scale_dims = [scale_rows as usize, scale_columns as usize];

    let input = bench.upload(source);
    let values = bench.upload(&raw(
        &vec![UNWRITTEN; rows * columns / 2],
        DType::U8,
        &[rows, columns / 2],
    ));
    let scales = bench.upload(&raw(
        &vec![UNWRITTEN; scale_bytes(layout, rows, columns)],
        DType::U8,
        &scale_dims,
    ));
    let factors = bench.upload(&Tensor::zeros(rows, DType::F32, &Device::Cpu).unwrap());
    let global = bench.upload(&Tensor::new(&[global_scale], &Device::Cpu).unwrap());

    bench.run(|| {
        ops::call::<Nvfp4Quantize>(QuantizeArgs {
            input: ops::operand(&input)?,
            values: ops::operand(&values)?,
            scales: ops::operand(&scales)?,
            global_scale: ops::operand(&global)?,
            token_scale: ops::operand(&factors)?,
            layout,
        })?;
        Ok(())
    });
    let encoded = Encoded {
        values: bytes_of(&bench.download(&values)),
        scales: bytes_of(&bench.download(&scales)),
        factors: floats(&bench.download(&factors)),
    };
    (encoded, [values, scales, factors])
}

/// The producer's problem: rows, columns, the encoder's global scale.
const ROWS: usize = 128;
const COLUMNS: usize = 2048;
const GLOBAL_SCALE: f32 = 50.0;

/// The producer's BF16 tile: normal values of a standard deviation of 0.05.
fn producer_source(zero_last_row: bool) -> Tensor {
    let mut draw = Draw::new(7);
    let mut data: Vec<f32> = (0..ROWS * COLUMNS)
        .map(|_| (draw.normal() * 0.05) as f32)
        .collect();
    if zero_last_row {
        data[(ROWS - 1) * COLUMNS..].fill(0.0);
    }
    Tensor::from_vec(data, (ROWS, COLUMNS), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
}

/// Half the E2M1 interval the quotient `unit` lies in, in units of the block's scale: the
/// interval starts at the largest code at or below `|unit|`, and a quotient at or past the last
/// code is in the last interval, `[4, 6]`.
fn half_step(unit: f64) -> f64 {
    let lower = E2M1
        .iter()
        .rposition(|code| *code <= unit.abs())
        .unwrap_or(0)
        .min(E2M1.len() - 2);
    0.5 * (E2M1[lower + 1] - E2M1[lower])
}

/// The relative error of the quotient the encoder rounds to E2M1: one rounding of the product
/// of the block's scale and the row's factor, the approximate reciprocal's two unit roundoffs
/// and one rounding of the multiplication, `γ₄(u_f32)` of the exact quotient.
fn quotient_error() -> f64 {
    gamma(4, U_F32)
}

#[test]
fn the_encoders_bytes_decode_to_its_input_within_half_a_step() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let source = producer_source(false);
    let exact = floats(&source);
    for layout in [ScaleLayout::Linear, ScaleLayout::Swizzled128X4] {
        let (encoded, _) = encode(&mut bench, &source, GLOBAL_SCALE, layout);

        let mut outside = Vec::new();
        for row in 0..ROWS {
            for column in 0..COLUMNS {
                let (code, scale) = encoded.element(layout, COLUMNS, row, column);
                let input = f64::from(exact[row * COLUMNS + column]);
                let unit = if scale == 0.0 { 0.0 } else { input / scale };
                let bound = (half_step(unit) + quotient_error() * unit.abs()) * scale.abs();
                let deviation = (code * scale - input).abs();
                // A NaN deviation fails, as a deviation past the bound does.
                if deviation.is_nan() || deviation > bound {
                    outside.push((row, column, input, code * scale, bound));
                }
            }
        }
        assert!(
            outside.is_empty(),
            "{layout}: {} of {} elements outside half an E2M1 step, first {:?}",
            outside.len(),
            ROWS * COLUMNS,
            outside.first()
        );
    }
}

/// A zero row's blocks have an amax of 0, so their scale is 0 and its reciprocal infinite: the
/// codes must still be zeros and the row's factor finite, since a padded row of a bucket reaches
/// the encoder and a NaN row poisons every later step.
#[test]
fn a_row_of_zeros_encodes_to_zeros_with_a_finite_factor() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let source = producer_source(true);
    for layout in [ScaleLayout::Linear, ScaleLayout::Swizzled128X4] {
        let (encoded, _) = encode(&mut bench, &source, GLOBAL_SCALE, layout);

        assert!(
            encoded.factors.iter().all(|factor| factor.is_finite()),
            "{layout}"
        );
        for row in 0..ROWS {
            for column in 0..COLUMNS {
                let (code, scale) = encoded.element(layout, COLUMNS, row, column);
                let decoded = code * scale;
                assert!(
                    decoded.is_finite(),
                    "{layout}: [{row}, {column}] decodes to {decoded}"
                );
                if row == ROWS - 1 {
                    assert_eq!(decoded, 0.0, "{layout}: the zero row decoded to {decoded}");
                }
            }
        }
    }
}

/// The packed product of `codes` rows by `weights` rows over `k`, each a code per element and an
/// E4M3 scale byte per block in the swizzled layout, times `alpha`, in FP64.
fn reference(
    (input, input_scales, m): (&[u8], &[u8], usize),
    (weight, weight_scales, n): (&[u8], &[u8], usize),
    k: usize,
    alpha: f64,
) -> Vec<f64> {
    let decode = |values: &[u8], scales: &[u8], rows: usize| -> Vec<f64> {
        let mut decoded = vec![0.0; rows * k];
        for row in 0..rows {
            for column in 0..k {
                let byte = values[row * k / 2 + column / 2];
                let code = e2m1(if column.is_multiple_of(2) {
                    byte & 0xf
                } else {
                    byte >> 4
                });
                let scale = e4m3(
                    scales[offset(ScaleLayout::Swizzled128X4, row, column / BLOCK, k / BLOCK)],
                );
                decoded[row * k + column] = code * scale;
            }
        }
        decoded
    };
    let (a, b) = (
        decode(input, input_scales, m),
        decode(weight, weight_scales, n),
    );
    let mut product = vec![0.0; m * n];
    for row in 0..m {
        for column in 0..n {
            let (a, b) = (&a[row * k..(row + 1) * k], &b[column * k..(column + 1) * k]);
            product[row * n + column] = alpha * a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        }
    }
    product
}

/// Random packed codes of `rows × k` elements, and block scale bytes in `[low, high)` laid out in
/// the swizzled table, its padding zero.
fn packed(draw: &mut Draw, rows: usize, k: usize, (low, high): (u32, u32)) -> (Vec<u8>, Vec<u8>) {
    let values = (0..rows * k / 2)
        .map(|_| draw.below(0, 256) as u8)
        .collect();
    let mut scales = vec![0_u8; scale_bytes(ScaleLayout::Swizzled128X4, rows, k)];
    for row in 0..rows {
        for block in 0..k / BLOCK {
            scales[offset(ScaleLayout::Swizzled128X4, row, block, k / BLOCK)] =
                draw.below(low, high) as u8;
        }
    }
    (values, scales)
}

/// Runs the packed product of `m` encoded rows by `n` weight rows over `k` on the device: the
/// rows' codes and scales are device tensors, the weight's are uploaded, and `alpha` is the
/// device's `[1]` FP32 tensor. The product is returned to the CPU as FP32.
fn product(
    bench: &mut support::Bench,
    (values, scales): (&Tensor, &Tensor),
    (weight, weight_scales): (&[u8], &[u8]),
    alpha: &Tensor,
    (m, n, k): (usize, usize, usize),
) -> Vec<f32> {
    let [scale_rows, scale_columns] = ScaleLayout::Swizzled128X4.shape(n as u64, k as u64);
    let weight = bench.upload(&raw(weight, DType::U8, &[n, k / 2]));
    let weight_scales = bench.upload(&raw(
        weight_scales,
        DType::F8E4M3,
        &[scale_rows as usize, scale_columns as usize],
    ));
    let out = bench.run(|| {
        let out = ops::empty((m, n), DType::BF16)?;
        ops::call::<Nvfp4Gemm>(GemmArgs {
            input: ops::operand(values)?,
            weight: ops::operand(&weight)?,
            input_scales: ops::operand(scales)?,
            weight_scales: ops::operand(&weight_scales)?,
            alpha: ops::operand(alpha)?,
            bias: None,
            out: ops::operand(&out)?,
        })?;
        Ok(out)
    });
    floats(&bench.download(&out))
}

/// Holds `out` to `exact` under the product's bound over `k`.
fn within_bound(out: &[f32], exact: &[f64], k: usize, what: &str) {
    let rtol = 2.0 * gamma(k, U_F32) + U_BF16;
    let outside: Vec<(usize, f32, f64)> = out
        .iter()
        .zip(exact)
        .enumerate()
        .filter(|(_, (actual, exact))| {
            // A NaN error fails, as an error past the bound does.
            let error = (f64::from(**actual) - **exact).abs();
            error.is_nan() || error > UNDERFLOW_BF16 + rtol * exact.abs()
        })
        .map(|(index, (actual, exact))| (index, *actual, *exact))
        .collect();
    assert!(
        outside.is_empty(),
        "{what}: {} of {} elements outside rtol {rtol:.3e}, first {:?}",
        outside.len(),
        out.len(),
        outside.first()
    );
}

/// The consumer multiplies the producer's own bytes: its codes, its swizzled scales and its rows'
/// factor, which is the same in every row and so the product's alpha. The weight's codes and
/// scale bytes are random, the scales between 2⁻¹ and 2², as a calibrated stack's are.
#[test]
fn the_product_multiplies_the_encoders_bytes_within_its_bound() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let layout = ScaleLayout::Swizzled128X4;
    let (encoded, [values, scales, factors]) =
        encode(&mut bench, &producer_source(false), GLOBAL_SCALE, layout);
    let (n, k) = (COLUMNS, COLUMNS);
    let (weight, weight_scales) = packed(&mut Draw::new(8), n, k, (0x30, 0x60));
    let alpha = factors.narrow(0, 0, 1).unwrap();

    let out = product(
        &mut bench,
        (&values, &scales),
        (&weight, &weight_scales),
        &alpha,
        (ROWS, n, k),
    );
    let exact = reference(
        (&encoded.values, &encoded.scales, ROWS),
        (&weight, &weight_scales, n),
        k,
        f64::from(encoded.factors[0]),
    );
    within_bound(&out, &exact, k, "the encoder's bytes");
}

/// The product of random codes and scales within a factor of four of one another, as a
/// calibrated checkpoint's blocks are, and a factor `alpha`.
#[test]
fn the_product_of_random_codes_is_within_its_bound() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let (m, n, k) = (128, 256, 2048);
    let mut draw = Draw::new(11);
    // E4M3 bytes 0x38..0x40 are 1 to 1.875, and 0x30..0x40 are 0.5 to 1.875.
    let (input, input_scales) = packed(&mut draw, m, k, (0x38, 0x40));
    let (weight, weight_scales) = packed(&mut draw, n, k, (0x30, 0x40));
    let alpha = 0.6875_f32;

    let [scale_rows, scale_columns] = ScaleLayout::Swizzled128X4.shape(m as u64, k as u64);
    let values = bench.upload(&raw(&input, DType::U8, &[m, k / 2]));
    let scales = bench.upload(&raw(
        &input_scales,
        DType::U8,
        &[scale_rows as usize, scale_columns as usize],
    ));
    let device_alpha = bench.upload(&Tensor::new(&[alpha], &Device::Cpu).unwrap());

    let out = product(
        &mut bench,
        (&values, &scales),
        (&weight, &weight_scales),
        &device_alpha,
        (m, n, k),
    );
    let exact = reference(
        (&input, &input_scales, m),
        (&weight, &weight_scales, n),
        k,
        f64::from(alpha),
    );
    within_bound(&out, &exact, k, "random codes");
}

/// The decoders are the formats' definitions: E4M3's bias, subnormals and largest value, and
/// E2M1's sign bit.
#[test]
fn the_decoders_are_the_formats_definitions() {
    assert_eq!(e4m3(0x38), 1.0);
    assert_eq!(e4m3(0x40), 2.0);
    assert_eq!(e4m3(0x01), 2.0_f64.powi(-9));
    assert_eq!(e4m3(0x7e), 448.0);
    assert_eq!(e4m3(0xb8), -1.0);
    assert!(e4m3(0x7f).is_nan());
    assert_eq!(e2m1(0x7), 6.0);
    assert_eq!(e2m1(0xf), -6.0);
    assert_eq!(e2m1(0x9), -0.5);
}
