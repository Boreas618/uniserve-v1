//! What the tensor primitives' device checks share: the values a check draws, the strided views
//! it traverses, and the comparison of a device result with a reference.
//!
//! A check runs a tensor library operation on device tensors (the primitives' kernels compute it
//! through the CUDA backend) and holds the result to a reference computed on the host: a formula
//! evaluated in `f64` or in the element's own integer arithmetic, or, for an operation that moves
//! elements, the CPU backend's result bit for bit.
//!
//! A floating bound is `|got − expected| ≤ atol + rtol·magnitude`, the magnitude being the
//! element's own or, for a bound that cancels, the output's largest, in the expressions of
//! `ops::Tolerance` (`crates/ops/src/tolerance.rs`). A value past the element type's largest
//! finite one is stored as an infinity and matched as one; a NaN matches a NaN.


// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use nn::{DType, Device, Tensor};
use ops::Tolerance;
use ops::tolerance::{accumulate, underflow};

/// The floating element types the primitives compute with.
pub(crate) const FLOATS: [DType; 4] = [DType::F16, DType::BF16, DType::F32, DType::F64];

/// The integer element types the primitives compute with.
pub(crate) const INTEGERS: [DType; 5] = [DType::U8, DType::U32, DType::I16, DType::I32, DType::I64];

/// The width in bits of an integer element type.
pub(crate) fn width(dtype: DType) -> u32 {
    size(dtype) as u32 * 8
}

/// The bytes of one element of `dtype`, a whole number of them.
pub(crate) fn size(dtype: DType) -> usize {
    dtype.size_in_bytes().expect("an element of whole bytes")
}

/// Whether an integer element type holds a sign.
pub(crate) fn signed(dtype: DType) -> bool {
    matches!(dtype, DType::I16 | DType::I32 | DType::I64)
}

/// A deterministic stream of values (SplitMix64), one per seed.
pub(crate) struct Draw(u64);

impl Draw {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x2545_f491_4f6c_dd1d)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value uniform in `[0, 1)`.
    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// A standard normal value (Box–Muller).
    pub(crate) fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }

    /// An integer uniform in `[low, high]`.
    pub(crate) fn between(&mut self, low: i64, high: i64) -> i64 {
        let span = (high - low + 1) as u64;
        low + (self.next() % span) as i64
    }
}

/// `values` as a contiguous CPU tensor of `dtype` and `shape`, each rounded to nearest into the
/// type (a floating type) or converted as a host cast converts it.
pub(crate) fn reals(values: &[f64], shape: &[usize], dtype: DType) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// `values` as a contiguous CPU tensor of the integer type `dtype`, each wrapped into its range
/// (the low bits are kept).
pub(crate) fn integers(values: &[i64], shape: &[usize], dtype: DType) -> Tensor {
    let wide = Tensor::from_vec(values.to_vec(), shape, &Device::Cpu).unwrap();
    if dtype == DType::I64 {
        wide
    } else {
        wide.to_dtype(dtype).unwrap()
    }
}

/// A contiguous CPU tensor of `dtype` values drawn from one seed.
///
/// A floating tensor is normal with deviation three; an integer one is uniform over a range its
/// element type holds, both signs where it has one. An FP8 tensor is uniform over every byte,
/// which holds its NaNs, both zeros and its largest values.
pub(crate) fn values(dtype: DType, shape: &[usize], seed: u64) -> Tensor {
    let count: usize = shape.iter().product();
    let mut draw = Draw::new(seed);
    if dtype == DType::F8E4M3 {
        let bytes: Vec<u8> = (0..count).map(|_| draw.next() as u8).collect();
        return Tensor::from_raw_buffer(&bytes, dtype, shape, &Device::Cpu).unwrap();
    }
    if dtype.is_float() {
        let drawn: Vec<f64> = (0..count).map(|_| draw.normal() * 3.0).collect();
        return reals(&drawn, shape, dtype);
    }
    let low = if signed(dtype) { -100 } else { 0 };
    let drawn: Vec<i64> = (0..count).map(|_| draw.between(low, 100)).collect();
    integers(&drawn, shape, dtype)
}

/// A view a check takes of the contiguous tensor it drew, on the device and on the host alike.
pub(crate) type View<'a> = &'a dyn Fn(&Tensor) -> nn::Result<Tensor>;

/// One strided input of [`LAYOUTS`]: its name, the shape of the contiguous tensor it is drawn as,
/// the offset of its seed, and the view taken of it.
pub(crate) struct Layout {
    pub(crate) name: &'static str,
    pub(crate) shape: &'static [usize],
    pub(crate) seed: u64,
    pub(crate) view: fn(&Tensor) -> nn::Result<Tensor>,
}

/// Every third element of a vector from its fourth on: a step that skips elements, taken as a
/// column of the rows of three a contiguous tail of the vector folds into.
fn stepped(tensor: &Tensor) -> nn::Result<Tensor> {
    let tail = tensor.narrow(0, 3, 36)?.reshape((12, 3))?;
    Ok(tail.narrow(1, 0, 1)?.squeeze(1)?)
}

/// `[1:3, ::2, 2:7]` of a `[4, 6, 8]` tensor: an offset window whose middle axis steps by two.
fn offset_window(tensor: &Tensor) -> nn::Result<Tensor> {
    let halved = tensor.reshape((4, 3, 2, 8))?.narrow(2, 0, 1)?.squeeze(2)?;
    Ok(halved.narrow(0, 1, 2)?.narrow(2, 2, 5)?)
}

/// The strided inputs of rank 1 to 6 a check traverses: the layouts an address computation gets
/// wrong — an offset window, a step that skips elements, a permutation that leaves no run of
/// axes to merge, a broadcast whose stride is zero, and an input wider than one program's block
/// of 1024 elements.
pub(crate) const LAYOUTS: [Layout; 14] = [
    Layout {
        name: "rank 1 contiguous",
        shape: &[37],
        seed: 0,
        view: |t| Ok(t.clone()),
    },
    Layout {
        name: "rank 1 over several blocks",
        shape: &[3 * 1024 + 17],
        seed: 1,
        view: |t| Ok(t.clone()),
    },
    Layout {
        name: "rank 1 stepped",
        shape: &[40],
        seed: 2,
        view: stepped,
    },
    Layout {
        name: "one element",
        shape: &[1],
        seed: 3,
        view: |t| Ok(t.clone()),
    },
    Layout {
        name: "rank 2 contiguous",
        shape: &[5, 7],
        seed: 4,
        view: |t| Ok(t.clone()),
    },
    Layout {
        name: "rank 2 transposed",
        shape: &[7, 5],
        seed: 5,
        view: |t| Ok(t.t()?),
    },
    Layout {
        name: "rank 2 broadcast rows",
        shape: &[1, 7],
        seed: 6,
        view: |t| Ok(t.broadcast_as((5, 7))?),
    },
    Layout {
        name: "rank 3 permuted",
        shape: &[3, 4, 5],
        seed: 7,
        view: |t| Ok(t.permute((2, 0, 1))?),
    },
    Layout {
        name: "rank 3 window",
        shape: &[4, 6, 8],
        seed: 8,
        view: offset_window,
    },
    Layout {
        name: "rank 4 permuted",
        shape: &[2, 3, 4, 5],
        seed: 9,
        view: |t| Ok(t.permute((0, 3, 1, 2))?),
    },
    Layout {
        name: "rank 4 broadcast",
        shape: &[2, 1, 4, 1],
        seed: 10,
        view: |t| Ok(t.broadcast_as((2, 3, 4, 5))?),
    },
    Layout {
        name: "rank 5 contiguous",
        shape: &[2, 3, 2, 3, 2],
        seed: 11,
        view: |t| Ok(t.clone()),
    },
    Layout {
        name: "rank 5 reversed",
        shape: &[2, 3, 2, 3, 2],
        seed: 12,
        view: |t| Ok(t.permute((4, 3, 2, 1, 0))?),
    },
    Layout {
        name: "rank 6 reversed",
        shape: &[2, 2, 3, 2, 2, 2],
        seed: 13,
        view: |t| Ok(t.permute((5, 4, 3, 2, 1, 0))?),
    },
];

/// The values a CPU tensor names, row-major, in `f64`.
pub(crate) fn real(tensor: &Tensor) -> Vec<f64> {
    tensor
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f64>()
        .unwrap()
}

/// The values a tensor of an integer type names, row-major, in `i64`.
pub(crate) fn whole(tensor: &Tensor) -> Vec<i64> {
    let tensor = tensor.to_device(&Device::Cpu).unwrap();
    let wide = if tensor.dtype() == DType::I64 {
        tensor
    } else {
        tensor.to_dtype(DType::I64).unwrap()
    };
    wide.flatten_all().unwrap().to_vec1::<i64>().unwrap()
}

/// The bytes of a tensor's elements in row-major order: what a moved element is compared by, a
/// NaN's payload and a zero's sign included.
pub(crate) fn bits(tensor: &Tensor) -> Vec<u8> {
    let mut bytes = Vec::new();
    tensor
        .to_device(&Device::Cpu)
        .unwrap()
        .contiguous()
        .unwrap()
        .write_bytes(&mut bytes)
        .unwrap();
    bytes
}

/// `Tolerance::rounding(reduction, accumulate(dtype), dtype)`: a result `reduction` roundings in
/// the computing type from exact, rounded once into `dtype`.
pub(crate) fn rounding(reduction: u64, dtype: DType) -> Tolerance {
    Tolerance::rounding(reduction, accumulate(dtype), dtype)
}

/// `Tolerance::dot(reduction, accumulate(dtype), dtype)`: a sum of terms of either sign.
pub(crate) fn dot(reduction: u64, dtype: DType) -> Tolerance {
    Tolerance::dot(reduction, accumulate(dtype), dtype)
}

/// The largest finite value of a floating element type.
fn largest(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => 65504.0,
        DType::BF16 => f64::from(f32::MAX) * (1.0 - 2.0_f64.powi(-8)) / (1.0 - 2.0_f64.powi(-24)),
        DType::F32 => f64::from(f32::MAX),
        _ => f64::MAX,
    }
}

/// Hold the device result `got` to `bound` around `expected`, the exact value of each element.
///
/// A bound of zero is equality, a NaN equal to a NaN. A rounding bound is relative, which holds
/// where the element type's values are: a value past its largest finite one is stored as an
/// infinity, and below its smallest normal one the type's grid is uniform, which the bound's
/// absolute part, the type's subnormal unit, allows one step of.
pub(crate) fn assert_close(label: &str, got: &Tensor, expected: &[f64], bound: Tolerance) {
    assert_within(label, got, expected, None, bound);
}

/// [`assert_close`] with each element's bound relative to its own `magnitudes` entry instead of
/// its expected value: a sum's error is bounded relative to the sum of its terms' magnitudes.
pub(crate) fn assert_within(
    label: &str,
    got: &Tensor,
    expected: &[f64],
    magnitudes: Option<&[f64]>,
    bound: Tolerance,
) {
    let result = real(got);
    assert_eq!(result.len(), expected.len(), "{label}: element count");
    let exact = bound.atol == 0.0 && bound.rtol == 0.0;
    let limit = largest(got.dtype());
    // The absolute part of a rounding bound is the output's subnormal unit, which for FP64 no
    // `f32` holds: it is restated in `f64`.
    let atol = if exact {
        0.0
    } else {
        f64::from(bound.atol).max(underflow(got.dtype()))
    };

    let expected: Vec<f64> = expected
        .iter()
        .map(|&value| {
            if !exact && value.abs() > limit && value.is_finite() {
                f64::INFINITY.copysign(value)
            } else {
                value
            }
        })
        .collect();
    let peak = expected
        .iter()
        .filter(|value| value.is_finite())
        .fold(0.0_f64, |peak, value| peak.max(value.abs()));

    let mut wrong = 0;
    let mut first = None;
    for (at, (&value, &reference)) in result.iter().zip(&expected).enumerate() {
        let same = value == reference || (value.is_nan() && reference.is_nan());
        let close = if exact || !reference.is_finite() {
            same
        } else {
            let magnitude = match magnitudes {
                Some(magnitudes) => magnitudes[at],
                None if bound.cancels => peak,
                None => reference.abs(),
            };
            let allowed = atol + f64::from(bound.rtol) * magnitude;
            (value - reference).abs() <= allowed
        };
        if !close {
            wrong += 1;
            first.get_or_insert((at, value, reference));
        }
    }
    if let Some((at, value, reference)) = first {
        panic!(
            "{label}: {wrong} of {} elements outside atol {atol:.3e} rtol {:.3e}; first at {at}: \
             got {value:e}, expected {reference:e}",
            result.len(),
            bound.rtol
        );
    }
}

/// Hold the integers of the device result `got` to `expected`, element for element.
pub(crate) fn assert_integers(label: &str, got: &Tensor, expected: &[i64]) {
    let result = whole(got);
    assert_eq!(result.len(), expected.len(), "{label}: element count");
    let wrong: Vec<usize> = (0..result.len())
        .filter(|&at| result[at] != expected[at])
        .collect();
    if let Some(&at) = wrong.first() {
        panic!(
            "{label}: {} of {} elements differ; first at {at}: got {}, expected {}",
            wrong.len(),
            result.len(),
            result[at],
            expected[at]
        );
    }
}

/// Hold the device result `got` to the bits of `expected`, element for element.
pub(crate) fn assert_same(label: &str, got: &Tensor, expected: &Tensor) {
    assert_eq!(got.dtype(), expected.dtype(), "{label}: element type");
    assert_eq!(got.dims(), expected.dims(), "{label}: shape");
    let size = size(got.dtype());
    let (got, expected) = (bits(got), bits(expected));
    let wrong: Vec<usize> = (0..got.len() / size)
        .filter(|&at| got[at * size..(at + 1) * size] != expected[at * size..(at + 1) * size])
        .collect();
    if let Some(&at) = wrong.first() {
        panic!(
            "{label}: {} of {} elements differ; first at {at}: got {:?}, expected {:?}",
            wrong.len(),
            got.len() / size,
            &got[at * size..(at + 1) * size],
            &expected[at * size..(at + 1) * size]
        );
    }
}

/// One axis of a block of a contiguous tensor: its first index, its length and its step.
pub(crate) type Range = (usize, usize, usize);

/// The view of the contiguous operand `whole` that the block `ranges` selects, one range per
/// axis: an offset window of it, stepped where a range steps.
pub(crate) fn window(whole: &ops::Operand, ranges: &[Range]) -> ops::Operand {
    let dims = whole.dims();
    let mut stride = 1_u64;
    let mut strides = vec![0_u64; dims.len()];
    for axis in (0..dims.len()).rev() {
        strides[axis] = stride;
        stride *= dims[axis] as u64;
    }

    let offset: u64 = ranges
        .iter()
        .zip(&strides)
        .map(|(&(start, _, _), &stride)| start as u64 * stride)
        .sum();
    let extents: Vec<u64> = ranges.iter().map(|&(_, length, _)| length as u64).collect();
    let steps: Vec<u64> = ranges
        .iter()
        .zip(&strides)
        .map(|(&(_, _, step), &stride)| step as u64 * stride)
        .collect();
    ops::Operand::with_strides(whole.offset_elements(offset), whole.dtype, &extents, &steps)
}

/// The row-major positions, in a contiguous tensor of `shape`, of the elements the block
/// `ranges` selects, in the block's own row-major order.
pub(crate) fn positions(shape: &[usize], ranges: &[Range]) -> Vec<usize> {
    let mut found = vec![0_usize];
    for (axis, &(start, length, step)) in ranges.iter().enumerate() {
        let inner: usize = shape[axis + 1..].iter().product();
        found = found
            .iter()
            .flat_map(|&base| (0..length).map(move |at| base + (start + at * step) * inner))
            .collect();
    }
    found
}

/// `buffer`'s bytes with the elements at `positions` replaced, in order, by the elements of
/// `elements` (the bytes of a contiguous tensor of the same element type), as a CPU tensor of
/// `buffer`'s shape.
pub(crate) fn placed(buffer: &Tensor, positions: &[usize], elements: &[u8]) -> Tensor {
    let size = size(buffer.dtype());
    let mut bytes = bits(buffer);
    for (at, &position) in positions.iter().enumerate() {
        bytes[position * size..(position + 1) * size]
            .copy_from_slice(&elements[at * size..(at + 1) * size]);
    }
    Tensor::from_raw_buffer(&bytes, buffer.dtype(), buffer.dims(), &Device::Cpu).unwrap()
}
