//! The CPU backend: host storage and the primitives tensor operations are built from.

use crate::layout::StridedBlocks;
use crate::op::{self, BinaryOp, BinaryOpT, CmpOp, IntUnaryOpT, ReduceOp, UnaryOp, UnaryOpT};
use crate::{DType, Error, Layout, Result, Shape, WithDType};
use float8::F8E4M3;
use half::{bf16, f16};

use super::conv2d::Conv2D;
use super::kernels::{
    Affine, AvgPool2D, Cmp, Col2Im1D, ConvTranspose1D, Gather, Im2Col1D, IndexAdd, IndexSelect,
    MatMul, MaxPool2D, ReduceIndex, ReduceSum, UpsampleNearest2D, WCond, copy_strided_src_,
    copy2d_,
};
use super::utils::{Map1, Map2, Map2U8, binary_map, binary_map_vec, unary_map, unary_map_vec};

#[derive(Debug, Clone)]
pub enum CpuStorage {
    U8(Vec<u8>),
    U32(Vec<u32>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    BF16(Vec<bf16>),
    F16(Vec<f16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    F8E4M3(Vec<F8E4M3>),
    /// FP4 (E2M1) elements as their packed bytes, two to a byte ([`DType::F4`]).
    F4(Vec<u8>),
    /// Signed 8-bit elements as their bytes ([`DType::I8`]): the host only moves them.
    I8(Vec<u8>),
    /// E8M0 scales as their bytes ([`DType::F8E8M0`]): the host only moves them.
    F8E8M0(Vec<u8>),
}

impl CpuStorage {
    /// A storage of `shape.elem_count()` zero-initialized elements of `dtype`.
    pub fn zeros(shape: &Shape, dtype: DType) -> Result<Self> {
        let elem_count = shape.elem_count();
        let storage = match dtype {
            DType::U8 => Self::U8(vec![0u8; elem_count]),
            DType::U32 => Self::U32(vec![0u32; elem_count]),
            DType::I16 => Self::I16(vec![0i16; elem_count]),
            DType::I32 => Self::I32(vec![0i32; elem_count]),
            DType::I64 => Self::I64(vec![0i64; elem_count]),
            DType::BF16 => Self::BF16(vec![bf16::ZERO; elem_count]),
            DType::F16 => Self::F16(vec![f16::ZERO; elem_count]),
            DType::F32 => Self::F32(vec![0f32; elem_count]),
            DType::F64 => Self::F64(vec![0f64; elem_count]),
            DType::F8E4M3 => Self::F8E4M3(vec![F8E4M3::ZERO; elem_count]),
            DType::F4 => Self::F4(vec![0u8; Self::packed_bytes(elem_count)?]),
            DType::I8 | DType::F8E8M0 => Self::bytes_of(dtype, vec![0u8; elem_count]),
        };
        Ok(storage)
    }

    /// A storage of the byte-element type `dtype` (`I8` or `F8E8M0`) holding `bytes`.
    pub(crate) fn bytes_of(dtype: DType, bytes: Vec<u8>) -> Self {
        match dtype {
            DType::I8 => Self::I8(bytes),
            DType::F8E8M0 => Self::F8E8M0(bytes),
            other => unreachable!("{other:?} is not a byte-element type"),
        }
    }

    pub(crate) fn packed_bytes(elements: usize) -> Result<usize> {
        DType::F4
            .storage_bytes(elements)
            .ok_or_else(|| Error::msg(format!("{elements} F4 elements exceed the address space")))
    }

    /// Serializes every element of this storage into little-endian bytes.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        fn encode_chunks<T: Copy, const N: usize>(
            values: &[T],
            to_bytes: impl Fn(T) -> [u8; N],
        ) -> Vec<u8> {
            let mut out = Vec::with_capacity(values.len() * N);
            for &v in values {
                out.extend_from_slice(&to_bytes(v));
            }
            out
        }

        match self {
            Self::U8(v) | Self::I8(v) | Self::F8E8M0(v) | Self::F4(v) => v.clone(),
            Self::F8E4M3(v) => v.iter().map(|x| x.to_bits()).collect(),
            Self::U32(v) => encode_chunks(v, u32::to_le_bytes),
            Self::I16(v) => encode_chunks(v, i16::to_le_bytes),
            Self::I32(v) => encode_chunks(v, i32::to_le_bytes),
            Self::I64(v) => encode_chunks(v, i64::to_le_bytes),
            Self::BF16(v) => encode_chunks(v, bf16::to_le_bytes),
            Self::F16(v) => encode_chunks(v, f16::to_le_bytes),
            Self::F32(v) => encode_chunks(v, f32::to_le_bytes),
            Self::F64(v) => encode_chunks(v, f64::to_le_bytes),
        }
    }

    /// Decodes little-endian bytes into a [`CpuStorage`] of `dtype`.
    ///
    /// For fixed-size dtypes, `data.len()` must be a multiple of the element size.
    pub fn from_le_bytes(dtype: DType, data: &[u8]) -> Result<Self> {
        fn decode_chunks<T, const N: usize>(
            data: &[u8],
            dtype: DType,
            from_bytes: impl Fn([u8; N]) -> T,
        ) -> Result<Vec<T>> {
            let (chunks, remainder) = data.as_chunks::<N>();
            if !remainder.is_empty() {
                crate::bail!(
                    "byte length {} is not a multiple of {dtype:?} element size {N}",
                    data.len()
                );
            }
            Ok(chunks.iter().copied().map(from_bytes).collect())
        }

        match dtype {
            DType::U8 => Ok(Self::U8(data.to_vec())),
            DType::I8 => Ok(Self::I8(data.to_vec())),
            DType::F8E8M0 => Ok(Self::F8E8M0(data.to_vec())),
            DType::F4 => Ok(Self::F4(data.to_vec())),
            DType::F8E4M3 => Ok(Self::F8E4M3(
                data.iter().copied().map(F8E4M3::from_bits).collect(),
            )),
            DType::U32 => Ok(Self::U32(decode_chunks(data, dtype, u32::from_le_bytes)?)),
            DType::I16 => Ok(Self::I16(decode_chunks(data, dtype, i16::from_le_bytes)?)),
            DType::I32 => Ok(Self::I32(decode_chunks(data, dtype, i32::from_le_bytes)?)),
            DType::I64 => Ok(Self::I64(decode_chunks(data, dtype, i64::from_le_bytes)?)),
            DType::BF16 => Ok(Self::BF16(decode_chunks(data, dtype, bf16::from_le_bytes)?)),
            DType::F16 => Ok(Self::F16(decode_chunks(data, dtype, f16::from_le_bytes)?)),
            DType::F32 => Ok(Self::F32(decode_chunks(data, dtype, f32::from_le_bytes)?)),
            DType::F64 => Ok(Self::F64(decode_chunks(data, dtype, f64::from_le_bytes)?)),
        }
    }

    pub(crate) fn from_vec<D: WithDType>(data: Vec<D>) -> Self {
        D::into_cpu_storage(data)
    }

    pub(crate) fn from_slice<D: WithDType>(data: &[D]) -> Self {
        Self::from_vec(data.to_vec())
    }

    pub fn as_slice<D: WithDType>(&self) -> Result<&[D]> {
        D::cpu_storage_slice(self)
    }

    pub(crate) fn map1<M: Map1>(&self, op: &M, layout: &Layout) -> Result<Self> {
        match self {
            Self::U8(vs) => Ok(Self::U8(op.f(vs, layout)?)),
            Self::U32(vs) => Ok(Self::U32(op.f(vs, layout)?)),
            Self::I16(vs) => Ok(Self::I16(op.f(vs, layout)?)),
            Self::I32(vs) => Ok(Self::I32(op.f(vs, layout)?)),
            Self::I64(vs) => Ok(Self::I64(op.f(vs, layout)?)),
            Self::BF16(vs) => Ok(Self::BF16(op.f(vs, layout)?)),
            Self::F16(vs) => Ok(Self::F16(op.f(vs, layout)?)),
            Self::F32(vs) => Ok(Self::F32(op.f(vs, layout)?)),
            Self::F64(vs) => Ok(Self::F64(op.f(vs, layout)?)),
            Self::F8E4M3(vs) => Ok(Self::F8E4M3(op.f(vs, layout)?)),
            Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                Err(Error::UnsupportedDTypeForOp(self.dtype(), "map1").bt())
            }
        }
    }

    fn binary_dtype_error(&self, rhs: &Self, op: &'static str) -> Error {
        if self.dtype() == rhs.dtype() {
            Error::UnsupportedDTypeForOp(self.dtype(), op).bt()
        } else {
            Error::DTypeMismatchBinaryOp {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
                op,
            }
            .bt()
        }
    }

    pub(crate) fn map2<M: Map2>(
        &self,
        op: &M,
        l1: &Layout,
        rhs: &Self,
        l2: &Layout,
    ) -> Result<Self> {
        match (self, rhs) {
            (Self::U8(v1), Self::U8(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::U32(v1), Self::U32(v2)) => Ok(Self::U32(op.f(v1, l1, v2, l2)?)),
            (Self::I16(v1), Self::I16(v2)) => Ok(Self::I16(op.f(v1, l1, v2, l2)?)),
            (Self::I32(v1), Self::I32(v2)) => Ok(Self::I32(op.f(v1, l1, v2, l2)?)),
            (Self::I64(v1), Self::I64(v2)) => Ok(Self::I64(op.f(v1, l1, v2, l2)?)),
            (Self::BF16(v1), Self::BF16(v2)) => Ok(Self::BF16(op.f(v1, l1, v2, l2)?)),
            (Self::F16(v1), Self::F16(v2)) => Ok(Self::F16(op.f(v1, l1, v2, l2)?)),
            (Self::F32(v1), Self::F32(v2)) => Ok(Self::F32(op.f(v1, l1, v2, l2)?)),
            (Self::F64(v1), Self::F64(v2)) => Ok(Self::F64(op.f(v1, l1, v2, l2)?)),
            (Self::F8E4M3(v1), Self::F8E4M3(v2)) => Ok(Self::F8E4M3(op.f(v1, l1, v2, l2)?)),
            _ => Err(self.binary_dtype_error(rhs, M::OP)),
        }
    }

    pub(crate) fn map2_u8<M: Map2U8>(
        &self,
        op: &M,
        l1: &Layout,
        rhs: &Self,
        l2: &Layout,
    ) -> Result<Self> {
        match (self, rhs) {
            (Self::U8(v1), Self::U8(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::U32(v1), Self::U32(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::I16(v1), Self::I16(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::I32(v1), Self::I32(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::I64(v1), Self::I64(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::BF16(v1), Self::BF16(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::F16(v1), Self::F16(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::F32(v1), Self::F32(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::F64(v1), Self::F64(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::F8E4M3(v1), Self::F8E4M3(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            _ => Err(self.binary_dtype_error(rhs, M::OP)),
        }
    }

    fn reduce_index(&self, op: &ReduceIndex, layout: &Layout) -> Result<Self> {
        if op.return_index {
            let indices = match self {
                Self::U8(vs) => op.reduce_indices(vs, layout)?,
                Self::U32(vs) => op.reduce_indices(vs, layout)?,
                Self::I16(vs) => op.reduce_indices(vs, layout)?,
                Self::I32(vs) => op.reduce_indices(vs, layout)?,
                Self::I64(vs) => op.reduce_indices(vs, layout)?,
                Self::BF16(vs) => op.reduce_indices(vs, layout)?,
                Self::F16(vs) => op.reduce_indices(vs, layout)?,
                Self::F32(vs) => op.reduce_indices(vs, layout)?,
                Self::F64(vs) => op.reduce_indices(vs, layout)?,
                Self::F8E4M3(vs) => op.reduce_indices(vs, layout)?,
                Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                    return Err(Error::UnsupportedDTypeForOp(self.dtype(), "reduce").bt());
                }
            };
            Ok(Self::U32(indices))
        } else {
            match self {
                Self::U8(vs) => Ok(Self::U8(op.reduce_values(vs, layout)?)),
                Self::U32(vs) => Ok(Self::U32(op.reduce_values(vs, layout)?)),
                Self::I16(vs) => Ok(Self::I16(op.reduce_values(vs, layout)?)),
                Self::I32(vs) => Ok(Self::I32(op.reduce_values(vs, layout)?)),
                Self::I64(vs) => Ok(Self::I64(op.reduce_values(vs, layout)?)),
                Self::BF16(vs) => Ok(Self::BF16(op.reduce_values(vs, layout)?)),
                Self::F16(vs) => Ok(Self::F16(op.reduce_values(vs, layout)?)),
                Self::F32(vs) => Ok(Self::F32(op.reduce_values(vs, layout)?)),
                Self::F64(vs) => Ok(Self::F64(op.reduce_values(vs, layout)?)),
                Self::F8E4M3(vs) => Ok(Self::F8E4M3(op.reduce_values(vs, layout)?)),
                Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                    Err(Error::UnsupportedDTypeForOp(self.dtype(), "reduce").bt())
                }
            }
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::U8(_) => DType::U8,
            Self::U32(_) => DType::U32,
            Self::I16(_) => DType::I16,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::BF16(_) => DType::BF16,
            Self::F16(_) => DType::F16,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::F8E4M3(_) => DType::F8E4M3,
            Self::F4(_) => DType::F4,
            Self::I8(_) => DType::I8,
            Self::F8E8M0(_) => DType::F8E8M0,
        }
    }

    /// The whole elements the storage holds: two packed F4 elements share each byte.
    pub fn elements(&self) -> usize {
        match self {
            Self::U8(values) => values.len(),
            Self::U32(values) => values.len(),
            Self::I16(values) => values.len(),
            Self::I32(values) => values.len(),
            Self::I64(values) => values.len(),
            Self::BF16(values) => values.len(),
            Self::F16(values) => values.len(),
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
            Self::F8E4M3(values) => values.len(),
            Self::F4(values) => values.len() * 2,
            Self::I8(values) | Self::F8E8M0(values) => values.len(),
        }
    }

    pub fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        // Primitive numeric source (integer or f32/f64) converted to any host-computable dtype.
        macro_rules! cast_prim {
            ($src:expr) => {
                match dtype {
                    DType::U8 => Ok(Self::U8(unary_map($src, layout, |v| v as u8))),
                    DType::U32 => Ok(Self::U32(unary_map($src, layout, |v| v as u32))),
                    DType::I16 => Ok(Self::I16(unary_map($src, layout, |v| v as i16))),
                    DType::I32 => Ok(Self::I32(unary_map($src, layout, |v| v as i32))),
                    DType::I64 => Ok(Self::I64(unary_map($src, layout, |v| v as i64))),
                    DType::F32 => Ok(Self::F32(unary_map($src, layout, |v| v as f32))),
                    DType::F64 => Ok(Self::F64(unary_map($src, layout, |v| v as f64))),
                    DType::BF16 => Ok(Self::BF16(unary_map($src, layout, |v| {
                        bf16::from_f64(v as f64)
                    }))),
                    DType::F16 => Ok(Self::F16(unary_map($src, layout, |v| {
                        f16::from_f64(v as f64)
                    }))),
                    DType::F8E4M3 => Ok(Self::F8E4M3(unary_map($src, layout, |v| {
                        F8E4M3::from_f64(v as f64)
                    }))),
                    DType::F4 | DType::I8 | DType::F8E8M0 => {
                        Err(Error::UnsupportedDTypeForOp(dtype, "to_dtype").bt())
                    }
                }
            };
        }

        // Low-precision float source (bf16 / f16 / f8e4m3) converted via exact `to_f32`/`to_f64`.
        macro_rules! cast_low_float {
            ($src:expr, $same:ident) => {{
                if dtype == DType::$same {
                    return Ok(Self::$same(unary_map($src, layout, |v| v)));
                }
                match dtype {
                    DType::U8 => Ok(Self::U8(unary_map($src, layout, |v| v.to_f32() as u8))),
                    DType::U32 => Ok(Self::U32(unary_map($src, layout, |v| v.to_f32() as u32))),
                    DType::I16 => Ok(Self::I16(unary_map($src, layout, |v| v.to_f32() as i16))),
                    DType::I32 => Ok(Self::I32(unary_map($src, layout, |v| v.to_f32() as i32))),
                    DType::I64 => Ok(Self::I64(unary_map($src, layout, |v| v.to_f32() as i64))),
                    DType::F32 => Ok(Self::F32(unary_map($src, layout, |v| v.to_f32()))),
                    DType::F64 => Ok(Self::F64(unary_map($src, layout, |v| v.to_f64()))),
                    DType::BF16 => Ok(Self::BF16(unary_map($src, layout, |v| {
                        bf16::from_f32(v.to_f32())
                    }))),
                    DType::F16 => Ok(Self::F16(unary_map($src, layout, |v| {
                        f16::from_f32(v.to_f32())
                    }))),
                    DType::F8E4M3 => Ok(Self::F8E4M3(unary_map($src, layout, |v| {
                        F8E4M3::from_f32(v.to_f32())
                    }))),
                    DType::F4 | DType::I8 | DType::F8E8M0 => {
                        Err(Error::UnsupportedDTypeForOp(dtype, "to_dtype").bt())
                    }
                }
            }};
        }

        match self {
            Self::U8(s) => cast_prim!(s),
            Self::U32(s) => cast_prim!(s),
            Self::I16(s) => cast_prim!(s),
            Self::I32(s) => cast_prim!(s),
            Self::I64(s) => cast_prim!(s),
            Self::F32(s) => cast_prim!(s),
            Self::F64(s) => cast_prim!(s),
            Self::BF16(s) => cast_low_float!(s, BF16),
            Self::F16(s) => cast_low_float!(s, F16),
            Self::F8E4M3(s) => cast_low_float!(s, F8E4M3),
            Self::I8(bytes) | Self::F8E8M0(bytes) if dtype == self.dtype() => {
                Ok(Self::bytes_of(dtype, unary_map(bytes, layout, |v| v)))
            }
            Self::I8(_) | Self::F8E8M0(_) => {
                Err(Error::UnsupportedDTypeForOp(dtype, "to_dtype").bt())
            }
            Self::F4(_) => Err(Error::UnsupportedDTypeForOp(DType::F4, "to_dtype").bt()),
        }
    }

    pub fn reduce(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        match op {
            ReduceOp::Sum => {
                let src_dims = layout.dims();
                let mut dst_dims = src_dims.to_vec();
                for &dim in reduce_dims.iter() {
                    dst_dims[dim] = 1;
                }
                let dst_shape = Shape::from(dst_dims);
                let mut reduce_dims = reduce_dims.to_vec();
                reduce_dims.sort();
                let reduce_dims_and_stride: Vec<_> = reduce_dims
                    .iter()
                    .map(|&d| (src_dims[d], src_dims[d + 1..].iter().product::<usize>()))
                    .collect();
                self.map1(
                    &ReduceSum {
                        dst_shape: &dst_shape,
                        reduce_dims: &reduce_dims,
                        reduce_dims_and_stride,
                    },
                    layout,
                )
            }
            ReduceOp::Min | ReduceOp::ArgMin | ReduceOp::Max | ReduceOp::ArgMax => {
                let reduce_dim_index = match reduce_dims {
                    [reduce_dim_index] => *reduce_dim_index,
                    _ => {
                        let op = match op {
                            ReduceOp::Min => "min",
                            ReduceOp::ArgMin => "argmin",
                            ReduceOp::Max => "max",
                            ReduceOp::ArgMax => "argmax",
                            _ => unreachable!(),
                        };
                        let dims = reduce_dims.to_vec();
                        Err(Error::OnlySingleDimension { op, dims })?
                    }
                };
                let (use_min, return_index) = match op {
                    ReduceOp::Min => (true, false),
                    ReduceOp::ArgMin => (true, true),
                    ReduceOp::Max => (false, false),
                    ReduceOp::ArgMax => (false, true),
                    _ => unreachable!(),
                };
                self.reduce_index(
                    &ReduceIndex {
                        reduce_dim_index,
                        use_min,
                        return_index,
                    },
                    layout,
                )
            }
        }
    }

    pub fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        self.map2_u8(&Cmp(op), lhs_l, rhs, rhs_l)
    }

    pub fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        self.map1(&Affine(mul, add), layout)
    }

    pub fn avg_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        self.map1(&AvgPool2D(kernel_size, stride), layout)
    }

    pub fn max_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        self.map1(&MaxPool2D(kernel_size, stride), layout)
    }

    pub fn upsample_nearest2d(&self, layout: &Layout, h: usize, w: usize) -> Result<Self> {
        self.map1(&UpsampleNearest2D(h, w), layout)
    }

    /// `op` of every element. An operation whose result on an integer is no integer of its
    /// type (`exp`, `neg` of an unsigned value, ...) is an error on an integer storage.
    pub fn unary(&self, op: UnaryOp, layout: &Layout) -> Result<Self> {
        match op {
            UnaryOp::Exp => self.float_unary_impl::<op::Exp>(layout),
            UnaryOp::Log => self.float_unary_impl::<op::Log>(layout),
            UnaryOp::Sin => self.float_unary_impl::<op::Sin>(layout),
            UnaryOp::Cos => self.float_unary_impl::<op::Cos>(layout),
            UnaryOp::Abs => self.unary_impl::<op::Abs>(layout),
            UnaryOp::Neg => self.float_unary_impl::<op::Neg>(layout),
            UnaryOp::Recip => self.float_unary_impl::<op::Recip>(layout),
            UnaryOp::Sqr => self.float_unary_impl::<op::Sqr>(layout),
            UnaryOp::Sqrt => self.float_unary_impl::<op::Sqrt>(layout),
            UnaryOp::Gelu => self.float_unary_impl::<op::Gelu>(layout),
            UnaryOp::GeluErf => self.float_unary_impl::<op::GeluErf>(layout),
            UnaryOp::Erf => self.float_unary_impl::<op::Erf>(layout),
            UnaryOp::Relu => self.unary_impl::<op::Relu>(layout),
            UnaryOp::Silu => self.float_unary_impl::<op::Silu>(layout),
            UnaryOp::Sigmoid => self.float_unary_impl::<op::Sigmoid>(layout),
            UnaryOp::Tanh => self.float_unary_impl::<op::Tanh>(layout),
            UnaryOp::Floor => self.unary_impl::<op::Floor>(layout),
            UnaryOp::Ceil => self.unary_impl::<op::Ceil>(layout),
            UnaryOp::Round => self.unary_impl::<op::Round>(layout),
            UnaryOp::Sign => self.unary_impl::<op::Sign>(layout),
        }
    }

    pub fn binary(&self, op: BinaryOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if matches!(op, BinaryOp::Div | BinaryOp::Remainder) && rhs.views_integer_zero(rhs_l) {
            crate::bail!(
                "integer division by zero in {}: the right operand holds a zero",
                op.name()
            )
        }

        macro_rules! integer_binary {
            ($f:expr) => {
                match (self, rhs) {
                    (Self::U8(lhs), Self::U8(rhs)) => {
                        Ok(Self::U8(binary_map(lhs_l, rhs_l, lhs, rhs, $f)))
                    }
                    (Self::U32(lhs), Self::U32(rhs)) => {
                        Ok(Self::U32(binary_map(lhs_l, rhs_l, lhs, rhs, $f)))
                    }
                    (Self::I16(lhs), Self::I16(rhs)) => {
                        Ok(Self::I16(binary_map(lhs_l, rhs_l, lhs, rhs, $f)))
                    }
                    (Self::I32(lhs), Self::I32(rhs)) => {
                        Ok(Self::I32(binary_map(lhs_l, rhs_l, lhs, rhs, $f)))
                    }
                    (Self::I64(lhs), Self::I64(rhs)) => {
                        Ok(Self::I64(binary_map(lhs_l, rhs_l, lhs, rhs, $f)))
                    }
                    _ => Err(self.binary_dtype_error(rhs, op.name())),
                }
            };
        }

        match op {
            BinaryOp::Add => self.binary_impl::<op::Add>(rhs, lhs_l, rhs_l),
            BinaryOp::Mul => self.binary_impl::<op::Mul>(rhs, lhs_l, rhs_l),
            BinaryOp::Sub => self.binary_impl::<op::Sub>(rhs, lhs_l, rhs_l),
            BinaryOp::Div => self.binary_impl::<op::Div>(rhs, lhs_l, rhs_l),
            BinaryOp::Maximum => self.binary_impl::<op::Maximum>(rhs, lhs_l, rhs_l),
            BinaryOp::Minimum => self.binary_impl::<op::Minimum>(rhs, lhs_l, rhs_l),
            BinaryOp::Remainder => integer_binary!(op::remainder),
            BinaryOp::BitwiseAnd => integer_binary!(|x, y| x & y),
            BinaryOp::BitwiseOr => integer_binary!(|x, y| x | y),
            BinaryOp::BitwiseXor => integer_binary!(|x, y| x ^ y),
            BinaryOp::BitwiseLeftShift => {
                integer_binary!(|x, y| x.wrapping_shl(op::shift_count(y)))
            }
            BinaryOp::BitwiseRightShift => {
                integer_binary!(|x, y| x.wrapping_shr(op::shift_count(y)))
            }
        }
    }

    fn views_integer_zero(&self, layout: &Layout) -> bool {
        fn views_zero<T: WithDType>(values: &[T], layout: &Layout) -> bool {
            match layout.contiguous_offsets() {
                Some((start, end)) => values[start..end].iter().any(T::is_zero),
                None => layout.strided_index().any(|index| values[index].is_zero()),
            }
        }

        match self {
            Self::U8(values) => views_zero(values, layout),
            Self::U32(values) => views_zero(values, layout),
            Self::I16(values) => views_zero(values, layout),
            Self::I32(values) => views_zero(values, layout),
            Self::I64(values) => views_zero(values, layout),
            _ => false,
        }
    }

    /// The bytes of the storage read as elements of `dtype`, an element type of whole bytes: a
    /// storage that holds the same bytes at the same positions, the bytes past its last whole
    /// element left out.
    pub fn view(&self, dtype: DType) -> Result<Self> {
        let from = self.dtype();
        let Some(to_size) = dtype.size_in_bytes() else {
            crate::bail!(
                "cannot view {from:?} elements as {dtype:?}: one of them is narrower than a byte"
            )
        };
        if from.size_in_bytes().is_none() {
            crate::bail!(
                "cannot view {from:?} elements as {dtype:?}: one of them is narrower than a byte"
            )
        }
        let bytes = self.to_le_bytes();
        let whole_len = (bytes.len() / to_size) * to_size;
        Self::from_le_bytes(dtype, &bytes[..whole_len])
    }

    pub(crate) fn unary_impl<B: IntUnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        match self {
            Self::U8(storage) => Ok(Self::U8(unary_map(storage, layout, B::u8))),
            Self::U32(storage) => Ok(Self::U32(unary_map(storage, layout, B::u32))),
            Self::I16(storage) => Ok(Self::I16(unary_map(storage, layout, B::i16))),
            Self::I32(storage) => Ok(Self::I32(unary_map(storage, layout, B::i32))),
            Self::I64(storage) => Ok(Self::I64(unary_map(storage, layout, B::i64))),
            _ => self.float_unary_impl::<B>(layout),
        }
    }

    pub(crate) fn float_unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        match self {
            Self::BF16(storage) => Ok(Self::BF16(unary_map_vec(
                storage,
                layout,
                B::bf16,
                B::bf16_vec,
            ))),
            Self::F16(storage) => Ok(Self::F16(unary_map_vec(
                storage,
                layout,
                B::f16,
                B::f16_vec,
            ))),
            Self::F32(storage) => Ok(Self::F32(unary_map_vec(
                storage,
                layout,
                B::f32,
                B::f32_vec,
            ))),
            Self::F64(storage) => Ok(Self::F64(unary_map_vec(
                storage,
                layout,
                B::f64,
                B::f64_vec,
            ))),
            Self::F8E4M3(storage) => Ok(Self::F8E4M3(unary_map(storage, layout, B::f8e4m3))),
            Self::U8(_)
            | Self::U32(_)
            | Self::I16(_)
            | Self::I32(_)
            | Self::I64(_)
            | Self::F4(_)
            | Self::I8(_)
            | Self::F8E8M0(_) => Err(Error::UnsupportedDTypeForOp(self.dtype(), B::NAME).bt()),
        }
    }

    pub(crate) fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        match (self, rhs) {
            (Self::BF16(lhs), Self::BF16(rhs)) => Ok(Self::BF16(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::bf16,
                B::bf16_vec,
                B::bf16_scalar_vec,
            ))),
            (Self::F16(lhs), Self::F16(rhs)) => Ok(Self::F16(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::f16,
                B::f16_vec,
                B::f16_scalar_vec,
            ))),
            (Self::F32(lhs), Self::F32(rhs)) => Ok(Self::F32(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::f32,
                B::f32_vec,
                B::f32_scalar_vec,
            ))),
            (Self::F64(lhs), Self::F64(rhs)) => Ok(Self::F64(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::f64,
                B::f64_vec,
                B::f64_scalar_vec,
            ))),
            (Self::U32(lhs), Self::U32(rhs)) => Ok(Self::U32(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::u32,
                B::u32_vec,
                B::u32_scalar_vec,
            ))),
            (Self::I16(lhs), Self::I16(rhs)) => Ok(Self::I16(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::i16,
                B::i16_vec,
                B::i16_scalar_vec,
            ))),
            (Self::I32(lhs), Self::I32(rhs)) => Ok(Self::I32(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::i32,
                B::i32_vec,
                B::i32_scalar_vec,
            ))),
            (Self::I64(lhs), Self::I64(rhs)) => Ok(Self::I64(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::i64,
                B::i64_vec,
                B::i64_scalar_vec,
            ))),
            (Self::U8(lhs), Self::U8(rhs)) => Ok(Self::U8(binary_map_vec(
                lhs_l,
                rhs_l,
                lhs,
                rhs,
                B::u8,
                B::u8_vec,
                B::u8_scalar_vec,
            ))),
            (Self::F8E4M3(lhs), Self::F8E4M3(rhs)) => {
                Ok(Self::F8E4M3(binary_map(lhs_l, rhs_l, lhs, rhs, B::f8e4m3)))
            }
            _ => Err(self.binary_dtype_error(rhs, B::NAME)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        match (self, dst) {
            (Self::U8(src), Self::U8(dst)) => copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o),
            (Self::U32(src), Self::U32(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::I16(src), Self::I16(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::I32(src), Self::I32(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::I64(src), Self::I64(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::BF16(src), Self::BF16(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F16(src), Self::F16(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F32(src), Self::F32(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F64(src), Self::F64(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F8E4M3(src), Self::F8E4M3(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::I8(src), Self::I8(dst)) | (Self::F8E8M0(src), Self::F8E8M0(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F4(_), Self::F4(_)) => {
                return Err(Error::UnsupportedDTypeForOp(DType::F4, "copy2d").bt());
            }
            (_, dst) => {
                return Err(Error::DTypeMismatchBinaryOp {
                    lhs: self.dtype(),
                    rhs: dst.dtype(),
                    op: "copy2d",
                }
                .bt());
            }
        }
        Ok(())
    }

    pub fn copy_strided_src(
        &self,
        dst: &mut Self,
        dst_offset: usize,
        src_l: &Layout,
    ) -> Result<()> {
        match (self, dst) {
            (Self::U8(src), Self::U8(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::U32(src), Self::U32(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::I16(src), Self::I16(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::I32(src), Self::I32(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::I64(src), Self::I64(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::BF16(src), Self::BF16(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::F16(src), Self::F16(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::F32(src), Self::F32(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::F64(src), Self::F64(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::F8E4M3(src), Self::F8E4M3(dst)) => {
                copy_strided_src_(src, dst, dst_offset, src_l)
            }
            (Self::I8(src), Self::I8(dst)) | (Self::F8E8M0(src), Self::F8E8M0(dst)) => {
                copy_strided_src_(src, dst, dst_offset, src_l)
            }
            (Self::F4(_), Self::F4(_)) => {
                return Err(Error::UnsupportedDTypeForOp(DType::F4, "copy_strided").bt());
            }
            (_, dst) => {
                return Err(Error::DTypeMismatchBinaryOp {
                    lhs: self.dtype(),
                    rhs: dst.dtype(),
                    op: "copy_strided",
                }
                .bt());
            }
        }
        Ok(())
    }

    pub fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        match self {
            Self::U8(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            Self::U32(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            Self::I16(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            Self::I32(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            Self::I64(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype(), "where-cond").bt()),
        }
    }

    pub fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        let op = Im2Col1D {
            l_k: params.k_size,
            padding: params.padding,
            stride: params.stride,
            dilation: params.dilation,
        };
        let col = self.map1(&op, l)?;
        let b = params.b_size;
        let n = params.c_out;
        let l_out = params.l_out();
        let k = op.l_k * params.c_in;
        let m = l_out;
        let col_l = Layout::contiguous((b, m, k));
        let kernel_c;
        let (kernel, kernel_offset) = if kernel_l.is_contiguous() {
            (kernel, kernel_l.start_offset())
        } else {
            let mut copy = Self::zeros(kernel_l.shape(), kernel.dtype())?;
            kernel.copy_strided_src(&mut copy, 0, kernel_l)?;
            kernel_c = copy;
            (&kernel_c, 0)
        };
        let kernel_l = Layout::contiguous_with_offset((1, n, k), kernel_offset)
            .transpose(1, 2)?
            .broadcast_as((b, k, n))?;
        let res = col.matmul(kernel, (b, m, n, k), &col_l, &kernel_l)?;
        let res_l = Layout::contiguous((b, l_out, params.c_out)).transpose(1, 2)?;
        let mut res_t = Self::zeros(res_l.shape(), res.dtype())?;
        res.copy_strided_src(&mut res_t, 0, &res_l)?;
        Ok(res_t)
    }

    pub fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        let can_use_col2im = kernel_l.is_contiguous()
            && params.dilation == 1
            && params.padding == 0
            && params.output_padding == 0;
        if can_use_col2im {
            let (b_size, c_in, l_in) = l.shape().dims3()?;
            let (c_in2, c_out, k_size) = kernel_l.shape().dims3()?;
            if c_in != c_in2 {
                crate::bail!(
                    "convtr1d: shape mismatch on c_in {:?} {:?}",
                    l.shape(),
                    kernel_l.shape()
                )
            }
            let kernel_l_mm = Layout::new(
                (b_size, c_in, k_size * c_out).into(),
                vec![0, k_size * c_out, 1],
                kernel_l.start_offset(),
            );
            let col = self.matmul(
                kernel,
                (b_size, l_in, c_out * k_size, c_in),
                &l.transpose(1, 2)?,
                &kernel_l_mm,
            )?;
            let col_l = Layout::contiguous((b_size, l_in, c_out, k_size));
            col.map1(
                &Col2Im1D {
                    stride: params.stride,
                },
                &col_l,
            )
        } else {
            self.map2(&ConvTranspose1D(params), l, kernel, kernel_l)
        }
    }

    pub fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        self.map2(&Conv2D(params), l, kernel, kernel_l)
    }

    pub fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        match ids {
            Self::U8(ids) => self.map1(&IndexSelect { ids, ids_l, dim }, l),
            Self::U32(ids) => self.map1(&IndexSelect { ids, ids_l, dim }, l),
            Self::I16(ids) => self.map1(&IndexSelect { ids, ids_l, dim }, l),
            Self::I32(ids) => self.map1(&IndexSelect { ids, ids_l, dim }, l),
            Self::I64(ids) => self.map1(&IndexSelect { ids, ids_l, dim }, l),
            _ => Err(Error::UnsupportedDTypeForOp(ids.dtype(), "index-select").bt()),
        }
    }

    pub fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        match ids {
            Self::U8(ids) => self.map1(&Gather { ids, ids_l, dim }, l),
            Self::U32(ids) => self.map1(&Gather { ids, ids_l, dim }, l),
            Self::I16(ids) => self.map1(&Gather { ids, ids_l, dim }, l),
            Self::I32(ids) => self.map1(&Gather { ids, ids_l, dim }, l),
            Self::I64(ids) => self.map1(&Gather { ids, ids_l, dim }, l),
            _ => Err(Error::UnsupportedDTypeForOp(ids.dtype(), "gather").bt()),
        }
    }

    pub fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        macro_rules! run_index_add {
            ($ids:expr) => {{
                let slice = match ids_l.contiguous_offsets() {
                    Some((a, b)) => &$ids[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                self.map2(&IndexAdd { ids: slice, dim }, l, src, src_l)
            }};
        }
        match ids {
            Self::U8(ids) => run_index_add!(ids),
            Self::U32(ids) => run_index_add!(ids),
            Self::I16(ids) => run_index_add!(ids),
            Self::I32(ids) => run_index_add!(ids),
            Self::I64(ids) => run_index_add!(ids),
            _ => Err(Error::UnsupportedDTypeForOp(ids.dtype(), "index-add").bt()),
        }
    }

    pub fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        self.map2(&MatMul(bmnk), lhs_l, rhs, rhs_l)
    }

    pub fn const_set(&mut self, s: crate::scalar::Scalar, l: &Layout) -> Result<()> {
        use crate::scalar::Scalar;
        fn set<T: WithDType>(src: &mut [T], l: &Layout, s: T) {
            match l.strided_blocks() {
                StridedBlocks::SingleBlock { start_offset, len } => {
                    src[start_offset..start_offset + len].fill(s)
                }
                StridedBlocks::UniformBlocks {
                    start_offset,
                    block_len,
                    count,
                    src_stride,
                } => {
                    for i in 0..count {
                        let start = start_offset + i * src_stride;
                        src[start..start + block_len].fill(s)
                    }
                }
                StridedBlocks::MultipleBlocks {
                    block_start_index,
                    block_len: 1,
                } => {
                    for src_index in block_start_index {
                        src[src_index] = s
                    }
                }
                StridedBlocks::MultipleBlocks {
                    block_start_index,
                    block_len,
                } => {
                    for src_index in block_start_index {
                        src[src_index..src_index + block_len].fill(s)
                    }
                }
            }
        }
        match (self, s) {
            (Self::BF16(storage), Scalar::BF16(v)) => set(storage, l, v),
            (Self::F16(storage), Scalar::F16(v)) => set(storage, l, v),
            (Self::F32(storage), Scalar::F32(v)) => set(storage, l, v),
            (Self::F64(storage), Scalar::F64(v)) => set(storage, l, v),
            (Self::U8(storage), Scalar::U8(v)) => set(storage, l, v),
            (Self::U32(storage), Scalar::U32(v)) => set(storage, l, v),
            (Self::I16(storage), Scalar::I16(v)) => set(storage, l, v),
            (Self::I32(storage), Scalar::I32(v)) => set(storage, l, v),
            (Self::I64(storage), Scalar::I64(v)) => set(storage, l, v),
            (Self::F8E4M3(storage), Scalar::F8E4M3(v)) => set(storage, l, v),
            (Self::F4(_), _) => Err(Error::UnsupportedDTypeForOp(DType::F4, "const_set").bt())?,
            (Self::I8(_), _) => Err(Error::UnsupportedDTypeForOp(DType::I8, "const_set").bt())?,
            (Self::F8E8M0(_), _) => {
                Err(Error::UnsupportedDTypeForOp(DType::F8E8M0, "const_set").bt())?
            }
            (st, s) => crate::bail!(
                "const_set dtype mismatch, expected {:?} but got {:?}",
                st.dtype(),
                s
            ),
        }
        Ok(())
    }
}
