//! CPU device allocation, host array conversion, and raw byte serialization.

use float8::F8E4M3;
use half::{bf16, f16, slice::HalfFloatSliceExt};

use super::storage::CpuStorage;
use crate::{DType, Error, Layout, Result, Shape, WithDType};

#[derive(Debug, Clone)]
pub struct CpuDevice;

impl CpuDevice {
    /// A storage of `shape.elem_count()` elements whose content is unspecified.
    ///
    /// # Safety
    ///
    /// The caller writes every element before it reads one.
    pub unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<CpuStorage> {
        // SAFETY: forwarded from caller.
        unsafe { CpuStorage::alloc_uninit(shape, dtype) }
    }
    pub fn zeros(&self, shape: &Shape, dtype: DType) -> Result<CpuStorage> {
        let elem_count = shape.elem_count();
        let storage = match dtype {
            DType::U8 => CpuStorage::U8(vec![0u8; elem_count]),
            DType::U32 => CpuStorage::U32(vec![0u32; elem_count]),
            DType::I16 => CpuStorage::I16(vec![0i16; elem_count]),
            DType::I32 => CpuStorage::I32(vec![0i32; elem_count]),
            DType::I64 => CpuStorage::I64(vec![0i64; elem_count]),
            DType::BF16 => CpuStorage::BF16(vec![bf16::ZERO; elem_count]),
            DType::F16 => CpuStorage::F16(vec![f16::ZERO; elem_count]),
            DType::F32 => CpuStorage::F32(vec![0f32; elem_count]),
            DType::F64 => CpuStorage::F64(vec![0f64; elem_count]),
            DType::F8E4M3 => CpuStorage::F8E4M3(vec![F8E4M3::ZERO; elem_count]),
            // All bits clear is an F4 zero.
            DType::F4 => CpuStorage::F4(vec![0u8; CpuStorage::packed_bytes(elem_count)?]),
            DType::I8 | DType::F8E8M0 => CpuStorage::bytes_of(dtype, vec![0u8; elem_count]),
        };
        Ok(storage)
    }
}

#[macro_export]
macro_rules! map_dtype {
    ($name:expr, $storage:ident, $fn:expr, ($($dtypes:ident),+)) => {
        match $storage {
            $($crate::CpuStorage::$dtypes(__e) => $crate::CpuStorage::$dtypes($fn(__e)),)*
            s => Err($crate::Error::UnsupportedDTypeForOp(s.dtype(), $name).bt())?,
        }
    };
}

/// Reads raw little-endian bytes of `dtype` into host storage (packed bytes kept for `F4`).
pub(crate) fn from_raw_bytes(data: &[u8], dtype: DType, shape: &Shape) -> Result<CpuStorage> {
    fn slice_storage<T: WithDType>(data: &[u8], shape: &Shape) -> Result<CpuStorage> {
        let size_in_bytes = size_of::<T>();
        let elem_count = data.len() / size_in_bytes;
        if elem_count != shape.elem_count() {
            return Err(Error::ShapeMismatch {
                buffer_size: elem_count,
                shape: shape.clone(),
            }
            .bt());
        }
        if (data.as_ptr() as usize).is_multiple_of(size_in_bytes) {
            // SAFETY: `data` is aligned for `T` and holds `elem_count` plain numeric elements.
            let slice: &[T] =
                unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, elem_count) };
            Ok(CpuStorage::from_slice(slice))
        } else {
            let mut vec: Vec<T> = Vec::with_capacity(elem_count);
            // SAFETY: `vec` owns `data.len()` writable bytes and `T` is a plain numeric type.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    vec.as_mut_ptr() as *mut u8,
                    data.len(),
                );
                vec.set_len(elem_count);
            }
            Ok(CpuStorage::from_vec(vec))
        }
    }
    match dtype {
        DType::U8 => slice_storage::<u8>(data, shape),
        DType::U32 => slice_storage::<u32>(data, shape),
        DType::I16 => slice_storage::<i16>(data, shape),
        DType::I32 => slice_storage::<i32>(data, shape),
        DType::I64 => slice_storage::<i64>(data, shape),
        DType::BF16 => slice_storage::<bf16>(data, shape),
        DType::F16 => slice_storage::<f16>(data, shape),
        DType::F32 => slice_storage::<f32>(data, shape),
        DType::F64 => slice_storage::<f64>(data, shape),
        DType::F8E4M3 => slice_storage::<F8E4M3>(data, shape),
        DType::F4 => {
            if DType::F4.storage_bytes(shape.elem_count()) != Some(data.len()) {
                return Err(Error::ShapeMismatch {
                    buffer_size: data.len(),
                    shape: shape.clone(),
                }
                .bt());
            }
            Ok(CpuStorage::F4(data.to_vec()))
        }
        DType::I8 | DType::F8E8M0 => {
            if data.len() != shape.elem_count() {
                return Err(Error::ShapeMismatch {
                    buffer_size: data.len(),
                    shape: shape.clone(),
                }
                .bt());
            }
            Ok(CpuStorage::bytes_of(dtype, data.to_vec()))
        }
    }
}

/// Writes the elements viewed by `layout` as little-endian bytes.
pub(crate) fn write_bytes<W: std::io::Write>(
    storage: &CpuStorage,
    layout: &Layout,
    f: &mut W,
) -> Result<()> {
    use byteorder::{LittleEndian, WriteBytesExt};

    fn collect<T: Copy>(slice: &[T], layout: &Layout) -> Vec<T> {
        match layout.contiguous_offsets() {
            Some((start, end)) => slice[start..end].to_vec(),
            None => layout.strided_index().map(|i| slice[i]).collect(),
        }
    }

    match storage {
        CpuStorage::BF16(s) => {
            let vs = collect(s, layout);
            for &v in vs.reinterpret_cast() {
                f.write_u16::<LittleEndian>(v)?;
            }
        }
        CpuStorage::F16(s) => {
            let vs = collect(s, layout);
            for &v in vs.reinterpret_cast() {
                f.write_u16::<LittleEndian>(v)?;
            }
        }
        CpuStorage::F32(s) => {
            for v in collect(s, layout) {
                f.write_f32::<LittleEndian>(v)?;
            }
        }
        CpuStorage::F64(s) => {
            for v in collect(s, layout) {
                f.write_f64::<LittleEndian>(v)?;
            }
        }
        CpuStorage::U32(s) => {
            for v in collect(s, layout) {
                f.write_u32::<LittleEndian>(v)?;
            }
        }
        CpuStorage::I16(s) => {
            for v in collect(s, layout) {
                f.write_i16::<LittleEndian>(v)?;
            }
        }
        CpuStorage::I32(s) => {
            for v in collect(s, layout) {
                f.write_i32::<LittleEndian>(v)?;
            }
        }
        CpuStorage::I64(s) => {
            for v in collect(s, layout) {
                f.write_i64::<LittleEndian>(v)?;
            }
        }
        CpuStorage::U8(s) | CpuStorage::I8(s) | CpuStorage::F8E8M0(s) => {
            let vs = collect(s, layout);
            f.write_all(&vs)?;
        }
        CpuStorage::F8E4M3(s) => {
            for v in collect(s, layout) {
                f.write_u8(v.to_bits())?;
            }
        }
        CpuStorage::F4(bytes) => {
            let whole = DType::F4.storage_bytes(layout.shape().elem_count()) == Some(bytes.len());
            if layout.start_offset() != 0 || !whole {
                return Err(Error::UnsupportedDTypeForOp(DType::F4, "write_bytes of a view").bt());
            }
            f.write_all(bytes)?;
        }
    }
    Ok(())
}

pub trait NdArray {
    fn shape(&self) -> Result<Shape>;

    fn to_cpu_storage(&self) -> CpuStorage;
}

impl<S: WithDType> NdArray for S {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        CpuStorage::from_slice(&[*self])
    }
}

impl<S: WithDType, const N: usize> NdArray for &[S; N] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        CpuStorage::from_slice(self.as_slice())
    }
}

impl<S: WithDType> NdArray for &[S] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        CpuStorage::from_slice(self)
    }
}

impl<S: WithDType, const N: usize, const M: usize> NdArray for &[[S; N]; M] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((M, N)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        CpuStorage::from_vec(self.concat())
    }
}

impl<S: WithDType, const N1: usize, const N2: usize, const N3: usize> NdArray
    for &[[[S; N3]; N2]; N1]
{
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((N1, N2, N3)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let mut vec = Vec::with_capacity(N1 * N2 * N3);
        for i1 in 0..N1 {
            for i2 in 0..N2 {
                vec.extend(self[i1][i2])
            }
        }
        CpuStorage::from_vec(vec)
    }
}

impl<S: WithDType, const N1: usize, const N2: usize, const N3: usize, const N4: usize> NdArray
    for &[[[[S; N4]; N3]; N2]; N1]
{
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((N1, N2, N3, N4)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let mut vec = Vec::with_capacity(N1 * N2 * N3 * N4);
        for i1 in 0..N1 {
            for i2 in 0..N2 {
                for i3 in 0..N3 {
                    vec.extend(self[i1][i2][i3])
                }
            }
        }
        CpuStorage::from_vec(vec)
    }
}

impl<S: WithDType> NdArray for Vec<S> {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        CpuStorage::from_slice(self.as_slice())
    }
}

impl<S: WithDType> NdArray for Vec<&[S]> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let n = self.len();
        let m = self[0].len();
        for v in self.iter() {
            if v.len() != m {
                crate::bail!("two elements have different len {m} {}", v.len())
            }
        }
        Ok(Shape::from((n, m)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let data = self.iter().copied().flatten().copied().collect::<Vec<_>>();
        CpuStorage::from_vec(data)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<S>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let n = self.len();
        let m = self[0].len();
        for v in self.iter() {
            if v.len() != m {
                crate::bail!("two elements have different len {m} {}", v.len())
            }
        }
        Ok(Shape::from((n, m)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let len: usize = self.iter().map(|v| v.len()).sum();
        let mut dst = Vec::with_capacity(len);
        for v in self.iter() {
            dst.extend(v.iter().copied());
        }
        CpuStorage::from_vec(dst)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<Vec<S>>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let shape0 = self[0].shape()?;
        let n = self.len();
        for v in self.iter() {
            let shape = v.shape()?;
            if shape != shape0 {
                crate::bail!("two elements have different shapes {shape:?} {shape0:?}")
            }
        }
        Ok(Shape::from([[n].as_slice(), shape0.dims()].concat()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        if self.is_empty() {
            return CpuStorage::from_vec(Vec::<S>::new());
        }
        let len: usize = self
            .iter()
            .map(|v| v.iter().map(|v| v.len()).sum::<usize>())
            .sum();
        let mut dst = Vec::with_capacity(len);
        for v1 in self.iter() {
            for v2 in v1.iter() {
                dst.extend(v2.iter().copied());
            }
        }
        CpuStorage::from_vec(dst)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<Vec<Vec<S>>>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let shape0 = self[0].shape()?;
        let n = self.len();
        for v in self.iter() {
            let shape = v.shape()?;
            if shape != shape0 {
                crate::bail!("two elements have different shapes {shape:?} {shape0:?}")
            }
        }
        Ok(Shape::from([[n].as_slice(), shape0.dims()].concat()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let len: usize = self
            .iter()
            .map(|v| {
                v.iter()
                    .map(|v| v.iter().map(|v| v.len()).sum::<usize>())
                    .sum::<usize>()
            })
            .sum();
        let mut dst = Vec::with_capacity(len);
        for v1 in self.iter() {
            for v2 in v1.iter() {
                for v3 in v2.iter() {
                    dst.extend(v3.iter().copied());
                }
            }
        }
        CpuStorage::from_vec(dst)
    }
}
