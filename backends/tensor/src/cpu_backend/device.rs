//! Host array conversion and raw little-endian byte serialization.

use half::slice::HalfFloatSliceExt;

use super::storage::CpuStorage;
use crate::{DType, Error, Layout, Result, Shape, WithDType};

/// Reads raw little-endian bytes of `dtype` into host storage (packed bytes kept for `F4`).
pub(crate) fn from_raw_bytes(data: &[u8], dtype: DType, shape: &Shape) -> Result<CpuStorage> {
    let expected = dtype.storage_bytes(shape.elem_count()).ok_or_else(|| {
        Error::ShapeMismatch {
            buffer_size: data.len(),
            shape: shape.clone(),
        }
        .bt()
    })?;
    if data.len() != expected {
        let buffer_size = match dtype.size_in_bytes() {
            Some(size) if data.len().is_multiple_of(size) => data.len() / size,
            _ => data.len(),
        };
        return Err(Error::ShapeMismatch {
            buffer_size,
            shape: shape.clone(),
        }
        .bt());
    }
    CpuStorage::from_le_bytes(dtype, data)
}

/// Writes the elements viewed by `layout` as little-endian bytes.
pub(crate) fn write_bytes<W: std::io::Write>(
    storage: &CpuStorage,
    layout: &Layout,
    f: &mut W,
) -> Result<()> {
    use byteorder::{LittleEndian, WriteBytesExt};

    fn map_io(err: std::io::Error) -> Error {
        Error::Msg(err.to_string()).bt()
    }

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
                f.write_u16::<LittleEndian>(v).map_err(map_io)?;
            }
        }
        CpuStorage::F16(s) => {
            let vs = collect(s, layout);
            for &v in vs.reinterpret_cast() {
                f.write_u16::<LittleEndian>(v).map_err(map_io)?;
            }
        }
        CpuStorage::F32(s) => {
            for v in collect(s, layout) {
                f.write_f32::<LittleEndian>(v).map_err(map_io)?;
            }
        }
        CpuStorage::F64(s) => {
            for v in collect(s, layout) {
                f.write_f64::<LittleEndian>(v).map_err(map_io)?;
            }
        }
        CpuStorage::U32(s) => {
            for v in collect(s, layout) {
                f.write_u32::<LittleEndian>(v).map_err(map_io)?;
            }
        }
        CpuStorage::I16(s) => {
            for v in collect(s, layout) {
                f.write_i16::<LittleEndian>(v).map_err(map_io)?;
            }
        }
        CpuStorage::I32(s) => {
            for v in collect(s, layout) {
                f.write_i32::<LittleEndian>(v).map_err(map_io)?;
            }
        }
        CpuStorage::I64(s) => {
            for v in collect(s, layout) {
                f.write_i64::<LittleEndian>(v).map_err(map_io)?;
            }
        }
        CpuStorage::U8(s) | CpuStorage::I8(s) | CpuStorage::F8E8M0(s) => {
            let vs = collect(s, layout);
            f.write_all(&vs).map_err(map_io)?;
        }
        CpuStorage::F8E4M3(s) => {
            for v in collect(s, layout) {
                f.write_u8(v.to_bits()).map_err(map_io)?;
            }
        }
        CpuStorage::F4(bytes) => {
            let whole = DType::F4.storage_bytes(layout.shape().elem_count()) == Some(bytes.len());
            if layout.start_offset() != 0 || !whole {
                return Err(Error::UnsupportedDTypeForOp(DType::F4, "write_bytes of a view").bt());
            }
            f.write_all(bytes).map_err(map_io)?;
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
