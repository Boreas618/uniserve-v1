//! Tensors, which the base holds and a package borrows.

use serde::{Deserialize, Serialize};

use crate::{Result, base};

/// The element type of a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    Bf16,
    F16,
    F32,
    Fp8,
    I32,
    I64,
    U32,
    U8,
}

impl DType {
    /// The bytes of one element.
    pub fn size(self) -> usize {
        match self {
            Self::Fp8 | Self::U8 => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 => 8,
        }
    }

    /// The type's name as a key path writes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Fp8 => "fp8",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U32 => "u32",
            Self::U8 => "u8",
        }
    }
}

/// An element type whose values a package computes on the host: what [`Tensor::host`] takes.
pub trait Element: Copy {
    /// The element type of a tensor of these values.
    const DTYPE: DType;

    /// The value's little-endian bytes.
    fn bytes(self) -> Vec<u8>;
}

impl Element for f32 {
    const DTYPE: DType = DType::F32;

    fn bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

impl Element for u32 {
    const DTYPE: DType = DType::U32;

    fn bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

impl Element for i32 {
    const DTYPE: DType = DType::I32;

    fn bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

impl Element for i64 {
    const DTYPE: DType = DType::I64;

    fn bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

impl Element for u8 {
    const DTYPE: DType = DType::U8;

    fn bytes(self) -> Vec<u8> {
        vec![self]
    }
}

/// A tensor on the rank's device. The base owns its storage; a package holds this handle for as
/// long as the base lends it: a weight for the model's life, a temporary until it is dropped,
/// a batch's input for the call it is lent to.
///
/// The handle is the tensor's one name in the module: it is not cloned, and dropping it ends
/// the package's hold of the storage, as dropping a tensor in PyTorch returns its memory to the
/// allocator. In a message it is its handle.
#[derive(Debug, Serialize, Deserialize)]
#[serde(transparent)]
#[repr(C)]
pub struct Tensor {
    pub(crate) id: u32,
}

impl Tensor {
    /// The tensor the base handed over as `id`.
    pub(crate) fn from_handle(id: u32) -> Self {
        Self { id }
    }

    /// The handle the base names the tensor by.
    pub fn handle(&self) -> u32 {
        self.id
    }

    /// A tensor that names no storage yet: the output of a kernel that chooses its shape and
    /// element type ([`crate::compute::Arg::Output`]).
    pub fn unbound() -> Self {
        Self { id: 0 }
    }

    /// The extents of the tensor's axes.
    pub fn shape(&self) -> Vec<usize> {
        base::tensor_shape(self)
    }

    /// The tensor's element type.
    pub fn dtype(&self) -> DType {
        base::tensor_dtype(self)
    }

    /// The extent of the first axis: the tokens of a batch's hidden states.
    pub fn len(&self) -> usize {
        self.shape().first().copied().unwrap_or(0)
    }

    /// Whether the first axis is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The extent of the last axis: the width of a hidden state.
    pub fn width(&self) -> usize {
        self.shape().last().copied().unwrap_or(0)
    }

    /// A tensor that lives as long as the model: what `open` computes and keeps. The base
    /// stores it in shared blocks under the digest of what it was computed from (the tensors
    /// read and the kernel that wrote it), so another rank, engine or start maps it instead of
    /// computing it again.
    pub fn new(shape: &[usize], dtype: DType) -> Self {
        base::tensor_new(shape, dtype)
    }

    /// A tensor on the host holding `values`, of the extents `shape`: what a model computes on
    /// the host from a request (positions, gather indices, a schedule's coefficients), which the
    /// operator `to_device` moves to the device, as `torch.tensor(values)` makes one.
    ///
    /// # Errors
    ///
    /// Another number of values than the shape holds.
    pub fn host<T: Element>(values: &[T], shape: &[usize]) -> Result<Self> {
        if values.len() != shape.iter().product::<usize>() {
            return Err(crate::Error::new(format!(
                "{} values for a tensor of {shape:?}",
                values.len()
            )));
        }
        let bytes: Vec<u8> = values.iter().flat_map(|value| value.bytes()).collect();

        base::tensor_host(&bytes, shape, T::DTYPE)
    }

    /// A host tensor of extents `shape` holding `bytes`, the little-endian elements of
    /// `dtype`: a constant of a type no host value of the package's own spells, such as BF16
    /// values a model computes as their bits.
    ///
    /// # Errors
    ///
    /// Another number of bytes than the shape's elements of `dtype` hold.
    pub fn from_bytes(bytes: &[u8], shape: &[usize], dtype: DType) -> Result<Self> {
        if bytes.len() != shape.iter().product::<usize>() * dtype.size() {
            return Err(crate::Error::new(format!(
                "{} bytes for a tensor of {shape:?} {dtype:?}",
                bytes.len()
            )));
        }

        base::tensor_host(bytes, shape, dtype)
    }

    /// A tensor of the step's workspace. Its storage is made by the first kernel that writes
    /// it, and returns to the workspace when the tensor is dropped.
    pub fn temporary(shape: &[usize], dtype: DType) -> Self {
        base::tensor_temporary(shape, dtype)
    }

    /// A temporary of this tensor's shape and element type.
    pub fn like(&self) -> Self {
        Self::temporary(&self.shape(), self.dtype())
    }

    /// The same elements viewed with the extents `shape`.
    ///
    /// # Errors
    ///
    /// A shape of another number of elements, or a tensor whose layout cannot be viewed so.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        base::tensor_reshape(self, shape)
    }

    /// `len` entries along `axis` from `start`, viewed in place.
    ///
    /// # Errors
    ///
    /// A range beyond the axis.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        base::tensor_narrow(self, axis, start, len)
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if self.id != 0 {
            base::tensor_release(self.id);
        }
    }
}
