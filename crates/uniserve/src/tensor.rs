//! Tensors, which the base holds and a package borrows.

use serde::{Deserialize, Serialize};

use crate::{Result, base};

pub use crate::abi::DType;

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
    /// The tensor the base passed on as `id`.
    pub(crate) fn from_handle(id: u32) -> Self {
        Self { id }
    }

    /// Reconstructs a borrowed tensor handle for custom cross-instance `Op::launch_listed`
    /// implementations (caller must wrap in `ManuallyDrop` so the handle is not released).
    pub fn from_handle_raw(id: u32) -> Self {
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
        base::tensor_shape(self.id)
    }

    /// The element strides along each axis of this view.
    pub fn strides(&self) -> Vec<usize> {
        base::tensor_strides(self.id)
    }

    /// The element offset into the underlying storage where this view starts.
    pub fn offset(&self) -> usize {
        base::tensor_offset(self.id)
    }

    /// The tensor's element type.
    pub fn dtype(&self) -> DType {
        base::tensor_dtype(self.id)
    }

    /// Raw little-endian bytes of a host-resident tensor.
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        base::tensor_read_bytes(self.id)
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
        Self::from_handle(base::tensor_new(shape, dtype))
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

        base::tensor_host(&bytes, shape, T::DTYPE).map(Self::from_handle)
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

        base::tensor_host(bytes, shape, dtype).map(Self::from_handle)
    }

    /// A tensor of the step's workspace. Its storage is made by the first kernel that writes
    /// it, and returns to the workspace when the tensor is dropped.
    pub fn temporary(shape: &[usize], dtype: DType) -> Self {
        Self::from_handle(base::tensor_temporary(shape, dtype))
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
        base::tensor_reshape(self.id, shape).map(Self::from_handle)
    }

    /// `len` entries along `axis` from `start`, viewed in place.
    ///
    /// # Errors
    ///
    /// A range beyond the axis.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        base::tensor_narrow(self.id, axis, start, len).map(Self::from_handle)
    }

    /// The tensor with axes `first` and `second` swapped, as a view.
    pub fn transpose(&self, first: usize, second: usize) -> Result<Self> {
        base::tensor_transpose(self.id, first, second).map(Self::from_handle)
    }

    /// The tensor with its axes reordered to `dims`, as a view.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        base::tensor_permute(self.id, dims).map(Self::from_handle)
    }

    /// The tensor broadcast to `shape`, as a zero-stride view (`Tensor.expand`).
    pub fn broadcast_as(&self, shape: &[usize]) -> Result<Self> {
        base::tensor_broadcast_as(self.id, shape).map(Self::from_handle)
    }

    /// The tensor's bytes reinterpreted as elements of `dtype`, as a view.
    pub fn view_as(&self, dtype: DType) -> Result<Self> {
        base::tensor_view_as(self.id, dtype).map(Self::from_handle)
    }

    /// The axes from `axis` onward folded into one, as a view.
    pub fn flatten_from(&self, axis: usize) -> Result<Self> {
        let shape = self.shape();
        let split = axis.min(shape.len());
        let mut folded = shape[..split].to_vec();
        folded.push(shape[split..].iter().product());
        self.reshape(&folded)
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if self.id != 0 {
            base::tensor_release(self.id);
        }
    }
}
