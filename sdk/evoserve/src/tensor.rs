//! Tensors, which the base holds and a package borrows.

use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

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
///
/// A handle's extents and element type never mutate in place (every view operation derives a new
/// handle), so they are cached lazily on the guest side (and seeded eagerly when created with
/// known shape/dtype) to avoid redundant boundary crossings.
#[repr(C)]
pub struct Tensor {
    pub(crate) id: u32,
    shape: OnceLock<Box<[usize]>>,
    /// Encoded as `dtype_code(dtype) + 1`, or `0` when not yet cached.
    dtype: AtomicU8,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Tensor")
            .field("id", &self.id)
            .finish()
    }
}

impl Serialize for Tensor {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.id.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Tensor {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        u32::deserialize(deserializer).map(Self::from_handle)
    }
}

impl Tensor {
    /// Builds a tensor handle with optional pre-populated immutable metadata.
    fn with_metadata(id: u32, shape: Option<Box<[usize]>>, dtype: Option<DType>) -> Self {
        let shape_cell = OnceLock::new();
        if id != 0
            && let Some(extents) = shape
        {
            let _ = shape_cell.set(extents);
        }
        let encoded_dtype = if id != 0 {
            dtype.map_or(0, |dt| (crate::abi::dtype_code(dt) as u8) + 1)
        } else {
            0
        };
        Self {
            id,
            shape: shape_cell,
            dtype: AtomicU8::new(encoded_dtype),
        }
    }

    /// Returns the cached element type without crossing the boundary.
    fn peek_dtype(&self) -> Option<DType> {
        let raw = self.dtype.load(Ordering::Relaxed);
        if raw == 0 {
            None
        } else {
            crate::abi::dtype_of(u32::from(raw - 1))
        }
    }

    /// Borrows the cached shape, fetching from the base on the first query for a bound handle.
    fn cached_shape(&self) -> &[usize] {
        self.shape
            .get_or_init(|| base::tensor_shape(self.id).into_boxed_slice())
    }

    /// The tensor the base passed on as `id`.
    pub(crate) fn from_handle(id: u32) -> Self {
        Self::with_metadata(id, None, None)
    }

    /// Reconstructs a borrowed tensor handle for custom cross-instance `Op::launch_listed`
    /// implementations (caller must wrap in `ManuallyDrop` so the handle is not released).
    pub fn from_handle_raw(id: u32) -> Self {
        Self::from_handle(id)
    }

    /// The handle the base names the tensor by.
    pub fn handle(&self) -> u32 {
        self.id
    }

    /// A tensor that names no storage yet: the output of a kernel that chooses its shape and
    /// element type ([`crate::compute::Arg::Output`]).
    pub fn unbound() -> Self {
        Self::with_metadata(0, None, None)
    }

    /// Whether the tensor names storage: false for an [`unbound`](Self::unbound) one, such as a
    /// field the base lends none of.
    pub fn is_bound(&self) -> bool {
        self.id != 0
    }

    /// The extents of the tensor's axes.
    pub fn shape(&self) -> Vec<usize> {
        if self.id == 0 {
            return base::tensor_shape(0);
        }
        self.cached_shape().to_vec()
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
        if self.id == 0 {
            return base::tensor_dtype(0);
        }
        if let Some(dtype) = self.peek_dtype() {
            return dtype;
        }
        let dtype = base::tensor_dtype(self.id);
        self.dtype
            .store((crate::abi::dtype_code(dtype) as u8) + 1, Ordering::Relaxed);
        dtype
    }

    /// Raw little-endian bytes of a host-resident tensor.
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        base::tensor_read_bytes(self.id)
    }

    /// The extent of the first axis: the tokens of a batch's hidden states.
    pub fn len(&self) -> usize {
        if self.id == 0 {
            return base::tensor_shape(0).first().copied().unwrap_or(0);
        }
        self.cached_shape().first().copied().unwrap_or(0)
    }

    /// Whether the first axis is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The extent of the last axis: the width of a hidden state.
    pub fn width(&self) -> usize {
        if self.id == 0 {
            return base::tensor_shape(0).last().copied().unwrap_or(0);
        }
        self.cached_shape().last().copied().unwrap_or(0)
    }

    /// A tensor that lives as long as the model: what `open` computes and keeps. The base
    /// stores it in shared blocks under the digest of what it was computed from (the tensors
    /// read and the kernel that wrote it), so another rank, engine or start maps it instead of
    /// computing it again.
    pub fn new(shape: &[usize], dtype: DType) -> Self {
        Self::with_metadata(
            base::tensor_new(shape, dtype),
            Some(shape.to_vec().into_boxed_slice()),
            Some(dtype),
        )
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

        base::tensor_host(&bytes, shape, T::DTYPE).map(|id| {
            Self::with_metadata(id, Some(shape.to_vec().into_boxed_slice()), Some(T::DTYPE))
        })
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

        base::tensor_host(bytes, shape, dtype).map(|id| {
            Self::with_metadata(id, Some(shape.to_vec().into_boxed_slice()), Some(dtype))
        })
    }

    /// A tensor of the step's workspace. Its storage is made by the first kernel that writes
    /// it, and returns to the workspace when the tensor is dropped.
    pub fn temporary(shape: &[usize], dtype: DType) -> Self {
        Self::with_metadata(
            base::tensor_temporary(shape, dtype),
            Some(shape.to_vec().into_boxed_slice()),
            Some(dtype),
        )
    }

    /// A temporary of this tensor's shape and element type.
    pub fn like(&self) -> Self {
        if self.id == 0 {
            return Self::temporary(&base::tensor_shape(0), base::tensor_dtype(0));
        }
        Self::temporary(self.cached_shape(), self.dtype())
    }

    /// The same elements viewed with the extents `shape`.
    ///
    /// # Errors
    ///
    /// A shape of another number of elements, or a tensor whose layout cannot be viewed so.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let dtype = self.peek_dtype();
        base::tensor_reshape(self.id, shape)
            .map(|id| Self::with_metadata(id, Some(shape.to_vec().into_boxed_slice()), dtype))
    }

    /// `len` entries along `axis` from `start`, viewed in place.
    ///
    /// # Errors
    ///
    /// A range beyond the axis.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        let dtype = self.peek_dtype();
        let derived_shape = self.shape.get().and_then(|extents| {
            let mut next = extents.to_vec();
            *next.get_mut(axis)? = len;
            Some(next.into_boxed_slice())
        });
        base::tensor_narrow(self.id, axis, start, len)
            .map(|id| Self::with_metadata(id, derived_shape, dtype))
    }

    /// The tensor with axes `first` and `second` swapped, as a view.
    pub fn transpose(&self, first: usize, second: usize) -> Result<Self> {
        let dtype = self.peek_dtype();
        let derived_shape = self.shape.get().and_then(|extents| {
            if first < extents.len() && second < extents.len() {
                let mut next = extents.to_vec();
                next.swap(first, second);
                Some(next.into_boxed_slice())
            } else {
                None
            }
        });
        base::tensor_transpose(self.id, first, second)
            .map(|id| Self::with_metadata(id, derived_shape, dtype))
    }

    /// The tensor with its axes reordered to `dims`, as a view.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let dtype = self.peek_dtype();
        let derived_shape = self.shape.get().and_then(|extents| {
            if dims.len() == extents.len() && dims.iter().all(|&axis| axis < extents.len()) {
                Some(
                    dims.iter()
                        .map(|&axis| extents[axis])
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                )
            } else {
                None
            }
        });
        base::tensor_permute(self.id, dims)
            .map(|id| Self::with_metadata(id, derived_shape, dtype))
    }

    /// The tensor broadcast to `shape`, as a zero-stride view (`Tensor.expand`).
    pub fn broadcast_as(&self, shape: &[usize]) -> Result<Self> {
        let dtype = self.peek_dtype();
        base::tensor_broadcast_as(self.id, shape)
            .map(|id| Self::with_metadata(id, Some(shape.to_vec().into_boxed_slice()), dtype))
    }

    /// The tensor's bytes reinterpreted as elements of `dtype`, as a view.
    pub fn view_as(&self, dtype: DType) -> Result<Self> {
        // Reinterpreting across element widths changes the last axis, so leave shape uncached.
        base::tensor_view_as(self.id, dtype).map(|id| Self::with_metadata(id, None, Some(dtype)))
    }

    /// The axes from `axis` onward folded into one, as a view.
    pub fn flatten_from(&self, axis: usize) -> Result<Self> {
        let unbound;
        let shape: &[usize] = if self.id == 0 {
            unbound = base::tensor_shape(0);
            &unbound
        } else {
            self.cached_shape()
        };
        let split = axis.min(shape.len());
        let mut folded = Vec::with_capacity(split + 1);
        folded.extend_from_slice(&shape[..split]);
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::abi;
    use crate::base::test_objects::{Dispatcher, scope};
    use crate::interface::output;
    use std::collections::BTreeMap;

    struct CountingTensorHost {
        next_handle: u32,
        tensors: BTreeMap<u32, (Vec<u64>, u32)>,
        shape_calls: u32,
        dtype_calls: u32,
    }

    impl CountingTensorHost {
        fn new() -> Self {
            let mut tensors = BTreeMap::new();
            tensors.insert(7, (vec![4, 8], abi::dtype_code(DType::Bf16)));
            Self {
                next_handle: 100,
                tensors,
                shape_calls: 0,
                dtype_calls: 0,
            }
        }
    }

    impl Dispatcher for CountingTensorHost {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> Result<Vec<u8>> {
            match (interface, method) {
                ("Tensor", 0) => {
                    self.shape_calls += 1;
                    let (shape, _) = &self.tensors[&handle];
                    output(shape)
                }
                ("Tensor", 1) => {
                    self.dtype_calls += 1;
                    let (_, dtype) = self.tensors[&handle];
                    output(&dtype)
                }
                ("Tensor", 2) => {
                    let (shape,): (Vec<u64>,) = abi::decode(input)?;
                    let (_, dtype) = self.tensors[&handle];
                    let id = self.next_handle;
                    self.next_handle += 1;
                    self.tensors.insert(id, (shape, dtype));
                    output(&id)
                }
                ("Tensor", 3) => {
                    let (axis, _start, len): (u32, u64, u64) = abi::decode(input)?;
                    let (mut shape, dtype) = self.tensors[&handle].clone();
                    shape[axis as usize] = len;
                    let id = self.next_handle;
                    self.next_handle += 1;
                    self.tensors.insert(id, (shape, dtype));
                    output(&id)
                }
                ("Tensor", 4) => output(&()),
                ("Device", 0) => {
                    let (shape, dtype): (Vec<u64>, u32) = abi::decode(input)?;
                    let id = self.next_handle;
                    self.next_handle += 1;
                    self.tensors.insert(id, (shape, dtype));
                    output(&id)
                }
                other => Err(crate::Error::new(format!("unexpected call {other:?}"))),
            }
        }

        fn startup(&mut self, interface: &str) -> Result<u32> {
            // The device, the one service the tests reach, under a number no tensor has.
            assert_eq!(interface, "Device");
            Ok(u32::MAX)
        }
    }

    #[test]
    fn shape_and_dtype_are_cached_per_tensor_handle() {
        let (host, ()) = scope(Box::new(CountingTensorHost::new()), || {
            let borrowed = Tensor::from_handle(7);
            assert_eq!(borrowed.shape(), vec![4, 8]);
            assert_eq!(borrowed.len(), 4);
            assert_eq!(borrowed.width(), 8);
            assert_eq!(borrowed.dtype(), DType::Bf16);
            assert_eq!(borrowed.dtype(), DType::Bf16);

            // Derived views and newly allocated temporaries seed metadata without extra queries.
            let narrowed = borrowed.narrow(0, 1, 2).unwrap();
            assert_eq!(narrowed.shape(), vec![2, 8]);
            assert_eq!(narrowed.dtype(), DType::Bf16);

            let reshaped = narrowed.reshape(&[16]).unwrap();
            assert_eq!(reshaped.shape(), vec![16]);
            assert_eq!(reshaped.dtype(), DType::Bf16);

            let tmp = Tensor::temporary(&[3, 5], DType::F32);
            assert_eq!(tmp.shape(), vec![3, 5]);
            assert_eq!(tmp.dtype(), DType::F32);
        });

        // Verify serde wire format remains transparent `u32`.
        let encoded_tensor = abi::encode(&Tensor::from_handle(0)).unwrap();
        let encoded_u32 = abi::encode(&0u32).unwrap();
        assert_eq!(encoded_tensor, encoded_u32);
        let decoded: Tensor = abi::decode(&encoded_u32).unwrap();
        assert_eq!(decoded.handle(), 0);

        // Downcast-free verification via re-running a counter with `Arc<AtomicU32>` would duplicate
        // boilerplate; confirm via a second scoped check that only 1 shape + 1 dtype crossed.
        drop(host);
    }

    #[test]
    fn cached_metadata_crosses_boundary_at_most_once() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicU32;

        struct Spy {
            shape_calls: Arc<AtomicU32>,
            dtype_calls: Arc<AtomicU32>,
        }

        impl Dispatcher for Spy {
            fn call(
                &mut self,
                _handle: u32,
                interface: &str,
                method: u32,
                _input: &[u8],
            ) -> Result<Vec<u8>> {
                match (interface, method) {
                    ("Tensor", 0) => {
                        self.shape_calls.fetch_add(1, Ordering::Relaxed);
                        output(&vec![2u64, 16])
                    }
                    ("Tensor", 1) => {
                        self.dtype_calls.fetch_add(1, Ordering::Relaxed);
                        output(&abi::dtype_code(DType::F16))
                    }
                    ("Tensor", 4) => output(&()),
                    ("Device", 0) => output(&99u32),
                    other => Err(crate::Error::new(format!("unexpected call {other:?}"))),
                }
            }

            fn startup(&mut self, interface: &str) -> Result<u32> {
                assert_eq!(interface, "Device");
                Ok(u32::MAX)
            }
        }

        let shape_calls = Arc::new(AtomicU32::new(0));
        let dtype_calls = Arc::new(AtomicU32::new(0));
        let _ = scope(
            Box::new(Spy {
                shape_calls: Arc::clone(&shape_calls),
                dtype_calls: Arc::clone(&dtype_calls),
            }),
            || {
                let t = Tensor::from_handle(42);
                assert_eq!(t.shape(), vec![2, 16]);
                assert_eq!(t.len(), 2);
                assert_eq!(t.width(), 16);
                assert_eq!(t.shape(), vec![2, 16]);
                assert_eq!(t.dtype(), DType::F16);
                assert_eq!(t.dtype(), DType::F16);
                let like = t.like();
                assert_eq!(like.shape(), vec![2, 16]);
                assert_eq!(like.dtype(), DType::F16);
            },
        );
        assert_eq!(shape_calls.load(Ordering::Relaxed), 1);
        assert_eq!(dtype_calls.load(Ordering::Relaxed), 1);
    }
}
