//! Tensors are N-dimensional arrays of elements of a single data type.

use std::ops::{
    Bound, Deref, Range, RangeBounds, RangeFrom, RangeFull, RangeInclusive, RangeTo,
    RangeToInclusive,
};
use std::sync::Arc;

use parking_lot::RwLock;

use crate::layout::{Dim, Dims, ShapeWithOneHole};
use crate::op::{BinaryOp, CmpOp, UnaryOp};
use crate::storage::{Storage, StorageRef};
use crate::{DType, Device, DeviceLocation, Error, Layout, Result, Shape, WithDType, bail};

struct Tensor_ {
    storage: Arc<RwLock<Storage>>,
    layout: Layout,
    dtype: DType,
    device: Device,
}

/// Borrowed storage or an ephemeral zero-copy view held under the owning `RwLock` guard.
enum Viewed<'a> {
    Borrowed(&'a Storage),
    Owned(Storage),
}

impl Deref for Viewed<'_> {
    type Target = Storage;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(s) => s,
        }
    }
}

impl AsRef<Tensor> for Tensor {
    fn as_ref(&self) -> &Tensor {
        self
    }
}

/// The core reference-counted tensor view over a device [`Storage`].
///
/// ```rust
/// use tensor::{Tensor, DType, Device};
///
/// let a = Tensor::arange(0f32, 6f32, &Device::Cpu)?.reshape((2, 3))?;
/// let b = Tensor::arange(0f32, 12f32, &Device::Cpu)?.reshape((3, 4))?;
///
/// let c = a.matmul(&b)?;
/// # Ok::<(), tensor::Error>(())
/// ```
///
/// Tensors are reference counted with [`Arc`] so cloning them is cheap.
#[derive(Clone)]
pub struct Tensor(Arc<Tensor_>);

macro_rules! unary_op {
    ($fn_name:ident, $op_name:ident) => {
        pub fn $fn_name(&self) -> Result<Self> {
            let shape = self.shape();
            if shape.elem_count() == 0 {
                if matches!(self.dtype(), DType::F4 | DType::I8 | DType::F8E8M0) {
                    return Err(Error::UnsupportedDTypeForOp(
                        self.dtype(),
                        UnaryOp::$op_name.name(),
                    )
                    .bt());
                }
                return Ok(self.clone());
            }
            let storage = self.with_storage(|s| s.unary(UnaryOp::$op_name, self.layout()))?;
            Ok(Tensor::of_storage(storage, shape.clone()))
        }
    };
}

macro_rules! binary_op {
    ($fn_name:ident, $op_name:ident) => {
        pub fn $fn_name(&self, rhs: &Self) -> Result<Self> {
            let shape = self.same_shape_binary_op(rhs, stringify!($fn_name))?;
            self.check_same_device_and_dtype(rhs, stringify!($fn_name))?;
            if shape.elem_count() == 0 {
                return Ok(self.clone());
            }
            let storage = Tensor::with_two_storages(self, rhs, |lhs_s, rhs_s| {
                lhs_s.binary(BinaryOp::$op_name, rhs_s, self.layout(), rhs.layout())
            })?;
            Ok(Tensor::of_storage(storage, shape.clone()))
        }
    };
}

macro_rules! binary_op_scalar {
    ($fn_name:ident, $op_name:ident) => {
        pub fn $fn_name<T: TensorOrScalar>(&self, rhs: T) -> Result<Self> {
            let rhs = match rhs.to_tensor_scalar()? {
                crate::scalar::TensorScalar::Tensor(rhs) => rhs,
                crate::scalar::TensorScalar::Scalar(rhs) => rhs
                    .to_dtype(self.dtype())?
                    .to_device(self.device())?
                    .broadcast_as(self.shape())?,
            };
            let shape = self.same_shape_binary_op(&rhs, stringify!($fn_name))?;
            self.check_same_device_and_dtype(&rhs, stringify!($fn_name))?;
            if self.elem_count() == 0 {
                return Ok(self.clone());
            }
            let storage = Tensor::with_two_storages(self, &rhs, |lhs_s, rhs_s| {
                lhs_s.binary(BinaryOp::$op_name, rhs_s, self.layout(), rhs.layout())
            })?;
            Ok(Tensor::of_storage(storage, shape.clone()))
        }
    };
}

macro_rules! broadcast_binary_op {
    ($fn_name:ident, $inner_fn_name:ident) => {
        pub fn $fn_name(&self, rhs: &Self) -> Result<Self> {
            let lhs = self;
            let shape = lhs
                .shape()
                .broadcast_shape_binary_op(rhs.shape(), stringify!($fn_name))?;
            let l_broadcast = shape != *lhs.shape();
            let r_broadcast = shape != *rhs.shape();
            match (l_broadcast, r_broadcast) {
                (true, true) => lhs
                    .broadcast_as(&shape)?
                    .$inner_fn_name(&rhs.broadcast_as(&shape)?),
                (false, true) => lhs.$inner_fn_name(&rhs.broadcast_as(&shape)?),
                (true, false) => lhs.broadcast_as(&shape)?.$inner_fn_name(rhs),
                (false, false) => lhs.$inner_fn_name(rhs),
            }
        }
    };
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        // Never trigger a blocking device-to-host copy from `Debug`: print values only when
        // already in host CPU storage, and print metadata only for backend tensors.
        if self.dtype() == DType::F4 || !matches!(self.device(), Device::Cpu) {
            return crate::display::format_debug(
                None,
                self.layout(),
                self.dtype(),
                self.device().location(),
                f,
            );
        }
        let guard = self.0.storage.read();
        let cpu = match &*guard {
            Storage::Cpu(cpu) => Some(cpu),
            Storage::Backend(_) => None,
        };
        crate::display::format_debug(cpu, self.layout(), self.dtype(), DeviceLocation::Cpu, f)
    }
}

impl std::fmt::Display for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.dtype() == DType::F4 {
            return crate::display::format_display(
                None,
                self.layout(),
                self.dtype(),
                self.device().location(),
                f,
            );
        }
        let host = self.to_device(&Device::Cpu).ok();
        match &host {
            Some(host) => {
                let (storage, layout) = host.storage_and_layout();
                let cpu = match &*storage {
                    Storage::Cpu(cpu) => Some(cpu),
                    Storage::Backend(_) => None,
                };
                crate::display::format_display(
                    cpu,
                    layout,
                    self.dtype(),
                    self.device().location(),
                    f,
                )
            }
            None => crate::display::format_display(
                None,
                self.layout(),
                self.dtype(),
                self.device().location(),
                f,
            ),
        }
    }
}

pub enum TensorScalar {
    Tensor(Tensor),
    Scalar(Tensor),
}

pub trait TensorOrScalar {
    fn to_tensor_scalar(self) -> Result<TensorScalar>;
}

impl TensorOrScalar for &Tensor {
    fn to_tensor_scalar(self) -> Result<TensorScalar> {
        Ok(TensorScalar::Tensor(self.clone()))
    }
}

impl<T: WithDType> TensorOrScalar for T {
    fn to_tensor_scalar(self) -> Result<TensorScalar> {
        let scalar = Tensor::new(self, &crate::Device::Cpu)?;
        Ok(TensorScalar::Scalar(scalar))
    }
}

#[derive(Debug)]
/// Generic structure used to index a slice of the tensor.
pub enum TensorIndexer {
    /// Selects elements for which an index has a specific value.
    Select(usize),
    /// Regular slice indexing a range of the tensor.
    Narrow(Bound<usize>, Bound<usize>),
    /// Indexing via a 1D tensor.
    IndexSelect(Tensor),
    Err(Error),
}

impl From<usize> for TensorIndexer {
    fn from(index: usize) -> Self {
        TensorIndexer::Select(index)
    }
}

impl From<&[u32]> for TensorIndexer {
    fn from(index: &[u32]) -> Self {
        match Tensor::new(index, &crate::Device::Cpu) {
            Ok(tensor) => TensorIndexer::IndexSelect(tensor),
            Err(e) => TensorIndexer::Err(e),
        }
    }
}

impl From<Vec<u32>> for TensorIndexer {
    fn from(index: Vec<u32>) -> Self {
        let len = index.len();
        match Tensor::from_vec(index, len, &crate::Device::Cpu) {
            Ok(tensor) => TensorIndexer::IndexSelect(tensor),
            Err(e) => TensorIndexer::Err(e),
        }
    }
}

impl From<&Tensor> for TensorIndexer {
    fn from(tensor: &Tensor) -> Self {
        TensorIndexer::IndexSelect(tensor.clone())
    }
}

trait RB: RangeBounds<usize> {}
impl RB for Range<usize> {}
impl RB for RangeFrom<usize> {}
impl RB for RangeFull {}
impl RB for RangeInclusive<usize> {}
impl RB for RangeTo<usize> {}
impl RB for RangeToInclusive<usize> {}

impl<T: RB> From<T> for TensorIndexer {
    fn from(range: T) -> Self {
        use std::ops::Bound::*;
        let start = match range.start_bound() {
            Included(idx) => Included(*idx),
            Excluded(idx) => Excluded(*idx),
            Unbounded => Unbounded,
        };
        let end = match range.end_bound() {
            Included(idx) => Included(*idx),
            Excluded(idx) => Excluded(*idx),
            Unbounded => Unbounded,
        };
        TensorIndexer::Narrow(start, end)
    }
}

/// Trait used to implement multiple signatures for slicing a tensor.
pub trait IndexOp<T> {
    fn i(&self, index: T) -> Result<Tensor>;
}

impl<T> IndexOp<T> for Tensor
where
    T: Into<TensorIndexer>,
{
    fn i(&self, index: T) -> Result<Tensor> {
        self.index(&[index.into()])
    }
}

impl<A> IndexOp<(A,)> for Tensor
where
    A: Into<TensorIndexer>,
{
    fn i(&self, (a,): (A,)) -> Result<Tensor> {
        self.index(&[a.into()])
    }
}

impl<A, B> IndexOp<(A, B)> for Tensor
where
    A: Into<TensorIndexer>,
    B: Into<TensorIndexer>,
{
    ///```rust
    /// use tensor::{Tensor, DType, Device, IndexOp};
    /// let a = Tensor::new(&[[0f32, 1., 2.], [3., 4., 5.], [6., 7., 8.]], &Device::Cpu)?;
    ///
    /// let b = a.i((1, 0))?;
    /// assert_eq!(b.to_scalar::<f32>()?, 3.);
    ///
    /// let c = a.i((..2, 1))?;
    /// assert_eq!(c.shape().dims(), &[2]);
    /// assert_eq!(c.to_vec1::<f32>()?, &[1., 4.]);
    ///
    /// let d = a.i((2.., ..))?;
    /// assert_eq!(d.shape().dims(), &[1, 3]);
    /// assert_eq!(d.to_vec2::<f32>()?, &[[6., 7., 8.]]);
    /// # Ok::<(), tensor::Error>(())
    /// ```
    fn i(&self, (a, b): (A, B)) -> Result<Tensor> {
        self.index(&[a.into(), b.into()])
    }
}

macro_rules! index_op_tuple {
    ($($t:ident : $v:ident),+) => {
        impl<$($t),*> IndexOp<($($t,)*)> for Tensor
        where
            $($t: Into<TensorIndexer>,)*
        {
            fn i(&self, ($($v,)*): ($($t,)*)) -> Result<Tensor> {
                self.index(&[$($v.into(),)*])
            }
        }
    };
}

index_op_tuple!(A: a, B: b, C: c);
index_op_tuple!(A: a, B: b, C: c, D: d);
index_op_tuple!(A: a, B: b, C: c, D: d, E: e);
index_op_tuple!(A: a, B: b, C: c, D: d, E: e, F: f);
index_op_tuple!(A: a, B: b, C: c, D: d, E: e, F: f, G: g);

impl Tensor {
    /// Resolves `self`'s view dtype against a locked backing storage guard.
    ///
    /// When `self` is a zero-copy dtype view sharing an aliasing backend's `RwLock`, this
    /// constructs the viewed storage handle while the shared lock guard remains held.
    fn resolve_read<'a>(&self, guard: &'a Storage) -> Result<Viewed<'a>> {
        if guard.dtype() == self.0.dtype {
            Ok(Viewed::Borrowed(guard))
        } else {
            Ok(Viewed::Owned(guard.view(self.0.dtype)?))
        }
    }

    pub(crate) fn with_storage<R>(&self, f: impl FnOnce(&Storage) -> Result<R>) -> Result<R> {
        let guard = self.0.storage.read();
        let view = self.resolve_read(&guard)?;
        f(&view)
    }

    pub(crate) fn with_storage_mut<R>(
        &self,
        f: impl FnOnce(&mut Storage) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.0.storage.write();
        if guard.dtype() == self.0.dtype {
            f(&mut guard)
        } else {
            let mut viewed = guard.view(self.0.dtype)?;
            f(&mut viewed)
        }
    }

    /// Locks two tensors for reading in canonical storage-address order, avoiding both
    /// self-lock deadlocks and cross-thread AB-BA lock inversions.
    pub(crate) fn with_two_storages<R>(
        a: &Tensor,
        b: &Tensor,
        f: impl FnOnce(&Storage, &Storage) -> Result<R>,
    ) -> Result<R> {
        let ka = a.storage_key();
        let kb = b.storage_key();
        if ka == kb {
            let guard = a.0.storage.read();
            let va = a.resolve_read(&guard)?;
            let vb = b.resolve_read(&guard)?;
            f(&va, &vb)
        } else if ka < kb {
            let ga = a.0.storage.read();
            let gb = b.0.storage.read();
            let va = a.resolve_read(&ga)?;
            let vb = b.resolve_read(&gb)?;
            f(&va, &vb)
        } else {
            let gb = b.0.storage.read();
            let ga = a.0.storage.read();
            let va = a.resolve_read(&ga)?;
            let vb = b.resolve_read(&gb)?;
            f(&va, &vb)
        }
    }

    /// Locks three tensors for reading in canonical storage-address order, deduplicating any
    /// tensors that share backing storage.
    pub(crate) fn with_three_storages<R>(
        a: &Tensor,
        b: &Tensor,
        c: &Tensor,
        f: impl FnOnce(&Storage, &Storage, &Storage) -> Result<R>,
    ) -> Result<R> {
        let mut keys = [
            (a.storage_key(), &a.0.storage),
            (b.storage_key(), &b.0.storage),
            (c.storage_key(), &c.0.storage),
        ];
        keys.sort_unstable_by_key(|&(k, _)| k);

        let mut unique: [(usize, Option<&Arc<RwLock<Storage>>>); 3] = [(0, None); 3];
        let mut n = 0usize;
        for (k, lock) in keys {
            if n == 0 || unique[n - 1].0 != k {
                unique[n] = (k, Some(lock));
                n += 1;
            }
        }

        let g0 = unique[0].1.map(|l| l.read());
        let g1 = unique[1].1.map(|l| l.read());
        let g2 = unique[2].1.map(|l| l.read());

        let lookup = |key: usize| -> &Storage {
            if unique[0].0 == key
                && let Some(ref g) = g0
            {
                return g;
            }
            if n > 1
                && unique[1].0 == key
                && let Some(ref g) = g1
            {
                return g;
            }
            if n > 2
                && unique[2].0 == key
                && let Some(ref g) = g2
            {
                return g;
            }
            unreachable!("every operand key was inserted into `unique`")
        };

        let va = a.resolve_read(lookup(a.storage_key()))?;
        let vb = b.resolve_read(lookup(b.storage_key()))?;
        let vc = c.resolve_read(lookup(c.storage_key()))?;
        f(&va, &vb, &vc)
    }

    /// Locks `dst` for writing and `src` for reading in canonical storage-address order.
    /// Callers must verify `!dst.same_storage(src)` beforehand.
    pub(crate) fn with_mut_and_read<R>(
        dst: &Tensor,
        src: &Tensor,
        f: impl FnOnce(&mut Storage, &Storage) -> Result<R>,
    ) -> Result<R> {
        debug_assert!(!dst.same_storage(src));
        if dst.storage_key() < src.storage_key() {
            let mut gd = dst.0.storage.write();
            let gs = src.0.storage.read();
            let vs = src.resolve_read(&gs)?;
            if gd.dtype() == dst.0.dtype {
                f(&mut gd, &vs)
            } else {
                let mut vd = gd.view(dst.0.dtype)?;
                f(&mut vd, &vs)
            }
        } else {
            let gs = src.0.storage.read();
            let mut gd = dst.0.storage.write();
            let vs = src.resolve_read(&gs)?;
            if gd.dtype() == dst.0.dtype {
                f(&mut gd, &vs)
            } else {
                let mut vd = gd.view(dst.0.dtype)?;
                f(&mut vd, &vs)
            }
        }
    }

    /// A view of `storage` under `layout`: its extents, strides and start offset, in elements.
    pub fn from_layout(storage: Storage, layout: Layout) -> Self {
        let dtype = storage.dtype();
        let device = storage.device();
        Tensor(Arc::new(Tensor_ {
            storage: Arc::new(RwLock::new(storage)),
            layout,
            dtype,
            device,
        }))
    }

    pub(crate) fn of_storage<S: Into<Shape>>(storage: Storage, shape: S) -> Self {
        let dtype = storage.dtype();
        let device = storage.device();
        Tensor(Arc::new(Tensor_ {
            storage: Arc::new(RwLock::new(storage)),
            layout: Layout::contiguous(shape),
            dtype,
            device,
        }))
    }

    pub(crate) fn view_with_layout(&self, layout: Layout) -> Self {
        Tensor(Arc::new(Tensor_ {
            storage: Arc::clone(&self.0.storage),
            layout,
            dtype: self.0.dtype,
            device: self.0.device.clone(),
        }))
    }

    /// Creates a new tensor filled with zeros.
    pub fn zeros<S: Into<Shape>>(shape: S, dtype: DType, device: &Device) -> Result<Self> {
        let shape = shape.into();
        let storage = device.zeros(&shape, dtype)?;
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Creates a new tensor on the specified device using the content and shape of the input.
    pub fn new<A: crate::NdArray>(array: A, device: &Device) -> Result<Self> {
        let shape = array.shape()?;
        let storage = device.storage(array)?;
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Creates a new 1D tensor with values from the interval `[start, end)` with step `1`.
    ///
    /// On a backend device that implements [`BackendDevice::arange`], integer ranges are
    /// generated directly on the device (offset by `start` on the device when `start != 0`) so
    /// captured graphs record no host-to-device input copy.
    pub fn arange<D: WithDType>(start: D, end: D, device: &Device) -> Result<Self> {
        if let Device::Backend(backend) = device {
            let mut len = 0usize;
            let mut current = start;
            let step = D::one();
            while current < end {
                len += 1;
                current += step;
            }
            if let Some(storage) = backend.arange(len, D::DTYPE)? {
                let base = Tensor::of_storage(Storage::Backend(storage), len);
                return if len == 0 || start == D::zero() {
                    Ok(base)
                } else {
                    base.add(&Self::full(start, len, device)?)
                };
            }
        }

        let mut data = Vec::new();
        let mut current = start;
        let step = D::one();
        while current < end {
            data.push(current);
            current += step;
        }
        let len = data.len();
        Self::from_vec(data, len, device)
    }

    /// Creates a new tensor initialized with values from the input vector.
    pub fn from_vec<S: ShapeWithOneHole, D: WithDType>(
        data: Vec<D>,
        shape: S,
        device: &Device,
    ) -> Result<Self> {
        let shape = shape.into_shape(data.len())?;
        let storage = device.storage_owned(data)?;
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Creates a new tensor initialized with values from the input slice.
    pub fn from_slice<S: ShapeWithOneHole, D: WithDType>(
        array: &[D],
        shape: S,
        device: &Device,
    ) -> Result<Self> {
        let shape = shape.into_shape(array.len())?;
        let storage = device.storage_from_slice(array)?;
        Ok(Tensor::of_storage(storage, shape))
    }

    pub(crate) fn same_shape_binary_op(&self, rhs: &Self, op: &'static str) -> Result<&Shape> {
        let lhs = self.shape();
        let rhs = rhs.shape();
        if lhs != rhs {
            Err(Error::ShapeMismatchBinaryOp {
                lhs: lhs.clone(),
                rhs: rhs.clone(),
                op,
            }
            .bt())
        } else {
            Ok(lhs)
        }
    }

    pub(crate) fn check_same_device_and_dtype(&self, rhs: &Self, op: &'static str) -> Result<()> {
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatchBinaryOp {
                lhs: self.device().location(),
                rhs: rhs.device().location(),
                op,
            }
            .bt());
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatchBinaryOp {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
                op,
            }
            .bt());
        }
        Ok(())
    }

    binary_op!(add, Add);
    binary_op!(mul, Mul);
    binary_op!(sub, Sub);
    binary_op!(div, Div);

    binary_op_scalar!(maximum, Maximum);
    binary_op_scalar!(minimum, Minimum);
    binary_op_scalar!(remainder, Remainder);
    binary_op_scalar!(bitwise_and, BitwiseAnd);
    binary_op_scalar!(bitwise_or, BitwiseOr);
    binary_op_scalar!(bitwise_xor, BitwiseXor);
    binary_op_scalar!(bitwise_left_shift, BitwiseLeftShift);
    binary_op_scalar!(bitwise_right_shift, BitwiseRightShift);

    broadcast_binary_op!(broadcast_add, add);
    broadcast_binary_op!(broadcast_mul, mul);
    broadcast_binary_op!(broadcast_sub, sub);
    broadcast_binary_op!(broadcast_div, div);
    broadcast_binary_op!(broadcast_maximum, maximum);
    broadcast_binary_op!(broadcast_minimum, minimum);
    broadcast_binary_op!(broadcast_remainder, remainder);
    broadcast_binary_op!(broadcast_bitwise_and, bitwise_and);
    broadcast_binary_op!(broadcast_bitwise_or, bitwise_or);
    broadcast_binary_op!(broadcast_bitwise_xor, bitwise_xor);
    broadcast_binary_op!(broadcast_bitwise_left_shift, bitwise_left_shift);
    broadcast_binary_op!(broadcast_bitwise_right_shift, bitwise_right_shift);
    broadcast_binary_op!(broadcast_eq, eq);
    broadcast_binary_op!(broadcast_ne, ne);
    broadcast_binary_op!(broadcast_lt, lt);
    broadcast_binary_op!(broadcast_le, le);
    broadcast_binary_op!(broadcast_gt, gt);
    broadcast_binary_op!(broadcast_ge, ge);

    unary_op!(recip, Recip);
    unary_op!(neg, Neg);
    unary_op!(exp, Exp);
    unary_op!(log, Log);
    unary_op!(sin, Sin);
    unary_op!(cos, Cos);
    unary_op!(tanh, Tanh);
    unary_op!(abs, Abs);
    unary_op!(sqr, Sqr);
    unary_op!(sqrt, Sqrt);
    unary_op!(gelu, Gelu);
    unary_op!(gelu_erf, GeluErf);
    unary_op!(erf, Erf);
    unary_op!(relu, Relu);
    unary_op!(silu, Silu);
    unary_op!(sigmoid, Sigmoid);
    unary_op!(ceil, Ceil);
    unary_op!(floor, Floor);
    unary_op!(round, Round);
    unary_op!(sign, Sign);

    /// Retrieves the single scalar value held in a 0D tensor.
    pub fn to_scalar<S: WithDType>(&self) -> Result<S> {
        if self.rank() != 0 {
            Err(Error::UnexpectedNumberOfDims {
                expected: 0,
                got: self.rank(),
                shape: self.shape().clone(),
            }
            .bt())?
        }
        let from_cpu = |cpu_storage: &crate::CpuStorage| {
            let data = cpu_storage.as_slice::<S>()?;
            Ok::<_, Error>(data[self.layout().start_offset()])
        };
        self.with_storage(|s| match s {
            Storage::Cpu(cpu) => from_cpu(cpu),
            Storage::Backend(b) => from_cpu(&b.to_cpu_storage()?),
        })
    }

    /// Returns a narrowed view along `dim` covering `start..start + len`.
    pub fn narrow<D: Dim>(&self, dim: D, start: usize, len: usize) -> Result<Self> {
        let dims = self.dims();
        let dim = dim.to_index(self.shape(), "narrow")?;
        if start > dims[dim] {
            return Err(Error::NarrowInvalidArgs {
                shape: self.shape().clone(),
                dim,
                start,
                len,
                msg: "start > dim_len",
            }
            .bt());
        }
        if start.checked_add(len).is_none_or(|end| end > dims[dim]) {
            return Err(Error::NarrowInvalidArgs {
                shape: self.shape().clone(),
                dim,
                start,
                len,
                msg: "start + len > dim_len",
            }
            .bt());
        }
        if start == 0 && dims[dim] == len {
            Ok(self.clone())
        } else {
            let layout = self.layout().narrow(dim, start, len)?;
            Ok(self.view_with_layout(layout))
        }
    }

    /// Element-wise comparison between two tensors, producing a `U8` tensor of 0/1 flags.
    pub fn cmp<T: TensorOrScalar>(&self, rhs: T, op: CmpOp) -> Result<Self> {
        let rhs = match rhs.to_tensor_scalar()? {
            crate::scalar::TensorScalar::Tensor(rhs) => rhs,
            crate::scalar::TensorScalar::Scalar(rhs) => rhs
                .to_dtype(self.dtype())?
                .to_device(self.device())?
                .broadcast_as(self.shape())?,
        };
        let shape = self.same_shape_binary_op(&rhs, "cmp")?;
        let storage = Tensor::with_two_storages(self, &rhs, |lhs_s, rhs_s| {
            lhs_s.cmp(op, rhs_s, self.layout(), rhs.layout())
        })?;
        Ok(Tensor::of_storage(storage, shape.dims()))
    }

    pub fn eq<T: TensorOrScalar>(&self, rhs: T) -> Result<Self> {
        self.cmp(rhs, CmpOp::Eq)
    }

    pub fn ne<T: TensorOrScalar>(&self, rhs: T) -> Result<Self> {
        self.cmp(rhs, CmpOp::Ne)
    }

    pub fn lt<T: TensorOrScalar>(&self, rhs: T) -> Result<Self> {
        self.cmp(rhs, CmpOp::Lt)
    }

    pub fn gt<T: TensorOrScalar>(&self, rhs: T) -> Result<Self> {
        self.cmp(rhs, CmpOp::Gt)
    }

    pub fn ge<T: TensorOrScalar>(&self, rhs: T) -> Result<Self> {
        self.cmp(rhs, CmpOp::Ge)
    }

    pub fn le<T: TensorOrScalar>(&self, rhs: T) -> Result<Self> {
        self.cmp(rhs, CmpOp::Le)
    }

    pub fn clamp<T1: TensorOrScalar, T2: TensorOrScalar>(&self, min: T1, max: T2) -> Result<Self> {
        self.maximum(min)?.minimum(max)
    }

    /// Batched matrix multiplication of `[..., m, k]` and `[..., k, n]` into `[..., m, n]`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        let a_dims = self.shape().dims();
        let b_dims = rhs.shape().dims();
        let dim = a_dims.len();

        if dim < 2 || b_dims.len() != dim {
            Err(Error::ShapeMismatchBinaryOp {
                lhs: self.shape().clone(),
                rhs: rhs.shape().clone(),
                op: "matmul",
            }
            .bt())?
        }

        let m = a_dims[dim - 2];
        let k = a_dims[dim - 1];
        let k2 = b_dims[dim - 2];
        let n = b_dims[dim - 1];

        let c_shape = Shape::from(&a_dims[..dim - 2]).extend(&[m, n]);
        let batching: usize = a_dims[..dim - 2].iter().product();
        let batching_b: usize = b_dims[..dim - 2].iter().product();
        if k != k2 || batching != batching_b {
            Err(Error::ShapeMismatchBinaryOp {
                lhs: self.shape().clone(),
                rhs: rhs.shape().clone(),
                op: "matmul",
            }
            .bt())?
        }
        if c_shape.elem_count() == 0 || k == 0 {
            self.check_same_device_and_dtype(rhs, "matmul")?;
            let storage = self.device().zeros(&c_shape, self.dtype())?;
            return Ok(Tensor::of_storage(storage, c_shape));
        }

        let storage = Tensor::with_two_storages(self, rhs, |lhs_s, rhs_s| {
            lhs_s.matmul(rhs_s, (batching, m, n, k), self.layout(), rhs.layout())
        })?;
        Ok(Tensor::of_storage(storage, c_shape))
    }

    pub(crate) fn index(&self, indexers: &[TensorIndexer]) -> Result<Self> {
        let dims = self.shape().dims();
        if indexers.len() > dims.len() {
            return Err(Error::UnexpectedNumberOfDims {
                expected: indexers.len(),
                got: dims.len(),
                shape: self.shape().clone(),
            }
            .bt());
        }
        let mut x = self.clone();
        let mut current_dim = 0;
        for (i, indexer) in indexers.iter().enumerate() {
            x = match indexer {
                TensorIndexer::Select(n) => x.narrow(current_dim, *n, 1)?.squeeze(current_dim)?,
                TensorIndexer::Narrow(left_bound, right_bound) => {
                    let start = match left_bound {
                        Bound::Included(n) => *n,
                        Bound::Excluded(n) => n.saturating_add(1),
                        Bound::Unbounded => 0,
                    };
                    let stop = match right_bound {
                        Bound::Included(n) => n.saturating_add(1),
                        Bound::Excluded(n) => *n,
                        Bound::Unbounded => dims[i],
                    };
                    let out = x.narrow(current_dim, start, stop.saturating_sub(start))?;
                    current_dim += 1;
                    out
                }
                TensorIndexer::IndexSelect(indexes) => {
                    if indexes.rank() != 1 {
                        crate::bail!("multi-dimensional tensor indexing is not supported")
                    }
                    let out = x.index_select(&indexes.to_device(x.device())?, current_dim)?;
                    current_dim += 1;
                    out
                }
                TensorIndexer::Err(e) => crate::bail!("indexing error {e:?}"),
            };
        }
        Ok(x)
    }

    /// Selects slices along `dim` at the 1D indices `indexes`.
    ///
    /// An index equal to its integer type's maximum value (`ABSENT`) yields a zero slice.
    pub fn index_select<D: Dim>(&self, indexes: &Self, dim: D) -> Result<Self> {
        let dim = dim.to_index(self.shape(), "index-select")?;
        let indexes_len = match indexes.dims() {
            [l] => *l,
            _ => Err(Error::ShapeMismatchBinaryOp {
                lhs: self.shape().clone(),
                rhs: indexes.shape().clone(),
                op: "index-select",
            }
            .bt())?,
        };
        let storage = Tensor::with_two_storages(self, indexes, |src_s, ids_s| {
            src_s.index_select(ids_s, self.layout(), indexes.layout(), dim)
        })?;
        let mut dims = self.dims().to_vec();
        dims[dim] = indexes_len;
        Ok(Tensor::of_storage(storage, dims))
    }

    /// Returns the data contained in a 1D tensor as a vector.
    pub fn to_vec1<S: WithDType>(&self) -> Result<Vec<S>> {
        if self.rank() != 1 {
            Err(Error::UnexpectedNumberOfDims {
                expected: 1,
                got: self.rank(),
                shape: self.shape().clone(),
            }
            .bt())?
        }
        let from_cpu = |cpu_storage: &crate::CpuStorage| {
            let data = cpu_storage.as_slice::<S>()?;
            let data = match self.0.layout.contiguous_offsets() {
                Some((o1, o2)) => data[o1..o2].to_vec(),
                None => self.0.layout.strided_index().map(|i| data[i]).collect(),
            };
            Ok::<Vec<_>, Error>(data)
        };
        self.with_storage(|s| match s {
            Storage::Cpu(storage) => from_cpu(storage),
            Storage::Backend(storage) => from_cpu(&storage.to_cpu_storage()?),
        })
    }

    /// Returns the data contained in a 2D tensor as a nested vector.
    pub fn to_vec2<S: WithDType>(&self) -> Result<Vec<Vec<S>>> {
        let (dim1, dim2) = self.shape().dims2()?;
        let from_cpu = |cpu_storage: &crate::CpuStorage| {
            let data = cpu_storage.as_slice::<S>()?;
            let mut rows = Vec::with_capacity(dim1);
            match self.0.layout.contiguous_offsets() {
                Some((o1, o2)) => {
                    let data = &data[o1..o2];
                    for idx_row in 0..dim1 {
                        rows.push(data[idx_row * dim2..(idx_row + 1) * dim2].to_vec());
                    }
                }
                None => {
                    let mut src_index = self.0.layout.strided_index();
                    for _ in 0..dim1 {
                        let row: Vec<S> =
                            src_index.by_ref().take(dim2).map(|idx| data[idx]).collect();
                        assert_eq!(row.len(), dim2);
                        rows.push(row);
                    }
                    assert!(src_index.next().is_none());
                }
            }
            Ok(rows)
        };
        self.with_storage(|s| match s {
            Storage::Cpu(storage) => from_cpu(storage),
            Storage::Backend(storage) => from_cpu(&storage.to_cpu_storage()?),
        })
    }

    /// Returns the data contained in a 3D tensor as a nested vector.
    pub fn to_vec3<S: WithDType>(&self) -> Result<Vec<Vec<Vec<S>>>> {
        let (dim1, dim2, dim3) = self.shape().dims3()?;
        let from_cpu = |cpu_storage: &crate::CpuStorage| {
            let data = cpu_storage.as_slice::<S>()?;
            let mut top_rows = Vec::with_capacity(dim1);
            match self.0.layout.contiguous_offsets() {
                Some((o1, o2)) => {
                    let data = &data[o1..o2];
                    let dim23 = dim2 * dim3;
                    for idx1 in 0..dim1 {
                        let slice = &data[idx1 * dim23..(idx1 + 1) * dim23];
                        let mut rows = Vec::with_capacity(dim2);
                        for idx2 in 0..dim2 {
                            rows.push(slice[idx2 * dim3..(idx2 + 1) * dim3].to_vec());
                        }
                        top_rows.push(rows);
                    }
                }
                None => {
                    let mut src_index = self.0.layout.strided_index();
                    for _ in 0..dim1 {
                        let mut rows = Vec::with_capacity(dim2);
                        for _ in 0..dim2 {
                            let row: Vec<S> =
                                src_index.by_ref().take(dim3).map(|idx| data[idx]).collect();
                            assert_eq!(row.len(), dim3);
                            rows.push(row);
                        }
                        top_rows.push(rows);
                    }
                    assert!(src_index.next().is_none());
                }
            }
            Ok(top_rows)
        };
        self.with_storage(|s| match s {
            Storage::Cpu(storage) => from_cpu(storage),
            Storage::Backend(storage) => from_cpu(&storage.to_cpu_storage()?),
        })
    }

    pub fn dtype(&self) -> DType {
        self.0.dtype
    }

    pub fn device(&self) -> &Device {
        &self.0.device
    }

    pub fn shape(&self) -> &Shape {
        self.layout().shape()
    }

    pub fn dims(&self) -> &[usize] {
        self.shape().dims()
    }

    pub fn layout(&self) -> &Layout {
        &self.0.layout
    }

    pub fn stride(&self) -> &[usize] {
        self.0.layout.stride()
    }

    pub fn rank(&self) -> usize {
        self.shape().rank()
    }

    pub fn elem_count(&self) -> usize {
        self.shape().elem_count()
    }

    pub fn transpose<D1: Dim, D2: Dim>(&self, dim1: D1, dim2: D2) -> Result<Tensor> {
        let dim1 = dim1.to_index(self.shape(), "transpose")?;
        let dim2 = dim2.to_index(self.shape(), "transpose")?;
        if dim1 == dim2 {
            return Ok(self.clone());
        }
        Ok(self.view_with_layout(self.0.layout.transpose(dim1, dim2)?))
    }

    pub fn permute<D: Dims>(&self, dims: D) -> Result<Tensor> {
        let dims = dims.to_indexes(self.shape(), "permute")?;
        let is_permutation =
            dims.len() == self.rank() && (0..dims.len()).all(|i| dims.contains(&i));
        if !is_permutation {
            bail!(
                "dimension mismatch in permute, tensor {:?}, dims: {:?}",
                self.dims(),
                dims
            )
        }
        Ok(self.view_with_layout(self.0.layout.permute(&dims)?))
    }

    pub fn is_contiguous(&self) -> bool {
        self.0.layout.is_contiguous()
    }

    pub fn copy(&self) -> Result<Tensor> {
        let storage = self.with_storage(|s| s.try_clone(self.layout()))?;
        Ok(Tensor(Arc::new(Tensor_ {
            storage: Arc::new(RwLock::new(storage)),
            layout: self.0.layout.clone(),
            dtype: self.0.dtype,
            device: self.0.device.clone(),
        })))
    }

    /// Moves the tensor to `device`.
    pub fn to_device(&self, device: &Device) -> Result<Tensor> {
        if self.device().same_device(device) {
            return Ok(self.clone());
        }

        let storage = self.with_storage(|s| match (s, device) {
            (Storage::Cpu(storage), Device::Backend(backend)) => {
                Ok(Storage::Backend(backend.storage_from_cpu_storage(storage)?))
            }
            (Storage::Backend(storage), Device::Cpu) => Ok(Storage::Cpu(storage.to_cpu_storage()?)),
            _ => bail!(
                "cannot move a tensor from {:?} to {:?}",
                self.device().location(),
                device.location()
            ),
        })?;

        let device = storage.device();
        Ok(Tensor(Arc::new(Tensor_ {
            storage: Arc::new(RwLock::new(storage)),
            layout: self.0.layout.clone(),
            dtype: self.0.dtype,
            device,
        })))
    }

    pub fn broadcast_as<S: Into<Shape>>(&self, shape: S) -> Result<Self> {
        Ok(self.view_with_layout(self.0.layout.broadcast_as(shape)?))
    }

    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        if self.dtype() == dtype {
            Ok(self.clone())
        } else {
            let shape = self.shape();
            let storage = self.with_storage(|s| s.to_dtype(self.layout(), dtype))?;
            Ok(Tensor::of_storage(storage, shape.clone()))
        }
    }

    /// Reinterprets the bytes of `self` as elements of `dtype` (PyTorch's `Tensor.view(dtype)`).
    ///
    /// On an aliasing backend device (`BackendStorage::view_aliases() == true`), the returned
    /// tensor shares the same storage lock (`same_storage` returns `true`) with zero copy.
    /// On CPU or non-aliasing host backends, the bytes are copied into a typed storage.
    pub fn view(&self, dtype: DType) -> Result<Self> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }

        // Validate element sizes and layout before touching or copying any backing storage.
        let (from, to) = match (self.0.dtype.size_in_bytes(), dtype.size_in_bytes()) {
            (Some(from), Some(to)) => (from, to),
            _ => {
                // Allow a backend to report its own domain error for sub-byte types (e.g. F4)
                // when appropriate, while failing fast before any copy.
                let _ = self.with_storage(|s| s.view(dtype))?;
                bail!("cannot view {:?} elements as {dtype:?}", self.0.dtype)
            }
        };
        let layout = self.0.layout.reinterpreted(from, to)?;

        let reach = if layout.shape().elem_count() == 0 {
            0
        } else {
            let mut reach = layout.start_offset();
            for (&extent, &stride) in layout.dims().iter().zip(layout.stride()) {
                let term = extent
                    .saturating_sub(1)
                    .checked_mul(stride)
                    .ok_or_else(|| Error::msg("view reach overflow"))?;
                reach = reach
                    .checked_add(term)
                    .ok_or_else(|| Error::msg("view reach overflow"))?;
            }
            reach
                .checked_add(1)
                .ok_or_else(|| Error::msg("view reach overflow"))?
        };

        let guard = self.0.storage.read();
        let viewed = guard.view(dtype)?;
        if layout.shape().elem_count() > 0 && reach > viewed.elements() {
            bail!(
                "a view of {:?} {:?} as {dtype:?} reaches element {reach} of a storage of {}",
                self.dims(),
                self.0.dtype,
                viewed.elements()
            )
        }

        if guard.view_aliases() {
            let device = viewed.device();
            drop(viewed);
            drop(guard);
            Ok(Tensor(Arc::new(Tensor_ {
                storage: Arc::clone(&self.0.storage),
                layout,
                dtype,
                device,
            })))
        } else {
            drop(guard);
            Ok(Tensor(Arc::new(Tensor_ {
                device: viewed.device(),
                storage: Arc::new(RwLock::new(viewed)),
                layout,
                dtype,
            })))
        }
    }

    pub fn reshape<S: ShapeWithOneHole>(&self, s: S) -> Result<Tensor> {
        let shape = s.into_shape(self.elem_count())?;
        if shape.elem_count() != self.elem_count() {
            return Err(Error::ShapeMismatchBinaryOp {
                lhs: self.shape().clone(),
                rhs: shape,
                op: "reshape",
            }
            .bt());
        }
        if self.is_contiguous() {
            Ok(self.view_with_layout(Layout::contiguous_with_offset(
                shape,
                self.0.layout.start_offset(),
            )))
        } else {
            let mut storage = self.device().alloc_uninit(&shape, self.dtype())?;
            self.with_storage(|s| s.copy_strided_src(&mut storage, 0, self.layout()))?;
            Ok(Tensor::of_storage(storage, shape))
        }
    }

    pub fn squeeze<D: Dim>(&self, dim: D) -> Result<Self> {
        let dims = self.dims();
        let dim = dim.to_index(self.shape(), "squeeze")?;
        if dims[dim] == 1 {
            let mut dims = dims.to_vec();
            let mut strides = self.stride().to_vec();
            dims.remove(dim);
            strides.remove(dim);
            Ok(self.view_with_layout(Layout::new(
                dims.into(),
                strides,
                self.0.layout.start_offset(),
            )))
        } else {
            Ok(self.clone())
        }
    }

    pub fn unsqueeze<D: Dim>(&self, dim: D) -> Result<Self> {
        let mut dims = self.dims().to_vec();
        let mut strides = self.stride().to_vec();
        let dim = dim.to_index_plus_one(self.shape(), "unsqueeze")?;
        dims.insert(dim, 1);
        let stride = if dim < strides.len() { strides[dim] } else { 1 };
        strides.insert(dim, stride);
        Ok(self.view_with_layout(Layout::new(
            dims.into(),
            strides,
            self.0.layout.start_offset(),
        )))
    }

    /// The storage used by this tensor, together with the layout to use to access it safely.
    pub fn storage_and_layout(&self) -> (StorageRef<'_>, &Layout) {
        (self.0.storage.read(), &self.0.layout)
    }

    #[inline]
    pub(crate) fn storage_key(&self) -> usize {
        let lock: &RwLock<Storage> = self.0.storage.as_ref();
        std::ptr::from_ref(lock).addr()
    }

    /// Whether two tensors share the same underlying storage lock and allocation.
    #[inline]
    pub fn same_storage(&self, rhs: &Self) -> bool {
        self.storage_key() == rhs.storage_key()
    }

    pub(crate) fn integer_scalar(&self, value: f64, op: &'static str) -> Result<Tensor> {
        let dtype = self.dtype();
        let (low, high) = match dtype {
            DType::U8 => (0., u8::MAX as f64),
            DType::U32 => (0., u32::MAX as f64),
            DType::I16 => (i16::MIN as f64, i16::MAX as f64),
            DType::I32 => (i32::MIN as f64, i32::MAX as f64),
            DType::I64 => (i64::MIN as f64, i64::MAX as f64),
            _ => bail!("{op}: {dtype:?} is no integer element type"),
        };
        let within = value >= low && value <= high && value < i64::MAX as f64;
        if value.fract() != 0. || !within {
            bail!(
                "{op}: the scalar {value} is no {dtype:?} value; arithmetic between an integer \
                 tensor and a scalar takes an integer of the element type, and a tensor \
                 converted with to_dtype takes any scalar"
            )
        }
        Tensor::new(value as i64, &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(self.device())?
            .broadcast_as(self.shape())
    }

    /// Multiplies each element by `mul` and adds `add`.
    pub fn affine(&self, mul: f64, add: f64) -> Result<Self> {
        if self.elem_count() == 0 {
            if matches!(self.dtype(), DType::F4 | DType::I8 | DType::F8E8M0) {
                return Err(Error::UnsupportedDTypeForOp(self.dtype(), "affine").bt());
            }
            return Ok(self.clone());
        }
        let storage = self.with_storage(|s| s.affine(self.layout(), mul, add))?;
        Ok(Tensor::of_storage(storage, self.shape()))
    }
}

macro_rules! bin_trait {
    ($trait:ident, $fn1:ident, |$mv:ident| $mul:expr, |$av:ident| $add:expr) => {
        impl<B: std::borrow::Borrow<Tensor>> std::ops::$trait<B> for Tensor {
            type Output = Result<Tensor>;

            fn $fn1(self, rhs: B) -> Self::Output {
                Tensor::$fn1(&self, rhs.borrow())
            }
        }

        impl<B: std::borrow::Borrow<Tensor>> std::ops::$trait<B> for &Tensor {
            type Output = Result<Tensor>;

            fn $fn1(self, rhs: B) -> Self::Output {
                Tensor::$fn1(&self, rhs.borrow())
            }
        }

        impl<B: std::borrow::Borrow<Tensor>> std::ops::$trait<Tensor> for Result<B> {
            type Output = Result<Tensor>;

            fn $fn1(self, rhs: Tensor) -> Self::Output {
                Tensor::$fn1(self?.borrow(), &rhs)
            }
        }

        impl<B: std::borrow::Borrow<Tensor>> std::ops::$trait<&Tensor> for Result<B> {
            type Output = Result<Tensor>;

            fn $fn1(self, rhs: &Tensor) -> Self::Output {
                Tensor::$fn1(self?.borrow(), rhs)
            }
        }

        impl<B: std::borrow::Borrow<Tensor>> std::ops::$trait<Result<B>> for Tensor {
            type Output = Result<Tensor>;

            fn $fn1(self, rhs: Result<B>) -> Self::Output {
                Tensor::$fn1(&self, rhs?.borrow())
            }
        }

        impl<B: std::borrow::Borrow<Tensor>> std::ops::$trait<Result<B>> for &Tensor {
            type Output = Result<Tensor>;

            fn $fn1(self, rhs: Result<B>) -> Self::Output {
                Tensor::$fn1(&self, rhs?.borrow())
            }
        }

        impl std::ops::$trait<f64> for Tensor {
            type Output = Result<Tensor>;

            fn $fn1(self, rhs: f64) -> Self::Output {
                std::ops::$trait::$fn1(&self, rhs)
            }
        }

        impl std::ops::$trait<f64> for &Tensor {
            type Output = Result<Tensor>;

            fn $fn1(self, rhs: f64) -> Self::Output {
                if self.dtype().is_int() {
                    let rhs = self.integer_scalar(rhs, stringify!($fn1))?;
                    return Tensor::$fn1(self, &rhs);
                }
                let $mv = rhs;
                let mul = $mul;
                let $av = rhs;
                let add = $add;
                self.affine(mul, add)
            }
        }
    };
}

bin_trait!(Add, add, |_v| 1., |v| v);
bin_trait!(Sub, sub, |_v| 1., |v| -v);
bin_trait!(Mul, mul, |v| v, |_v| 0.);
bin_trait!(Div, div, |v| 1. / v, |_v| 0.);

impl std::ops::Add<Tensor> for f64 {
    type Output = Result<Tensor>;

    fn add(self, rhs: Tensor) -> Self::Output {
        rhs + self
    }
}

impl std::ops::Add<&Tensor> for f64 {
    type Output = Result<Tensor>;

    fn add(self, rhs: &Tensor) -> Self::Output {
        rhs + self
    }
}

impl std::ops::Mul<Tensor> for f64 {
    type Output = Result<Tensor>;

    fn mul(self, rhs: Tensor) -> Self::Output {
        rhs * self
    }
}

impl std::ops::Mul<&Tensor> for f64 {
    type Output = Result<Tensor>;

    fn mul(self, rhs: &Tensor) -> Self::Output {
        rhs * self
    }
}

impl std::ops::Sub<Tensor> for f64 {
    type Output = Result<Tensor>;

    fn sub(self, rhs: Tensor) -> Self::Output {
        self - &rhs
    }
}

impl std::ops::Sub<&Tensor> for f64 {
    type Output = Result<Tensor>;

    fn sub(self, rhs: &Tensor) -> Self::Output {
        if rhs.dtype().is_int() {
            return Tensor::sub(&rhs.integer_scalar(self, "sub")?, rhs);
        }
        rhs.affine(-1., self)
    }
}

impl std::ops::Div<Tensor> for f64 {
    type Output = Result<Tensor>;

    fn div(self, rhs: Tensor) -> Self::Output {
        self / &rhs
    }
}

impl std::ops::Div<&Tensor> for f64 {
    type Output = Result<Tensor>;

    fn div(self, rhs: &Tensor) -> Self::Output {
        if rhs.dtype().is_int() {
            return Tensor::div(&rhs.integer_scalar(self, "div")?, rhs);
        }
        rhs.recip()?.affine(self, 0.0)
    }
}
