//! CUDA and meta devices, device storage, and tensor-library backend primitives.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use platform::{CaptureStatus, DevicePtr, Lease, Stream};
use tensor::backend::{BackendDevice, BackendStorage, Recording};
use tensor::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use tensor::nditer::MAX_DIMS;
use tensor::op::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use tensor::scalar::Scalar;
use tensor::{CpuStorage, DType, Device, DeviceLocation, Layout, Shape, Storage, Tensor};

use crate::arange::Arange;
use crate::base::{ALIGNMENT, Allocation};
use crate::cast::Cast;
use crate::context::{self, CudaRecording, MetaRecording};
use crate::conv::Conv;
use crate::copy_strided::CopyStrided;
use crate::elementwise::{
    BinaryArgs, ElementwiseBinary, ElementwiseUnary, ElementwiseWhere, UnaryArgs, WhereArgs,
};
use crate::fill::Fill;
use crate::gemm::{Gemm, WeightOrder};
use crate::index::Index;
use crate::reduce::Reduce;
use crate::{Error, Op, Operand, Result, call, cast, conv, copy_strided, gemm, index, reduce};
use hlse::primitives::{Binary, Indexing, Reduction, Unary};

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

/// The CUDA device of GPU `ordinal`.
pub fn cuda(ordinal: usize) -> Device {
    Device::Backend(Arc::new(OpsDevice::cuda(ordinal)))
}

/// The meta device: the device of tensors with a shape, an element type and no data.
pub fn meta() -> Device {
    Device::Backend(Arc::new(OpsDevice::meta()))
}

/// The GPU `device` names: `Some` for a CUDA device and `None` for the meta device.
///
/// # Errors
///
/// [`Error::ForeignTensor`], naming `operation`, for the CPU and for a device of another
/// backend.
pub(crate) fn gpu(device: &Device, operation: &'static str) -> Result<Option<usize>> {
    if let Device::Backend(backend) = device
        && let Some(ops_device) = backend.as_any().downcast_ref::<OpsDevice>()
    {
        return Ok(ops_device.gpu);
    }

    Err(Error::ForeignTensor {
        operation,
        location: device.location(),
    })
}

/// A device of this backend: either GPU `Some(ordinal)` or the meta device (`None`).
#[derive(Debug)]
pub(crate) struct OpsDevice {
    /// The GPU's index among the host's CUDA devices, or `None` for the meta device.
    gpu: Option<usize>,
}

impl OpsDevice {
    pub(crate) const fn cuda(ordinal: usize) -> Self {
        Self { gpu: Some(ordinal) }
    }

    pub(crate) const fn meta() -> Self {
        Self { gpu: None }
    }

    pub(crate) const fn new(gpu: Option<usize>) -> Self {
        Self { gpu }
    }
}

impl BackendDevice for OpsDevice {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn location(&self) -> DeviceLocation {
        match self.gpu {
            Some(ordinal) => DeviceLocation::Backend {
                kind: "cuda",
                ordinal,
            },
            None => DeviceLocation::Backend {
                kind: "meta",
                ordinal: 0,
            },
        }
    }

    fn same_device(&self, other: &dyn BackendDevice) -> bool {
        let Some(other) = other.as_any().downcast_ref::<Self>() else {
            return false;
        };
        match (self.gpu, other.gpu) {
            (Some(lhs), Some(rhs)) => lhs == rhs,
            _ => true,
        }
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> tensor::Result<Box<dyn BackendStorage>> {
        let storage = CudaStorage::of_elements(shape.elem_count(), dtype, self.gpu)?;
        storage.fill(&Layout::contiguous(shape.clone()), 0)?;
        Ok(Box::new(storage))
    }

    unsafe fn alloc_uninit(
        &self,
        shape: &Shape,
        dtype: DType,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        let storage = CudaStorage::of_elements(shape.elem_count(), dtype, self.gpu)?;
        Ok(Box::new(storage))
    }

    fn storage_from_cpu_storage(
        &self,
        storage: &CpuStorage,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        Ok(Box::new(from_host(storage, self.gpu)?))
    }

    fn synchronize(&self) -> tensor::Result<()> {
        Ok(synchronize()?)
    }

    fn capture(
        &self,
        forward: &mut dyn FnMut() -> tensor::Result<()>,
    ) -> tensor::Result<Box<dyn Recording>> {
        match self.gpu {
            Some(_) => Ok(Box::new(CudaRecording::capture(forward)?)),
            None => {
                forward()?;
                Ok(Box::new(MetaRecording))
            }
        }
    }

    fn replay(&self, recording: &dyn Recording) -> tensor::Result<()> {
        match self.gpu {
            Some(_) => {
                let recording =
                    recording
                        .as_any()
                        .downcast_ref::<CudaRecording>()
                        .ok_or(Error::Break(
                            "a CUDA device replays a recording another device made".into(),
                        ))?;
                let context = context::current("a replay")?;
                let stream = context
                    .stream()
                    .ok_or(Error::Break("a meta context replays no CUDA graph".into()))?;
                Ok(recording.launch(stream)?)
            }
            None => {
                if recording.as_any().is::<MetaRecording>() {
                    return Ok(());
                }
                Err(
                    Error::Break("the meta device replays a recording another device made".into())
                        .into(),
                )
            }
        }
    }
}

/// The host-to-device copy: a storage of the thread's context with the elements of `storage`.
///
/// The block comes from the context's allocator at addresses no tensor of this forward had, so
/// an input copy issued before a replay is not overwritten by the replay's earlier kernels; the
/// bytes are written into the context's
/// input buffer and copied, recorded as an input copy or only counted, as the context is
/// ([`input::copy_to_device`]).
///
/// # Errors
///
/// As [`CudaStorage::allocate`] and [`input::copy_to_device`].
fn from_host(storage: &CpuStorage, asked: Option<usize>) -> Result<CudaStorage> {
    let bytes = host_bytes(storage);
    let device = CudaStorage::allocate_unused(bytes.len() as u64, storage.dtype(), asked)?;

    // The block was just allocated for exactly these bytes; the copy reaches it through the
    // block's lease.
    context::copy_to_device(device.address(), device.lease(), bytes)?;
    Ok(device)
}

/// The elements of a host storage as the bytes the device holds them in.
fn host_bytes(storage: &CpuStorage) -> &[u8] {
    /// The memory of `values`. Every element type of a host storage is plain data without
    /// padding, so each of its bytes is initialized.
    fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
        // SAFETY: the slice's memory is `size_of_val(values)` initialized bytes, borrowed for
        // the slice's lifetime.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
    }

    match storage {
        CpuStorage::U8(values) => bytes_of(values),
        CpuStorage::U32(values) => bytes_of(values),
        CpuStorage::I16(values) => bytes_of(values),
        CpuStorage::I32(values) => bytes_of(values),
        CpuStorage::I64(values) => bytes_of(values),
        CpuStorage::BF16(values) => bytes_of(values),
        CpuStorage::F16(values) => bytes_of(values),
        CpuStorage::F32(values) => bytes_of(values),
        CpuStorage::F64(values) => bytes_of(values),
        CpuStorage::F8E4M3(values) => bytes_of(values),
        // F4, I8 and E8M0 are held on the host as their bytes.
        CpuStorage::F4(values) | CpuStorage::I8(values) | CpuStorage::F8E8M0(values) => values,
    }
}

/// Waits for everything issued on the stream of the thread's context. A meta context issued
/// nothing.
fn synchronize() -> Result<()> {
    let context = context::current("a wait for the device")?;

    match context.stream() {
        Some(stream) => Ok(stream.synchronize()?),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Storage
// ---------------------------------------------------------------------------

/// The elements of a tensor on a GPU, or the extent of a tensor that has none.
#[derive(Debug)]
pub(crate) struct CudaStorage {
    /// The device address of the first byte. Nothing reads it for a meta storage.
    address: u64,
    /// The length in bytes.
    bytes: u64,
    dtype: DType,
    /// The GPU the bytes are on, or `None` for a meta storage, which has no data and reports the
    /// meta device.
    gpu: Option<usize>,
    /// What the bytes are: a block of the context's allocator, memory an owner lent by its
    /// lease, or none for a meta storage.
    backing: Backing,
}

/// What a [`CudaStorage`]'s bytes are.
#[derive(Clone, Debug)]
enum Backing {
    /// A block of the context's allocator, shared with every storage that reads the same bytes
    /// as another element type; it lies in the allocator's leased region.
    Allocated(Arc<Allocation>),
    /// Memory an owner lent: a weight, a published constant, a lent operand, a graph's inputs.
    /// This type frees none of it; the lease keeps it mapped.
    Leased(Lease),
    /// No bytes: a meta storage, whose address is only stated.
    Meta,
}

impl CudaStorage {
    /// A storage of `bytes` bytes of `dtype` from the allocator of the context installed on this
    /// thread: on the context's GPU, or meta under a meta context.
    ///
    /// `asked` is the GPU of the device the caller named, when it named a CUDA device. A meta
    /// context gives a meta storage whatever was named.
    ///
    /// # Errors
    ///
    /// [`Error::NoContext`]; [`Error::WrongDevice`] when a launching context computes on another
    /// GPU than `asked`; [`Error::OutOfMemory`].
    pub(crate) fn allocate(bytes: u64, dtype: DType, asked: Option<usize>) -> Result<Self> {
        Self::from_context(bytes, dtype, asked, false)
    }

    /// As [`CudaStorage::allocate`], at addresses no storage of this forward had
    /// ([`Allocator::allocate_unused`]): the destination of a host-to-device copy.
    pub(crate) fn allocate_unused(bytes: u64, dtype: DType, asked: Option<usize>) -> Result<Self> {
        Self::from_context(bytes, dtype, asked, true)
    }

    /// A storage allocated from the thread's context.
    fn from_context(bytes: u64, dtype: DType, asked: Option<usize>, unused: bool) -> Result<Self> {
        let context = context::current("an allocation")?;
        let gpu = context.ordinal();

        if let (Some(asked), Some(context)) = (asked, gpu)
            && asked != context
        {
            return Err(Error::WrongDevice { asked, context });
        }

        let block = if unused {
            context.allocate_unused(bytes)?
        } else {
            context.allocate(bytes)?
        };
        let address = block.address();

        Ok(Self {
            address,
            bytes,
            dtype,
            gpu,
            backing: Backing::Allocated(Arc::new(block)),
        })
    }

    /// A storage of `elements` elements of `dtype` from the thread's context
    /// ([`CudaStorage::allocate`]).
    pub(crate) fn of_elements(elements: usize, dtype: DType, asked: Option<usize>) -> Result<Self> {
        let bytes = byte_length(dtype, elements as u64)?;
        Self::allocate(bytes, dtype, asked)
    }

    /// A storage over `elements` elements of `dtype` at the start of `lease`'s range on GPU
    /// `gpu`, which this type never frees.
    ///
    /// # Errors
    ///
    /// [`Error::TooLarge`]; [`Error::Shape`] when the elements do not lie inside the range.
    fn leased(lease: &Lease, elements: usize, dtype: DType, gpu: usize) -> Result<Self> {
        let bytes = byte_length(dtype, elements as u64)?;
        if !lease.covers(lease.address(), bytes) {
            return Err(Error::Shape(format!(
                "{elements} {} elements take {bytes} bytes, past the {} their lease lends",
                crate::abi::name(dtype),
                lease.bytes()
            )));
        }
        Ok(Self {
            address: lease.address(),
            bytes,
            dtype,
            gpu: Some(gpu),
            backing: Backing::Leased(lease.clone()),
        })
    }

    /// A meta storage of `elements` elements of `dtype` stated at `address`.
    pub(crate) fn meta_at(address: u64, elements: usize, dtype: DType) -> Result<Self> {
        Ok(Self {
            address,
            bytes: byte_length(dtype, elements as u64)?,
            dtype,
            gpu: None,
            backing: Backing::Meta,
        })
    }

    /// The lease of the memory the storage lies in: its allocator's region or its owner's;
    /// `None` for a meta storage and a block of an allocator that backs no memory.
    pub(crate) fn lease(&self) -> Option<&Lease> {
        match &self.backing {
            Backing::Allocated(block) => block.lease(),
            Backing::Leased(lease) => Some(lease),
            Backing::Meta => None,
        }
    }

    /// The storage of a backend tensor as this backend's storage.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignTensor`] for the storage of another backend.
    pub(crate) fn of(storage: &dyn BackendStorage) -> Result<&Self> {
        storage
            .as_any()
            .downcast_ref::<Self>()
            .ok_or_else(|| Error::ForeignTensor {
                operation: "a tensor operation",
                location: storage.device().location(),
            })
    }

    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    /// A storage over the same bytes whose elements are read as `dtype`, an element type of
    /// whole bytes: no kernel is launched and nothing is copied, so what is written through
    /// either storage is read through the other. The result shares the allocation's block, so
    /// the bytes stay allocated while either storage lives; the bytes past its last whole
    /// element are none of its elements. A meta storage gives a meta storage.
    ///
    /// # Errors
    ///
    /// [`Error::ElementType`] when `dtype` or the storage's element type is narrower than a
    /// byte: its bytes hold no whole number of elements. The packed bytes of an NVFP4 tensor are
    /// stated as a `U8` tensor by whoever owns them ([`retained`], [`external`]).
    pub(crate) fn reinterpreted(&self, dtype: DType) -> Result<Self> {
        if self.dtype.size_in_bytes().is_none() || dtype.size_in_bytes().is_none() {
            return Err(Error::ElementType {
                operation: "a view of a tensor as another element type",
                dtype,
                reason: "one of the two element types is narrower than a byte",
            });
        }

        Ok(Self {
            address: self.address,
            bytes: self.bytes,
            dtype,
            gpu: self.gpu,
            backing: self.backing.clone(),
        })
    }

    /// The device address of the first byte.
    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    /// The device the storage reports: the CUDA device of its GPU, or the meta device.
    pub(crate) fn device(&self) -> Arc<dyn BackendDevice> {
        Arc::new(OpsDevice::new(self.gpu))
    }

    /// The length in bytes.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The whole elements the storage holds.
    pub(crate) fn elements(&self) -> usize {
        let elements = match self.dtype.size_in_bytes() {
            // A packed F4 element, the one element narrower than a byte: two share a byte.
            None => self.bytes * 2,
            Some(size) => self.bytes / size as u64,
        };

        // The byte length came from an element count that was a `usize`.
        elements as usize
    }

    /// The kernel argument of the elements `layout` views in this storage: the address of the
    /// first one, the element type, and the layout's dimensions and strides, in elements.
    ///
    /// # Errors
    ///
    /// [`Error::Rank`] for more than [`MAX_DIMS`] axes; [`Error::ElementType`] for a view into a
    /// packed tensor that starts inside a byte; [`Error::MetaOperand`] for a meta storage while
    /// a context that launches is installed.
    pub(crate) fn operand(&self, layout: &Layout) -> Result<Operand> {
        let rank = layout.dims().len();
        if rank > MAX_DIMS {
            return Err(Error::Rank {
                rank,
                limit: MAX_DIMS,
            });
        }

        // A kernel would read an address nothing backs. Which context is installed says whether
        // one is about to: under a meta context every operand may be meta, and with no context
        // nothing launches.
        if self.gpu.is_none() && context::installed().is_some_and(|context| !context.is_meta()) {
            return Err(Error::MetaOperand);
        }

        let offset = layout.start_offset() as u64;
        let address = match self.dtype.size_in_bytes() {
            None if offset == 0 => self.address,
            None => {
                return Err(Error::ElementType {
                    operation: "a kernel operand",
                    dtype: self.dtype,
                    reason: "a view into a packed tensor starts inside a byte",
                });
            }
            Some(size) => self.address + offset * size as u64,
        };

        // A device operand carries its memory's lease, and a capture in progress holds it.
        let lease = self.lease().cloned();
        if let Some(lease) = &lease {
            crate::base::hold(lease);
        }
        let operand =
            Operand::with_layout(lease, DevicePtr::from_address(address), self.dtype, layout);
        // A kernel's operand is what its launch reads or writes, whether it reaches the launch
        // as an argument or inside a native call's structure: it folds into the fingerprint of
        // the call recorded (`crate::fingerprint`).
        context::fold_installed(|folder| {
            folder.word(10);
            folder.address(address);
            folder.text(crate::abi::name(self.dtype));
            for (dim, stride) in operand.dims().iter().zip(operand.strides()) {
                folder.word(*dim as u64);
                folder.word(*stride as u64);
            }
        });
        Ok(operand)
    }

    /// The device-to-host read: every element of the storage, at the same positions.
    ///
    /// The copy is issued on the stream of the thread's context after everything the stream
    /// holds, and this waits for it.
    ///
    /// # Errors
    ///
    /// [`Error::MetaRead`] for a meta storage and under a meta context; [`Error::NoContext`];
    /// [`Error::CapturedRead`] while the stream is being captured; [`Error::Platform`] when the
    /// stream cannot be queried, copied on or waited for.
    pub(crate) fn read(&self) -> Result<CpuStorage> {
        if self.gpu.is_none() {
            return Err(Error::MetaRead);
        }

        let context = context::current("a device-to-host read")?;
        let Some(stream) = context.stream() else {
            return Err(Error::MetaRead);
        };
        if stream.capture_status()? != CaptureStatus::None {
            return Err(Error::CapturedRead);
        }

        // SAFETY: every element type below is plain data of which any bit pattern is a value.
        let storage = unsafe {
            match self.dtype {
                DType::U8 => CpuStorage::U8(self.read_as(stream)?),
                DType::U32 => CpuStorage::U32(self.read_as(stream)?),
                DType::I16 => CpuStorage::I16(self.read_as(stream)?),
                DType::I32 => CpuStorage::I32(self.read_as(stream)?),
                DType::I64 => CpuStorage::I64(self.read_as(stream)?),
                DType::BF16 => CpuStorage::BF16(self.read_as(stream)?),
                DType::F16 => CpuStorage::F16(self.read_as(stream)?),
                DType::F32 => CpuStorage::F32(self.read_as(stream)?),
                DType::F64 => CpuStorage::F64(self.read_as(stream)?),
                DType::F8E4M3 => CpuStorage::F8E4M3(self.read_as(stream)?),
                // The packed types are held on the host as their bytes.
                DType::F4 => CpuStorage::F4(self.read_as(stream)?),
                DType::I8 => CpuStorage::I8(self.read_as(stream)?),
                DType::F8E8M0 => CpuStorage::F8E8M0(self.read_as(stream)?),
                dtype => {
                    return Err(Error::ElementType {
                        operation: "a device-to-host read",
                        dtype,
                        reason: "the host storage of the element type is unknown to this backend",
                    });
                }
            }
        };
        Ok(storage)
    }

    /// The storage's bytes as a vector of `T`, copied on `stream` and waited for.
    ///
    /// # Safety
    ///
    /// Any bit pattern is a value of `T`.
    unsafe fn read_as<T: Copy>(&self, stream: &Stream) -> Result<Vec<T>> {
        let count = self.bytes as usize / size_of::<T>();
        let source = self
            .lease()
            .ok_or(Error::Unleased {
                address: self.address,
            })?
            .narrow(self.address, (count * size_of::<T>()) as u64)?;

        let mut values = Vec::<T>::with_capacity(count);
        // SAFETY: the buffer holds `count` elements of `T`; zeroing them first makes each a value
        // of `T` (any bit pattern is one, as the caller states) and its bytes initialized.
        unsafe {
            std::ptr::write_bytes(values.as_mut_ptr(), 0, count);
            values.set_len(count);
        }
        // SAFETY: the vector's elements are `count * size_of::<T>()` initialized bytes, borrowed
        // mutably for the copy, which completes before `copy_to_host` returns.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), size_of_val(&*values))
        };
        platform::copy_to_host(bytes, &source, stream)?;
        Ok(values)
    }
}

/// The bytes `elements` elements of `dtype` occupy ([`DType::storage_bytes`]): two NVFP4
/// elements share a byte, the last byte of an odd count half used.
///
/// # Errors
///
/// [`Error::TooLarge`] for more bytes than the address space holds.
fn byte_length(dtype: DType, elements: u64) -> Result<u64> {
    usize::try_from(elements)
        .ok()
        .and_then(|elements| dtype.storage_bytes(elements))
        .map(|bytes| bytes as u64)
        .ok_or(Error::TooLarge { elements, dtype })
}

/// A new tensor of `shape` elements of `dtype` from the context installed on this thread: a
/// block of its allocator, on the context's GPU, and a meta tensor under a meta context.
///
/// The elements are unspecified until something writes them: a fused operator allocates its
/// output with this and launches the kernel that fills it.
///
/// # Errors
///
/// [`Error::NoContext`]; [`Error::OutOfMemory`]; [`Error::TooLarge`].
pub fn empty(shape: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
    let shape = shape.into();
    let elems = shape.elem_count();
    crate::context::note_written(dtype, &[elems.max(1)], &[1]);
    let storage = CudaStorage::of_elements(elems, dtype, None)?;

    Ok(Tensor::from_storage(
        Storage::Backend(Box::new(storage)),
        shape,
    ))
}

/// A tensor over device memory an owner lends: KV pages, state buffers, latents, a graph's
/// inputs, of `shape` elements of `dtype` at the start of `lease`'s range on `device`. The tensor
/// holds the lease, so the memory stays mapped while it, any operand made from it, or any graph
/// captured over it exists; dropping it frees nothing.
///
/// # Errors
///
/// [`Error::ForeignTensor`] when `device` is not a device of this backend;
/// [`Error::Unsupported`] for the meta device, whose tensors [`meta_at`] states;
/// [`Error::TooLarge`]; [`Error::Shape`] when the elements do not lie inside the range.
///
/// # Safety
///
/// Nothing but the kernels launched on the tensor writes its elements while a kernel launched on
/// it may read them, until the stream work issued on it, the replays of a graph captured over it
/// included, has completed.
pub unsafe fn external(
    lease: &Lease,
    shape: impl Into<Shape>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    over(lease, shape.into(), dtype, device)
}

/// The tensor of `shape` elements of `dtype` at `strides` elements apart from the start of
/// `lease`'s range: a view of lent memory whose elements are not contiguous, such as one field of
/// every page of a device arena, whose pages lie at the stride of their alignment.
///
/// # Errors
///
/// As [`external`], and for `strides` of another rank than `shape`.
///
/// # Safety
///
/// As [`external`], for every element the strides address.
pub unsafe fn external_strided(
    lease: &Lease,
    shape: impl Into<Shape>,
    strides: &[usize],
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let shape = shape.into();
    let span = strided_span(&shape, strides)?;
    let gpu = launching(device, "a strided tensor over lent memory")?;
    let storage = CudaStorage::leased(lease, span, dtype, gpu)?;

    Ok(Tensor::from_layout(
        Storage::Backend(Box::new(storage)),
        Layout::new(shape, strides.to_vec(), 0),
    ))
}

/// The tensor `operand` views, over the memory its lease lends: what the base lends a package's
/// kernel for an operand of a call it computes ([`crate::Packages`]), with the operand's extents
/// and strides, so a kernel reads a broadcast, a slice or a permutation as the view it is.
///
/// `device` is the device of the context the call computes under; over the meta device the
/// tensor is a meta tensor at the operand's address, which a profile run's kernel folds into its
/// launch's fingerprint as the GPU's does.
///
/// # Errors
///
/// As [`external`]; [`Error::Unleased`] for an operand of no lease over a GPU.
///
/// # Safety
///
/// As [`external`], for every element the operand's layout addresses.
pub unsafe fn lent(operand: &Operand, device: &Device) -> Result<Tensor> {
    let layout = operand.layout();
    let span = strided_span(layout.shape(), layout.stride())?;
    let storage = match gpu(device, "a tensor over a lent operand")? {
        None => CudaStorage::meta_at(operand.ptr().address(), span, operand.dtype)?,
        Some(gpu) => {
            let lease = operand.lease().ok_or(Error::Unleased {
                address: operand.ptr().address(),
            })?;
            let bytes = byte_length(operand.dtype, span as u64)?;
            CudaStorage::leased(
                &lease.narrow(operand.ptr().address(), bytes)?,
                span,
                operand.dtype,
                gpu,
            )?
        }
    };

    Ok(Tensor::from_layout(
        Storage::Backend(Box::new(storage)),
        Layout::new(layout.shape().clone(), layout.stride().to_vec(), 0),
    ))
}

/// A tensor over retained storage: a weight or a published constant, which its owner keeps
/// mapped and no allocator takes back, of `shape` elements of `dtype` at the start of `lease`'s
/// range. The tensor holds the lease.
///
/// A tensor of a device is made over a lease, never over a bare address, so no tensor reaches a
/// kernel, a copy or a capture without the memory it views being kept:
///
/// ```compile_fail
/// let weight = ops::retained(0x1000_u64, 4_usize, tensor::DType::U8, &ops::cuda(0));
/// ```
///
/// # Errors
///
/// As [`external`].
pub fn retained(
    lease: &Lease,
    shape: impl Into<Shape>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    over(lease, shape.into(), dtype, device)
}

/// A tensor of no elements of `dtype` on `device` at address zero, which reads and writes no
/// memory and so holds no lease: what names an argument no kernel dereferences, as
/// [`Operand::unread`] does for a call.
///
/// # Errors
///
/// [`Error::ForeignTensor`] when `device` is not a device of this backend.
pub fn unread(dtype: DType, device: &Device) -> Result<Tensor> {
    let storage = CudaStorage {
        address: 0,
        bytes: 0,
        dtype,
        gpu: gpu(device, "a tensor of no elements")?,
        backing: Backing::Meta,
    };
    Ok(Tensor::from_storage(
        Storage::Backend(Box::new(storage)),
        Shape::from(0usize),
    ))
}

/// A meta tensor of `shape` elements of `dtype` stated at `address`: an input or a weight of a
/// profile run, which has a shape, an element type and an address its launches fold
/// (`crate::fingerprint`), and no bytes.
///
/// # Errors
///
/// [`Error::TooLarge`].
pub fn meta_at(address: u64, shape: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
    let shape = shape.into();
    let storage = CudaStorage::meta_at(address, shape.elem_count(), dtype)?;
    Ok(Tensor::from_storage(
        Storage::Backend(Box::new(storage)),
        shape,
    ))
}

/// As [`meta_at`], `strides` elements apart along each axis: the meta view of a strided view
/// of lent memory ([`external_strided`]).
///
/// # Errors
///
/// [`Error::TooLarge`]; [`Error::Shape`] for `strides` of another rank than `shape`.
pub fn meta_strided_at(
    address: u64,
    shape: impl Into<Shape>,
    strides: &[usize],
    dtype: DType,
) -> Result<Tensor> {
    let shape = shape.into();
    let span = strided_span(&shape, strides)?;
    let storage = CudaStorage::meta_at(address, span, dtype)?;
    Ok(Tensor::from_layout(
        Storage::Backend(Box::new(storage)),
        Layout::new(shape, strides.to_vec(), 0),
    ))
}

/// The elements a view of `shape` at `strides` reaches: the last element's offset plus one.
///
/// # Errors
///
/// [`Error::Shape`] for `strides` of another rank than `shape`.
fn strided_span(shape: &Shape, strides: &[usize]) -> Result<usize> {
    if strides.len() != shape.rank() {
        return Err(Error::Shape(format!(
            "a view of {:?} elements at strides {strides:?}",
            shape.dims()
        )));
    }
    Ok(shape
        .dims()
        .iter()
        .zip(strides)
        .map(|(&extent, &stride)| extent.saturating_sub(1) * stride)
        .sum::<usize>()
        + usize::from(shape.elem_count() > 0))
}

/// The GPU of `device`, which a tensor over lent memory is on.
///
/// # Errors
///
/// As [`gpu`]; [`Error::Unsupported`] for the meta device, whose tensors have no memory to lend.
fn launching(device: &Device, operation: &'static str) -> Result<usize> {
    gpu(device, operation)?.ok_or_else(|| Error::Unsupported {
        operation,
        reason: "the meta device holds no memory; a meta tensor is stated at an address \
                 (`meta_at`)"
            .to_owned(),
    })
}

/// The tensor of `shape` elements of `dtype` at the start of `lease`'s range on `device`.
fn over(lease: &Lease, shape: Shape, dtype: DType, device: &Device) -> Result<Tensor> {
    let gpu = launching(device, "a tensor over lent memory")?;
    let storage = CudaStorage::leased(lease, shape.elem_count(), dtype, gpu)?;

    Ok(Tensor::from_storage(
        Storage::Backend(Box::new(storage)),
        shape,
    ))
}

/// The first address [`meta_tensor`] states a tensor at: far above any region an execution
/// context allocates in, so a meta weight and an activation of one profile run never share an
/// address, and far from zero, so no argument check takes one for a null pointer.
const META_BASE: u64 = 1 << 48;

/// The next address [`meta_tensor`] states a tensor at. Every meta tensor of the process draws
/// from this one cursor, so two of them never share an address.
static META_CURSOR: AtomicU64 = AtomicU64::new(META_BASE);

/// A meta tensor of `shape` elements of `dtype` at an address no other meta tensor of the
/// process takes: an input or a weight of a profile run, which has a shape and an element type
/// and no bytes, and takes no block of a context's allocator.
///
/// Each tensor takes its bytes rounded up to whole [`ALIGNMENT`] blocks, at least one, so the
/// distance between two meta tensors is a multiple of the alignment a device allocation has.
///
/// # Errors
///
/// When `shape` elements of `dtype` overflow the address space, or the meta address range is
/// exhausted.
pub fn meta_tensor(shape: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
    let shape = shape.into();
    let span = dtype
        .storage_bytes(shape.elem_count())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .and_then(|bytes| bytes.max(1).checked_next_multiple_of(ALIGNMENT))
        .ok_or_else(|| {
            Error::Shape(format!(
                "a meta tensor of {:?} {} elements overflows the address space",
                shape.dims(),
                crate::abi::name(dtype)
            ))
        })?;

    let address = META_CURSOR.fetch_add(span, Ordering::Relaxed);
    if address.checked_add(span).is_none() {
        return Err(Error::Shape(
            "the meta device's address range is exhausted".to_owned(),
        ));
    }
    meta_at(address, shape, dtype)
}

/// The kernel argument of `tensor`: the address of its first element, its element type, and
/// its dimensions and strides in elements, as the tensor's layout views its storage.
///
/// The operand borrows the tensor's memory: the caller keeps the tensor alive until the launch
/// that takes the operand has been issued.
///
/// # Errors
///
/// [`Error::ForeignTensor`] for a CPU tensor and for a tensor of another backend;
/// [`Error::Rank`] for more than [`MAX_DIMS`] axes; [`Error::ElementType`] for a view into a
/// packed tensor that starts inside a byte; [`Error::MetaOperand`] for a meta tensor while a
/// context that launches is installed.
pub fn operand(tensor: &Tensor) -> Result<Operand> {
    let (storage, layout) = tensor.storage_and_layout();

    match &*storage {
        Storage::Backend(storage) => CudaStorage::of(storage.as_ref())?.operand(layout),
        Storage::Cpu(_) => Err(Error::ForeignTensor {
            operation: "a kernel operand",
            location: tensor.device().location(),
        }),
    }
}

// ---------------------------------------------------------------------------
// Tensor-library primitives
// ---------------------------------------------------------------------------

/// The operators only the primitives launch: the generic elementwise, conversion, copy, fill,
/// position, gather and reduction operators of the module's table. A product and a convolution are
/// primitives too, and their operators (`gemm`, the convolutions) are also the fused operators a
/// layer launches itself.
pub const GENERIC_OPERATORS: [&str; 9] = [
    Arange::NAME,
    Cast::NAME,
    CopyStrided::NAME,
    ElementwiseBinary::NAME,
    ElementwiseUnary::NAME,
    ElementwiseWhere::NAME,
    Fill::NAME,
    Index::NAME,
    Reduce::NAME,
];

/// A new contiguous storage of `shape` elements of `dtype` from the thread's context, with its
/// kernel argument.
fn output(shape: &Shape, dtype: DType) -> Result<(CudaStorage, Operand)> {
    let storage = CudaStorage::of_elements(shape.elem_count(), dtype, None)?;
    let operand = storage.operand(&Layout::contiguous(shape.clone()))?;

    Ok((storage, operand))
}

/// Launches `copy_strided` of `source` into `destination`, which have one shape and at least
/// one element.
fn copy(source: Operand, destination: Operand) -> Result<()> {
    let args = copy_strided::Args {
        source,
        destination,
    };

    call::<CopyStrided>(args)
}

impl CudaStorage {
    /// Stores the element whose bits are `bits` at every position `layout` views in `self`.
    pub(crate) fn fill(&self, layout: &Layout, bits: u64) -> Result<()> {
        let destination = self.operand(layout)?;
        if destination.numel() == 0 {
            return Ok(());
        }

        let args = crate::fill::Args { destination, bits };
        call::<Fill>(args)
    }
}

/// The refusal of `operation`, for which this backend's kernels lack `reason`.
fn unsupported(operation: &'static str, reason: impl Into<String>) -> Error {
    Error::Unsupported {
        operation,
        reason: reason.into(),
    }
}

/// A convolution parameter as the 32-bit value a convolution descriptor carries.
fn word(value: usize, operation: &'static str) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        unsupported(
            operation,
            format!("{value} exceeds a convolution's 32-bit parameters"),
        )
    })
}

/// The element as the bits `fill` stores: the element's own encoding in the low bytes.
fn scalar_bits(value: Scalar) -> u64 {
    match value {
        Scalar::U8(value) => u64::from(value),
        Scalar::U32(value) => u64::from(value),
        // A signed integer travels as its two's complement at the element's width.
        Scalar::I16(value) => u64::from(value as u16),
        Scalar::I32(value) => u64::from(value as u32),
        Scalar::I64(value) => value as u64,
        Scalar::BF16(value) => u64::from(value.to_bits()),
        Scalar::F16(value) => u64::from(value.to_bits()),
        Scalar::F32(value) => u64::from(value.to_bits()),
        Scalar::F64(value) => value.to_bits(),
        Scalar::F8E4M3(value) => u64::from(value.to_bits()),
    }
}

/// The stride between consecutive rows of `layout` read as a matrix whose rows are its last
/// axis, when it is one: the last axis is contiguous, the axes before it step as one row axis,
/// and a row does not overlap the next.
///
/// That is the form `gemm` reads a matrix in: a row count, a row length and a row stride, which
/// its library takes as a leading dimension no shorter than a row.
fn row_stride(layout: &Layout) -> Option<usize> {
    let (dims, strides) = (layout.dims(), layout.stride());
    let (&columns, leading) = dims.split_last()?;

    if columns != 1 && strides[leading.len()] != 1 {
        return None;
    }

    // The leading axes folded from the innermost outward: `rows` of them `stride` apart so far.
    let mut rows = 1;
    let mut stride = columns;
    for (&extent, &step) in leading.iter().zip(&strides[..leading.len()]).rev() {
        if extent == 1 {
            continue;
        }
        if rows == 1 {
            stride = step;
        } else if step != rows * stride {
            return None;
        }
        rows *= extent;
    }

    (rows == 1 || stride >= columns).then_some(stride)
}

/// The matrix of `rows` rows of `columns` elements that `layout` views in `storage`, as `gemm`
/// reads one, or `None` when its rows are not evenly spaced contiguous runs ([`row_stride`]).
fn matrix(
    storage: &CudaStorage,
    layout: &Layout,
    rows: usize,
    columns: usize,
) -> Result<Option<Operand>> {
    let Some(stride) = row_stride(layout) else {
        return Ok(None);
    };

    let rows = Layout::new(
        Shape::from_dims(&[rows, columns]),
        vec![stride, 1],
        layout.start_offset(),
    );
    storage.operand(&rows).map(Some)
}

impl CudaStorage {
    /// `function` of every element `layout` views, with the function's `scalars`.
    fn map(&self, function: Unary, scalars: [f64; 2], layout: &Layout) -> Result<Self> {
        let x = self.operand(layout)?;
        let (storage, out) = output(layout.shape(), self.dtype())?;

        if out.numel() > 0 {
            call::<ElementwiseUnary>(UnaryArgs {
                x,
                out,
                function,
                scalars,
            })?;
        }
        Ok(storage)
    }

    /// `function` of the elements of `self` and `rhs`, which their layouts view in one shape.
    fn zip(
        &self,
        function: Binary,
        rhs: &dyn BackendStorage,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        let lhs = self.operand(lhs_layout)?;
        let rhs = Self::of(rhs)?.operand(rhs_layout)?;
        let (storage, out) = output(
            lhs_layout.shape(),
            crate::elementwise::output(function, self.dtype()),
        )?;

        if out.numel() > 0 {
            call::<ElementwiseBinary>(BinaryArgs {
                lhs,
                rhs,
                out,
                function,
            })?;
        }
        Ok(storage)
    }

    /// The elements `layout` views, contiguous in a new storage: one `copy_strided`.
    fn packed(&self, layout: &Layout) -> Result<Self> {
        let source = self.operand(layout)?;
        let (storage, destination) = output(layout.shape(), self.dtype())?;

        if destination.numel() > 0 {
            copy(source, destination)?;
        }
        Ok(storage)
    }

    /// The elements `layout` views converted to `dtype`, contiguous in a new storage.
    fn converted(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        // A conversion between one type and itself moves elements, which is `copy_strided`'s.
        if dtype == self.dtype() {
            return self.packed(layout);
        }

        let x = self.operand(layout)?;
        let (storage, out) = output(layout.shape(), dtype)?;

        if out.numel() > 0 {
            call::<Cast>(cast::Args { x, out })?;
        }
        Ok(storage)
    }

    /// The elements `layout` views folded along `axes` by `function`.
    fn folded(&self, function: Reduction, layout: &Layout, axes: &[usize]) -> Result<Self> {
        let mut dims = layout.dims().to_vec();
        for &axis in axes {
            dims[axis] = 1;
        }

        let x = self.operand(layout)?;
        let (storage, out) = output(
            &Shape::from_dims(&dims),
            reduce::output(function, self.dtype()),
        )?;

        // A sum over an axis of no element still has outputs to write, which are zero.
        if out.numel() > 0 {
            call::<Reduce>(reduce::Args {
                x,
                out,
                axes,
                function,
            })?;
        }
        Ok(storage)
    }

    /// `self` read along `axis` at `indices`, whose kernel argument has the shape `dims` of the
    /// result.
    fn gathered(
        &self,
        layout: &Layout,
        indices: Operand,
        dims: &[usize],
        axis: usize,
    ) -> Result<Self> {
        let source = self.operand(layout)?;
        let (storage, destination) = output(&Shape::from_dims(dims), self.dtype())?;

        if destination.numel() > 0 {
            call::<Index>(index::Args {
                source,
                indices,
                destination,
                axis,
                function: Indexing::Gather,
            })?;
        }
        Ok(storage)
    }

    /// Stores or adds `source` at the positions `indices` name along `axis` of `destination`,
    /// which is contiguous.
    fn scatter(
        function: Indexing,
        source: Operand,
        indices: Operand,
        destination: Operand,
        axis: usize,
    ) -> Result<()> {
        if source.numel() == 0 {
            return Ok(());
        }

        call::<Index>(index::Args {
            source,
            indices,
            destination,
            axis,
            function,
        })
    }

    /// The kernel argument of the one-dimensional indices `layout` views in `self`, repeated
    /// off `axis` to the shape `dims`: one index per position along the axis, stated as every
    /// broadcast operand is, with a zero stride on the other axes.
    fn along(&self, layout: &Layout, dims: &[usize], axis: usize) -> Result<Operand> {
        let mut strides = vec![0; dims.len()];
        strides[axis] = layout.stride().first().copied().unwrap_or(0);

        self.operand(&Layout::new(
            Shape::from_dims(dims),
            strides,
            layout.start_offset(),
        ))
    }

    /// The batched matrix product: `b` products of an `m` by `k` matrix of `self` with a `k` by
    /// `n` matrix of `rhs`.
    ///
    /// `gemm` multiplies one matrix of rows by one weight matrix. Where every batch member
    /// multiplies the same right-hand matrix (a batch of one, and a right-hand side broadcast
    /// over the batch), the batch folds into the rows and the product is one launch; the
    /// right-hand matrix is read in place when its rows or its columns are contiguous runs (a
    /// transposed weight is read in the order it is stored), and through a contiguous copy
    /// otherwise. A batch of distinct right-hand matrices is one launch per member, over
    /// contiguous operands. An operand `gemm` cannot read in place costs one `copy_strided`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an element type `gemm` does not multiply.
    fn product(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        let dtype = self.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(unsupported(
                "matmul",
                format!("the gemm operator multiplies bf16, f16 and f32 matrices, not {dtype:?}"),
            ));
        }
        if u32::try_from(k).is_err() {
            return Err(unsupported(
                "matmul",
                format!("a contraction over {k} elements exceeds the gemm operator's length"),
            ));
        }

        let shape = Shape::from_dims(&[b * m, n]);
        let (storage, out) = output(&shape, dtype)?;
        if out.numel() == 0 {
            return Ok(storage);
        }
        if k == 0 {
            // A sum of no product.
            storage.fill(&Layout::contiguous(shape), 0)?;
            return Ok(storage);
        }

        // The product accumulates in FP32 and rounds once into the element type, as the CPU
        // backend's product of 16-bit floats does, which is what every product's key states.
        let multiply = |input: Operand, weight: Operand, out: Operand, order: WeightOrder| {
            crate::call::<Gemm>(gemm::Args {
                input,
                weight,
                bias: None,
                out,
                alpha: 1.0,
                order,
            })
        };

        let batch = rhs_layout.dims().len() - 2;
        let shared = rhs_layout.dims()[..batch]
            .iter()
            .zip(rhs_layout.stride())
            .all(|(&extent, &stride)| extent == 1 || stride == 0);

        if shared {
            // A copy lives until the launch that reads it has been issued.
            let lhs_copy;
            let input = match matrix(self, lhs_layout, b * m, k)? {
                Some(input) => input,
                None => {
                    lhs_copy = self.packed(lhs_layout)?;
                    lhs_copy.operand(&Layout::contiguous((b * m, k)))?
                }
            };

            // The one right-hand matrix: the last two axes at the first batch member.
            let strides = &rhs_layout.stride()[batch..];
            let stored = Layout::new(
                Shape::from_dims(&[k, n]),
                strides.to_vec(),
                rhs_layout.start_offset(),
            );
            let transposed = Layout::new(
                Shape::from_dims(&[n, k]),
                vec![strides[1], strides[0]],
                rhs_layout.start_offset(),
            );

            let rhs_copy;
            let (weight, order) = if let Some(weight) = matrix(rhs, &stored, k, n)? {
                (weight, WeightOrder::KxN)
            } else if let Some(weight) = matrix(rhs, &transposed, n, k)? {
                (weight, WeightOrder::NxK)
            } else {
                rhs_copy = rhs.packed(&stored)?;
                let weight = rhs_copy.operand(&Layout::contiguous((k, n)))?;
                (weight, WeightOrder::KxN)
            };

            multiply(input, weight, out, order)?;
            return Ok(storage);
        }

        // Distinct right-hand matrices: member `i` of each contiguous operand is one product.
        let (lhs_copy, rhs_copy);
        let (lhs, lhs_start) = if lhs_layout.is_contiguous() {
            (self, lhs_layout.start_offset())
        } else {
            lhs_copy = self.packed(lhs_layout)?;
            (&lhs_copy, 0)
        };
        let (rhs, rhs_start) = if rhs_layout.is_contiguous() {
            (rhs, rhs_layout.start_offset())
        } else {
            rhs_copy = rhs.packed(rhs_layout)?;
            (&rhs_copy, 0)
        };

        for member in 0..b {
            let member_of = |operand: &Self, start: usize, rows: usize, columns: usize| {
                let layout = Layout::contiguous_with_offset(
                    (rows, columns),
                    start + member * rows * columns,
                );
                operand.operand(&layout)
            };

            multiply(
                member_of(lhs, lhs_start, m, k)?,
                member_of(rhs, rhs_start, k, n)?,
                member_of(&storage, 0, m, n)?,
                WeightOrder::KxN,
            )?;
        }
        Ok(storage)
    }

    /// The convolution of the input `layout` views with the filter `kernel_layout` views in
    /// `kernel`, launched as the `conv` operator over packed operands.
    ///
    /// `dims` are the output's dimensions, `spatial` the operator's spatial rank and `window` the
    /// convolution's stride, padding and dilation per spatial axis; a spatial rank of three
    /// states a two-dimensional convolution as the three-dimensional one over a depth of one,
    /// and every operand then gains that axis. The tensor library splits a grouped convolution
    /// into convolutions of one group, and the precision of FP32 products is a model's
    /// numerical declaration, which a tensor operation does not carry: the call states one group
    /// and exact FP32 products.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`], naming `operation`, for an element type the convolution packages
    /// do not compute.
    fn convolved(
        &self,
        layout: &Layout,
        (kernel, kernel_layout): (&Self, &Layout),
        dims: &[usize],
        (spatial, transposed, window): (u32, bool, [[u32; 3]; 3]),
        operation: &'static str,
    ) -> Result<Self> {
        if !matches!(self.dtype(), DType::BF16 | DType::F32) {
            return Err(unsupported(
                operation,
                format!(
                    "the convolution operator computes bf16 and f32, not {:?}",
                    self.dtype()
                ),
            ));
        }

        // The operator's entry derives row-major strides for every operand.
        let (input_copy, kernel_copy);
        let (input, input_start) = if layout.is_contiguous() {
            (self, layout.start_offset())
        } else {
            input_copy = self.packed(layout)?;
            (&input_copy, 0)
        };
        let (kernel, kernel_start) = if kernel_layout.is_contiguous() {
            (kernel, kernel_layout.start_offset())
        } else {
            kernel_copy = kernel.packed(kernel_layout)?;
            (&kernel_copy, 0)
        };

        let storage = Self::of_elements(dims.iter().product(), self.dtype(), None)?;
        if dims.contains(&0) {
            return Ok(storage);
        }

        // `[n, c, h, w]` as `[n, c, 1, h, w]` for the three-dimensional operator.
        let view = |operand: &Self, dims: &[usize], start: usize| {
            let dims = match spatial {
                3 => vec![dims[0], dims[1], 1, dims[2], dims[3]],
                _ => dims.to_vec(),
            };
            operand.operand(&Layout::contiguous_with_offset(dims, start))
        };

        let [stride, padding, dilation] = window;
        crate::call::<Conv>(conv::Args {
            input: view(input, layout.dims(), input_start)?,
            weight: view(kernel, kernel_layout.dims(), kernel_start)?,
            bias: None,
            out: view(&storage, dims, 0)?,
            transposed,
            stride,
            padding,
            dilation,
            groups: 1,
            precision: conv::ProductPrecision::Exact,
        })?;

        Ok(storage)
    }
}

impl BackendStorage for CudaStorage {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn dtype(&self) -> DType {
        Self::dtype(self)
    }

    fn device(&self) -> Arc<dyn BackendDevice> {
        Self::device(self)
    }

    fn elements(&self) -> usize {
        Self::elements(self)
    }

    fn try_clone(&self, _layout: &Layout) -> tensor::Result<Box<dyn BackendStorage>> {
        // The copy keeps every element at its position, so it is the whole storage that moves.
        let whole = Layout::contiguous(self.elements());
        let source = self.operand(&whole)?;

        let clone = Self::allocate(self.bytes(), self.dtype(), None)?;
        let destination = clone.operand(&whole)?;
        if destination.numel() > 0 {
            copy(source, destination)?;
        }

        Ok(Box::new(clone))
    }

    fn to_cpu_storage(&self) -> tensor::Result<CpuStorage> {
        Ok(self.read()?)
    }

    fn affine(
        &self,
        layout: &Layout,
        mul: f64,
        add: f64,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        Ok(Box::new(self.map(Unary::Affine, [mul, add], layout)?))
    }

    fn powf(&self, layout: &Layout, exponent: f64) -> tensor::Result<Box<dyn BackendStorage>> {
        Ok(Box::new(self.map(Unary::Powf, [exponent, 0.0], layout)?))
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> tensor::Result<Box<dyn BackendStorage>> {
        Ok(Box::new(self.map(Unary::Elu, [alpha, 0.0], layout)?))
    }

    fn unary(&self, op: UnaryOp, layout: &Layout) -> tensor::Result<Box<dyn BackendStorage>> {
        let function = match op {
            UnaryOp::Exp => Unary::Exp,
            UnaryOp::Log => Unary::Log,
            UnaryOp::Sin => Unary::Sin,
            UnaryOp::Cos => Unary::Cos,
            UnaryOp::Abs => Unary::Abs,
            UnaryOp::Neg => Unary::Neg,
            UnaryOp::Recip => Unary::Recip,
            UnaryOp::Sqr => Unary::Sqr,
            UnaryOp::Sqrt => Unary::Sqrt,
            UnaryOp::Gelu => Unary::Gelu,
            UnaryOp::GeluErf => Unary::GeluErf,
            UnaryOp::Erf => Unary::Erf,
            UnaryOp::Relu => Unary::Relu,
            UnaryOp::Silu => Unary::Silu,
            UnaryOp::Sigmoid => Unary::Sigmoid,
            UnaryOp::Tanh => Unary::Tanh,
            UnaryOp::Floor => Unary::Floor,
            UnaryOp::Ceil => Unary::Ceil,
            UnaryOp::Round => Unary::Round,
            UnaryOp::Sign => Unary::Sign,
        };

        Ok(Box::new(self.map(function, [0.0; 2], layout)?))
    }

    fn binary(
        &self,
        op: BinaryOp,
        rhs: &dyn BackendStorage,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        let function = match op {
            BinaryOp::Add => Binary::Add,
            BinaryOp::Mul => Binary::Mul,
            BinaryOp::Sub => Binary::Sub,
            BinaryOp::Div => Binary::Div,
            BinaryOp::Maximum => Binary::Maximum,
            BinaryOp::Minimum => Binary::Minimum,
            BinaryOp::Remainder => Binary::Remainder,
            BinaryOp::BitwiseAnd => Binary::BitwiseAnd,
            BinaryOp::BitwiseOr => Binary::BitwiseOr,
            BinaryOp::BitwiseXor => Binary::BitwiseXor,
            BinaryOp::BitwiseLeftShift => Binary::BitwiseLeftShift,
            BinaryOp::BitwiseRightShift => Binary::BitwiseRightShift,
        };

        Ok(Box::new(self.zip(function, rhs, lhs_layout, rhs_layout)?))
    }

    fn cmp(
        &self,
        op: CmpOp,
        rhs: &dyn BackendStorage,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        let function = match op {
            CmpOp::Eq => Binary::Eq,
            CmpOp::Ne => Binary::Ne,
            CmpOp::Le => Binary::Le,
            CmpOp::Ge => Binary::Ge,
            CmpOp::Lt => Binary::Lt,
            CmpOp::Gt => Binary::Gt,
        };

        Ok(Box::new(self.zip(function, rhs, lhs_layout, rhs_layout)?))
    }

    fn where_cond(
        &self,
        layout: &Layout,
        on_true: &dyn BackendStorage,
        true_layout: &Layout,
        on_false: &dyn BackendStorage,
        false_layout: &Layout,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        let on_true = Self::of(on_true)?;
        let on_false = Self::of(on_false)?;

        let condition = self.operand(layout)?;
        let (on_true, dtype) = (on_true.operand(true_layout)?, on_true.dtype());
        let on_false = on_false.operand(false_layout)?;
        let (storage, out) = output(layout.shape(), dtype)?;

        if out.numel() > 0 {
            call::<ElementwiseWhere>(WhereArgs {
                condition,
                on_true,
                on_false,
                out,
            })?;
        }
        Ok(Box::new(storage))
    }

    fn reduce(
        &self,
        op: ReduceOp,
        layout: &Layout,
        dims: &[usize],
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        let function = match op {
            ReduceOp::Sum => Reduction::Sum,
            ReduceOp::Min => Reduction::Min,
            ReduceOp::Max => Reduction::Max,
            ReduceOp::ArgMin => Reduction::ArgMin,
            ReduceOp::ArgMax => Reduction::ArgMax,
        };

        Ok(Box::new(self.folded(function, layout, dims)?))
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> tensor::Result<Box<dyn BackendStorage>> {
        Ok(Box::new(self.converted(layout, dtype)?))
    }

    fn view(&self, dtype: DType) -> tensor::Result<Box<dyn BackendStorage>> {
        Ok(Box::new(self.reinterpreted(dtype)?))
    }

    fn matmul(
        &self,
        rhs: &dyn BackendStorage,
        bmnk: (usize, usize, usize, usize),
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        let rhs = Self::of(rhs)?;

        Ok(Box::new(self.product(rhs, bmnk, lhs_layout, rhs_layout)?))
    }

    fn index_select(
        &self,
        ids: &dyn BackendStorage,
        layout: &Layout,
        ids_layout: &Layout,
        dim: usize,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        let mut dims = layout.dims().to_vec();
        dims[dim] = ids_layout.shape().elem_count();

        let indices = Self::of(ids)?.along(ids_layout, &dims, dim)?;
        Ok(Box::new(self.gathered(layout, indices, &dims, dim)?))
    }

    fn gather(
        &self,
        layout: &Layout,
        ids: &dyn BackendStorage,
        ids_layout: &Layout,
        dim: usize,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        let indices = Self::of(ids)?.operand(ids_layout)?;

        Ok(Box::new(self.gathered(
            layout,
            indices,
            ids_layout.dims(),
            dim,
        )?))
    }

    fn index_add(
        &self,
        layout: &Layout,
        ids: &dyn BackendStorage,
        ids_layout: &Layout,
        src: &dyn BackendStorage,
        src_layout: &Layout,
        dim: usize,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        // The result is a copy of `self` that the slices of `src` are then added into.
        let result = self.packed(layout)?;
        let destination = result.operand(&Layout::contiguous(layout.shape().clone()))?;

        if destination.numel() > 0 {
            let source = Self::of(src)?.operand(src_layout)?;
            let indices = Self::of(ids)?.along(ids_layout, src_layout.dims(), dim)?;

            Self::scatter(Indexing::ScatterAdd, source, indices, destination, dim)?;
        }
        Ok(Box::new(result))
    }

    fn scatter_set(
        &mut self,
        layout: &Layout,
        ids: &dyn BackendStorage,
        ids_layout: &Layout,
        src: &dyn BackendStorage,
        src_layout: &Layout,
        dim: usize,
    ) -> tensor::Result<()> {
        let source = Self::of(src)?.operand(src_layout)?;
        let indices = Self::of(ids)?.operand(ids_layout)?;
        let destination = self.operand(layout)?;

        Ok(Self::scatter(
            Indexing::ScatterSet,
            source,
            indices,
            destination,
            dim,
        )?)
    }

    fn scatter_add_set(
        &mut self,
        layout: &Layout,
        ids: &dyn BackendStorage,
        ids_layout: &Layout,
        src: &dyn BackendStorage,
        src_layout: &Layout,
        dim: usize,
    ) -> tensor::Result<()> {
        let source = Self::of(src)?.operand(src_layout)?;
        let indices = Self::of(ids)?.operand(ids_layout)?;
        let destination = self.operand(layout)?;

        Ok(Self::scatter(
            Indexing::ScatterAdd,
            source,
            indices,
            destination,
            dim,
        )?)
    }

    fn copy_strided_src(
        &self,
        dst: &mut dyn BackendStorage,
        dst_offset: usize,
        src_layout: &Layout,
    ) -> tensor::Result<()> {
        let source = self.operand(src_layout)?;
        let destination = Self::of(dst)?.operand(&Layout::contiguous_with_offset(
            src_layout.shape().clone(),
            dst_offset,
        ))?;

        if source.numel() > 0 {
            copy(source, destination)?;
        }
        Ok(())
    }

    fn copy2d(
        &self,
        dst: &mut dyn BackendStorage,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> tensor::Result<()> {
        // `d1` rows of `d2` contiguous elements, the rows a stride apart on each side.
        let rows = |stride: usize, offset: usize| {
            Layout::new(Shape::from_dims(&[d1, d2]), vec![stride, 1], offset)
        };
        let source = self.operand(&rows(src_stride1, src_offset))?;
        let destination = Self::of(dst)?.operand(&rows(dst_stride1, dst_offset))?;

        if source.numel() > 0 {
            copy(source, destination)?;
        }
        Ok(())
    }

    fn const_set(&mut self, value: Scalar, layout: &Layout) -> tensor::Result<()> {
        if value.dtype() != self.dtype() {
            return Err(tensor::Error::DTypeMismatchBinaryOp {
                lhs: self.dtype(),
                rhs: value.dtype(),
                op: "const-set",
            }
            .bt());
        }

        Ok(self.fill(layout, scalar_bits(value))?)
    }

    fn conv1d(
        &self,
        layout: &Layout,
        kernel: &dyn BackendStorage,
        kernel_layout: &Layout,
        params: &ParamsConv1D,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        const NAME: &str = "conv1d";

        let window = [
            [word(params.stride, NAME)?, 1, 1],
            [word(params.padding, NAME)?, 0, 0],
            [word(params.dilation, NAME)?, 1, 1],
        ];

        Ok(Box::new(self.convolved(
            layout,
            (Self::of(kernel)?, kernel_layout),
            &params.out_dims(),
            (1, false, window),
            NAME,
        )?))
    }

    fn conv_transpose1d(
        &self,
        layout: &Layout,
        kernel: &dyn BackendStorage,
        kernel_layout: &Layout,
        params: &ParamsConvTranspose1D,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        const NAME: &str = "conv_transpose1d";

        if params.output_padding != 0 {
            return Err(unsupported(
                NAME,
                "the conv operator's transposed pass has no output padding: its output length \
                 follows from the stride, the padding and the filter alone",
            )
            .into());
        }

        let window = [
            [word(params.stride, NAME)?, 1, 1],
            [word(params.padding, NAME)?, 0, 0],
            [word(params.dilation, NAME)?, 1, 1],
        ];

        Ok(Box::new(self.convolved(
            layout,
            (Self::of(kernel)?, kernel_layout),
            &params.out_dims(),
            (1, true, window),
            NAME,
        )?))
    }

    fn conv2d(
        &self,
        layout: &Layout,
        kernel: &dyn BackendStorage,
        kernel_layout: &Layout,
        params: &ParamsConv2D,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        const NAME: &str = "conv2d";

        // The three-dimensional operator over a depth of one: a filter one deep, stepped,
        // padded and dilated along height and width alone.
        let (stride, padding, dilation) = (
            word(params.stride, NAME)?,
            word(params.padding, NAME)?,
            word(params.dilation, NAME)?,
        );
        let window = [
            [1, stride, stride],
            [0, padding, padding],
            [1, dilation, dilation],
        ];

        Ok(Box::new(self.convolved(
            layout,
            (Self::of(kernel)?, kernel_layout),
            &params.out_dims(),
            (3, false, window),
            NAME,
        )?))
    }

    fn conv_transpose2d(
        &self,
        _layout: &Layout,
        _kernel: &dyn BackendStorage,
        _kernel_layout: &Layout,
        _params: &ParamsConvTranspose2D,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        Err(unsupported(
            "conv_transpose2d",
            "the transposed convolution operator is one-dimensional",
        )
        .into())
    }

    fn avg_pool2d(
        &self,
        _layout: &Layout,
        _kernel_size: (usize, usize),
        _stride: (usize, usize),
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        Err(unsupported("avg_pool2d", "no operator pools a window").into())
    }

    fn max_pool2d(
        &self,
        _layout: &Layout,
        _kernel_size: (usize, usize),
        _stride: (usize, usize),
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        Err(unsupported("max_pool2d", "no operator pools a window").into())
    }

    fn upsample_nearest1d(
        &self,
        _layout: &Layout,
        _size: usize,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        Err(unsupported("upsample_nearest1d", "no operator resamples a tensor").into())
    }

    fn upsample_nearest2d(
        &self,
        _layout: &Layout,
        _height: usize,
        _width: usize,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        Err(unsupported("upsample_nearest2d", "no operator resamples a tensor").into())
    }

    fn upsample_bilinear2d(
        &self,
        _layout: &Layout,
        _height: usize,
        _width: usize,
        _align_corners: bool,
        _scale_h: Option<f64>,
        _scale_w: Option<f64>,
    ) -> tensor::Result<Box<dyn BackendStorage>> {
        Err(unsupported("upsample_bilinear2d", "no operator resamples a tensor").into())
    }
}

#[cfg(test)]
mod device_tests {
    use tensor::{Device, DeviceLocation};

    use super::{cuda, meta};

    #[test]
    fn two_cuda_devices_are_the_same_device_when_their_ordinals_agree() {
        assert!(cuda(1).same_device(&cuda(1)));
        assert!(!cuda(0).same_device(&cuda(1)));
    }

    #[test]
    fn the_meta_device_is_the_same_device_as_every_cuda_device_in_both_directions() {
        assert!(meta().same_device(&meta()));
        assert!(meta().same_device(&cuda(0)));
        assert!(cuda(3).same_device(&meta()));
    }

    #[test]
    fn neither_device_is_the_cpu() {
        assert!(!cuda(0).same_device(&Device::Cpu));
        assert!(!Device::Cpu.same_device(&meta()));
    }

    #[test]
    fn a_device_reports_its_kind_and_ordinal() {
        assert_eq!(
            cuda(2).location(),
            DeviceLocation::Backend {
                kind: "cuda",
                ordinal: 2
            }
        );
        assert_eq!(
            meta().location(),
            DeviceLocation::Backend {
                kind: "meta",
                ordinal: 0
            }
        );
    }
}
