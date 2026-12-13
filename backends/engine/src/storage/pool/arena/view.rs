//! Device-side arena slice views (`View`) and spare step-page segments (`Spare`).

use std::sync::Arc;

use platform::{DeviceId, Lease, StreamFence};
use tensor::{DType, Tensor};

use crate::error::{Error, Result};
use crate::storage::allocation::Storage;

/// Step pages of a shape past the arena's own: storage of this process mapped at the start of
/// a spare segment ([`Arena::spare`]), from byte `offset` of the arena. Dropping it unmaps and
/// frees the storage, so its holders keep it until nothing addresses it: until every graph
/// captured over it is released and the device passed its last replay.
pub(crate) struct Spare {
    /// The arena's storage, which the spare is a segment of; `None` for an arena of no device.
    pub(super) storage: Option<Arc<Storage>>,
    /// The spare segment's index in the storage.
    pub(super) index: usize,
    /// The byte of the arena the storage starts at.
    pub(super) offset: u64,
    /// The bytes mapped there.
    pub(super) bytes: u64,
    /// The spare pages of the shape the step pages are for, which the memory trace states.
    pub(super) tokens: u32,
}

impl Spare {
    /// Whether storage is mapped for the spare: `false` for one of an arena of no device or
    /// measured over meta tensors.
    pub(crate) fn mapped(&self) -> bool {
        self.storage.is_some()
    }

    /// The byte of the arena the spare's storage starts at.
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// The bytes of storage mapped there.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Spare {
    fn drop(&mut self) {
        let Some(storage) = self.storage.take() else {
            return;
        };
        platform::trace::spare(
            false,
            storage.device().map_or(-1, |device| device.0),
            self.index,
            (storage.address() + self.offset, self.bytes),
            self.tokens,
        );
        // Releasing the segment unmaps it, a driver call that takes the capability of background
        // work, which a drop is not given: the release thread runs it with its own, as it runs
        // every release a drop defers.
        let (index, bytes) = (self.index, self.bytes);
        let Some(device) = storage.device() else {
            return;
        };
        platform::reclaim::defer(move |reclaim| {
            // Every graph and GPU event referencing this spare held an `Arc<Spare>` lease;
            // `Spare::drop` runs strictly after all GPU work has completed and dropped its leases.
            let fence = StreamFence::unexposed(device);
            let released = storage
                .prepare_unmap(vec![index], true, &fence)
                .and_then(|permit| storage.release_segments(reclaim, permit));
            match released {
                Ok(pending) => {
                    pending.into_detached();
                    tracing::info!(
                        bytes,
                        "released step pages past the arena's from a spare segment"
                    );
                }
                // The addresses stay reserved, so the storage is freed with the arena's at the
                // latest; the segment is not handed out while it is mapped.
                Err(error) => {
                    tracing::error!(%error, "a spare segment's step pages were not released");
                }
            }
            Ok(())
        });
    }
}

impl std::fmt::Debug for Spare {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Spare")
            .field("offset", &self.offset)
            .field("bytes", &self.bytes)
            .finish()
    }
}

/// The range of device addresses an arena's pages lie in, as a forward is lent it: the views a
/// kernel reads and writes pages through are tensors over it, each holding the view's lease.
///
/// The lease keeps the arena's reservation, and for a shape whose step pages lie in a spare
/// segment, that segment ([`Spare`]): a graph captured over the view addresses the arena's base,
/// and keeps them mapped while it can replay. The pages a kernel reaches through a device
/// table's index inside them are the buffer pool's to give out and take back.
#[derive(Clone, Debug)]
pub struct View {
    /// The address of the arena's first byte; `0` for an arena of no device, whose tensors are
    /// meta tensors and whose addresses are never read.
    pub(super) address: u64,
    /// The byte of the arena its first byte is.
    pub(super) offset: u64,
    /// The bytes it spans.
    pub(super) bytes: u64,
    pub(super) device: Option<DeviceId>,
    /// The lease of the memory the view spans; `None` for an arena of no device.
    pub(super) lease: Option<Lease>,
}

impl View {
    /// The bytes the view spans.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The byte of the arena the view's first byte is.
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// The view of the `bytes` from byte `offset` of this one, which addresses its pages from
    /// that byte, under the same lease.
    pub(crate) fn range(&self, offset: u64, bytes: u64) -> Self {
        Self {
            address: match self.device {
                Some(_) => self.address + offset,
                None => 0,
            },
            offset: self.offset + offset,
            bytes: bytes.min(self.bytes.saturating_sub(offset)),
            device: self.device,
            lease: self.lease.clone(),
        }
    }

    /// This view under `lease`, which covers it: a shape's view through step pages in a spare
    /// segment, leased from the spare so the segment stays mapped while a graph over the view
    /// can replay.
    pub(crate) fn leased(self, lease: Lease) -> Self {
        Self {
            lease: Some(lease),
            ..self
        }
    }

    /// The tensor of `shape` elements of `dtype` at `address`, `strides` elements apart, over
    /// the view's memory: a tensor of the view's device holding the lease narrowed to the bytes
    /// it spans, or a meta tensor for an arena of no device.
    fn tensor(
        &self,
        address: u64,
        shape: &[usize],
        strides: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        let (Some(device), Some(lease)) = (self.device, &self.lease) else {
            return Ok(ops::meta_strided_at(address, shape, strides, dtype)?);
        };
        let size = ops::abi::bytes(dtype).unwrap_or(1);
        let last: usize = shape
            .iter()
            .zip(strides)
            .map(|(&extent, &stride)| extent.saturating_sub(1) * stride)
            .sum();
        let span = if shape.iter().product::<usize>() == 0 {
            0
        } else {
            (last as u64 + 1) * size
        };
        // Table-addressed arena views are held inside captured CUDA graphs across dynamic segment
        // map/unmap/park/move transitions (including segment 0 starting unmapped when `ro_held == 0`
        // or shrinking to zero). Preserve reservation ownership without claiming a direct-mapping
        // `DeviceModel` lease on segment 0 or its field offsets; page-level safety is verified via
        // table entries (`Unit` / `GiveBack` / `Grow`) and `Range::Page`, while any direct copy or
        // readback narrows via `Lease::narrow` to mint a live `TraceId`.
        let window = lease.narrow_reservation(address, span)?;
        // A captured graph addresses this window for as long as it can replay.
        platform::trace::view(address, span, self.offset + (address - self.address));
        // SAFETY: the view lies inside the arena's memory, which the window's lease keeps
        // mapped; what writes its pages is ordered by the buffer pool's stamps.
        Ok(unsafe {
            ops::external_strided(
                &window,
                shape,
                strides,
                dtype,
                &ops::cuda(device.0 as usize),
            )
        }?)
    }

    /// The arena as `dtype` elements, `[bytes / size]`: what a recurrent kernel addresses by the
    /// page columns' byte offsets (`hlse::context::Field::arena`).
    ///
    /// # Errors
    ///
    /// An element type of no whole-byte width.
    pub(crate) fn typed(&self, dtype: DType) -> Result<Tensor> {
        let size = ops::abi::bytes(dtype)
            .filter(|size| *size > 0)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "an arena view of {} elements",
                    ops::abi::name(dtype)
                ))
            })?;
        let elements = (self.bytes / size) as usize;
        // Meta views carry a non-null aligned address so planning walks over a meta arena satisfy
        // native `hlse_plan` non-null/alignment checks without reading any address.
        let address = match self.device {
            Some(_) => self.address,
            None => ops::allocator::ALIGNMENT,
        };
        self.tensor(address, &[elements], &[1], dtype)
    }

    /// `shape` elements of `dtype` from byte `offset`, `strides` elements apart: one field of
    /// every page of a class.
    ///
    /// # Errors
    ///
    /// What the tensor library refuses of the view.
    pub(crate) fn strided(
        &self,
        offset: u64,
        shape: &[usize],
        strides: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        // Meta views start at one alignment unit so planning walks over a meta arena satisfy
        // native `hlse_plan` non-null/alignment checks while preserving each field's offset.
        let address = match self.device {
            Some(_) => self.address + offset,
            None => ops::allocator::ALIGNMENT + offset,
        };
        // The caller computed the shape from the view's bytes, so the strides reach no byte past
        // it.
        self.tensor(address, shape, strides, dtype)
    }
}
