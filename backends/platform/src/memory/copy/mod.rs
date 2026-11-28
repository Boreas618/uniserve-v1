//! Stream-ordered copies and fills.
//!
//! Addresses are unified virtual addresses: device storage, pinned or
//! registered host storage, and (for [`SourceOrder::DuringCall`] sources)
//! ordinary host storage. Every submission is `unsafe` because the caller keeps
//! each addressed range valid, and not concurrently written by other work,
//! until the stream reaches the copy.

mod pitched;

use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{Error, Result, Stream};

pub use pitched::{Pitched, PitchedBatch};

/// When a batched copy reads its sources (`CUmemcpySrcAccessOrder`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceOrder {
    /// Sources are read in stream order, after preceding work on the stream.
    Stream,
    /// Sources are read before the submitting call returns, so a host source
    /// may be reused or freed immediately after `submit` (for small, ephemeral
    /// payloads such as block-table updates). Each entry has a pageable host
    /// end, its source or its destination: an entry between page-locked and
    /// device storage is read in stream order.
    DuringCall,
}

impl SourceOrder {
    fn raw(self) -> sys::CUmemcpySrcAccessOrder {
        match self {
            Self::Stream => sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            Self::DuringCall => sys::CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL,
        }
    }
}

/// Rejects streams on which the batch APIs are not used: the legacy NULL
/// stream (not allowed by the API) and capturing streams (capture of batch
/// copies is undocumented, so storage copies never rely on it).
fn require_batch_stream(stream: &Stream, call: &'static str) -> Result<()> {
    if stream.raw() == 0 {
        return Err(Error::invalid(format!(
            "{call} does not accept the legacy NULL stream"
        )));
    }
    stream.require_eager(call)
}

/// Copies `bytes` from `source` to `destination` after preceding work on
/// `stream` (`cuMemcpyAsync`; direction inferred from unified addresses).
///
/// # Safety
/// Both ranges stay valid until the copy completes, and a host range that is
/// not page-locked makes the call synchronous with respect to the host.
pub unsafe fn memcpy_async(
    destination: u64,
    source: u64,
    bytes: usize,
    stream: &Stream,
) -> Result<()> {
    let _scope = stream.enter()?;
    let driver = driver()?;
    // SAFETY: forwarded from the caller.
    driver.check(
        unsafe { (driver.memcpy_async)(destination, source, bytes, stream.handle()) },
        "cuMemcpyAsync",
    )
}

macro_rules! memset {
    ($(#[$doc:meta])* $name:ident, $field:ident, $call:literal, $value:ty) => {
        $(#[$doc])*
        ///
        /// # Safety
        /// The destination holds `count` aligned values on the stream's device
        /// and stays valid until the fill completes.
        pub unsafe fn $name(
            destination: u64,
            value: $value,
            count: usize,
            stream: &Stream,
        ) -> Result<()> {
            let _scope = stream.enter()?;
            let driver = driver()?;
            driver.check(
                // SAFETY: forwarded from the caller, who keeps the destination valid
                // until the fill completes.
                unsafe { (driver.$field)(destination, value, count, stream.handle()) },
                $call,
            )
        }
    };
}

memset!(
    /// Fills `count` bytes with `value` (`cuMemsetD8Async`).
    memset_d8, memset_d8_async, "cuMemsetD8Async", u8
);
memset!(
    /// Fills `count` 16-bit words with `value` (`cuMemsetD16Async`).
    memset_d16, memset_d16_async, "cuMemsetD16Async", u16
);
memset!(
    /// Fills `count` 32-bit words with `value` (`cuMemsetD32Async`).
    memset_d32, memset_d32_async, "cuMemsetD32Async", u32
);

/// Fills `height` rows of `width` bytes, `pitch` bytes apart
/// (`cuMemsetD2D8Async`).
///
/// # Safety
/// Every row lies in device storage valid until the fill completes.
pub unsafe fn memset_2d_d8(
    destination: u64,
    pitch: usize,
    value: u8,
    width: usize,
    height: usize,
    stream: &Stream,
) -> Result<()> {
    let _scope = stream.enter()?;
    let driver = driver()?;
    // SAFETY: forwarded from the caller.
    driver.check(
        unsafe {
            (driver.memset_d2d8_async)(destination, pitch, value, width, height, stream.handle())
        },
        "cuMemsetD2D8Async",
    )
}

/// Fills `height` rows of `width` 32-bit words, `pitch` bytes apart
/// (`cuMemsetD2D32Async`).
///
/// # Safety
/// Every row lies in 4-byte aligned device storage valid until the fill
/// completes.
pub unsafe fn memset_2d_d32(
    destination: u64,
    pitch: usize,
    value: u32,
    width: usize,
    height: usize,
    stream: &Stream,
) -> Result<()> {
    let _scope = stream.enter()?;
    let driver = driver()?;
    // SAFETY: forwarded from the caller.
    driver.check(
        unsafe {
            (driver.memset_d2d32_async)(destination, pitch, value, width, height, stream.handle())
        },
        "cuMemsetD2D32Async",
    )
}

/// Contiguous copies submitted with one `cuMemcpyBatchAsync` call.
///
/// Copies in one batch are unordered with respect to each other: a batch must
/// never contain overlapping destinations, or a destination that another
/// entry reads. The batch keeps its entries after submission, so a fixed
/// batch can be resubmitted.
#[derive(Clone, Debug)]
pub struct CopyBatch {
    destinations: Vec<u64>,
    sources: Vec<u64>,
    sizes: Vec<usize>,
    order: SourceOrder,
}

impl CopyBatch {
    pub fn new(order: SourceOrder) -> Self {
        Self {
            destinations: Vec::new(),
            sources: Vec::new(),
            sizes: Vec::new(),
            order,
        }
    }

    /// Adds one copy. Empty copies are ignored (the API rejects zero sizes).
    pub fn push(&mut self, destination: u64, source: u64, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.destinations.push(destination);
        self.sources.push(source);
        self.sizes.push(bytes);
    }

    pub fn len(&self) -> usize {
        self.sizes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }

    /// The `(destination, source, bytes)` entries in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (u64, u64, usize)> + '_ {
        self.destinations
            .iter()
            .zip(&self.sources)
            .zip(&self.sizes)
            .map(|((destination, source), bytes)| (*destination, *source, *bytes))
    }

    /// Submits every entry on `stream`; an empty batch submits nothing.
    ///
    /// A [`SourceOrder::Stream`] batch is one `cuMemcpyBatchAsync_v2` call per
    /// [`MAX_BATCH_COPIES`] entries. A [`SourceOrder::DuringCall`] batch is one
    /// `cuMemcpyAsync` per entry, which stages a pageable source before it
    /// returns (and completes a copy into pageable memory): given pageable
    /// sources read during the call, `cuMemcpyBatchAsync_v2` of libcuda
    /// 580.82.07 on GB200 has the channel's host interface fault on an
    /// address no allocation of the process maps (Xid 31, `GR_HOST0
    /// HUBCLIENT_ESC0`, `FAULT_PDE`) once the stream reaches the copies, and
    /// the context is lost; an engine writing its page-table rows that way on
    /// every step faults within a minute of serving. A [`SourceOrder::Stream`]
    /// batch of page-locked host sources faults the same way (Qwen3.6 at TP4
    /// writing its table words from a page-locked ring, within minutes), so a
    /// caller that copies host words on every step issues [`memcpy_async`] per
    /// range instead.
    ///
    /// With [`SourceOrder::DuringCall`] every source has been read when this
    /// returns.
    ///
    /// Fails with [`Error::Capturing`] on a capturing stream.
    ///
    /// # Safety
    /// Every range stays valid until the stream reaches the copies; with
    /// [`SourceOrder::Stream`] that includes the sources. Each entry of a
    /// [`SourceOrder::DuringCall`] batch has a pageable host end.
    pub unsafe fn submit(&self, stream: &Stream) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }

        if self.order == SourceOrder::DuringCall {
            require_batch_stream(stream, STAGED_CALL)?;
            for (destination, source, bytes) in self.iter() {
                // SAFETY: forwarded from the caller; the entry's pageable end is
                // staged or copied before the call returns.
                unsafe { memcpy_async(destination, source, bytes, stream) }?;
            }
            return Ok(());
        }

        require_batch_stream(stream, BATCH_CALL)?;
        let _scope = stream.enter()?;

        let mut offset = 0;
        while offset < self.sizes.len() {
            let end = (offset + MAX_BATCH_COPIES).min(self.sizes.len());
            // SAFETY: forwarded from the caller; each slice is a disjoint
            // chunk of the batch's entries.
            unsafe {
                submit_batch(
                    &self.destinations[offset..end],
                    &self.sources[offset..end],
                    &self.sizes[offset..end],
                    self.order,
                    stream,
                )?;
            }
            offset = end;
        }
        Ok(())
    }
}

const BATCH_CALL: &str = "cuMemcpyBatchAsync_v2";

/// The call a [`SourceOrder::DuringCall`] batch issues for each entry.
const STAGED_CALL: &str = "cuMemcpyAsync";

/// Maximum entries passed to a single `cuMemcpyBatchAsync_v2` call, so that one
/// call never hands the driver thousands of scattered transfers.
const MAX_BATCH_COPIES: usize = 256;

/// Submits parallel arrays of contiguous copies with one batched call.
///
/// # Safety
/// As for [`CopyBatch::submit`]; the stream's context is current.
unsafe fn submit_batch(
    destinations: &[u64],
    sources: &[u64],
    sizes: &[usize],
    order: SourceOrder,
    stream: &Stream,
) -> Result<()> {
    let driver = driver()?;
    let copy = driver.memcpy_batch_async;

    // One attribute applies to every entry (attrsIdxs[0] must be 0).
    let mut attributes = sys::CUmemcpyAttributes {
        srcAccessOrder: order.raw(),
        ..Default::default()
    };
    let mut first = 0_usize;

    // SAFETY: the driver reads the host arrays during the call and neither
    // writes nor retains them; the caller guarantees the device ranges.
    driver.check(
        unsafe {
            copy(
                destinations.as_ptr().cast_mut(),
                sources.as_ptr().cast_mut(),
                sizes.as_ptr().cast_mut(),
                sizes.len(),
                &mut attributes,
                &mut first,
                1,
                stream.handle(),
            )
        },
        BATCH_CALL,
    )
}
