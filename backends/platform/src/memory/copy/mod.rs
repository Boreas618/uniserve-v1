//! Stream-ordered copies and fills.
//!
//! Addresses are unified virtual addresses: device storage, pinned or
//! registered host storage, and (for [`Ends::Pageable`] batches) ordinary host
//! storage. Every submission is `unsafe` because the caller keeps each
//! addressed range valid, and not concurrently written by other work, until
//! the stream reaches the copy.

mod pitched;

use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{Error, Result, Stream};

pub use pitched::{Pitched, PitchedBatch};

/// What the copies of a batch connect, which decides how the batch is
/// submitted.
///
/// Only copies between device storage go through the driver's batched calls
/// (`cuMemcpyBatchAsync_v2`, `cuMemcpy3DBatchAsync_v2`). A batched call with a
/// host end, page-locked or pageable, read in stream order or during the call,
/// loses the device's context in a serving engine on GB200 with libcuda
/// 580.82.07 (docs/known-issues.md, "Batched copies with a host end"), so a
/// batch with a host end submits each copy with its own call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ends {
    /// Device storage at both ends: one batched call, sources read in stream
    /// order behind preceding work on the stream.
    Device,
    /// Page-locked (pinned or registered) host storage at one end: one call
    /// per copy, each returning at once and reading its source in stream
    /// order.
    PageLocked,
    /// Pageable host storage at one end: one call per copy, which stages a
    /// pageable source before it returns and completes a copy into pageable
    /// storage before it returns, so every source has been read, and a host
    /// destination written, when the submission returns.
    Pageable,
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

/// Contiguous copies submitted together, as [`Ends`] states: one batched call
/// per [`MAX_BATCH_COPIES`] copies between device storage, one call per copy
/// with a host end.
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
    ends: Ends,
}

impl CopyBatch {
    /// An empty batch of copies whose ends are `ends`.
    pub fn new(ends: Ends) -> Self {
        Self {
            destinations: Vec::new(),
            sources: Vec::new(),
            sizes: Vec::new(),
            ends,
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

    /// Submits every entry on `stream`, behind the work the stream holds; an
    /// empty batch submits nothing.
    ///
    /// An [`Ends::Device`] batch is one `cuMemcpyBatchAsync_v2` call per
    /// [`MAX_BATCH_COPIES`] entries, its sources read in stream order. A batch
    /// with a host end is one `cuMemcpyAsync` per entry: from page-locked
    /// storage each call returns at once and the copy reads its source in
    /// stream order; with a pageable end each call stages the source, or
    /// completes the copy into the pageable destination, before it returns.
    ///
    /// Fails with [`Error::Capturing`] on a capturing stream.
    ///
    /// # Safety
    /// Every range stays valid until the stream reaches the copies, the
    /// sources of an [`Ends::Device`] or [`Ends::PageLocked`] batch included.
    /// Each entry's ends are what the batch's [`Ends`] states.
    pub unsafe fn submit(&self, stream: &Stream) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }

        if self.ends != Ends::Device {
            require_batch_stream(stream, ENTRY_CALL)?;
            for (destination, source, bytes) in self.iter() {
                // SAFETY: forwarded from the caller; a pageable end is staged
                // or copied before the call returns.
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
                    stream,
                )?;
            }
            offset = end;
        }
        Ok(())
    }
}

const BATCH_CALL: &str = "cuMemcpyBatchAsync_v2";

/// The call a batch with a host end issues for each entry.
const ENTRY_CALL: &str = "cuMemcpyAsync";

/// Maximum entries passed to a single `cuMemcpyBatchAsync_v2` call, so that one
/// call never hands the driver thousands of scattered transfers.
const MAX_BATCH_COPIES: usize = 256;

/// Submits parallel arrays of contiguous copies between device storage with
/// one batched call, their sources read in stream order.
///
/// # Safety
/// As for [`CopyBatch::submit`]; the stream's context is current.
unsafe fn submit_batch(
    destinations: &[u64],
    sources: &[u64],
    sizes: &[usize],
    stream: &Stream,
) -> Result<()> {
    let driver = driver()?;
    let copy = driver.memcpy_batch_async;

    // One attribute applies to every entry (attrsIdxs[0] must be 0).
    let mut attributes = sys::CUmemcpyAttributes {
        srcAccessOrder: sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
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
