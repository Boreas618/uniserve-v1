//! Stream-ordered copies and fills over leases.
//!
//! Every device or page-locked range a copy or fill touches is named by a [`Lease`] of exactly
//! those bytes, and what the call submits holds the leases until the device passed it
//! ([`Issued`]): a copy cannot outlive the memory it reads or writes, whoever drops what. Pageable
//! host memory is a borrowed slice, and only for copies whose host side completes during the call
//! ([`copy_from_host`], [`copy_to_host`]).
//!
//! How a copy is submitted follows from the kinds of its ends ([`Memory`]). Only copies between
//! device memory go through the driver's batched calls (`cuMemcpyBatchAsync_v2`,
//! `cuMemcpy3DBatchAsync_v2`): a batched call with a host end, page-locked or pageable, read in
//! stream order or during the call, loses the device's context in a serving engine on GB200 with
//! libcuda 580.82.07, so a copy with a
//! page-locked end is submitted with a call of its own.

mod pitched;
mod sm;

use crate::driver::driver;
use crate::memory::lease::{Access, CopyDst, Event, Keeper, Lease, Memory, Recording};
use crate::sys::cuda as sys;
use crate::{CaptureStatus, Error, Point, Result, Stream};

pub use pitched::{Pitched, PitchedBatch};
pub use sm::{DEFAULT_SM_COPY_RING_BYTES, SmCopier, SmCopyBatch, SmCopyDesc};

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

/// Fails unless `to` and `from` lend the same number of bytes.
fn require_same_length(to: u64, from: u64) -> Result<()> {
    if to != from {
        return Err(Error::invalid(format!(
            "a copy of {from} bytes into {to} bytes: a copy's ends are leases of exactly the \
             bytes it copies"
        )));
    }
    Ok(())
}

/// Records one read end and one write end of a copy on `stream` in the memory trace / live ledger.
pub(super) fn trace_copy_raw(
    stream: &Stream,
    to_addr: u64,
    to_trace: u64,
    from: &Lease,
    fill: bool,
) -> Result<()> {
    if !crate::trace::wants("issue") {
        return Ok(());
    }
    crate::trace::try_issue(
        stream.raw(),
        crate::trace::Range::Address(from.address()),
        (false, false),
        false,
        from.trace_id(),
    )?;
    crate::trace::try_issue(
        stream.raw(),
        crate::trace::Range::Address(to_addr),
        (true, fill),
        false,
        to_trace,
    )?;
    Ok(())
}

/// Records one read end and one write end of a copy on `stream` in the memory trace / live ledger.
pub(super) fn trace_copy_ends<A: Access>(
    stream: &Stream,
    to: &Lease<A>,
    from: &Lease,
    fill: bool,
) -> Result<()> {
    trace_copy_raw(stream, to.raw_address(), to.trace_id(), from, fill)
}

/// Records one destination write/fill on `stream` in the memory trace / live ledger.
fn trace_fill<A: Access>(stream: &Stream, to: &Lease<A>, fill: bool) -> Result<()> {
    if !crate::trace::wants("issue") {
        return Ok(());
    }
    crate::trace::try_issue(
        stream.raw(),
        crate::trace::Range::Address(to.raw_address()),
        (true, fill),
        false,
        to.trace_id(),
    )
}

/// Records one source read on `stream` in the memory trace / live ledger.
fn trace_read(stream: &Stream, from: &Lease) -> Result<()> {
    if !crate::trace::wants("issue") {
        return Ok(());
    }
    crate::trace::try_issue(
        stream.raw(),
        crate::trace::Range::Address(from.address()),
        (false, false),
        false,
        from.trace_id(),
    )
}

/// Copies the bytes `from` lends into the bytes `to` lends (whether kernel-facing [`Lease`] or
/// base-private [`Lease<crate::ReadWrite>`]), behind the work `stream` holds (`cuMemcpyAsync`).
/// Each end is device or page-locked memory; the copy reads and writes them in stream order,
/// after the call returned.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when the leases differ in length; [`Error::Capturing`] on a
/// capturing stream, whose copies a [`CopyRecorder`] records; the driver's refusal.
pub fn copy<A: Access>(to: &Lease<A>, from: &Lease, stream: &Stream) -> Result<Event<Recording>> {
    require_same_length(to.bytes(), from.bytes())?;
    stream.require_eager(ENTRY_CALL)?;

    let mut recording = Event::recording(stream);
    if to.bytes() == 0 {
        return Ok(recording);
    }
    trace_copy_ends(stream, to, from, true)?;
    // SAFETY: both ranges are leased; `recording` holds the leases until the device passed the copy.
    unsafe {
        memcpy_async(
            to.raw_address(),
            from.address(),
            to.bytes() as usize,
            stream,
        )
    }?;
    recording.hold(to.clone());
    recording.hold(from.clone());
    Ok(recording)
}

/// Maximum pageable host-to-device copy length CUDA stages asynchronously into its internal
/// pinned buffer (`64 KiB`); larger pageable `cuMemcpyAsync` transfers synchronize `stream` inside
/// the driver while busy-spinning in userspace unless `stream` is drained first via a blocking
/// event wait.
const PAGEABLE_ASYNC_STAGE_BYTES: usize = 64 * 1024;

/// Maximum bytes transferred in one synchronous pageable `cuMemcpyAsync` slice (`4 MiB`), keeping
/// multi-MiB pageable host uploads and readbacks bounded so no single driver call monopolizes
/// internal CUDA transfer/context locks for tens of milliseconds.
const PAGEABLE_COPY_CHUNK_BYTES: usize = 4 << 20;

/// Yields `(offset, len)` slices partitioning `total_bytes` into chunks of at most `chunk_bytes`.
fn pageable_chunks(total_bytes: usize, chunk_bytes: usize) -> impl Iterator<Item = (usize, usize)> {
    let step = chunk_bytes.max(1);
    let mut offset = 0usize;
    std::iter::from_fn(move || {
        if offset >= total_bytes {
            return None;
        }
        let len = (total_bytes - offset).min(step);
        let at = offset;
        offset += len;
        Some((at, len))
    })
}

/// Copies the pageable host bytes `from` into the bytes `to` lends (whether kernel-facing
/// [`Lease`] or base-private [`Lease<crate::ReadWrite>`]), behind the work `stream` holds
/// (`cuMemcpyAsync`): the driver stages the bytes before the call returns, so `from` may be
/// reused at once; the device writes `to` in stream order.
///
/// `from` is pageable memory: page-locked memory is reached through its lease, whose owner never
/// lends it as a slice ([`Lease::page_locked`]).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when the lengths differ; [`Error::Capturing`] on a capturing stream;
/// the driver's refusal.
pub fn copy_from_host<A: Access>(
    to: &Lease<A>,
    from: &[u8],
    stream: &Stream,
) -> Result<Event<Recording>> {
    require_same_length(to.bytes(), from.len() as u64)?;
    stream.require_eager(ENTRY_CALL)?;

    let mut recording = Event::recording(stream);
    if from.is_empty() {
        return Ok(recording);
    }
    trace_fill(stream, to, true)?;
    if from.len() <= PAGEABLE_ASYNC_STAGE_BYTES {
        // SAFETY: the destination is leased by `recording`; CUDA stages small pageable sources
        // (`<= 64 KiB`) before `cuMemcpyAsync` returns, within the borrow of `from`.
        unsafe { memcpy_async(to.raw_address(), from.as_ptr() as u64, from.len(), stream) }?;
    } else {
        // Drain preceding GPU work on `stream` via an OS-blocking event wait BEFORE issuing large
        // pageable `cuMemcpyAsync`: CUDA executes pageable H2D copies above 64 KiB synchronously
        // while busy-spinning in userspace, which would otherwise stall co-resident serving ranks
        // whenever `stream` waits behind an active kernel.
        Point::record_blocking(stream)?.wait()?;
        let base_dst = to.raw_address();
        let base_src = from.as_ptr();
        for (offset, len) in pageable_chunks(from.len(), PAGEABLE_COPY_CHUNK_BYTES) {
            // SAFETY: `[offset, offset + len)` lies within both `to` (held by `recording`) and
            // `from`, and each pageable chunk is staged before `cuMemcpyAsync` returns.
            unsafe {
                memcpy_async(
                    base_dst + offset as u64,
                    base_src.wrapping_add(offset) as u64,
                    len,
                    stream,
                )
            }?;
            if offset + len < from.len() {
                std::thread::yield_now();
            }
        }
    }
    recording.hold(to.clone());
    Ok(recording)
}

/// Copies the bytes `from` lends into the pageable host bytes `to`, behind the work `stream`
/// holds, and returns once they are there: a copy into pageable memory completes before the
/// driver's call returns, and a point recorded behind it is observed before this returns.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when the lengths differ; [`Error::Capturing`] on a capturing stream;
/// the driver's refusal, or a device fault reported for the work the stream held.
pub fn copy_to_host(to: &mut [u8], from: &Lease, stream: &Stream) -> Result<()> {
    require_same_length(to.len() as u64, from.bytes())?;
    stream.require_eager(ENTRY_CALL)?;
    if to.is_empty() {
        return Ok(());
    }

    trace_read(stream, from)?;
    // Drain preceding GPU work on `stream` via a blocking event wait BEFORE submitting the
    // pageable `cuMemcpyAsync`: CUDA executes pageable D2H copies synchronously under the
    // driver/context synchronization path while busy-spinning in userspace, which would
    // otherwise stall co-resident serving threads on the same GPU whenever `stream` waits behind
    // an active kernel or collective.
    Point::record_blocking(stream)?.wait()?;
    let base_dst = to.as_mut_ptr();
    let base_src = from.address();
    for (offset, len) in pageable_chunks(to.len(), PAGEABLE_COPY_CHUNK_BYTES) {
        // SAFETY: `[offset, offset + len)` lies within `from` (leased for the call) and `to`
        // (borrowed until the blocking point below completes).
        unsafe {
            memcpy_async(
                base_dst.wrapping_add(offset) as u64,
                base_src + offset as u64,
                len,
                stream,
            )
        }?;
        if offset + len < to.len() {
            std::thread::yield_now();
        }
    }
    Point::record_blocking(stream)?.wait()?;
    Ok(())
}

/// Copies `bytes` from `source` to `destination` after preceding work on
/// `stream` (`cuMemcpyAsync`; direction inferred from unified addresses).
///
/// # Safety
/// Both ranges stay valid until the copy completes, the stream's context is
/// already current on this thread, and a host range that is not page-locked
/// makes the call synchronous with respect to the host.
#[track_caller]
unsafe fn memcpy_async_in_context(
    destination: u64,
    source: u64,
    bytes: usize,
    stream: &Stream,
) -> Result<()> {
    let driver = driver()?;
    // SAFETY: forwarded from the caller.
    driver.check(
        unsafe { driver.memcpy_async(destination, source, bytes, stream.handle()) },
        ENTRY_CALL,
    )
}

/// Copies `bytes` from `source` to `destination` after preceding work on
/// `stream` (`cuMemcpyAsync`; direction inferred from unified addresses).
///
/// # Safety
/// Both ranges stay valid until the copy completes, and a host range that is
/// not page-locked makes the call synchronous with respect to the host.
#[track_caller]
unsafe fn memcpy_async(destination: u64, source: u64, bytes: usize, stream: &Stream) -> Result<()> {
    let _scope = stream.enter()?;
    // SAFETY: context is entered above; remaining preconditions forwarded from caller.
    unsafe { memcpy_async_in_context(destination, source, bytes, stream) }
}

/// A value a fill repeats: one byte, or a 16- or 32-bit word.
trait Word: Copy {
    /// The driver call that fills `count` values at `destination` with `value`.
    ///
    /// # Safety
    /// The destination holds `count` aligned values on the stream's device
    /// and stays valid until the fill completes.
    unsafe fn fill(destination: u64, value: Self, count: usize, stream: &Stream) -> Result<()>;
}

macro_rules! word {
    ($value:ty, $raw:ident, $field:ident, $call:literal) => {
        impl Word for $value {
            unsafe fn fill(
                destination: u64,
                value: Self,
                count: usize,
                stream: &Stream,
            ) -> Result<()> {
                // SAFETY: forwarded from the caller.
                unsafe { $raw(destination, value, count, stream) }
            }
        }

        /// The fill over an address, for the crate's own owners of memory no lease lends.
        ///
        /// # Safety
        /// The destination holds `count` aligned values on the stream's device
        /// and stays valid until the fill completes.
        pub(crate) unsafe fn $raw(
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
                unsafe { driver.$field(destination, value, count, stream.handle()) },
                $call,
            )
        }
    };
}

word!(u8, memset_d8, memset_d8_async, "cuMemsetD8Async");
word!(u16, memset_d16, memset_d16_async, "cuMemsetD16Async");
word!(u32, memset_d32, memset_d32_async, "cuMemsetD32Async");

/// Issues a fill of every value `to` lends with `value` on `stream`, eager or capturing: the
/// caller holds the lease for as long as the fill can run.
fn issue_fill<A: Access, V: Word>(to: &Lease<A>, value: V, stream: &Stream) -> Result<()> {
    let width = size_of::<V>() as u64;
    if !to.bytes().is_multiple_of(width) || !to.raw_address().is_multiple_of(width) {
        return Err(Error::invalid(format!(
            "a fill of {width}-byte values over {} bytes at {:#x}",
            to.bytes(),
            to.raw_address()
        )));
    }
    if to.bytes() == 0 {
        return Ok(());
    }
    // SAFETY: the destination is `to`'s whole range of aligned values, which the caller holds
    // until the fill ran.
    unsafe {
        V::fill(
            to.raw_address(),
            value,
            (to.bytes() / width) as usize,
            stream,
        )
    }
}

/// Fills `to` on `stream` as [`fill_u8`] and its kin state.
fn fill<A: Access, V: Word>(to: &Lease<A>, value: V, stream: &Stream) -> Result<Event<Recording>> {
    stream.require_eager(FILL_CALL)?;
    if to.bytes() > 0 {
        trace_fill(stream, to, true)?;
    }
    issue_fill(to, value, stream)?;

    let mut recording = Event::recording(stream);
    recording.hold(to.clone());
    Ok(recording)
}

/// Sets every byte `to` lends (whether kernel-facing [`Lease`] or base-private
/// [`Lease<crate::ReadWrite>`]) to `value`, behind the work `stream` holds (`cuMemsetD8Async`).
///
/// # Errors
///
/// [`Error::Capturing`] on a capturing stream, whose fills a [`CopyRecorder`] records; the
/// driver's refusal.
pub fn fill_u8<A: Access>(to: &Lease<A>, value: u8, stream: &Stream) -> Result<Event<Recording>> {
    fill(to, value, stream)
}

/// Sets every 32-bit word `to` lends (whether kernel-facing [`Lease`] or base-private
/// [`Lease<crate::ReadWrite>`]) to `value`, behind the work `stream` holds (`cuMemsetD32Async`).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when the lease's bytes are not whole, aligned words;
/// [`Error::Capturing`] on a capturing stream; the driver's refusal.
pub fn fill_u32<A: Access>(to: &Lease<A>, value: u32, stream: &Stream) -> Result<Event<Recording>> {
    fill(to, value, stream)
}

/// The call a fill's refusal on a capturing stream names.
const FILL_CALL: &str = "cuMemsetD*Async";

/// Copies and fills recorded on a stream being captured. The graph copies and fills at each of
/// its replays, so every lease named goes to the keeper, which keeps it for as long as the graph
/// can replay: nothing recorded returns an [`Event`], and nothing is held by a value a caller
/// could drop.
pub struct CopyRecorder<'a, K: Keeper> {
    stream: &'a Stream,
    keeper: &'a mut K,
}

impl<'a, K: Keeper> CopyRecorder<'a, K> {
    /// The recording of copies and fills on `stream`, whose leases `keeper` keeps.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] unless the stream is being captured (eager copies and fills
    /// are [`copy`] and [`fill_u8`]).
    pub fn new(stream: &'a Stream, keeper: &'a mut K) -> Result<Self> {
        if stream.capture_status()? != CaptureStatus::Active {
            return Err(Error::invalid(
                "copies and fills are recorded on a stream being captured",
            ));
        }
        Ok(Self { stream, keeper })
    }

    /// Records a copy of the bytes `from` lends into the bytes `to` lends.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when the leases differ in length; the keeper's refusal of a
    /// lease; the driver's refusal.
    pub fn copy(&mut self, to: &Lease, from: &Lease) -> Result<()> {
        require_same_length(to.bytes(), from.bytes())?;
        if to.bytes() == 0 {
            return Ok(());
        }

        // The keeper holds the leases before the graph can hold their addresses.
        self.keeper.keep(to.clone())?;
        self.keeper.keep(from.clone())?;
        // SAFETY: both ranges are leased by the keeper for as long as the graph can replay.
        unsafe {
            memcpy_async(
                to.address(),
                from.address(),
                to.bytes() as usize,
                self.stream,
            )
        }
    }

    /// Records a fill of every byte `to` lends with `value`.
    ///
    /// # Errors
    ///
    /// The keeper's refusal of the lease; the driver's refusal.
    pub fn fill_u8(&mut self, to: &Lease, value: u8) -> Result<()> {
        self.keeper.keep(to.clone())?;
        issue_fill(to, value, self.stream)
    }
}

/// The bytes `height` rows of `row` bytes, `pitch` bytes apart, span from the first.
fn rows_span(pitch: usize, row: usize, height: usize) -> Result<u64> {
    if height > 1 && pitch < row {
        return Err(Error::invalid(format!(
            "rows of {row} bytes overlap at a pitch of {pitch} bytes"
        )));
    }
    height
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(pitch))
        .and_then(|start| start.checked_add(row))
        .map(|span| span as u64)
        .ok_or_else(|| Error::invalid("rows that span more than the address space"))
}

/// `height` rows of `width` values, `pitch` bytes apart.
#[derive(Clone, Copy)]
struct Rows {
    pitch: usize,
    width: usize,
    height: usize,
}

/// Fills `height` rows of `width` values from the first byte `to` lends, `pitch` bytes apart.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when the rows reach past the lease or overlap, or the lease is not
/// aligned to the value; [`Error::Capturing`] on a capturing stream; the driver's refusal.
fn fill_rows(
    to: &Lease,
    Rows {
        pitch,
        width,
        height,
    }: Rows,
    value_bytes: usize,
    stream: &Stream,
    call: &'static str,
    fill: impl FnOnce(&crate::driver::Driver) -> sys::CUresult,
) -> Result<Event<Recording>> {
    let row = width
        .checked_mul(value_bytes)
        .ok_or_else(|| Error::invalid("a row longer than the address space"))?;
    let span = rows_span(pitch, row, height)?;
    if span > to.bytes() || !to.address().is_multiple_of(value_bytes as u64) {
        return Err(Error::invalid(format!(
            "{height} rows of {width} {value_bytes}-byte values at a pitch of {pitch} bytes span \
             {span} bytes, past the {} bytes leased at {:#x}",
            to.bytes(),
            to.address()
        )));
    }
    stream.require_eager(call)?;

    let mut recording = Event::recording(stream);
    if width == 0 || height == 0 {
        return Ok(recording);
    }
    let full = span == to.bytes() && (height <= 1 || pitch == row);
    trace_fill(stream, to, full)?;
    let _scope = stream.enter()?;
    let driver = driver()?;
    driver.check(fill(driver), call)?;
    recording.hold(to.clone());
    Ok(recording)
}

/// Fills `height` rows of `width` 32-bit words with `value`, `pitch` bytes apart, from the first
/// byte `to` lends (`cuMemsetD2D32Async`).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when the rows reach past the lease or overlap, or the lease is not
/// 4-byte aligned; [`Error::Capturing`] on a capturing stream; the driver's refusal.
pub fn fill_rows_u32(
    to: &Lease,
    pitch: usize,
    width: usize,
    height: usize,
    value: u32,
    stream: &Stream,
) -> Result<Event<Recording>> {
    let (address, handle) = (to.address(), stream.handle());
    let rows = Rows {
        pitch,
        width,
        height,
    };
    fill_rows(to, rows, 4, stream, "cuMemsetD2D32Async", |driver| {
        // SAFETY: the rows lie inside the lease, which the returned work holds until the device
        // passed the fill.
        unsafe { driver.memset_d2d32_async(address, pitch, value, width, height, handle) }
    })
}

/// Contiguous copies submitted together: one batched call per [`MAX_BATCH_COPIES`] copies
/// between device memory, one call per copy with a page-locked end.
///
/// Copies in one batch are unordered with respect to each other: a batch must
/// never contain overlapping destinations, or a destination that another
/// entry reads. The batch keeps its entries after submission, so a fixed
/// batch can be resubmitted.
#[derive(Clone, Debug, Default)]
pub struct CopyBatch {
    /// `(destination, source)` leases of the copies between device memory.
    device: Vec<(CopyDst, Lease)>,
    /// `(destination, source)` leases of the copies with a page-locked end.
    host: Vec<(CopyDst, Lease)>,
}

impl CopyBatch {
    /// An empty batch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a copy of the bytes `from` lends into the bytes `to` lends (whether kernel-facing
    /// [`Lease`] or base-private [`Lease<crate::ReadWrite>`]). Empty copies are ignored (the
    /// batched call rejects zero sizes).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when the leases differ in length.
    pub fn push<A: Access>(&mut self, to: Lease<A>, from: Lease) -> Result<()> {
        require_same_length(to.bytes(), from.bytes())?;
        if to.bytes() == 0 {
            return Ok(());
        }
        let dst_mem = to.raw_memory();
        let dst = to.into_copy_dst();
        match (dst_mem, from.memory()) {
            (Memory::Device, Memory::Device) => self.device.push((dst, from)),
            _ => self.host.push((dst, from)),
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.device.len() + self.host.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Submits every copy on `stream`, behind the work the stream holds; an empty batch submits
    /// nothing. The copies between device memory are one `cuMemcpyBatchAsync_v2` call per
    /// [`MAX_BATCH_COPIES`] of them, their sources read in stream order; a copy with a
    /// page-locked end is one `cuMemcpyAsync`, which returns at once and reads its source in
    /// stream order. The returned work holds every copy's leases.
    ///
    /// # Errors
    ///
    /// [`Error::Capturing`] on a capturing stream, [`Error::InvalidArgument`] on the legacy NULL
    /// stream; the driver's refusal, after which the copies submitted before it stay held.
    pub fn submit(&self, stream: &Stream) -> Result<Event<Recording>> {
        let mut recording = Event::recording(stream);
        if self.is_empty() {
            return Ok(recording);
        }
        require_batch_stream(stream, BATCH_CALL)?;
        let _scope = stream.enter()?;

        for (to, from) in &self.host {
            trace_copy_raw(stream, to.address(), to.trace_id(), from, true)?;
            recording.hold_erased(to.clone().into_held());
            recording.hold(from.clone());
            // SAFETY: both ends are leased, `recording` holds them from here on, and `_scope`
            // already made `stream`'s context current above.
            unsafe {
                memcpy_async_in_context(to.address(), from.address(), to.bytes() as usize, stream)
            }?;
        }

        for chunk in self.device.chunks(MAX_BATCH_COPIES) {
            let destinations: Vec<u64> = chunk.iter().map(|(to, _)| to.address()).collect();
            let sources: Vec<u64> = chunk.iter().map(|(_, from)| from.address()).collect();
            let sizes: Vec<usize> = chunk.iter().map(|(to, _)| to.bytes() as usize).collect();
            for (to, from) in chunk {
                trace_copy_raw(stream, to.address(), to.trace_id(), from, true)?;
                recording.hold_erased(to.clone().into_held());
                recording.hold(from.clone());
            }
            // SAFETY: every end of the chunk is device memory held by `recording`.
            unsafe { submit_batch(&destinations, &sources, &sizes, stream) }?;
        }
        Ok(recording)
    }
}

const BATCH_CALL: &str = "cuMemcpyBatchAsync_v2";

/// The call a copy with a page-locked or pageable end issues.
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

    // One attribute applies to every entry.
    let mut attributes = sys::CUmemcpyAttributes {
        srcAccessOrder: sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        ..Default::default()
    };

    // SAFETY: the driver reads the host arrays during the call and neither
    // writes nor retains them; the caller guarantees the device ranges.
    driver.check(
        unsafe {
            driver.memcpy_batch_async(
                destinations,
                sources,
                sizes,
                &mut attributes,
                stream.handle(),
            )
        },
        BATCH_CALL,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{DevicePtr, DeviceRange};

    /// A lease over addresses nothing dereferences, of the given kind.
    fn lease(address: u64, bytes: usize, memory: Memory) -> Lease {
        let range = DeviceRange::new(DevicePtr::from_address(address), bytes);
        // SAFETY: nothing copies over the range; the tests only check what a batch accepts.
        unsafe {
            match memory {
                Memory::Device => Lease::new(Arc::new(()), range),
                Memory::PageLocked => Lease::page_locked(Arc::new(()), range),
            }
        }
    }

    /// A copy's ends are leases of exactly the bytes it copies: ends of different lengths are
    /// refused, and a copy of no byte adds nothing.
    #[test]
    fn a_batch_refuses_ends_of_different_lengths() {
        let mut batch = CopyBatch::new();
        assert!(
            batch
                .push(
                    lease(0x1000, 64, Memory::Device),
                    lease(0x2000, 32, Memory::Device)
                )
                .is_err()
        );
        batch
            .push(
                lease(0x1000, 0, Memory::Device),
                lease(0x2000, 0, Memory::Device),
            )
            .unwrap();
        assert!(batch.is_empty());

        batch
            .push(
                lease(0x1000, 64, Memory::Device),
                lease(0x2000, 64, Memory::PageLocked),
            )
            .unwrap();
        batch
            .push(
                lease(0x3000, 64, Memory::Device),
                lease(0x4000, 64, Memory::Device),
            )
            .unwrap();
        assert_eq!(batch.len(), 2);
    }

    /// A pitched copy is accepted only when every row of every layer of each operand lies
    /// inside that operand's lease.
    #[test]
    fn a_pitched_copy_lies_inside_its_leases() {
        let pitched = |source_bytes| Pitched {
            destination: lease(0x10_0000, 3 * 2 * 16, Memory::Device),
            destination_pitch: 16,
            destination_layer: 2,
            source: lease(0x20_0000, source_bytes, Memory::PageLocked),
            source_pitch: 32,
            source_layer: 3,
            width: 16,
            height: 2,
            depth: 3,
        };
        // The source's last row of its last layer starts at (2 * 3 + 1) * 32 = 224.
        let mut batch = PitchedBatch::new();
        batch.push(pitched(224 + 16)).unwrap();
        assert!(batch.push(pitched(224 + 15)).is_err());
        assert_eq!(batch.len(), 1);
    }

    #[test]
    fn pageable_chunks_partitions_transfers_without_gaps_or_overlap() {
        assert!(
            pageable_chunks(0, PAGEABLE_COPY_CHUNK_BYTES)
                .next()
                .is_none()
        );

        let exact: Vec<_> =
            pageable_chunks(2 * PAGEABLE_COPY_CHUNK_BYTES, PAGEABLE_COPY_CHUNK_BYTES).collect();
        assert_eq!(
            exact,
            vec![
                (0, PAGEABLE_COPY_CHUNK_BYTES),
                (PAGEABLE_COPY_CHUNK_BYTES, PAGEABLE_COPY_CHUNK_BYTES),
            ]
        );

        let uneven: Vec<_> = pageable_chunks(
            2 * PAGEABLE_COPY_CHUNK_BYTES + 123,
            PAGEABLE_COPY_CHUNK_BYTES,
        )
        .collect();
        assert_eq!(
            uneven,
            vec![
                (0, PAGEABLE_COPY_CHUNK_BYTES),
                (PAGEABLE_COPY_CHUNK_BYTES, PAGEABLE_COPY_CHUNK_BYTES),
                (2 * PAGEABLE_COPY_CHUNK_BYTES, 123),
            ]
        );
    }
}
