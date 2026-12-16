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
//! `cuMemcpy3DBatchAsync_v2`): batched driver calls with a host end are unstable under concurrent
//! serving load on some driver builds, so any copy with a host end is submitted with its own
//! single-transfer driver call.

mod pitched;
mod sm;

use crate::Background;
use crate::driver::driver;
use crate::memory::lease::{Access, CopyDst, Event, Keeper, Lease, Memory, Recording};
use crate::sys::cuda as sys;
use crate::{CaptureStatus, Error, Point, Result, Stream};

pub use pitched::{Pitched, PitchedBatch};
pub use sm::{SmCopier, SmCopyBatch, SmCopyDesc};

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

/// Records one read end (when `trace_source` is true) and one write end of a copy on `stream` in
/// the memory trace / live ledger.
///
/// Direct-memory copies pass `trace_source = true` so `DeviceModel` validates both `from` and `to`
/// in `Range::Address` space. Page-tracked KV transfers (whose source contents and cross-stream
/// ordering are already validated in `Range::Page` space, and whose source `Lease` is still held
/// by the copy's `Event` for `Rule::Owner`/`Guard`/`Leased`) pass `trace_source = false` so `to`
/// still enforces `Rule::ReadOnly`/`Guard`/`Lease`/`Order`/`Completion` without double-checking
/// the source as an unwritten direct address.
pub(super) fn trace_copy_entry(
    stream_raw: usize,
    to_addr: u64,
    to_trace: u64,
    from: &Lease,
    fill: bool,
    trace_source: bool,
) -> Result<()> {
    if !crate::trace::wants("issue") {
        return Ok(());
    }
    if trace_source {
        crate::trace::try_issue(
            stream_raw,
            crate::trace::Range::Address(from.address()),
            (false, false),
            false,
            from.trace_id(),
        )?;
    }
    crate::trace::try_issue(
        stream_raw,
        crate::trace::Range::Address(to_addr),
        (true, fill),
        false,
        to_trace,
    )?;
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
    trace_copy_entry(stream.raw(), to_addr, to_trace, from, fill, true)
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
/// pinned buffer (`64 KiB`); larger pageable transfers stage through [`crate::PinnedBuffer`]
/// so the copy remains truly asynchronous on the stream without synchronous userspace spinning
/// inside the driver.
const PAGEABLE_ASYNC_STAGE_BYTES: usize = 64 * 1024;

/// Copies the pageable host bytes `from` into the bytes `to` lends (whether kernel-facing
/// [`Lease`] or base-private [`Lease<crate::ReadWrite>`]), behind the work `stream` holds
/// (`cuMemcpyAsync`): the driver or [`crate::PinnedBuffer`] stages the bytes before the call
/// returns, so `from` may be reused at once; the device writes `to` in stream order.
///
/// `from` is pageable memory: page-locked memory is reached through its lease, whose owner never
/// lends it as a slice ([`Lease::page_locked`]).
///
/// A source larger than the driver stages itself goes through the pinned slab pool, which the
/// copy enlarges when the pool has no room.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when the lengths differ; [`Error::Capturing`] on a capturing stream;
/// the driver's refusal.
pub fn copy_from_host<A: Access>(
    background: &Background,
    to: &Lease<A>,
    from: &[u8],
    stream: &Stream,
) -> Result<Event<Recording>> {
    copy_from_host_staged(to, from, stream, |bytes| {
        crate::PinnedBuffer::read_only(background, stream.device(), bytes)
    })
}

/// As [`copy_from_host`], staging a large source through page-locked memory its owner reserved
/// beforehand ([`crate::PinnedBuffer::carve`]), so the copy calls the driver for no allocation
/// and any thread may make it.
///
/// # Errors
///
/// As [`copy_from_host`], and [`Error::PinnedReserve`] when the reserved staging has no room for
/// `from`.
pub fn copy_from_host_reserved<A: Access>(
    to: &Lease<A>,
    from: &[u8],
    stream: &Stream,
) -> Result<Event<Recording>> {
    copy_from_host_staged(to, from, stream, |bytes| {
        crate::PinnedBuffer::carve_read_only(stream.device(), bytes)
    })
}

/// The copy of [`copy_from_host`] through the staging `stage` hands for a source the driver does
/// not stage itself.
fn copy_from_host_staged<A: Access>(
    to: &Lease<A>,
    from: &[u8],
    stream: &Stream,
    stage: impl FnOnce(usize) -> Result<crate::PinnedBuffer>,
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
        // Stage through a pinned buffer so the H2D transfer stays purely asynchronous on `stream`
        // without synchronizing or busy-spinning inside `cuMemcpyAsync`.
        let mut staged = stage(from.len())?;
        // SAFETY: `staged` is freshly carved and not yet visible to any GPU stream.
        unsafe { staged.as_mut_slice() }.copy_from_slice(from);
        let staged = std::sync::Arc::new(staged);
        let src_lease = staged.lease();
        // SAFETY: both `to` and `src_lease` are held by `recording` until `stream` passes the copy.
        unsafe { memcpy_async(to.raw_address(), src_lease.address(), from.len(), stream) }?;
        recording.hold(src_lease);
    }
    recording.hold(to.clone());
    Ok(recording)
}

/// Copies the bytes `from` lends into the pageable host bytes `to`, behind the work `stream`
/// holds, and returns once they are there: a copy into pageable memory completes before the call
/// returns, and a point recorded behind it is observed before this returns. The copy stages
/// through the pinned slab pool, which it enlarges when the pool has no room.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when the lengths differ; [`Error::Capturing`] on a capturing stream;
/// the driver's refusal, or a device fault reported for the work the stream held.
pub fn copy_to_host(
    background: &Background,
    to: &mut [u8],
    from: &Lease,
    stream: &Stream,
) -> Result<()> {
    copy_to_host_staged(to, from, stream, |bytes| {
        crate::PinnedBuffer::new(background, stream.device(), bytes)
    })
}

/// As [`copy_to_host`], staging through page-locked memory its owner reserved beforehand
/// ([`crate::PinnedBuffer::carve`]), so the copy calls the driver for no allocation and any
/// thread may make it.
///
/// # Errors
///
/// As [`copy_to_host`], and [`Error::PinnedReserve`] when the reserved staging has no room for
/// `to`.
pub fn copy_to_host_reserved(to: &mut [u8], from: &Lease, stream: &Stream) -> Result<()> {
    copy_to_host_staged(to, from, stream, |bytes| {
        crate::PinnedBuffer::carve(stream.device(), bytes)
    })
}

/// The copy of [`copy_to_host`] through the staging `stage` hands for its bytes.
fn copy_to_host_staged(
    to: &mut [u8],
    from: &Lease,
    stream: &Stream,
    stage: impl FnOnce(usize) -> Result<crate::PinnedBuffer>,
) -> Result<()> {
    require_same_length(to.len() as u64, from.bytes())?;
    stream.require_eager(ENTRY_CALL)?;
    if to.is_empty() {
        return Ok(());
    }

    trace_read(stream, from)?;
    // Bounce through a pinned buffer and wait via an OS-blocking stream point
    // (`CU_EVENT_BLOCKING_SYNC`) so D2H readback never busy-spins inside synchronous pageable
    // `cuMemcpyAsync`.
    let staged = stage(to.len())?;
    // SAFETY: `staged` is live and exclusively owned until the blocking point below completes.
    unsafe { memcpy_async(staged.address(), from.address(), to.len(), stream) }?;
    Point::record_blocking(stream)?.wait()?;
    // SAFETY: the blocking point behind the D2H copy completed above.
    to.copy_from_slice(unsafe { staged.as_slice() });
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

/// Contiguous copies submitted together: one batched call per [`COPY_BATCH_CAPACITY`] copies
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

/// Sorts and merges adjacent contiguous `(destination, source)` copy pairs sharing the same
/// backing owners, memory attributes, and permission regions.
///
/// Safe because [`CopyBatch`] requires all destinations in a batch to be disjoint and never read
/// by another entry in the same batch.
fn coalesce_copy_pairs(pairs: &[(CopyDst, Lease)]) -> Vec<(CopyDst, Lease)> {
    if pairs.len() <= 1 {
        return pairs.to_vec();
    }
    let mut sorted = pairs.to_vec();
    sorted.sort_unstable_by_key(|(to, from)| (to.address(), from.address()));
    let mut merged: Vec<(CopyDst, Lease)> = Vec::with_capacity(sorted.len());
    let mut prev_to_region: crate::memory::lease::CachedRegionBounds = None;
    let mut prev_from_region: crate::memory::lease::CachedRegionBounds = None;
    for (to, from) in sorted {
        if let Some((prev_to, prev_from)) = merged.last_mut()
            && prev_to
                .address()
                .checked_add(prev_to.bytes())
                .is_some_and(|end| end == to.address())
            && prev_from
                .raw_address()
                .checked_add(prev_from.bytes())
                .is_some_and(|end| end == from.raw_address())
            && let Some(merged_to) = prev_to.merge_contiguous_cached(&to, &mut prev_to_region)
            && let Some(merged_from) =
                prev_from.merge_contiguous_cached(&from, None, &mut prev_from_region)
        {
            *prev_to = merged_to;
            *prev_from = merged_from;
            continue;
        }
        prev_to_region = None;
        prev_from_region = None;
        merged.push((to, from));
    }
    merged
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
    /// [`COPY_BATCH_CAPACITY`] of them, their sources read in stream order; a copy with a
    /// page-locked end is one `cuMemcpyAsync`, which returns at once and reads its source in
    /// stream order. The returned work holds every copy's leases.
    ///
    /// # Errors
    ///
    /// [`Error::Capturing`] on a capturing stream, [`Error::InvalidArgument`] on the legacy NULL
    /// stream; the driver's refusal, after which the copies submitted before it stay held.
    pub fn submit(&self, stream: &Stream) -> Result<Event<Recording>> {
        self.submit_impl(stream, 0, None, true)
    }

    /// Like [`Self::submit`], for page-tracked KV transfers whose source contents and cross-stream
    /// ordering are already recorded in `Range::Page` space.
    ///
    /// Every source and destination [`Lease`] is still held until completion (`Rule::Owner`,
    /// `Rule::Guard`, `Rule::Leased`), and every destination write is still traced in
    /// `Range::Address` space (`Rule::ReadOnly`, `Rule::Guard`, `Rule::Lease`, `Rule::Order`,
    /// `Rule::Completion`).
    pub fn submit_paged(&self, stream: &Stream) -> Result<Event<Recording>> {
        self.submit_impl(stream, 0, None, false)
    }

    /// Submits every copy on `stream` with explicit `CUmemcpyAttributes::flags`, optional
    /// background [`crate::driver_gate`] pacing, and caller-controlled source address-space
    /// tracing (`trace_source = false` for page-tracked KV/state arenas; used by
    /// [`crate::runtime::CopyEngine`]).
    pub(crate) fn submit_with(
        &self,
        stream: &Stream,
        flags: u32,
        background: Option<&Background>,
        trace_source: bool,
    ) -> Result<Event<Recording>> {
        self.submit_impl(stream, flags, background, trace_source)
    }

    fn submit_impl(
        &self,
        stream: &Stream,
        flags: u32,
        background: Option<&Background>,
        trace_source: bool,
    ) -> Result<Event<Recording>> {
        let mut recording = Event::recording(stream);
        if self.is_empty() {
            return Ok(recording);
        }
        require_batch_stream(stream, BATCH_CALL)?;
        let _scope = stream.enter()?;

        let host = coalesce_copy_pairs(&self.host);
        for (to, from) in host {
            trace_copy_entry(
                stream.raw(),
                to.address(),
                to.trace_id(),
                &from,
                true,
                trace_source,
            )?;
            let dst_addr = to.address();
            let src_addr = from.address();
            let bytes = to.bytes() as usize;
            recording.hold_erased(to.into_held());
            recording.hold(from);
            let _gate = background.map(|bg| crate::driver_gate::enter_driver_op(bg, ENTRY_CALL));
            // SAFETY: both ends are leased, `recording` holds them from here on, and `_scope`
            // already made `stream`'s context current above.
            unsafe { memcpy_async_in_context(dst_addr, src_addr, bytes, stream) }?;
        }

        let device = coalesce_copy_pairs(&self.device);
        for chunk in device.chunks(COPY_BATCH_CAPACITY) {
            let destinations: Vec<u64> = chunk.iter().map(|(to, _)| to.address()).collect();
            let sources: Vec<u64> = chunk.iter().map(|(_, from)| from.address()).collect();
            let sizes: Vec<usize> = chunk.iter().map(|(to, _)| to.bytes() as usize).collect();
            for (to, from) in chunk {
                trace_copy_entry(
                    stream.raw(),
                    to.address(),
                    to.trace_id(),
                    from,
                    true,
                    trace_source,
                )?;
                recording.hold_erased(to.clone().into_held());
                recording.hold(from.clone());
            }
            let _gate = background.map(|bg| crate::driver_gate::enter_driver_op(bg, BATCH_CALL));
            // SAFETY: every end of the chunk is device memory held by `recording`.
            unsafe { submit_batch(&destinations, &sources, &sizes, flags, stream) }?;
        }
        Ok(recording)
    }
}

const BATCH_CALL: &str = "cuMemcpyBatchAsync_v2";

/// The call a copy with a page-locked or pageable end issues.
const ENTRY_CALL: &str = "cuMemcpyAsync";

/// Maximum entries passed to a single `cuMemcpyBatchAsync_v2` / `cuMemcpy3DBatchAsync_v2` call.
pub const COPY_BATCH_CAPACITY: usize = 256;

/// Submits parallel arrays of contiguous copies between device storage with
/// one batched call, their sources read in stream order.
///
/// # Safety
/// As for [`CopyBatch::submit`]; the stream's context is current.
unsafe fn submit_batch(
    destinations: &[u64],
    sources: &[u64],
    sizes: &[usize],
    flags: u32,
    stream: &Stream,
) -> Result<()> {
    let driver = driver()?;

    // One attribute applies to every entry.
    let mut attributes = sys::CUmemcpyAttributes {
        srcAccessOrder: sys::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        flags,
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

    /// Contiguous host and device copy entries sharing backing owners coalesce into single runs,
    /// while non-contiguous entries remain separate.
    #[test]
    fn a_batch_coalesces_contiguous_host_and_device_copies() {
        let dst_owner = Arc::new(());
        let src_owner = Arc::new(());
        let mk = |owner: &Arc<()>, addr: u64, bytes: usize, memory: Memory| {
            let range = DeviceRange::new(DevicePtr::from_address(addr), bytes);
            // SAFETY: synthetic addresses for coalescing logic only; never dereferenced.
            unsafe {
                match memory {
                    Memory::Device => Lease::new(Arc::clone(owner), range),
                    Memory::PageLocked => Lease::page_locked(Arc::clone(owner), range),
                }
            }
        };

        let mut batch = CopyBatch::new();
        // Out-of-order contiguous host run [0x1000..0x3000) <- [0x8000..0xA000) plus a gap entry.
        batch
            .push(
                mk(&dst_owner, 0x2000, 0x1000, Memory::PageLocked),
                mk(&src_owner, 0x9000, 0x1000, Memory::Device),
            )
            .unwrap();
        batch
            .push(
                mk(&dst_owner, 0x1000, 0x1000, Memory::PageLocked),
                mk(&src_owner, 0x8000, 0x1000, Memory::Device),
            )
            .unwrap();
        batch
            .push(
                mk(&dst_owner, 0x5000, 0x1000, Memory::PageLocked),
                mk(&src_owner, 0xC000, 0x1000, Memory::Device),
            )
            .unwrap();

        let coalesced = coalesce_copy_pairs(&batch.host);
        assert_eq!(coalesced.len(), 2);
        assert_eq!(coalesced[0].0.address(), 0x1000);
        assert_eq!(coalesced[0].0.bytes(), 0x2000);
        assert_eq!(coalesced[0].1.address(), 0x8000);
        assert_eq!(coalesced[0].1.bytes(), 0x2000);
        assert_eq!(coalesced[1].0.address(), 0x5000);
        assert_eq!(coalesced[1].0.bytes(), 0x1000);
    }

    /// Child helper invoked under `HLSE_DEVICE_LEDGER=1` (`Mode::Enforce`) by
    /// [`paged_copy_tracing_under_live_device_ledger`]:
    /// 1. A page-tracked move whose source was written in `Range::Page` space (e.g. a forward
    ///    write to `MutableArena`) passes `Range::Page` read/write + `trace_copy_entry(..., false)`
    ///    on a `ReadWrite` destination with 0 refusals, while keeping `Rule::Leased` active on the
    ///    source lease.
    /// 2. `trace_copy_entry(..., false)` on a `ReadOnly` destination still refuses `Rule::ReadOnly`.
    /// 3. Direct `trace_copy_entry(..., true)` on an unwritten `ReadWrite` source still refuses
    ///    `Rule::Unwritten`, and reading an unwritten `Range::Page` still refuses `Rule::Unwritten`.
    #[test]
    #[ignore = "[hw:helper] child helper invoked by paged_copy_tracing_under_live_device_ledger"]
    fn paged_copy_tracing_live_device_ledger_child() {
        if std::env::var("HLSE_TEST_PAGED_COPY_LEDGER_CHILD").as_deref() != Ok("1") {
            return;
        }
        use crate::ledger::{DeviceRuleError, Rule};
        use crate::regions::RegionAccess;
        use crate::trace::{self, Range};

        let stream_raw = 0x8888_0001usize;
        let owner = Arc::new(());

        let rw_base = 0x0610_0000_0000_u64;
        let ro_base = 0x0620_0000_0000_u64;
        let rw_alias_base = 0x0630_0000_0000_u64;
        let seg_bytes = 0x100_0000_u64;

        trace::map_range(Range::Address(rw_base), seg_bytes, RegionAccess::ReadWrite);
        trace::map_range(Range::Address(ro_base), seg_bytes, RegionAccess::ReadOnly);
        trace::map_range(
            Range::Address(rw_alias_base),
            seg_bytes,
            RegionAccess::ReadWrite,
        );

        let page_off = 0x38_0000_u64;
        let page_bytes = 0x18_0000_usize;
        let src_page = Range::Page {
            base: rw_base,
            arena: 0,
            offset: page_off,
        };
        let dst_page = Range::Page {
            base: rw_base,
            arena: 1,
            offset: 0,
        };
        let unwritten_page = Range::Page {
            base: rw_base,
            arena: 0,
            offset: page_off + page_bytes as u64,
        };

        // 1. Place & initialize `src_page` in `Range::Page` space (as `sync_entries` + forward do),
        //    leaving `Range::Address(rw_base + page_off)` unwritten in direct address space.
        trace::try_place_batch(&[src_page]).expect("place src_page");
        trace::try_issue(stream_raw, src_page, (true, true), false, 0).expect("fill src_page");

        // SAFETY: synthetic pure-CPU mapped range; never dereferenced.
        let src_lease = unsafe {
            Lease::new(
                Arc::clone(&owner),
                DeviceRange::new(DevicePtr::from_address(rw_base + page_off), page_bytes),
            )
        };
        // SAFETY: synthetic pure-CPU mapped writable alias; never dereferenced.
        let dst_rw_lease = unsafe {
            Lease::new_read_write(
                Arc::clone(&owner),
                DeviceRange::new(DevicePtr::from_address(rw_alias_base), page_bytes),
            )
        };
        // SAFETY: synthetic pure-CPU mapped read-only range; never dereferenced.
        let dst_ro_lease = unsafe {
            Lease::new(
                Arc::clone(&owner),
                DeviceRange::new(DevicePtr::from_address(ro_base), page_bytes),
            )
        };

        // Page-tracked move: `Range::Page` checks `src_page` written + `dst_page` fill;
        // `trace_copy_entry(..., false)` validates `dst_rw_lease` without double-checking `src`
        // as an unwritten direct address.
        trace::try_issue(stream_raw, src_page, (false, false), true, 0).expect("read src_page");
        trace::try_issue(stream_raw, dst_page, (true, true), true, 0).expect("fill dst_page");
        trace_copy_entry(
            stream_raw,
            dst_rw_lease.raw_address(),
            dst_rw_lease.trace_id(),
            &src_lease,
            true,
            false,
        )
        .expect("page-tracked copy into rw alias must pass");

        let pt = trace::try_record(stream_raw).expect("record point");
        trace::try_observe(pt).expect("observe point");
        let conformance = trace::conformance();
        let dm = conformance
            .iter()
            .find(|c| c.checker == "device_model")
            .expect("device_model active");
        assert_eq!(
            dm.refusals, 0,
            "valid page-tracked copy must incur 0 refusals: {:?}",
            dm.refused
        );

        // 2. Writing to a `ReadOnly` destination through `trace_copy_entry(..., false)` must still
        //    refuse `Rule::ReadOnly`.
        let ro_err = trace_copy_entry(
            stream_raw,
            dst_ro_lease.raw_address(),
            dst_ro_lease.trace_id(),
            &src_lease,
            true,
            false,
        )
        .expect_err("page-tracked copy into ReadOnly VA must refuse ReadOnly");
        assert!(
            matches!(
                ro_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::ReadOnly
                })
            ),
            "expected Rule::ReadOnly, got {ro_err:?}"
        );

        // 3. Direct copy (`trace_source = true`) on the exact same unwritten direct source must
        //    still refuse `Rule::Unwritten`, and reading an unwritten `Range::Page` must still
        //    refuse `Rule::Unwritten`.
        let direct_err = trace_copy_entry(
            stream_raw,
            dst_rw_lease.raw_address(),
            dst_rw_lease.trace_id(),
            &src_lease,
            true,
            true,
        )
        .expect_err("direct copy from unwritten ReadWrite source must refuse Unwritten");
        assert!(
            matches!(
                direct_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::Unwritten
                })
            ),
            "expected Rule::Unwritten, got {direct_err:?}"
        );
        let page_err = trace::try_issue(stream_raw, unwritten_page, (false, false), true, 0)
            .expect_err("reading unwritten Range::Page must refuse Unwritten");
        assert!(
            matches!(
                page_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::Unwritten
                })
            ),
            "expected page Rule::Unwritten, got {page_err:?}"
        );

        // 4. Unmapping `rw_base` while `src_lease` is held must still refuse `Rule::Leased`.
        trace::release(Range::Address(rw_base));
        trace::unmap(Range::Address(rw_base));
        let leased_err = trace::try_record(stream_raw)
            .expect_err("unmapping source segment while src_lease lives must refuse Leased");
        assert!(
            matches!(
                leased_err,
                Error::Ledger(DeviceRuleError {
                    op: "unmap",
                    rule: Rule::Leased
                })
            ),
            "expected Rule::Leased, got {leased_err:?}"
        );

        drop(src_lease);
        drop(dst_rw_lease);
        drop(dst_ro_lease);
    }

    #[test]
    fn paged_copy_tracing_under_live_device_ledger() {
        let exe = std::env::current_exe().expect("current test binary");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "memory::copy::tests::paged_copy_tracing_live_device_ledger_child",
                "--ignored",
                "--nocapture",
            ])
            .env(crate::ledger::ENV, "1")
            .env("HLSE_TEST_PAGED_COPY_LEDGER_CHILD", "1")
            .status()
            .expect("spawn paged copy live ledger child");
        assert!(
            status.success(),
            "paged_copy_tracing_live_device_ledger_child failed: {status}"
        );
    }
}
