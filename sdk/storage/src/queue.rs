//! Dual-lane lock-free queue pair between a scheduler and the buffer pool: physically separate
//! hot (online step) and cold (background maintenance) submission and completion rings in one
//! shared memory object, with shared registers and one eventfd doorbell per end.
//!
//! One memfd holds a header, eight cache-line-separated ring indices, doorbell words, registers,
//! and four SPSC rings:
//! - Ring 0 (`HotSub`): engine → buffer pool online step requests;
//! - Ring 1 (`HotComp`): buffer pool → engine online completions and upcalls;
//! - Ring 2 (`ColdSub`): engine → buffer pool maintenance requests (`List`, `Evict`, `SetTarget`);
//! - Ring 3 (`ColdComp`): buffer pool → engine maintenance completions.
//!
//! Each ring has one producer index and one consumer index written by opposite ends on separate
//! cache-line separations, so neither side takes a lock and a saturated cold maintenance ring
//! never head-of-line blocks hot step submissions or completions.
//!
//! A record is an 8-byte length word followed by its bytes, padded to an 8-byte boundary. An index
//! counts total bytes ever produced or consumed on that ring, so bytes currently buffered are
//! `produced.wrapping_sub(consumed)`.
//!
//! **Doorbells.** Both ends share one eventfd doorbell each ([`QueueDescriptors`], unchanged
//! 3-FD wire shape). Each end declares the [`Interest`] bits it sleeps on (`HOT_RECORDS`,
//! `HOT_ROOM`, `COLD_RECORDS`, `COLD_ROOM`, `REGISTERS`) and checks the other end's monotonically
//! incremented per-kind publication counters across a `SeqCst` fence ([`QueuePair::arm`]). A busy
//! peer incurs zero syscalls, at most one eventfd write occurs per sleep, and no publication races
//! lost wakeups.
//!
//! **v4 Memory Layout** (bytes from start of memfd, native 64-bit words, separation `S`):
//! - `0`: `MAGIC` (`0x756e_6973_7170_0004`)
//! - `8`: `hot_ring_bytes`
//! - `16`: `cold_ring_bytes`
//! - `24`: `registers`
//! - `32`: `separation` (`S`)
//! - `1S..8S`: 8 ring indices (`HotSub` prod/cons, `HotComp` prod/cons, `ColdSub` prod/cons,
//!   `ColdComp` prod/cons)
//! - `9S`: buffer pool declared interest; `10S`: engine → pool signal counters (5 words)
//! - `11S`: engine declared interest; `12S`: pool → engine signal counters (5 words)
//! - `13S`: `registers` × 8-byte atomic registers
//! - next multiple of `S`: `HotSub` (`hot_ring_bytes`), `HotComp` (`hot_ring_bytes`),
//!   `ColdSub` (`cold_ring_bytes`), `ColdComp` (`cold_ring_bytes`).

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::time::{Duration, Instant};

use rustix::event::{EventfdFlags, PollFd, PollFlags, Timespec, eventfd, poll};
use rustix::fs::{MemfdFlags, fstat, ftruncate, memfd_create};

use crate::{Error, Result};

/// Identifies the v4 dual-lane layout; any other magic is refused.
const MAGIC: u64 = 0x756e_6973_7170_0004;

/// Cache-line separation of words written by opposite ends, preventing false sharing and
/// adjacent-line prefetcher ping-pong (128 bytes on x86-64 and AArch64).
pub const SEPARATION: usize = std::mem::align_of::<crossbeam_utils::CachePadded<u8>>();

/// Header word offsets (bytes from start of memfd).
const HEADER_HOT_RING_BYTES: usize = 8;
const HEADER_COLD_RING_BYTES: usize = 16;
const HEADER_REGISTERS: usize = 24;
const HEADER_SEPARATION: usize = 32;
const HEADER_BYTES: usize = 40;

/// Four SPSC rings inside one memfd: hot submission, hot completion, cold submission, cold
/// completion.
const RING_COUNT: usize = 4;
const HOT_SUB: usize = 0;
const HOT_COMP: usize = 1;
const COLD_SUB: usize = 2;
const COLD_COMP: usize = 3;

/// Separations layout: header at `0`, 8 ring indices at `1..9`, 4 doorbell slots at `9..13`,
/// registers from `13`.
const INDICES: usize = 1;
const DOORBELLS: usize = INDICES + RING_COUNT * 2;
const REGISTERS: usize = DOORBELLS + 4;

/// Where the registers begin in a layout of separation `separation`.
fn registers_at(separation: usize) -> Option<usize> {
    separation.checked_mul(REGISTERS)
}

/// Where the four ring buffers begin: the next multiple of `separation` after the registers.
fn rings_at(separation: usize, registers: usize) -> Option<usize> {
    registers
        .checked_mul(8)?
        .checked_add(registers_at(separation)?)?
        .checked_next_multiple_of(separation)
}

/// Total mapped byte length for `(separation, registers, hot_ring_bytes, cold_ring_bytes)`.
fn total_bytes(
    separation: usize,
    registers: usize,
    hot_ring_bytes: usize,
    cold_ring_bytes: usize,
) -> Option<usize> {
    let rings = rings_at(separation, registers)?;
    let hot_pair = hot_ring_bytes.checked_mul(2)?;
    let cold_pair = cold_ring_bytes.checked_mul(2)?;
    rings.checked_add(hot_pair)?.checked_add(cold_pair)
}

/// The bytes of a record's length word in every queue ring.
pub const LENGTH_WORD: usize = 8;

/// Internal alias for [`LENGTH_WORD`].
const LENGTH: usize = LENGTH_WORD;

/// Doorbell end indices.
const POOL: usize = 0;
const ENGINE: usize = 1;

/// Number of distinct publication kinds tracked per end (matching individual bits of [`Interest`]).
const KINDS: usize = 5;

/// Priority lane of a [`QueuePair`]: physically separate SPSC submission and completion rings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lane {
    /// Latency-critical online serving requests and completions (`Attach`, `Detach`, `Grow`,
    /// `Commit`, `Pin`, `Release`, `Reply`, `Moved`, `Take`, `Import`, `Advance`, etc.).
    Hot = 0,
    /// Background/maintenance requests and completions (`List`, `Evict`, `SetTarget`, etc.)
    /// physically isolated so bulk queues never head-of-line block [`Lane::Hot`].
    Cold = 1,
}

impl Lane {
    const fn index(self) -> usize {
        self as usize
    }

    const fn record_interest(self) -> Interest {
        match self {
            Self::Hot => Interest::HOT_RECORDS,
            Self::Cold => Interest::COLD_RECORDS,
        }
    }

    const fn room_interest(self) -> Interest {
        match self {
            Self::Hot => Interest::HOT_ROOM,
            Self::Cold => Interest::COLD_ROOM,
        }
    }
}

bitflags::bitflags! {
    /// Publication kinds an end waits for when arming its doorbell ([`QueuePair::arm`]).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct Interest: u64 {
        /// A record arrived on the hot-lane ring this end reads.
        const HOT_RECORDS = 1 << 0;
        /// Room opened on the hot-lane ring this end writes.
        const HOT_ROOM = 1 << 1;
        /// A record arrived on the cold-lane ring this end reads.
        const COLD_RECORDS = 1 << 2;
        /// Room opened on the cold-lane ring this end writes.
        const COLD_ROOM = 1 << 3;
        /// Registers were updated by the peer ([`QueuePair::notify_registers`]).
        const REGISTERS = 1 << 4;

        /// Either lane has a newly written record to read.
        const RECORDS = Self::HOT_RECORDS.bits() | Self::COLD_RECORDS.bits();
        /// Either lane opened newly freed room to write.
        const ROOM = Self::HOT_ROOM.bits() | Self::COLD_ROOM.bits();
    }
}

/// Snapshot of publication counters observed by one end ([`QueuePair::signals`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Signals([u64; KINDS]);

/// Descriptors carrying one queue pair across processes or `exec`: shared memory memfd plus one
/// eventfd doorbell per end.
#[derive(Debug)]
pub struct QueueDescriptors {
    pub memory: OwnedFd,
    pub pool: OwnedFd,
    pub engine: OwnedFd,
}

impl QueueDescriptors {
    /// Number of descriptors carried per queue pair.
    pub const COUNT: usize = 3;

    /// Descriptors in wire transfer order: shared memory, pool doorbell, engine doorbell.
    pub fn into_array(self) -> [OwnedFd; Self::COUNT] {
        [self.memory, self.pool, self.engine]
    }

    /// Consumes the next queue pair's descriptors from `received`.
    pub fn take(received: &mut impl Iterator<Item = OwnedFd>) -> Option<Self> {
        Some(Self {
            memory: received.next()?,
            pool: received.next()?,
            engine: received.next()?,
        })
    }
}

/// RAII shared read/write `mmap` of a queue pair's backing memfd.
struct SharedMapping {
    base: NonNull<u8>,
    bytes: usize,
}

impl SharedMapping {
    fn map(memory: &OwnedFd, bytes: usize) -> Result<Self> {
        // SAFETY: shared mapping of an owned memfd; `Drop` unmaps the exact length.
        let address = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                bytes,
                rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE,
                rustix::mm::MapFlags::SHARED,
                memory,
                0,
            )
        }
        .map_err(io::Error::from)?;
        let base = NonNull::new(address.cast())
            .ok_or_else(|| Error::Protocol("mmap returned a null address".into()))?;
        Ok(Self { base, bytes })
    }

    fn check_u64_slot(&self, offset: usize) {
        assert!(
            offset.is_multiple_of(8) && offset.checked_add(8).is_some_and(|end| end <= self.bytes),
            "queue shared-memory u64 access at offset {offset} out of bounds or unaligned for {} bytes",
            self.bytes
        );
    }

    fn atomic_u64(&self, offset: usize) -> &AtomicU64 {
        self.check_u64_slot(offset);
        // SAFETY: alignment and bounds checked above; mapping outlives `&self`.
        unsafe { &*self.base.as_ptr().add(offset).cast::<AtomicU64>() }
    }

    fn read_u64(&self, offset: usize) -> u64 {
        self.check_u64_slot(offset);
        // SAFETY: alignment and bounds checked above.
        unsafe { self.base.as_ptr().add(offset).cast::<u64>().read() }
    }

    fn write_u64(&self, offset: usize, value: u64) {
        self.check_u64_slot(offset);
        // SAFETY: alignment and bounds checked above.
        unsafe { self.base.as_ptr().add(offset).cast::<u64>().write(value) };
    }

    fn copy_from(&self, offset: usize, src: &[u8]) {
        assert!(
            offset
                .checked_add(src.len())
                .is_some_and(|end| end <= self.bytes),
            "queue write [{offset}, +{}) exceeds {} bytes",
            src.len(),
            self.bytes
        );
        // SAFETY: bounds verified above; `src` cannot overlap this shared mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.base.as_ptr().add(offset), src.len());
        }
    }

    fn copy_to(&self, offset: usize, dst: &mut [u8]) {
        assert!(
            offset
                .checked_add(dst.len())
                .is_some_and(|end| end <= self.bytes),
            "queue read [{offset}, +{}) exceeds {} bytes",
            dst.len(),
            self.bytes
        );
        // SAFETY: bounds verified above; `dst` cannot overlap this shared mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.base.as_ptr().add(offset),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
    }
}

impl Drop for SharedMapping {
    fn drop(&mut self) {
        // SAFETY: exact length created by `SharedMapping::map`.
        let _ = unsafe { rustix::mm::munmap(self.base.as_ptr().cast(), self.bytes) };
    }
}

/// One end of a v4 dual-lane lock-free queue pair.
pub struct QueuePair {
    mapping: SharedMapping,
    memory: OwnedFd,
    doorbells: [OwnedFd; 2],

    /// Ring byte capacities per lane (`[hot, cold]`), each a power of two >= 64.
    ring_bytes: [usize; 2],
    registers: usize,
    separation: usize,
    /// Start offset of `HotSub`; `HotComp`, `ColdSub`, `ColdComp` follow contiguously.
    rings: usize,

    engine: bool,
    /// Private producer/consumer byte cursors per lane (`[hot, cold]`).
    produced: [u64; 2],
    consumed: [u64; 2],
}

// SAFETY: shared memory is touched only through atomics and bounded copies; `&mut self` keeps
// each end's ring cursors single-threaded.
unsafe impl Send for QueuePair {}

impl QueuePair {
    /// Creates a v4 dual-lane queue pair with equal `ring_bytes` on both hot and cold lanes and
    /// `registers` atomic register words, returning the buffer pool's end.
    pub fn create(ring_bytes: usize, registers: usize) -> Result<Self> {
        Self::create_dual(ring_bytes, ring_bytes, registers)
    }

    /// Creates a v4 dual-lane queue pair with independent `hot_ring_bytes` and `cold_ring_bytes`
    /// capacities (each a power of two of at least 64) and `registers` register words, returning
    /// the buffer pool's end.
    pub fn create_dual(
        hot_ring_bytes: usize,
        cold_ring_bytes: usize,
        registers: usize,
    ) -> Result<Self> {
        for (label, size) in [("hot", hot_ring_bytes), ("cold", cold_ring_bytes)] {
            if !size.is_power_of_two() || size < 64 {
                return Err(Error::Protocol(format!(
                    "a {label} ring of {size} bytes is not a power of two of at least 64"
                )));
            }
        }
        let rings = rings_at(SEPARATION, registers)
            .ok_or_else(|| Error::Protocol(format!("{registers} registers overflow a layout")))?;
        let bytes = total_bytes(SEPARATION, registers, hot_ring_bytes, cold_ring_bytes)
            .ok_or_else(|| {
                Error::Protocol(format!(
                    "rings ({hot_ring_bytes}/{cold_ring_bytes} bytes) with {registers} registers overflow a layout"
                ))
            })?;

        let memory =
            memfd_create(c"hlse-queue-pair", MemfdFlags::CLOEXEC).map_err(io::Error::from)?;
        ftruncate(&memory, bytes as u64).map_err(io::Error::from)?;
        let doorbells = [doorbell()?, doorbell()?];

        let mapping = SharedMapping::map(&memory, bytes)?;
        mapping.write_u64(HEADER_HOT_RING_BYTES, hot_ring_bytes as u64);
        mapping.write_u64(HEADER_COLD_RING_BYTES, cold_ring_bytes as u64);
        mapping.write_u64(HEADER_REGISTERS, registers as u64);
        mapping.write_u64(HEADER_SEPARATION, SEPARATION as u64);
        mapping.write_u64(0, MAGIC);
        Ok(Self {
            mapping,
            memory,
            doorbells,
            ring_bytes: [hot_ring_bytes, cold_ring_bytes],
            registers,
            separation: SEPARATION,
            rings,
            engine: false,
            produced: [0; 2],
            consumed: [0; 2],
        })
    }

    /// Maps an existing v4 dual-lane queue pair as the engine's end (`engine = true`) or the
    /// buffer pool's end (`engine = false`), resuming from the published cursors on both lanes.
    pub fn open(descriptors: QueueDescriptors, engine: bool) -> Result<Self> {
        let QueueDescriptors {
            memory,
            pool,
            engine: engine_doorbell,
        } = descriptors;
        let stat = fstat(&memory).map_err(io::Error::from)?;
        let bytes = usize::try_from(stat.st_size).map_err(|_| {
            Error::Protocol(format!(
                "a queue pair of {} bytes has no header",
                stat.st_size
            ))
        })?;
        if bytes < HEADER_BYTES {
            return Err(Error::Protocol(format!(
                "a queue pair of {bytes} bytes has no header"
            )));
        }

        let mapping = SharedMapping::map(&memory, bytes)?;
        let magic = mapping.read_u64(0);
        let hot_ring_bytes = mapping.read_u64(HEADER_HOT_RING_BYTES) as usize;
        let cold_ring_bytes = mapping.read_u64(HEADER_COLD_RING_BYTES) as usize;
        let registers = mapping.read_u64(HEADER_REGISTERS) as usize;
        let separation = mapping.read_u64(HEADER_SEPARATION) as usize;
        let separated =
            separation.is_power_of_two() && separation >= HEADER_BYTES && separation >= KINDS * 8;
        let rings = separated.then(|| rings_at(separation, registers)).flatten();
        let fits = separated
            && total_bytes(separation, registers, hot_ring_bytes, cold_ring_bytes)
                .is_some_and(|total| total == bytes);
        if magic != MAGIC
            || !hot_ring_bytes.is_power_of_two()
            || hot_ring_bytes < 64
            || !cold_ring_bytes.is_power_of_two()
            || cold_ring_bytes < 64
            || !fits
        {
            return Err(Error::Protocol(
                "the memory is not a v4 dual-lane queue pair of this layout".into(),
            ));
        }

        let mut pair = Self {
            mapping,
            memory,
            doorbells: [pool, engine_doorbell],
            ring_bytes: [hot_ring_bytes, cold_ring_bytes],
            registers,
            separation,
            rings: rings.unwrap_or_default(),
            engine,
            produced: [0; 2],
            consumed: [0; 2],
        };
        for lane in [Lane::Hot, Lane::Cold] {
            let li = lane.index();
            pair.produced[li] = pair.index(pair.writes(lane), false).load(Ordering::Acquire);
            pair.consumed[li] = pair.index(pair.reads(lane), true).load(Ordering::Acquire);
            if !pair.produced[li].is_multiple_of(8) || !pair.consumed[li].is_multiple_of(8) {
                return Err(Error::Protocol(format!(
                    "a queue pair's {lane:?} lane indices (produced={}, consumed={}) are not 8-byte aligned",
                    pair.produced[li], pair.consumed[li]
                )));
            }
        }
        Ok(pair)
    }

    /// Borrowed descriptors in wire order (`[memory, pool_doorbell, engine_doorbell]`).
    pub fn descriptors(&self) -> [BorrowedFd<'_>; QueueDescriptors::COUNT] {
        [
            self.memory.as_fd(),
            self.doorbells[POOL].as_fd(),
            self.doorbells[ENGINE].as_fd(),
        ]
    }

    /// Duplicates all three descriptors for handoff to a peer or `exec` successor.
    pub fn duplicate(&self) -> Result<QueueDescriptors> {
        Ok(QueueDescriptors {
            memory: self.memory.try_clone()?,
            pool: self.doorbells[POOL].try_clone()?,
            engine: self.doorbells[ENGINE].try_clone()?,
        })
    }

    /// Largest single record accepted on `lane`.
    pub fn max_record_on(&self, lane: Lane) -> usize {
        self.ring_bytes[lane.index()] - LENGTH
    }

    /// Largest single record accepted on the hot lane.
    pub fn max_record(&self) -> usize {
        self.max_record_on(Lane::Hot)
    }

    /// Shared atomic register word `index`.
    pub fn register(&self, index: usize) -> &AtomicU64 {
        assert!(
            index < self.registers,
            "register {index} of {}",
            self.registers
        );
        let at = REGISTERS * self.separation + index * 8;
        self.mapping.atomic_u64(at)
    }

    /// Submits `request` on `lane` (engine end). Returns `Ok(false)` when `lane` is full.
    pub fn submit_on(&mut self, lane: Lane, request: &[u8]) -> Result<bool> {
        debug_assert!(self.engine, "only the engine's end submits");
        self.push(lane, request)
    }

    /// Submits a latency-critical request on [`Lane::Hot`] (engine end).
    pub fn submit_hot(&mut self, request: &[u8]) -> Result<bool> {
        self.submit_on(Lane::Hot, request)
    }

    /// Submits a maintenance request on [`Lane::Cold`] (engine end).
    pub fn submit_cold(&mut self, request: &[u8]) -> Result<bool> {
        self.submit_on(Lane::Cold, request)
    }

    /// Submits `request` on [`Lane::Hot`] (engine end).
    pub fn submit(&mut self, request: &[u8]) -> Result<bool> {
        self.submit_hot(request)
    }

    /// Reads the next completion from `lane` into `completion` (engine end).
    pub fn next_completion_on(&mut self, lane: Lane, completion: &mut Vec<u8>) -> Result<bool> {
        debug_assert!(self.engine, "only the engine's end reads completions");
        self.pop(lane, completion)
    }

    /// Reads the next completion with strict hot-before-cold priority (engine end).
    pub fn next_completion_prioritized(
        &mut self,
        completion: &mut Vec<u8>,
    ) -> Result<Option<Lane>> {
        debug_assert!(self.engine, "only the engine's end reads completions");
        if self.pop(Lane::Hot, completion)? {
            return Ok(Some(Lane::Hot));
        }
        if self.pop(Lane::Cold, completion)? {
            return Ok(Some(Lane::Cold));
        }
        Ok(None)
    }

    /// Reads the next completion (strictly prioritizing [`Lane::Hot`] over [`Lane::Cold`]).
    pub fn next_completion(&mut self, completion: &mut Vec<u8>) -> Result<bool> {
        Ok(self.next_completion_prioritized(completion)?.is_some())
    }

    /// Reads the next request from `lane` into `request` (buffer pool end).
    pub fn next_request_on(&mut self, lane: Lane, request: &mut Vec<u8>) -> Result<bool> {
        debug_assert!(!self.engine, "only the buffer pool's end reads requests");
        self.pop(lane, request)
    }

    /// Reads the next request with strict hot-before-cold priority (buffer pool end).
    pub fn next_request_prioritized(&mut self, request: &mut Vec<u8>) -> Result<Option<Lane>> {
        debug_assert!(!self.engine, "only the buffer pool's end reads requests");
        if self.pop(Lane::Hot, request)? {
            return Ok(Some(Lane::Hot));
        }
        if self.pop(Lane::Cold, request)? {
            return Ok(Some(Lane::Cold));
        }
        Ok(None)
    }

    /// Reads the next request (strictly prioritizing [`Lane::Hot`] over [`Lane::Cold`]).
    pub fn next_request(&mut self, request: &mut Vec<u8>) -> Result<bool> {
        Ok(self.next_request_prioritized(request)?.is_some())
    }

    /// Writes `completion` on `lane` (buffer pool end). Returns `Ok(false)` when `lane` is full.
    pub fn complete_on(&mut self, lane: Lane, completion: &[u8]) -> Result<bool> {
        debug_assert!(!self.engine, "only the buffer pool's end completes");
        self.push(lane, completion)
    }

    /// Writes a latency-critical completion on [`Lane::Hot`] (buffer pool end).
    pub fn complete_hot(&mut self, completion: &[u8]) -> Result<bool> {
        self.complete_on(Lane::Hot, completion)
    }

    /// Writes a maintenance completion on [`Lane::Cold`] (buffer pool end).
    pub fn complete_cold(&mut self, completion: &[u8]) -> Result<bool> {
        self.complete_on(Lane::Cold, completion)
    }

    /// Writes `completion` on [`Lane::Hot`] (buffer pool end).
    pub fn complete(&mut self, completion: &[u8]) -> Result<bool> {
        self.complete_hot(completion)
    }

    /// Free bytes currently writable on `lane`'s outgoing ring (including record length headers).
    pub fn room_on(&self, lane: Lane) -> Result<usize> {
        let li = lane.index();
        let consumed = self.index(self.writes(lane), true).load(Ordering::Acquire);
        let used = self.produced[li].wrapping_sub(consumed);
        let cap = self.ring_bytes[li];
        if used > cap as u64 {
            return Err(Error::Protocol(format!(
                "a {lane:?} queue's consumer index {consumed} is not behind its producer index {}",
                self.produced[li]
            )));
        }
        Ok(cap - used as usize)
    }

    /// Free bytes currently writable on [`Lane::Hot`]'s outgoing ring.
    pub fn room(&self) -> Result<usize> {
        self.room_on(Lane::Hot)
    }

    /// Announces that registers were updated, ringing the peer's doorbell if armed for
    /// [`Interest::REGISTERS`].
    pub fn notify_registers(&self) {
        self.publish(Interest::REGISTERS);
    }

    /// Reads the peer's per-kind publication counters before inspecting rings/registers.
    pub fn signals(&self) -> Signals {
        let own = self.own();
        Signals(std::array::from_fn(|kind| {
            self.signal(own, kind).load(Ordering::Acquire)
        }))
    }

    /// Declares sleep `interest` and checks whether any matching publication arrived since `seen`.
    pub fn arm(&self, interest: Interest, seen: Signals) -> bool {
        if interest.is_empty() {
            return true;
        }
        self.interest(self.own())
            .store(interest.bits(), Ordering::Relaxed);
        fence(Ordering::SeqCst);
        let arrived = self.arrived(interest, seen);
        if arrived {
            self.disarm();
        }
        !arrived
    }

    /// Clears this end's armed sleep interest.
    pub fn disarm(&self) {
        self.interest(self.own()).store(0, Ordering::Relaxed);
    }

    /// Borrowed fd of this end's doorbell eventfd.
    pub fn doorbell(&self) -> BorrowedFd<'_> {
        self.doorbells[self.own()].as_fd()
    }

    /// Drains any pending wakeup count from this end's doorbell.
    pub fn drain(&self) {
        let mut count = [0_u8; 8];
        let _ = rustix::io::read(self.doorbell(), &mut count);
    }

    /// Blocks until any publication matching `interest` arrives after `seen`, or `timeout` passes.
    pub fn wait(
        &self,
        interest: Interest,
        seen: Signals,
        timeout: Option<Duration>,
    ) -> Result<bool> {
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        loop {
            if !self.arm(interest, seen) {
                return Ok(true);
            }
            let remaining =
                deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
            if remaining.is_some_and(|remaining| remaining.is_zero()) {
                self.disarm();
                return Ok(false);
            }

            let spec = remaining.map(|remaining| {
                Timespec::try_from(remaining).unwrap_or(Timespec {
                    tv_sec: i64::MAX,
                    tv_nsec: 999_999_999,
                })
            });
            let mut doorbell = [PollFd::from_borrowed_fd(self.doorbell(), PollFlags::IN)];
            let polled = poll(&mut doorbell, spec.as_ref());
            self.disarm();
            self.drain();
            if let Err(error) = polled
                && error != rustix::io::Errno::INTR
            {
                return Err(io::Error::from(error).into());
            }
        }
    }

    fn arrived(&self, interest: Interest, seen: Signals) -> bool {
        let own = self.own();
        (0..KINDS)
            .filter(|kind| interest.bits() & (1 << kind) != 0)
            .any(|kind| self.signal(own, kind).load(Ordering::Acquire) != seen.0[kind])
    }

    fn writes(&self, lane: Lane) -> usize {
        match (self.engine, lane) {
            (true, Lane::Hot) => HOT_SUB,
            (false, Lane::Hot) => HOT_COMP,
            (true, Lane::Cold) => COLD_SUB,
            (false, Lane::Cold) => COLD_COMP,
        }
    }

    fn reads(&self, lane: Lane) -> usize {
        match (self.engine, lane) {
            (true, Lane::Hot) => HOT_COMP,
            (false, Lane::Hot) => HOT_SUB,
            (true, Lane::Cold) => COLD_COMP,
            (false, Lane::Cold) => COLD_SUB,
        }
    }

    fn own(&self) -> usize {
        if self.engine { ENGINE } else { POOL }
    }

    fn other(&self) -> usize {
        1 - self.own()
    }

    fn index(&self, ring: usize, consumer: bool) -> &AtomicU64 {
        let offset = (INDICES + 2 * ring + usize::from(consumer)) * self.separation;
        self.mapping.atomic_u64(offset)
    }

    fn interest(&self, end: usize) -> &AtomicU64 {
        let offset = (DOORBELLS + 2 * end) * self.separation;
        self.mapping.atomic_u64(offset)
    }

    fn signal(&self, end: usize, kind: usize) -> &AtomicU64 {
        let offset = (DOORBELLS + 2 * end + 1) * self.separation + kind * 8;
        self.mapping.atomic_u64(offset)
    }

    fn publish(&self, kind: Interest) {
        debug_assert_eq!(kind.bits().count_ones(), 1);
        let other = self.other();
        let index = kind.bits().trailing_zeros() as usize;
        self.signal(other, index).fetch_add(1, Ordering::Release);
        fence(Ordering::SeqCst);
        let interest = self.interest(other);
        if interest.load(Ordering::Relaxed) & kind.bits() != 0
            && interest.swap(0, Ordering::AcqRel) != 0
        {
            ring(&self.doorbells[other]);
        }
    }

    fn ring_base(&self, ring: usize) -> usize {
        let hot = self.ring_bytes[0];
        let cold = self.ring_bytes[1];
        match ring {
            HOT_SUB => self.rings,
            HOT_COMP => self.rings + hot,
            COLD_SUB => self.rings + 2 * hot,
            COLD_COMP => self.rings + 2 * hot + cold,
            _ => unreachable!("invalid ring index {ring}"),
        }
    }

    fn push(&mut self, lane: Lane, record: &[u8]) -> Result<bool> {
        let li = lane.index();
        let cap = self.ring_bytes[li];
        if record.len() > self.max_record_on(lane) {
            return Err(Error::Protocol(format!(
                "a record of {} bytes exceeds a {lane:?} ring of {cap} bytes",
                record.len()
            )));
        }
        let need = LENGTH + record.len().next_multiple_of(8);
        if need > self.room_on(lane)? {
            return Ok(false);
        }

        let ring = self.writes(lane);
        let mask = cap - 1;
        let at = self.produced[li] as usize & mask;
        self.mapping
            .write_u64(self.ring_base(ring) + at, record.len() as u64);
        self.copy_in(ring, cap, (at + LENGTH) & mask, record);

        self.produced[li] = self.produced[li].wrapping_add(need as u64);
        self.index(ring, false)
            .store(self.produced[li], Ordering::Release);
        self.publish(lane.record_interest());
        Ok(true)
    }

    fn pop(&mut self, lane: Lane, record: &mut Vec<u8>) -> Result<bool> {
        let li = lane.index();
        let cap = self.ring_bytes[li];
        let ring = self.reads(lane);
        let produced = self.index(ring, false).load(Ordering::Acquire);
        let available = produced.wrapping_sub(self.consumed[li]);
        if available == 0 {
            return Ok(false);
        }
        if available > cap as u64 || !available.is_multiple_of(8) {
            return Err(Error::Protocol(format!(
                "a {lane:?} queue's producer index {produced} does not follow its consumer index {}",
                self.consumed[li]
            )));
        }

        let mask = cap - 1;
        let at = self.consumed[li] as usize & mask;
        let length = self.mapping.read_u64(self.ring_base(ring) + at);
        let need = usize::try_from(length)
            .ok()
            .and_then(|len| len.checked_next_multiple_of(8))
            .and_then(|padded| padded.checked_add(LENGTH));
        let need = match need {
            Some(need) if length <= self.max_record_on(lane) as u64 && need as u64 <= available => {
                need
            }
            _ => {
                return Err(Error::Protocol(format!(
                    "a {lane:?} record states {length} bytes where {available} were produced"
                )));
            }
        };

        record.clear();
        record.resize(length as usize, 0);
        self.copy_out(ring, cap, (at + LENGTH) & mask, record);

        self.consumed[li] = self.consumed[li].wrapping_add(need as u64);
        self.index(ring, true)
            .store(self.consumed[li], Ordering::Release);
        self.publish(lane.room_interest());
        Ok(true)
    }

    fn copy_in(&self, ring: usize, cap: usize, at: usize, bytes: &[u8]) {
        let base = self.ring_base(ring);
        let first = bytes.len().min(cap - at);
        self.mapping.copy_from(base + at, &bytes[..first]);
        if first < bytes.len() {
            self.mapping.copy_from(base, &bytes[first..]);
        }
    }

    fn copy_out(&self, ring: usize, cap: usize, at: usize, bytes: &mut [u8]) {
        let base = self.ring_base(ring);
        let first = bytes.len().min(cap - at);
        self.mapping.copy_to(base + at, &mut bytes[..first]);
        if first < bytes.len() {
            self.mapping.copy_to(base, &mut bytes[first..]);
        }
    }
}

fn doorbell() -> Result<OwnedFd> {
    Ok(eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).map_err(io::Error::from)?)
}

fn ring(doorbell: &OwnedFd) {
    let one = 1_u64.to_ne_bytes();
    let _ = rustix::io::write(doorbell, &one);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ends(ring_bytes: usize, registers: usize) -> (QueuePair, QueuePair) {
        let pool = QueuePair::create(ring_bytes, registers).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        (engine, pool)
    }

    const LOST: Duration = Duration::from_secs(30);

    #[test]
    fn records_arrive_whole_and_in_order_across_both_lanes() {
        let (mut engine, mut pool) = ends(64, 0);
        let mut taken = Vec::new();

        for lane in [Lane::Hot, Lane::Cold] {
            for round in 0..200usize {
                let record: Vec<u8> = (0..round % 57).map(|byte| (round + byte) as u8).collect();
                assert!(engine.submit_on(lane, &record).unwrap());
                assert!(pool.next_request_on(lane, &mut taken).unwrap());
                assert_eq!(taken, record);

                assert!(pool.complete_on(lane, &record).unwrap());
                assert!(engine.next_completion_on(lane, &mut taken).unwrap());
                assert_eq!(taken, record);
            }
            assert!(!pool.next_request_on(lane, &mut taken).unwrap());
            assert!(!engine.next_completion_on(lane, &mut taken).unwrap());
        }
    }

    #[test]
    fn saturated_cold_lane_never_blocks_hot_lane_and_hot_drains_first() {
        let pool = QueuePair::create_dual(128, 64, 0).unwrap();
        let mut engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut pool = pool;
        let mut taken = Vec::new();

        // Saturate cold submission queue completely (4 records x 16 B = 64 B).
        for idx in 0..4u8 {
            assert!(engine.submit_cold(&[idx; 8]).unwrap());
        }
        assert!(!engine.submit_cold(&[9; 8]).unwrap());
        assert_eq!(engine.room_on(Lane::Cold).unwrap(), 0);

        // Hot lane remains completely unobstructed and drains strictly before cold.
        assert!(engine.submit_hot(b"hot-step-1").unwrap());
        assert!(engine.submit_hot(b"hot-step-2").unwrap());

        assert_eq!(
            pool.next_request_prioritized(&mut taken).unwrap(),
            Some(Lane::Hot)
        );
        assert_eq!(taken, b"hot-step-1");
        assert_eq!(
            pool.next_request_prioritized(&mut taken).unwrap(),
            Some(Lane::Hot)
        );
        assert_eq!(taken, b"hot-step-2");

        // Once hot is drained, cold records drain in FIFO order.
        for idx in 0..4u8 {
            assert_eq!(
                pool.next_request_prioritized(&mut taken).unwrap(),
                Some(Lane::Cold)
            );
            assert_eq!(taken, [idx; 8]);
        }
        assert_eq!(pool.next_request_prioritized(&mut taken).unwrap(), None);

        // Same isolation in the completion direction.
        for idx in 0..4u8 {
            assert!(pool.complete_cold(&[idx; 8]).unwrap());
        }
        assert!(!pool.complete_cold(&[9; 8]).unwrap());
        assert!(pool.complete_hot(b"hot-done").unwrap());

        assert_eq!(
            engine.next_completion_prioritized(&mut taken).unwrap(),
            Some(Lane::Hot)
        );
        assert_eq!(taken, b"hot-done");
        for idx in 0..4u8 {
            assert_eq!(
                engine.next_completion_prioritized(&mut taken).unwrap(),
                Some(Lane::Cold)
            );
            assert_eq!(taken, [idx; 8]);
        }
    }

    #[test]
    fn a_full_queue_refuses_a_record_and_takes_it_once_one_was_consumed() {
        let (mut engine, mut pool) = ends(64, 0);
        let mut taken = Vec::new();

        for value in 0..4u8 {
            assert!(engine.submit(&[value; 8]).unwrap());
        }
        assert!(!engine.submit(&[4; 8]).unwrap());
        assert_eq!(engine.room().unwrap(), 0);

        assert!(pool.next_request(&mut taken).unwrap());
        assert_eq!(taken, [0; 8]);
        assert!(engine.submit(&[4; 8]).unwrap());

        for value in 1..5u8 {
            assert!(pool.next_request(&mut taken).unwrap());
            assert_eq!(taken, [value; 8]);
        }
        assert!(!pool.next_request(&mut taken).unwrap());
    }

    #[test]
    fn a_record_longer_than_a_ring_is_an_error() {
        let (mut engine, _pool) = ends(64, 0);
        assert!(engine.submit(&[0; 56]).unwrap());
        assert!(engine.submit(&[0; 57]).is_err());
        assert!(engine.submit_cold(&[0; 57]).is_err());
    }

    #[test]
    fn a_successor_continues_from_the_published_indices_on_both_lanes() {
        let (mut engine, mut pool) = ends(64, 0);
        let mut taken = Vec::new();
        assert!(engine.submit_hot(b"first").unwrap());
        assert!(engine.submit_hot(b"second").unwrap());
        assert!(engine.submit_cold(b"cold-1").unwrap());
        assert!(pool.next_request_on(Lane::Hot, &mut taken).unwrap());
        assert!(pool.complete_hot(b"done").unwrap());
        assert!(pool.complete_cold(b"cold-done").unwrap());

        let mut successor = QueuePair::open(pool.duplicate().unwrap(), false).unwrap();
        drop(pool);
        assert_eq!(
            successor.next_request_prioritized(&mut taken).unwrap(),
            Some(Lane::Hot)
        );
        assert_eq!(taken, b"second");
        assert_eq!(
            successor.next_request_prioritized(&mut taken).unwrap(),
            Some(Lane::Cold)
        );
        assert_eq!(taken, b"cold-1");
        assert!(successor.complete_hot(b"again").unwrap());

        assert_eq!(
            engine.next_completion_prioritized(&mut taken).unwrap(),
            Some(Lane::Hot)
        );
        assert_eq!(taken, b"done");
        assert_eq!(
            engine.next_completion_prioritized(&mut taken).unwrap(),
            Some(Lane::Hot)
        );
        assert_eq!(taken, b"again");
        assert_eq!(
            engine.next_completion_prioritized(&mut taken).unwrap(),
            Some(Lane::Cold)
        );
        assert_eq!(taken, b"cold-done");
    }

    fn write_word(pair: &QueuePair, offset: i64, value: u64) {
        let bytes = value.to_ne_bytes();
        let [memory, ..] = pair.descriptors();
        let written = rustix::io::pwrite(memory, &bytes, offset as u64).unwrap();
        assert_eq!(written, 8);
    }

    #[test]
    fn an_index_or_a_length_out_of_range_is_an_error_to_the_other_end() {
        let (mut engine, mut pool) = ends(64, 0);
        let mut taken = Vec::new();

        let separation = SEPARATION as i64;
        // Hot submission producer index further ahead than ring capacity.
        write_word(&engine, INDICES as i64 * separation, 72);
        assert!(pool.next_request(&mut taken).is_err());

        // Length word in hot submission ring claiming more than produced.
        write_word(&engine, INDICES as i64 * separation, 16);
        write_word(&engine, REGISTERS as i64 * separation, 40);
        assert!(pool.next_request(&mut taken).is_err());

        // Hot submission consumer index ahead of producer.
        write_word(&engine, (INDICES as i64 + 1) * separation, 1 << 40);
        assert!(engine.submit(b"record").is_err());
    }

    #[test]
    fn registers_are_shared_and_start_at_zero() {
        let (engine, pool) = ends(64, 3);
        assert_eq!(pool.register(2).load(Ordering::Acquire), 0);
        engine.register(2).store(7, Ordering::Release);
        assert_eq!(pool.register(2).load(Ordering::Acquire), 7);
        assert_eq!(pool.register(0).load(Ordering::Acquire), 0);
    }

    #[test]
    fn memory_that_is_not_a_queue_pair_is_refused() {
        let pool = QueuePair::create(64, 0).unwrap();
        write_word(&pool, 0, 0);
        assert!(QueuePair::open(pool.duplicate().unwrap(), true).is_err());

        for separation in [16, 96] {
            let pool = QueuePair::create(64, 0).unwrap();
            write_word(&pool, HEADER_SEPARATION as i64, separation);
            assert!(
                QueuePair::open(pool.duplicate().unwrap(), true).is_err(),
                "{separation}"
            );
        }
    }

    #[test]
    fn a_sleeping_end_wakes_for_lane_specific_and_register_publications() {
        let (mut engine, mut pool) = ends(64, 1);

        let sleeper = std::thread::spawn(move || {
            let mut request = Vec::new();
            let seen = pool.signals();
            if !pool.next_request_on(Lane::Cold, &mut request).unwrap() {
                assert!(pool.wait(Interest::COLD_RECORDS, seen, Some(LOST)).unwrap());
                assert!(pool.next_request_on(Lane::Cold, &mut request).unwrap());
            }
            assert_eq!(request, b"cold-wake");

            assert!(pool.wait(Interest::REGISTERS, seen, Some(LOST)).unwrap());
            pool.register(0).load(Ordering::Acquire)
        });

        assert!(engine.submit_cold(b"cold-wake").unwrap());
        let seen = engine.signals();
        while engine.room_on(Lane::Cold).unwrap() != 64 {
            assert!(engine.wait(Interest::COLD_ROOM, seen, Some(LOST)).unwrap());
        }
        engine.register(0).store(9, Ordering::Release);
        engine.notify_registers();
        assert_eq!(sleeper.join().unwrap(), 9);
    }

    #[test]
    fn an_end_wakes_for_what_it_declared_and_for_nothing_else() {
        let (mut engine, pool) = ends(64, 1);

        let seen = pool.signals();
        engine.notify_registers();
        assert!(
            !pool
                .wait(Interest::HOT_RECORDS, seen, Some(Duration::from_millis(50)))
                .unwrap()
        );
        assert!(pool.wait(Interest::REGISTERS, seen, Some(LOST)).unwrap());

        // Cold publication does not wake an end waiting exclusively for HOT_RECORDS.
        let seen = pool.signals();
        assert!(engine.submit_cold(b"cold-only").unwrap());
        assert!(
            !pool
                .wait(Interest::HOT_RECORDS, seen, Some(Duration::from_millis(50)))
                .unwrap()
        );
        assert!(pool.wait(Interest::COLD_RECORDS, seen, Some(LOST)).unwrap());

        // Unarmed publication rings nothing.
        let seen = pool.signals();
        assert!(engine.submit_hot(b"quiet").unwrap());
        let mut doorbell = [PollFd::from_borrowed_fd(pool.doorbell(), PollFlags::IN)];
        assert_eq!(poll(&mut doorbell, Some(&Timespec::default())).unwrap(), 0);
        assert!(pool.wait(Interest::HOT_RECORDS, seen, Some(LOST)).unwrap());
    }

    #[test]
    fn ends_that_sleep_on_their_doorbells_lose_no_wake_up() {
        let (mut engine, mut pool) = ends(256, 0);
        const RECORDS: u64 = 100_000;

        let server = std::thread::spawn(move || {
            let mut request = Vec::new();
            let mut served = 0;
            while served < RECORDS {
                let seen = pool.signals();
                let Some(lane) = pool.next_request_prioritized(&mut request).unwrap() else {
                    assert!(pool.wait(Interest::RECORDS, seen, Some(LOST)).unwrap());
                    continue;
                };
                loop {
                    let seen = pool.signals();
                    if pool.complete_on(lane, &request).unwrap() {
                        break;
                    }
                    assert!(pool.wait(lane.room_interest(), seen, Some(LOST)).unwrap());
                }
                served += 1;
            }
        });

        let mut completion = Vec::new();
        let (mut sent, mut received) = (0u64, 0u64);
        while received < RECORDS {
            let seen = engine.signals();
            let mut progressed = false;
            if sent < RECORDS {
                let mut record = sent.to_le_bytes().to_vec();
                record.resize(8 + (sent % 23) as usize, sent as u8);
                let lane = if sent % 7 == 0 { Lane::Cold } else { Lane::Hot };
                if engine.submit_on(lane, &record).unwrap() {
                    sent += 1;
                    progressed = true;
                }
            }
            while engine.next_completion(&mut completion).unwrap() {
                let number = u64::from_le_bytes(completion[..8].try_into().unwrap());
                assert_eq!(completion.len(), 8 + (number % 23) as usize);
                assert!(completion[8..].iter().all(|byte| *byte == number as u8));
                received += 1;
                progressed = true;
            }
            if !progressed {
                let interest = if sent < RECORDS {
                    Interest::RECORDS | Interest::ROOM
                } else {
                    Interest::RECORDS
                };
                assert!(engine.wait(interest, seen, Some(LOST)).unwrap());
            }
        }
        server.join().unwrap();
    }

    #[test]
    fn open_rejects_unaligned_shared_memory_indices() {
        let pool = QueuePair::create(64, 0).unwrap();
        pool.index(pool.reads(Lane::Cold), false)
            .store(3, Ordering::Release);
        let dup = pool.duplicate().unwrap();
        assert!(QueuePair::open(dup, true).is_err());
    }

    #[test]
    fn ring_cursors_wrap_across_u64_max_without_overflow() {
        let mut pool = QueuePair::create(64, 0).unwrap();
        let dup = pool.duplicate().unwrap();
        let mut engine = QueuePair::open(dup, true).unwrap();

        // Advance both ends' hot submission ring indices near `u64::MAX` (aligned to 8 bytes)
        // so the very next push/pop crosses the 64-bit wrap boundary.
        let near_max = u64::MAX - 15;
        let ring = engine.writes(Lane::Hot);
        engine.produced[Lane::Hot.index()] = near_max;
        engine.index(ring, false).store(near_max, Ordering::Release);
        pool.consumed[Lane::Hot.index()] = near_max;
        pool.index(ring, true).store(near_max, Ordering::Release);

        let payload = b"wrap-boundary-record";
        assert!(engine.submit_on(Lane::Hot, payload).unwrap());
        assert!(engine.produced[Lane::Hot.index()] < near_max);

        let mut received = Vec::new();
        assert!(pool.next_request_on(Lane::Hot, &mut received).unwrap());
        assert_eq!(received, payload);
        assert_eq!(
            pool.consumed[Lane::Hot.index()],
            engine.produced[Lane::Hot.index()]
        );
    }
}
