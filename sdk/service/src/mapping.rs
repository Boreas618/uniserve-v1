//! Files mapped read-only into this process ([`Mapping`]) and size-sealed shared atomic pages
//! ([`AtomicPage`]).
//!
//! A mapping reads a file's bytes where the kernel keeps them: pages come in as they are read and
//! cost address space, not resident memory, until then. A read returns the file's bytes at the
//! moment of the read, so a mapping is sound only of a file nothing changes while it is mapped:
//! a memory file sealed against writes and size changes, which no process can change
//! ([`Mapping::sealed`] checks the seals), or a file the deployment never rewrites while it
//! serves from it, such as a checkpoint's shards ([`Mapping::file`]).
//!
//! [`AtomicPage`] is the mutable counterpart for cross-process lock-free counters: a `memfd`
//! sealed against growth, shrinking, and further seal changes (`SealFlags::GROW | SHRINK | SEAL`),
//! exposed exclusively through atomic `&[AtomicU64]` operations so two processes on one host can
//! publish and scrape live counters with zero IPC and zero locks.

use std::fs::File;
use std::io;
use std::ops::Deref;
use std::os::fd::{AsFd, AsRawFd as _, BorrowedFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::{Mmap, MmapMut, MmapOptions};
use rustix::fs::{MemfdFlags, SealFlags};

/// Seals required on every [`AtomicPage`] memory file: size is frozen permanently so neither peer
/// can truncate the mapping and raise SIGBUS, while writes remain permitted for atomic updates.
const ATOMIC_PAGE_SEALS: SealFlags = SealFlags::GROW
    .union(SealFlags::SHRINK)
    .union(SealFlags::SEAL);

/// A read-only shared mapping of a file's bytes, unmapped when this value drops. The file it was
/// made from may be closed meanwhile; the mapping keeps the file's pages.
#[derive(Debug)]
pub struct Mapping(Mmap);

impl Mapping {
    /// Maps the whole of `file`, which must be open for reading, read-only.
    ///
    /// The file must not change while it is mapped. A write by another process would change the
    /// bytes this mapping has already handed out, and a truncation raises SIGBUS on a read past
    /// the new end: like a write through `/proc/self/mem`, a change made from outside this
    /// process is beyond what the type system rules out. The base maps only files a deployment
    /// does not rewrite while it serves from them, and rewriting one is the operator's error.
    ///
    /// # Errors
    ///
    /// When the kernel refuses the mapping.
    pub fn file(file: &File) -> io::Result<Self> {
        // SAFETY: the mapping is read-only and nothing in this process writes the file through
        // it; that no other process changes the file while it is mapped is this function's
        // contract with its callers, stated above.
        let map = unsafe { Mmap::map(file) }?;
        Ok(Self(map))
    }

    /// Maps the first `bytes` bytes of the memory file `file`, which must be sealed against
    /// writes, growth and shrinking (`memfd_create(2)` with `MFD_ALLOW_SEALING`) and hold at
    /// least that many bytes. Seals are never removed, so no process can change what this
    /// mapping reads.
    ///
    /// # Errors
    ///
    /// `InvalidData` when the file lacks a seal or is shorter than `bytes`; the kernel's error
    /// when it cannot report the file's seals or length, or refuses the mapping.
    pub fn sealed(file: &impl AsFd, bytes: usize) -> io::Result<Self> {
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message);

        let required = SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK;
        if !rustix::fs::fcntl_get_seals(file)?.contains(required) {
            return Err(invalid(
                "the file is not sealed against writes and size changes",
            ));
        }
        let length = rustix::fs::fstat(file)?.st_size;
        if u64::try_from(length).map_or(true, |length| length < bytes as u64) {
            return Err(invalid("the file is shorter than the bytes to map"));
        }

        // SAFETY: the file is sealed against writes and shrinking and holds `bytes` bytes, so
        // the bytes this read-only mapping covers stay as they are while it lives.
        let map = unsafe { MmapOptions::new().len(bytes).map(file.as_fd().as_raw_fd()) }?;
        Ok(Self(map))
    }
}

impl Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

/// A size-sealed shared anonymous memory page exposing `slots` lock-free [`AtomicU64`] cells.
///
/// Created by a writer via [`Self::create`] (retaining its `memfd` descriptor so it may cross a
/// local Unix socket via `SCM_RIGHTS`) and mapped into a peer via [`Self::open`]. Access is
/// strictly atomic (`&[AtomicU64]`): the underlying `MmapMut` is never dereferenced as plain
/// `&[u8]` or `&mut [u8]`.
#[derive(Debug)]
pub struct AtomicPage {
    map: MmapMut,
    slots: usize,
    fd: Option<OwnedFd>,
}

impl AtomicPage {
    /// Creates a new zero-initialized shared atomic page of `slots` [`AtomicU64`] slots backed by
    /// a `memfd` sealed with `SealFlags::GROW | SHRINK | SEAL`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `slots` is zero or overflows byte length; otherwise the OS error from
    /// `memfd_create`, `ftruncate`, `fcntl`, or `mmap`.
    pub fn create(slots: usize) -> io::Result<Self> {
        let bytes = atomic_page_bytes(slots)?;
        let len_u64 = u64::try_from(bytes).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "atomic page byte length exceeds u64",
            )
        })?;
        let fd = rustix::fs::memfd_create(
            c"hlse-atomic",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )?;
        rustix::fs::ftruncate(&fd, len_u64)?;
        rustix::fs::fcntl_add_seals(&fd, ATOMIC_PAGE_SEALS)?;

        // SAFETY: `fd` is a freshly created `memfd` sized to `bytes` and permanently sealed
        // against growth and shrinking (`GROW | SHRINK | SEAL`). The resulting mapping is never
        // dereferenced as non-atomic `&[u8]`/`&mut [u8]` — all accesses go through `&[AtomicU64]`.
        let map = unsafe { MmapOptions::new().len(bytes).map_mut(fd.as_raw_fd()) }?;
        verify_alignment(&map)?;
        Ok(Self {
            map,
            slots,
            fd: Some(fd),
        })
    }

    /// Maps an existing size-sealed memory file (`GROW | SHRINK | SEAL`) of at least `slots`
    /// [`AtomicU64`] slots as a shared [`AtomicPage`].
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `slots` is zero or overflows; `InvalidData` when the file lacks
    /// `GROW | SHRINK | SEAL` seals or is shorter than `slots * 8` bytes; otherwise the OS error
    /// from `fcntl`, `fstat`, or `mmap`.
    pub fn open(file: &impl AsFd, slots: usize) -> io::Result<Self> {
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message);
        let bytes = atomic_page_bytes(slots)?;

        if !rustix::fs::fcntl_get_seals(file)?.contains(ATOMIC_PAGE_SEALS) {
            return Err(invalid(
                "the atomic page file is not sealed against size and seal changes",
            ));
        }
        let length = rustix::fs::fstat(file)?.st_size;
        if u64::try_from(length).map_or(true, |length| length < bytes as u64) {
            return Err(invalid(
                "the atomic page file is shorter than the requested slots",
            ));
        }

        // SAFETY: `file` is verified to carry `GROW | SHRINK | SEAL` seals and contain at least
        // `bytes` bytes, so the shared mapping cannot be truncated while alive. All memory
        // accesses occur exclusively through atomic operations on `&[AtomicU64]`.
        let map = unsafe {
            MmapOptions::new()
                .len(bytes)
                .map_mut(file.as_fd().as_raw_fd())
        }?;
        verify_alignment(&map)?;
        Ok(Self {
            map,
            slots,
            fd: None,
        })
    }

    /// Borrowed descriptor of the backing `memfd` for `SCM_RIGHTS` transfer; present on pages
    /// created with [`Self::create`].
    pub fn descriptor(&self) -> Option<BorrowedFd<'_>> {
        self.fd.as_ref().map(AsFd::as_fd)
    }

    /// Number of [`AtomicU64`] slots exposed by this page.
    pub fn len(&self) -> usize {
        self.slots
    }

    /// Whether this page has zero slots (always `false` for valid pages).
    pub fn is_empty(&self) -> bool {
        self.slots == 0
    }

    /// Shared view of the page's [`AtomicU64`] slots.
    #[inline]
    pub fn as_slice(&self) -> &[AtomicU64] {
        let ptr = self.map.as_ptr().cast::<AtomicU64>();
        // SAFETY: `map` is page-aligned (verified against `align_of::<AtomicU64>()` at
        // construction), covers at least `slots * size_of::<AtomicU64>()` initialized bytes backed
        // by a size-sealed `memfd`, stays mapped for `&self`, and is accessed exclusively through
        // `AtomicU64` interior-mutable operations.
        unsafe { std::slice::from_raw_parts(ptr, self.slots) }
    }

    /// Atomically loads slot `index` with `order`, returning `0` when out of bounds.
    #[inline]
    pub fn load(&self, index: usize, order: Ordering) -> u64 {
        self.as_slice()
            .get(index)
            .map_or(0, |slot| slot.load(order))
    }

    /// Atomically stores `value` into slot `index` with `order`; ignored when out of bounds.
    #[inline]
    pub fn store(&self, index: usize, value: u64, order: Ordering) {
        if let Some(slot) = self.as_slice().get(index) {
            slot.store(value, order);
        }
    }

    /// Atomically adds `delta` to slot `index` with `order`, returning the previous value (or `0`
    /// when out of bounds).
    #[inline]
    pub fn fetch_add(&self, index: usize, delta: u64, order: Ordering) -> u64 {
        self.as_slice()
            .get(index)
            .map_or(0, |slot| slot.fetch_add(delta, order))
    }
}

fn atomic_page_bytes(slots: usize) -> io::Result<usize> {
    if slots == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "atomic page requires at least one slot",
        ));
    }
    slots
        .checked_mul(std::mem::size_of::<AtomicU64>())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "atomic page slot count overflows byte length",
            )
        })
}

fn verify_alignment(map: &MmapMut) -> io::Result<()> {
    let align = std::mem::align_of::<AtomicU64>();
    if !(map.as_ptr() as usize).is_multiple_of(align) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "atomic page mapping is not aligned for AtomicU64",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_page_shares_lockfree_updates_across_mappings() -> io::Result<()> {
        let writer = AtomicPage::create(9)?;
        assert_eq!(writer.len(), 9);
        assert!(!writer.is_empty());
        let fd = writer
            .descriptor()
            .ok_or_else(|| io::Error::other("created AtomicPage must hold descriptor"))?;

        let reader = AtomicPage::open(&fd, 9)?;
        assert!(reader.descriptor().is_none());
        assert_eq!(reader.len(), 9);
        for slot in 0..9 {
            assert_eq!(reader.load(slot, Ordering::Acquire), 0);
        }

        writer.fetch_add(0, 42, Ordering::Release);
        writer.store(2, 7, Ordering::Release);
        writer.fetch_add(8, 3, Ordering::Release);

        assert_eq!(reader.load(0, Ordering::Acquire), 42);
        assert_eq!(reader.load(2, Ordering::Acquire), 7);
        assert_eq!(reader.load(8, Ordering::Acquire), 3);
        assert_eq!(reader.as_slice()[0].load(Ordering::Acquire), 42);
        Ok(())
    }

    #[test]
    fn atomic_page_rejects_zero_unsealed_and_short_files() -> io::Result<()> {
        let zero = AtomicPage::create(0);
        assert!(matches!(zero, Err(err) if err.kind() == io::ErrorKind::InvalidInput));

        let unsealed = rustix::fs::memfd_create(
            c"unsealed-atomic",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )?;
        rustix::fs::ftruncate(&unsealed, 64)?;
        let err = AtomicPage::open(&unsealed, 4);
        assert!(matches!(err, Err(e) if e.kind() == io::ErrorKind::InvalidData));

        let small = AtomicPage::create(2)?;
        let fd = small
            .descriptor()
            .ok_or_else(|| io::Error::other("created AtomicPage must hold descriptor"))?;
        let short = AtomicPage::open(&fd, 4);
        assert!(matches!(short, Err(e) if e.kind() == io::ErrorKind::InvalidData));
        Ok(())
    }
}
