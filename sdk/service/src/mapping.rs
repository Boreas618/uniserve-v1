//! Files mapped read-only into this process ([`Mapping`]).
//!
//! A mapping reads a file's bytes where the kernel keeps them: pages come in as they are read and
//! cost address space, not resident memory, until then. A read returns the file's bytes at the
//! moment of the read, so a mapping is sound only of a file nothing changes while it is mapped:
//! a memory file sealed against writes and size changes, which no process can change
//! ([`Mapping::sealed`] checks the seals), or a file the deployment never rewrites while it
//! serves from it, such as a checkpoint's shards ([`Mapping::file`]).

use std::fs::File;
use std::io;
use std::ops::Deref;
use std::os::fd::{AsFd, AsRawFd as _};

use memmap2::{Mmap, MmapOptions};
use rustix::fs::SealFlags;

// NAME-PENDING: `Mapping`, `Mapping::file`, `Mapping::sealed`.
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
