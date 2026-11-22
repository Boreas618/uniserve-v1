//! Files mapped read-only into this process ([`Mapping`]).
//!
//! A mapping reads a file's bytes where the kernel keeps them: pages come in as they are read and
//! cost address space, not resident memory, until then. A read returns the file's bytes at the
//! moment of the read, so a mapping is sound only of a file nothing changes while it is mapped:
//! a file the deployment never rewrites while it serves from it, such as a checkpoint's shards
//! ([`Mapping::file`]).

use std::fs::File;
use std::io;
use std::ops::Deref;

use memmap2::Mmap;

// NAME-PENDING: `Mapping`, `Mapping::file`.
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
}

impl Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}
