//! Physically backed anonymous memory files ([`anonymous`]): they have no name, cross processes
//! only by descriptor, and the kernel frees them with their last descriptor or mapping. A file
//! whose contents are final is sealed ([`seal`]), so no holder of a descriptor can change them.

use std::fs::File;
use std::io;
use std::os::fd::AsFd;

use rustix::fs::{FallocateFlags, MemfdFlags, SealFlags};

/// The seals of a file whose contents are final: no write, no growth, no shrinking, and no seal
/// removed or added after them.
const FINAL_SEALS: SealFlags = SealFlags::WRITE
    .union(SealFlags::GROW)
    .union(SealFlags::SHRINK)
    .union(SealFlags::SEAL);

/// Allocates `size` bytes of physically reserved anonymous shared memory (`memfd_create`) and
/// returns its writable descriptor.
///
/// The memory has no name: it reaches another process only as a descriptor passed beside a
/// message (`SCM_RIGHTS`), and the kernel frees it once the last descriptor and the last mapping
/// of it are gone, so nothing outlives a process that crashes. The file admits seals ([`seal`]).
///
/// # Errors
///
/// Fails when `size` is zero or does not fit a file offset, or when the kernel refuses the file or
/// its storage.
pub fn anonymous(size: usize) -> io::Result<File> {
    if size == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "shared memory must not be empty",
        ));
    }
    // A file's length is a signed offset (`off_t`).
    if i64::try_from(size).is_err() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "shared memory is too large",
        ));
    }

    let descriptor = rustix::fs::memfd_create(
        c"evoserve-media",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )?;
    let file = File::from(descriptor);
    reserve(&file, size as u64)?;
    Ok(file)
}

/// Seals `file`, an [`anonymous`] file whose contents are final, against writes, size changes and
/// further seals. A writable shared mapping of it must not exist.
///
/// # Errors
///
/// When the kernel refuses a seal: the file admits none, or a writable mapping of it exists.
pub fn seal(file: &File) -> io::Result<()> {
    rustix::fs::fcntl_add_seals(file, FINAL_SEALS)?;
    Ok(())
}

/// Whether the file `descriptor` names is sealed against writes and size changes, as [`seal`]
/// leaves it.
///
/// # Errors
///
/// When the kernel cannot read the file's seals.
pub fn sealed(descriptor: &impl AsFd) -> io::Result<bool> {
    let seals = rustix::fs::fcntl_get_seals(descriptor)?;
    Ok(seals.contains(SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK))
}

/// Reserves `length` bytes of pages for `file` before anyone maps it writable: a sparse
/// allocation can otherwise raise SIGBUS during a later mapped write. A memory file supports
/// `fallocate` itself, which is what `posix_fallocate` calls for it.
fn reserve(file: &File, length: u64) -> io::Result<()> {
    rustix::fs::fallocate(file, FallocateFlags::empty(), 0, length)?;
    Ok(())
}
