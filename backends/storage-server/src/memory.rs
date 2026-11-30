//! The host memory the server creates: memfds on the host's huge pages when it has them to
//! give, placed on a NUMA node.

use std::io;
use std::os::fd::OwnedFd;

/// A memfd named `name` of at least `bytes`, backed by huge pages when the host has
/// them to give, whose pages are allocated on `numa_node` when one is
/// given: a rank's part of a host region, a worker's host storage, or the host copy of an
/// epoch's weights. Returns the memfd and its size as made, a whole number of huge pages when
/// huge pages back it: the size the server's ledger counts.
///
/// Memory created `sealable` takes seals until the server seals it read-only once it holds
/// published content ([`seal_read_only`]); any other memory is created with every seal closed,
/// so no process it reaches can seal it and refuse the writable mappings its ranks need.
pub(crate) fn shared_memory(
    name: &str,
    bytes: u64,
    numa_node: Option<u32>,
    sealable: bool,
) -> io::Result<(OwnedFd, u64)> {
    use rustix::fs::{MemfdFlags, ftruncate, memfd_create};

    // Huge pages hold the memory in fewer TLB entries for the copies that
    // read and write it. A hugetlb memfd is sized in whole pages of the host's default huge page
    // size, which the file states as its block size; a shared mapping reserves its pages: a
    // mapping the host cannot reserve fails, so one is made and dropped here before the memory
    // is passed on.
    let flags = if sealable {
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING
    } else {
        MemfdFlags::CLOEXEC
    };
    let huge = memfd_create(name, flags | MemfdFlags::HUGETLB)
        .ok()
        .and_then(|descriptor| {
            let page = u64::try_from(rustix::fs::fstat(&descriptor).ok()?.st_blksize).ok()?;
            let size = bytes.checked_next_multiple_of(page)?;
            (ftruncate(&descriptor, size).is_ok() && reserves(&descriptor, size))
                .then_some((descriptor, size))
        });
    let (descriptor, size) = match huge {
        Some(huge) => huge,
        None => {
            let descriptor = memfd_create(name, flags)?;
            ftruncate(&descriptor, bytes)?;
            (descriptor, bytes)
        }
    };
    if let Some(node) = numa_node {
        prefer_node(&descriptor, size, node)?;
    }
    Ok((descriptor, size))
}

/// Makes the memory of `descriptor`, created [`shared_memory`] `sealable`, read-only from now on
/// for every process, through every descriptor of it: no mapping made later may write it, no
/// `write(2)` reaches it, and its size stays (`F_SEAL_FUTURE_WRITE`, `F_SEAL_GROW`,
/// `F_SEAL_SHRINK`, then `F_SEAL_SEAL`, so no seal is taken away). A writable mapping made before,
/// the one the copy that filled it wrote through, keeps writing until its owner unmaps it: the
/// caller seals once that writer has ended.
///
/// # Errors
///
/// The kernel's refusal: memory created without `sealable`, or a kernel without the seals.
pub(crate) fn seal_read_only(descriptor: &OwnedFd) -> io::Result<()> {
    use rustix::fs::{SealFlags, fcntl_add_seals};

    let seals = SealFlags::FUTURE_WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL;
    fcntl_add_seals(descriptor, seals)?;
    Ok(())
}

/// RAII guard for a temporary shared `mmap` created to apply a NUMA policy or probe reservation.
struct TempMapping {
    address: *mut std::ffi::c_void,
    length: usize,
}

impl TempMapping {
    fn map(
        descriptor: &OwnedFd,
        length: usize,
        protection: rustix::mm::ProtFlags,
    ) -> io::Result<Self> {
        // SAFETY: creates a fresh shared mapping of `descriptor` that `Drop` or `unmap` releases.
        let address = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                length,
                protection,
                rustix::mm::MapFlags::SHARED,
                descriptor,
                0,
            )
        }?;
        Ok(Self { address, length })
    }

    fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.address
    }

    fn unmap(mut self) -> io::Result<()> {
        let address = std::mem::replace(&mut self.address, std::ptr::null_mut());
        if address.is_null() {
            return Ok(());
        }
        // SAFETY: `address` was returned by `mmap` with length `self.length` and is cleared above.
        unsafe { rustix::mm::munmap(address, self.length) }?;
        Ok(())
    }
}

impl Drop for TempMapping {
    fn drop(&mut self) {
        if !self.address.is_null() {
            // SAFETY: `self.address` was returned by `mmap` with length `self.length`.
            let _ = unsafe { rustix::mm::munmap(self.address, self.length) };
        }
    }
}

/// Make `node` the preferred NUMA node of the pages of the shared memory
/// object `descriptor` holds, `bytes` long: a shared object keeps the
/// policy of a mapping of it for every process that maps it later, so the
/// pages land on `node` whoever first touches them. Pages fall back to
/// other nodes when `node` has none free.
pub(crate) fn prefer_node(descriptor: &OwnedFd, bytes: u64, node: u32) -> io::Result<()> {
    let length = usize::try_from(bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "host memory too large"))?;
    // The node mask holds the bits of nodes 0 to `node`, in whole words: a node the kernel does
    // not know is refused by `mbind`.
    let mut mask = vec![0_u64; node as usize / 64 + 1];
    mask[node as usize / 64] |= 1 << (node % 64);
    let mask_bits = mask.len() as u64 * 64;
    let mapping = TempMapping::map(descriptor, length, rustix::mm::ProtFlags::READ)?;
    // SAFETY: mbind of the mapping made above, with a node mask of `mask_bits` bits.
    let bound = unsafe {
        libc::syscall(
            libc::SYS_mbind,
            mapping.as_ptr(),
            length,
            libc::MPOL_PREFERRED,
            mask.as_ptr(),
            // The kernel reads one bit fewer than `maxnode` states (mbind(2)).
            mask_bits + 1,
            0_u32,
        )
    };
    let error = (bound != 0).then(io::Error::last_os_error);
    mapping.unmap()?;
    match error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Whether a shared mapping of `bytes` of `descriptor` can be made.
fn reserves(descriptor: &OwnedFd, bytes: u64) -> bool {
    let Ok(length) = usize::try_from(bytes) else {
        return false;
    };
    TempMapping::map(descriptor, length, rustix::mm::ProtFlags::READ).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_for_a_numa_node_allocates_its_pages_there() {
        use std::os::fd::AsFd;

        use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};

        // The last node the process may allocate on, as the kernel states them: on a host of one
        // node, node 0.
        let allowed = platform::host::allowed_numa_nodes().unwrap();
        let node = (0..1024_u32)
            .rev()
            .find(|node| allowed[*node as usize / 64] & 1 << (node % 64) != 0)
            .unwrap();
        let bytes = 4 << 20;
        let (descriptor, _) =
            shared_memory("evoserve-host-memory", bytes, Some(node), false).unwrap();

        // A process's first touch allocates the pages, wherever it runs.
        // SAFETY: a new shared mapping of the memfd, unmapped below.
        let address = unsafe {
            mmap(
                std::ptr::null_mut(),
                bytes as usize,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                descriptor.as_fd(),
                0,
            )
        }
        .unwrap();
        // SAFETY: writes inside the mapping made above.
        unsafe { std::ptr::write_bytes(address.cast::<u8>(), 1, bytes as usize) };
        let (policy, preferred) = platform::host::page_policy(address as usize).unwrap();
        let placed = platform::host::page_node(address as usize).unwrap();
        // SAFETY: the mapping made above.
        unsafe { munmap(address, bytes as usize) }.unwrap();

        assert_eq!(policy, libc::MPOL_PREFERRED);
        assert_eq!(preferred[node as usize / 64], 1 << (node % 64));
        assert_eq!(placed, node);
    }

    /// Whether a shared mapping of `bytes` of `descriptor` with `protection` can be made.
    fn maps(descriptor: &OwnedFd, bytes: usize, protection: rustix::mm::ProtFlags) -> bool {
        TempMapping::map(descriptor, bytes, protection).is_ok()
    }

    /// Published content sealed read-only is mapped writable by no one afterwards, through the
    /// very descriptor that created it, and stays readable; memory that is not sealable refuses
    /// every seal, so no process it reaches seals it against its writers.
    #[test]
    fn sealed_memory_is_mapped_read_only_and_unsealable_memory_takes_no_seal() {
        use rustix::mm::ProtFlags;

        let bytes = 4 << 20;
        let (published, _) = shared_memory("evoserve-published", bytes, None, true).unwrap();
        let length = bytes as usize;
        assert!(maps(&published, length, ProtFlags::READ | ProtFlags::WRITE));
        seal_read_only(&published).unwrap();
        assert!(!maps(
            &published,
            length,
            ProtFlags::READ | ProtFlags::WRITE
        ));
        assert!(maps(&published, length, ProtFlags::READ));

        let (mutable, _) = shared_memory("evoserve-mutable", bytes, None, false).unwrap();
        assert!(seal_read_only(&mutable).is_err());
        assert!(maps(&mutable, length, ProtFlags::READ | ProtFlags::WRITE));
    }
}
