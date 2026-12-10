//! Anonymous shared-memory files (`memfd_create`) carrying a connection's buffered bytes across
//! an in-place daemon `exec`.
//!
//! [`hlse_core::connections::Connections`] holds every connection's unconsumed received
//! bytes and unwritten response bytes; the handover writes each into a memfd of its own, whose
//! descriptor the next image inherits, so the handoff file carries none of them. The next image
//! reads them back into the machine it restores ([`take`]).

use std::fs::File;
use std::io::{self, Read as _, Seek as _, SeekFrom, Write as _};
use std::os::fd::OwnedFd;

/// A memfd holding exactly `bytes`, for the next image of an exec to read back with [`take`] at
/// `[0, bytes.len())`.
pub(crate) fn hold(bytes: &[u8]) -> io::Result<OwnedFd> {
    let mut file = service::shm::anonymous(c"hlse-connection", Some(bytes.len().max(1)))?;
    file.write_all(bytes)?;
    Ok(OwnedFd::from(file))
}

/// The bytes at `[start, end)` of the memfd `fd` an exec's handover wrote ([`hold`]).
pub(crate) fn take(fd: OwnedFd, start: usize, end: usize) -> io::Result<Vec<u8>> {
    let len = end.checked_sub(start).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("a handed-over buffer ends at {end}, before its start {start}"),
        )
    })?;
    let mut file = File::from(fd);
    let mut bytes = vec![0_u8; len];
    file.seek(SeekFrom::Start(start as u64))?;
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}
