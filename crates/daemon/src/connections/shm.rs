//! Anonymous shared-memory buffers (`memfd_create`) carrying raw socket bytes between
//! the daemon's connection backend and protocol handler packages (`specs/core.md` §3.6).
//!
//! Each accepted connection owns an anonymous shared-memory receive buffer (`rx`) and
//! transmit buffer (`tx`). Because the backing storage is a kernel memfd, its file
//! descriptor can be shared across the daemon/engine process boundary and preserved across
//! `fexecve` without copying or dropping buffered bytes.

use std::fs::File;
use std::io::{self, Read as _, Seek as _, SeekFrom, Write as _};
use std::os::fd::{AsFd as _, OwnedFd};

/// A growable shared-memory byte queue backed by an anonymous `memfd`.
#[derive(Debug)]
pub(crate) struct ShmBuffer {
    file: File,
    /// Number of committed bytes from the start of the buffer (consumed prefix).
    read_pos: usize,
    /// Number of written bytes from the start of the buffer.
    write_pos: usize,
    /// Allocated file capacity in bytes.
    capacity: usize,
}

impl ShmBuffer {
    /// Default initial shared-memory allocation per connection buffer (64 KiB).
    pub(crate) const INITIAL_CAPACITY: usize = 64 * 1024;

    /// Allocates a fresh anonymous shared-memory buffer with at least `initial_capacity` bytes.
    pub(crate) fn new(initial_capacity: usize) -> io::Result<Self> {
        let capacity = initial_capacity.max(4096);
        let file = proto::shared_memory::anonymous(capacity)?;
        Ok(Self {
            file,
            read_pos: 0,
            write_pos: 0,
            capacity,
        })
    }

    /// Reconstructs a buffer from an inherited memfd descriptor and byte range after `exec`.
    pub(crate) fn from_fd(fd: OwnedFd, read_pos: usize, write_pos: usize) -> io::Result<Self> {
        let file = File::from(fd);
        let len = usize::try_from(file.metadata()?.len()).unwrap_or(write_pos);
        Ok(Self {
            file,
            read_pos: read_pos.min(write_pos),
            write_pos,
            capacity: len.max(write_pos),
        })
    }

    /// Duplicates the underlying memfd descriptor (for sharing with an engine or across `exec`).
    pub(crate) fn duplicate_fd(&self) -> io::Result<OwnedFd> {
        self.file.as_fd().try_clone_to_owned()
    }

    /// Unconsumed readable bytes currently stored in the buffer.
    pub(crate) fn readable_len(&self) -> usize {
        self.write_pos.saturating_sub(self.read_pos)
    }

    /// Current read cursor offset.
    pub(crate) fn read_pos(&self) -> usize {
        self.read_pos
    }

    /// Current write cursor offset.
    pub(crate) fn write_pos(&self) -> usize {
        self.write_pos
    }

    /// Appends `bytes` at `write_pos`, growing the memfd when needed.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let needed = self.write_pos.saturating_add(bytes.len());
        if needed > self.capacity {
            let next = needed.max(self.capacity.saturating_mul(2));
            self.file.set_len(next as u64)?;
            self.capacity = next;
        }
        self.file.seek(SeekFrom::Start(self.write_pos as u64))?;
        self.file.write_all(bytes)?;
        self.write_pos = needed;
        Ok(())
    }

    /// Reads all currently unread bytes `[read_pos..write_pos]` without advancing `read_pos`.
    pub(crate) fn peek_all(&mut self) -> io::Result<Vec<u8>> {
        let len = self.readable_len();
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0_u8; len];
        self.file.seek(SeekFrom::Start(self.read_pos as u64))?;
        self.file.read_exact(&mut out)?;
        Ok(out)
    }

    /// Marks `count` leading bytes as consumed; compacts cursors to 0 when the buffer empties.
    pub(crate) fn consume(&mut self, count: usize) {
        let step = count.min(self.readable_len());
        self.read_pos += step;
        if self.read_pos == self.write_pos {
            self.read_pos = 0;
            self.write_pos = 0;
        }
    }
}
