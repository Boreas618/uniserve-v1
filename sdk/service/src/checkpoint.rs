//! CRIU-style process-state checkpoint and restore primitives ([`Checkpointable`], [`FdTable`]).
//!
//! Across an in-place daemon or Storage Server upgrade, stateful subsystems serialize their pure
//! data into a [`Checkpointable::Snapshot`] and register every kernel file descriptor they own
//! (listening sockets, client connections, pidfds, memfds, lock files) in a shared [`FdTable`].
//! Each snapshot stores explicit slot indices instead of relying on fragile positional ordering
//! across nested subsystems.

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// Answer sent by a successor process to its predecessor during an in-place process handover,
/// shared by the daemon and the Storage Server.
///
/// `P` carries an optional process-specific pre-copy checkpoint acknowledgement (for example,
/// the Storage Server's prepared ledger version); processes without a pre-copy round use the
/// default `P = ()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HandoverReply<P = ()> {
    /// The successor speaks every stated version/format and proceeds with the handover.
    Accepted,
    /// The successor prepared pre-copied state `P` and is ready for the boundary.
    Prepared(P),
    /// The successor refuses the handover for `reason` and serves nothing.
    Refused { reason: String },
    /// The successor serves from the boundary on, under process id `pid`.
    Serving { pid: u32 },
}

impl<P: Serialize + DeserializeOwned> crate::Message for HandoverReply<P> {
    fn encode(&self) -> io::Result<Vec<u8>> {
        crate::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        crate::msgpack::decode_lenient(payload)
    }
}

/// The files a process restored from its predecessor's checkpoint and does not own yet: the
/// sockets and records at the predecessor's paths stay the predecessor's while it serves, so a
/// successor that refuses the handover, or cannot tell its predecessor that it serves, removes
/// none of them as it drops what it restored. Once the successor told its predecessor that it
/// serves ([`HandoverReply::Serving`]), it calls [`Inheritance::serve`], and every file restored
/// under the inheritance is its own from then on, removed when it stops. Clones share one state.
#[derive(Debug, Clone, Default)]
pub struct Inheritance(Arc<AtomicBool>);

impl Inheritance {
    /// The files of a handover that has not passed: removed by no one this process restored.
    pub fn new() -> Self {
        Self::default()
    }

    /// The files of a process that owns what it restores at once, as a restore within one
    /// process does.
    pub fn owned() -> Self {
        let inheritance = Self::new();
        inheritance.serve();
        inheritance
    }

    /// This process serves in its predecessor's place: the files restored under this
    /// inheritance are its own.
    pub fn serve(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Whether this process owns the files restored under this inheritance.
    pub fn owns(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Unified CRIU-style checkpoint and restore contract for stateful subsystems crossing an
/// in-place process upgrade.
///
/// Implementations serialize pure data fields into [`Self::Snapshot`] and register all owned
/// kernel descriptors in [`FdTable`], recording their slot indices in the snapshot. Restoration
/// consumes descriptors by slot index and rebuilds live resources using [`Self::Context`].
pub trait Checkpointable: Sized {
    /// Serializable snapshot payload carrying data state and [`FdTable`] slot indices.
    type Snapshot: Serialize + DeserializeOwned;
    /// External collaborators or runtime configuration required during restoration.
    type Context;
    /// Error returned when checkpointing or restoring fails.
    type Error;

    /// Captures live state into a serializable snapshot, registering owned descriptors in `fds`.
    ///
    /// # Errors
    ///
    /// Fails when the subsystem is not in a checkpointable state or a descriptor cannot be
    /// extracted or duplicated.
    fn checkpoint(self, fds: &mut FdTable) -> Result<Self::Snapshot, Self::Error>;

    /// Reconstructs live state from `snap`, taking owned descriptors from `fds`.
    ///
    /// # Errors
    ///
    /// Fails when a referenced descriptor slot is missing or the restored state is invalid.
    fn restore(
        snap: Self::Snapshot,
        fds: &mut FdTable,
        ctx: &Self::Context,
    ) -> Result<Self, Self::Error>;
}

/// POSIX file-descriptor table paired with a serialized checkpoint snapshot.
///
/// Descriptors pushed during [`Checkpointable::checkpoint`] receive stable zero-based slot
/// indices stored inside snapshots. On the restoring process, [`FdTable::from_fds`] reconstructs
/// the table from the `SCM_RIGHTS` descriptor array and each subsystem takes its own descriptors
/// by slot index.
#[derive(Debug, Default)]
pub struct FdTable {
    slots: Vec<Option<OwnedFd>>,
}

impl FdTable {
    /// Creates an empty descriptor table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a descriptor table populated with `fds` at slots `0..fds.len()`.
    #[must_use]
    pub fn from_fds(fds: impl IntoIterator<Item = OwnedFd>) -> Self {
        Self {
            slots: fds.into_iter().map(Some).collect(),
        }
    }

    /// Registers `fd` in the table and returns its zero-based slot index.
    pub fn push(&mut self, fd: OwnedFd) -> usize {
        let slot = self.slots.len();
        self.slots.push(Some(fd));
        slot
    }

    /// Registers every descriptor in `fds` and returns their slot indices in order.
    pub fn extend(&mut self, fds: impl IntoIterator<Item = OwnedFd>) -> Vec<usize> {
        fds.into_iter().map(|fd| self.push(fd)).collect()
    }

    /// Takes ownership of the descriptor at `slot`.
    ///
    /// # Errors
    ///
    /// Fails with [`io::ErrorKind::InvalidData`] if `slot` is out of range or was already taken.
    pub fn take(&mut self, slot: usize) -> io::Result<OwnedFd> {
        self.slots
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("checkpoint descriptor slot {slot} is missing or already taken"),
                )
            })
    }

    /// Borrows the descriptor at `slot` without taking ownership.
    ///
    /// # Errors
    ///
    /// Fails with [`io::ErrorKind::InvalidData`] if `slot` is out of range or was already taken.
    pub fn get(&self, slot: usize) -> io::Result<BorrowedFd<'_>> {
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .map(AsFd::as_fd)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("checkpoint descriptor slot {slot} is missing or already taken"),
                )
            })
    }

    /// Duplicates the descriptor at `slot` without removing it from the table.
    ///
    /// # Errors
    ///
    /// Fails if `slot` is absent or duplicating the descriptor fails.
    pub fn clone_fd(&self, slot: usize) -> io::Result<OwnedFd> {
        self.get(slot)?.try_clone_to_owned()
    }

    /// Number of descriptor slots allocated in this table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether no descriptor slots have been registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Borrows every descriptor in slot order for `SCM_RIGHTS` transmission while retaining
    /// ownership in case the successor refuses the checkpoint and the predecessor must restore.
    ///
    /// # Errors
    ///
    /// Fails with [`io::ErrorKind::InvalidData`] if any slot has already been taken.
    pub fn borrowed(&self) -> io::Result<Vec<BorrowedFd<'_>>> {
        self.slots
            .iter()
            .enumerate()
            .map(|(slot, fd)| {
                fd.as_ref().map(AsFd::as_fd).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("checkpoint descriptor slot {slot} was already taken"),
                    )
                })
            })
            .collect()
    }

    /// Duplicates every descriptor in slot order while keeping the table intact for rollback.
    ///
    /// # Errors
    ///
    /// Fails if any slot was already taken or duplicating a descriptor fails.
    pub fn clone_all(&self) -> io::Result<Vec<OwnedFd>> {
        self.slots
            .iter()
            .enumerate()
            .map(|(slot, fd)| {
                fd.as_ref()
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("checkpoint descriptor slot {slot} was already taken"),
                        )
                    })?
                    .as_fd()
                    .try_clone_to_owned()
            })
            .collect()
    }

    /// Consumes the table and returns all descriptors in slot order.
    ///
    /// # Errors
    ///
    /// Fails with [`io::ErrorKind::InvalidData`] if any slot was already taken.
    pub fn into_fds(self) -> io::Result<Vec<OwnedFd>> {
        self.slots
            .into_iter()
            .enumerate()
            .map(|(slot, fd)| {
                fd.ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("checkpoint descriptor slot {slot} was already taken"),
                    )
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read as _, Write as _};

    use super::*;

    #[test]
    fn fd_table_push_take_and_reject_double_take() {
        let (r1, mut w1) = {
            let (r, w) = crate::pipe_cloexec().expect("pipe");
            (r, std::fs::File::from(w))
        };
        let (r2, mut w2) = {
            let (r, w) = crate::pipe_cloexec().expect("pipe");
            (r, std::fs::File::from(w))
        };
        w1.write_all(b"one").expect("write");
        w2.write_all(b"two").expect("write");

        let mut table = FdTable::new();
        let s1 = table.push(r1);
        let s2 = table.push(r2);
        assert_eq!((s1, s2, table.len()), (0, 1, 2));
        assert_eq!(table.borrowed().expect("borrowed").len(), 2);

        // Out-of-order restoration by explicit slot index.
        let mut f2 = std::fs::File::from(table.take(s2).expect("take s2"));
        let mut f1 = std::fs::File::from(table.take(s1).expect("take s1"));
        let mut b1 = [0_u8; 3];
        let mut b2 = [0_u8; 3];
        f1.read_exact(&mut b1).expect("read");
        f2.read_exact(&mut b2).expect("read");
        assert_eq!((&b1, &b2), (b"one", b"two"));

        assert_eq!(
            table.take(s1).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            table.take(99).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn handover_reply_round_trips_over_connection_for_unit_and_typed_progress() {
        let (mut left, mut right) = crate::Connection::pair().expect("pair");
        let unit_replies = [
            HandoverReply::<()>::Accepted,
            HandoverReply::Refused {
                reason: "version mismatch".to_owned(),
            },
            HandoverReply::Serving { pid: 4242 },
        ];
        for reply in &unit_replies {
            left.deliver(reply).expect("deliver unit reply");
            assert_eq!(right.recv_next::<HandoverReply>().expect("recv"), *reply);
        }

        let typed = HandoverReply::Prepared((7_u64, 3_usize, 11_u64, 19_u64));
        left.deliver(&typed).expect("deliver typed reply");
        assert_eq!(
            right
                .recv_next::<HandoverReply<(u64, usize, u64, u64)>>()
                .expect("recv typed"),
            typed
        );

        // Lenient decoding skips unknown fields written by another build.
        #[derive(Serialize)]
        enum FutureReply {
            Refused { reason: String, detail: u32 },
        }
        impl crate::Message for FutureReply {
            fn encode(&self) -> io::Result<Vec<u8>> {
                crate::msgpack::encode(self)
            }
            fn decode(_: &[u8]) -> io::Result<Self> {
                unreachable!()
            }
        }
        left.deliver(&FutureReply::Refused {
            reason: "extra field".to_owned(),
            detail: 99,
        })
        .expect("deliver future reply");
        assert_eq!(
            right.recv_next::<HandoverReply>().expect("decode lenient"),
            HandoverReply::Refused {
                reason: "extra field".to_owned(),
            }
        );
    }

    #[test]
    fn fd_table_round_trip_via_into_fds_and_from_fds() {
        let (r, w) = crate::pipe_cloexec().expect("pipe");
        let mut table = FdTable::new();
        let slot = table.push(r);
        let cloned = table.clone_all().expect("clone_all");
        assert_eq!(cloned.len(), 1);
        let raw = table.into_fds().expect("into_fds");
        let mut restored = FdTable::from_fds(raw);
        assert!(restored.take(slot).is_ok());
        drop(w);
    }
}
