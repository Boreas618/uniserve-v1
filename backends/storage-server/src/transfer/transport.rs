//! Unified RDMA transport abstraction across NIXL and Mooncake Transfer Engine.
//!
//! A single associated-type [`Transport`] trait captures registration, region slicing, protocol
//! encoding, 2D row-strided posting, completion waiting/settling, and loopback calibration:
//!
//! - [`LoopbackPair`] is statically monomorphized over `T: Transport` for calibration with zero
//!   runtime transport branching.
//! - [`RegisteredRange`], [`RegionHandle`], [`RemoteTarget`], and [`ActiveTransfer`] erase `T`
//!   once at the runtime dispatch boundary so `storage`, `contexts`, `staging`, `network`, and
//!   `threads` operate over one transport-agnostic contract without parallel per-transport enums.

use std::any::Any;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ::storage::protocol::{LinkEnd, Registration};
use ::storage::settings::Transports;
use hlse::kv::Transport as TransportKind;
use serde::{Deserialize, Serialize};

use crate::Error;

use super::mooncake;
use super::network::Network;
use super::nixl;

/// The key of the next NIXL registration of the process (`nixl::Region::key`):
/// keys are never reused while the process, and with it its agent, lives.
static NIXL_KEYS: AtomicU64 = AtomicU64::new(1);

/// A key for a new NIXL registration.
pub(super) fn nixl_key() -> u64 {
    NIXL_KEYS.fetch_add(1, Ordering::Relaxed)
}

/// Which way a move between this host and another host goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Direction {
    /// From the other host's region into this host's allocation: a READ.
    Read,
    /// From this host's allocation into the other host's region: a WRITE.
    Write,
}

/// How a copy from another host's storage reaches this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemotePath {
    /// Another host's device storage of the NVLink fabric, imported by its fabric handle and
    /// copied by the copy engines of the destination's GPU.
    Fabric,
    /// A NIXL READ this host's agent posts through the host's RDMA ports (and a NIXL WRITE the
    /// other way, at the same rate).
    Read,
    /// A READ the Transfer Engine of this host posts through the host's RDMA ports (and a WRITE
    /// the other way, at the same rate).
    Mooncake,
}

/// Whether a registered storage range resides in host DRAM or GPU VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryKind {
    Host,
    Device,
}

/// A transport-agnostic 2D row-strided READ or WRITE between a local and remote registration.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowTransfer {
    pub(crate) direction: Direction,
    pub(crate) local_offset: u64,
    pub(crate) local_pitch: u64,
    pub(crate) remote_offset: u64,
    pub(crate) remote_pitch: u64,
    pub(crate) row_bytes: u64,
    pub(crate) rows: u64,
}

impl RowTransfer {
    /// A single contiguous RDMA READ of `len` bytes from offset 0 into offset 0.
    pub(crate) const fn contiguous_read(len: usize) -> Self {
        Self {
            direction: Direction::Read,
            local_offset: 0,
            local_pitch: 0,
            remote_offset: 0,
            remote_pitch: 0,
            row_bytes: len as u64,
            rows: 1,
        }
    }
}

/// Associated-type contract implemented by every RDMA transfer transport (NIXL and Mooncake
/// Transfer Engine).
pub(crate) trait Transport: Send + Sync + 'static {
    /// Owned local RDMA registration, deregistered on drop.
    type Registration: Send + Sync + 'static;
    /// Copyable handle to a locally registered range.
    type Region: Copy + Send + Sync + fmt::Debug + 'static;
    /// Remote peer endpoint and base address/region descriptor.
    type Endpoint: Send + Sync + 'static;
    /// In-flight RDMA READ or WRITE operation.
    type Transfer: Send + 'static;

    /// Wire-level transport selector (`Nixl` or `Mooncake`).
    const KIND: TransportKind;

    /// Calibrated [`RemotePath`] corresponding to this transport.
    const REMOTE_PATH: RemotePath;

    /// Registers `[address, address + len)` of `kind` with this transport.
    ///
    /// # Safety
    ///
    /// `[address, address + len)` must stay mapped (and writable when `writable` is true) until
    /// after the returned registration drops, with no Rust references aliasing its bytes.
    unsafe fn register(
        &self,
        kind: MemoryKind,
        address: u64,
        len: usize,
        writable: bool,
    ) -> Result<Self::Registration, Error>;

    /// Extracts the copyable [`Self::Region`] handle from an owned registration.
    fn region(registration: &Self::Registration) -> Self::Region;

    /// Narrows a local [`Self::Region`] to `[offset, offset + bytes)`.
    fn slice_region(region: Self::Region, offset: u64, bytes: u64) -> Self::Region;

    /// Encodes a local [`Self::Region`] as a wire protocol [`Registration`].
    fn protocol_registration(region: Self::Region, end: LinkEnd, bytes: u64) -> Registration;

    /// Exports this endpoint's peer-discovery metadata blob.
    fn export_metadata(&self) -> Result<Vec<u8>, Error>;

    /// Posts a 2D row-strided READ or WRITE between `local` and `remote`.
    fn post_rows(
        &self,
        local: Self::Region,
        remote: &Self::Endpoint,
        transfer: RowTransfer,
    ) -> Result<Self::Transfer, Error>;

    /// Waits until `transfer` completes, from `expected` on, bounded by `timeout`.
    fn wait(
        transfer: &mut Self::Transfer,
        expected: Instant,
        timeout: Duration,
    ) -> Result<(), Error>;

    /// Reports whether a transfer whose wait failed no longer reads or writes its regions.
    fn settle(transfer: &mut Self::Transfer) -> bool;

    /// Creates a local `(source, reader)` loopback pair for RDMA calibration on this host.
    fn loopback_pair() -> Result<(Self, Self), Error>
    where
        Self: Sized;

    /// Connects `self` (the reader) to `source` and turns each registered source region into a
    /// remote [`Self::Endpoint`].
    fn connect_loopback(
        &self,
        source: &Self,
        sources: &[Self::Region],
    ) -> Result<Vec<Self::Endpoint>, Error>;
}

/// Remote NIXL target: the peer agent name and its registered region descriptor.
#[derive(Clone, Debug)]
pub(crate) struct NixlEndpoint {
    pub(crate) peer: String,
    pub(crate) region: nixl::Region,
}

/// Remote Mooncake Transfer Engine target: opened segment handle and remote base address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MooncakeEndpoint {
    pub(crate) segment: mooncake::SegmentId,
    pub(crate) address: u64,
}

impl Transport for nixl::Agent {
    type Registration = nixl::Registration;
    type Region = nixl::Region;
    type Endpoint = NixlEndpoint;
    type Transfer = nixl::Transfer;

    const KIND: TransportKind = TransportKind::Nixl;
    const REMOTE_PATH: RemotePath = RemotePath::Read;

    unsafe fn register(
        &self,
        kind: MemoryKind,
        address: u64,
        len: usize,
        writable: bool,
    ) -> Result<Self::Registration, Error> {
        let region = nixl::Region {
            segment: nixl_segment(kind),
            address,
            len,
            key: nixl_key(),
        };
        let access = if writable {
            nixl::Access::ReadWrite
        } else {
            nixl::Access::Read
        };
        // SAFETY: forwarded from caller.
        unsafe { nixl::Agent::register(self, region, access) }
    }

    fn region(registration: &Self::Registration) -> Self::Region {
        registration.region()
    }

    fn slice_region(region: Self::Region, offset: u64, bytes: u64) -> Self::Region {
        nixl::Region {
            address: region.address + offset,
            len: bytes as usize,
            ..region
        }
    }

    fn protocol_registration(region: Self::Region, end: LinkEnd, _bytes: u64) -> Registration {
        Registration {
            end,
            key: region.key,
            address: region.address,
            bytes: region.len as u64,
            // The server fills in fabric handles from its own allocation records.
            fabric: None,
        }
    }

    fn export_metadata(&self) -> Result<Vec<u8>, Error> {
        self.metadata()
    }

    fn post_rows(
        &self,
        local: Self::Region,
        remote: &Self::Endpoint,
        transfer: RowTransfer,
    ) -> Result<Self::Transfer, Error> {
        let len = usize::try_from(transfer.row_bytes)
            .map_err(|_| Error::NixlArgument("a chunk exceeds the address space".to_owned()))?;
        let row_region = |region: nixl::Region, offset: u64, pitch: u64, row: u64| nixl::Region {
            address: region.address + offset + row * pitch,
            len,
            ..region
        };
        let copies: Vec<nixl::CopyDesc> = (0..transfer.rows)
            .map(|row| {
                let local_row = row_region(local, transfer.local_offset, transfer.local_pitch, row);
                let remote_row = row_region(
                    remote.region,
                    transfer.remote_offset,
                    transfer.remote_pitch,
                    row,
                );
                match transfer.direction {
                    Direction::Write => nixl::CopyDesc {
                        source: local_row,
                        destination: remote_row,
                    },
                    Direction::Read => nixl::CopyDesc {
                        source: remote_row,
                        destination: local_row,
                    },
                }
            })
            .collect();
        match transfer.direction {
            Direction::Write => self.write(&remote.peer, &copies),
            Direction::Read => self.read(&remote.peer, &copies),
        }
    }

    fn wait(
        transfer: &mut Self::Transfer,
        expected: Instant,
        timeout: Duration,
    ) -> Result<(), Error> {
        transfer.wait(expected, timeout)
    }

    fn settle(transfer: &mut Self::Transfer) -> bool {
        matches!(transfer.poll(), Ok(true))
    }

    fn loopback_pair() -> Result<(Self, Self), Error> {
        let backend = nixl::Backend::of_host(Transports::Rdma)?;
        let source = nixl::Agent::new(&nixl::agent_name()?, &backend)?;
        let reader = nixl::Agent::new(&nixl::agent_name()?, &backend)?;
        Ok((source, reader))
    }

    fn connect_loopback(
        &self,
        source: &Self,
        sources: &[Self::Region],
    ) -> Result<Vec<Self::Endpoint>, Error> {
        let peer = self.load_peer(&source.metadata()?)?;
        Ok(sources
            .iter()
            .copied()
            .map(|region| NixlEndpoint {
                peer: peer.clone(),
                region,
            })
            .collect())
    }
}

impl Transport for mooncake::Engine {
    type Registration = mooncake::Registration;
    type Region = u64;
    type Endpoint = MooncakeEndpoint;
    type Transfer = mooncake::Batch;

    const KIND: TransportKind = TransportKind::Mooncake;
    const REMOTE_PATH: RemotePath = RemotePath::Mooncake;

    unsafe fn register(
        &self,
        _kind: MemoryKind,
        address: u64,
        len: usize,
        writable: bool,
    ) -> Result<Self::Registration, Error> {
        if !writable {
            return Err(Error::TransferEngineArgument(
                "a read-only allocation crosses hosts over NIXL: the Transfer Engine registers \
                 storage for remote writes"
                    .to_owned(),
            ));
        }
        // SAFETY: forwarded from caller.
        unsafe { mooncake::Engine::register(self, address, len) }
    }

    fn region(registration: &Self::Registration) -> Self::Region {
        registration.address()
    }

    fn slice_region(region: Self::Region, offset: u64, _bytes: u64) -> Self::Region {
        region + offset
    }

    fn protocol_registration(region: Self::Region, end: LinkEnd, bytes: u64) -> Registration {
        Registration {
            end,
            // Mooncake Transfer Engine names a registered range by address alone.
            key: 0,
            address: region,
            bytes,
            fabric: None,
        }
    }

    fn export_metadata(&self) -> Result<Vec<u8>, Error> {
        Ok(self.name().as_bytes().to_vec())
    }

    fn post_rows(
        &self,
        local: Self::Region,
        remote: &Self::Endpoint,
        transfer: RowTransfer,
    ) -> Result<Self::Transfer, Error> {
        let copies: Vec<mooncake::CopyDesc> = (0..transfer.rows)
            .map(|row| mooncake::CopyDesc {
                local: local + transfer.local_offset + row * transfer.local_pitch,
                remote: remote.address + transfer.remote_offset + row * transfer.remote_pitch,
                len: transfer.row_bytes,
            })
            .collect();
        match transfer.direction {
            Direction::Write => self.write(remote.segment, &copies),
            Direction::Read => self.read(remote.segment, &copies),
        }
    }

    fn wait(
        transfer: &mut Self::Transfer,
        expected: Instant,
        timeout: Duration,
    ) -> Result<(), Error> {
        transfer.wait(expected, timeout)
    }

    fn settle(transfer: &mut Self::Transfer) -> bool {
        transfer.settle()
    }

    fn loopback_pair() -> Result<(Self, Self), Error> {
        let host = crate::host_name()?;
        let topology = mooncake::Topology::of_host()?;
        let source = mooncake::Engine::new(&host, &topology)?;
        let reader = mooncake::Engine::new(&host, &topology)?;
        Ok((source, reader))
    }

    fn connect_loopback(
        &self,
        source: &Self,
        sources: &[Self::Region],
    ) -> Result<Vec<Self::Endpoint>, Error> {
        let segment = self.open(source.name())?;
        Ok(sources
            .iter()
            .copied()
            .map(|address| MooncakeEndpoint { segment, address })
            .collect())
    }
}

/// The calibrated [`RemotePath`] corresponding to a cross-host [`TransportKind`].
pub(crate) fn remote_path(transport: TransportKind) -> RemotePath {
    match transport {
        TransportKind::Nixl => nixl::Agent::REMOTE_PATH,
        TransportKind::Mooncake => mooncake::Engine::REMOTE_PATH,
    }
}

/// A statically monomorphized local `(source, reader)` loopback pair for timing RDMA READs during
/// host calibration.
pub(crate) struct LoopbackPair<T: Transport> {
    /// Declared before `source` and `reader` so source registrations deregister before endpoints
    /// drop.
    source_registrations: Vec<T::Registration>,
    source: T,
    reader: T,
}

impl<T: Transport> LoopbackPair<T> {
    /// Creates two RDMA endpoints (`source` and `reader`) on this host for transport `T`.
    pub(crate) fn new() -> Result<Self, Error> {
        let (source, reader) = T::loopback_pair()?;
        Ok(Self {
            source_registrations: Vec::new(),
            source,
            reader,
        })
    }

    /// Registers a source storage range on `source`, retaining its registration for the lifetime
    /// of `self`.
    ///
    /// # Safety
    ///
    /// `[address, address + len)` must remain mapped writable for the full lifetime of `self`,
    /// with no Rust references aliasing its bytes.
    pub(crate) unsafe fn register_source(
        &mut self,
        kind: MemoryKind,
        address: u64,
        len: usize,
    ) -> Result<T::Region, Error> {
        // SAFETY: forwarded from caller.
        let registration = unsafe { self.source.register(kind, address, len, true) }?;
        let region = T::region(&registration);
        self.source_registrations.push(registration);
        Ok(region)
    }

    /// Connects `reader` to `source` after all source ranges are registered, returning one
    /// [`Transport::Endpoint`] per source region.
    pub(crate) fn connect(&self, sources: &[T::Region]) -> Result<Vec<T::Endpoint>, Error> {
        self.reader.connect_loopback(&self.source, sources)
    }

    /// Registers a destination storage range on `reader`.
    ///
    /// # Safety
    ///
    /// `[address, address + len)` must remain mapped writable until the returned registration
    /// drops, with no Rust references aliasing its bytes.
    pub(crate) unsafe fn register_reader(
        &self,
        kind: MemoryKind,
        address: u64,
        len: usize,
    ) -> Result<T::Registration, Error> {
        // SAFETY: forwarded from caller.
        unsafe { self.reader.register(kind, address, len, true) }
    }

    /// Posts a single contiguous RDMA READ of `len` bytes from `source` into `destination`.
    pub(crate) fn read(
        &self,
        source: &T::Endpoint,
        destination: T::Region,
        len: usize,
    ) -> Result<T::Transfer, Error> {
        self.reader
            .post_rows(destination, source, RowTransfer::contiguous_read(len))
    }
}

/// Provides access to the process's lazily initialized instance of transport `T`.
pub(super) trait TransportAccess<T: Transport> {
    fn transport(&self) -> Result<&T, String>;
}

trait ErasedRegistration: Send + Sync {
    fn region(&self) -> RegionHandle;
}

struct TypedRegistration<T: Transport>(T::Registration);

impl<T: Transport> ErasedRegistration for TypedRegistration<T> {
    fn region(&self) -> RegionHandle {
        RegionHandle::new::<T>(T::region(&self.0))
    }
}

/// Owned type-erased RDMA registration for any [`Transport`], deregistered on drop.
pub(crate) struct RegisteredRange(Box<dyn ErasedRegistration>);

impl RegisteredRange {
    /// Wraps a concrete [`Transport::Registration`].
    pub(crate) fn new<T: Transport>(registration: T::Registration) -> Self {
        Self(Box::new(TypedRegistration::<T>(registration)))
    }

    /// Returns a cloneable handle to the registered local region.
    pub(crate) fn region(&self) -> RegionHandle {
        self.0.region()
    }
}

trait ErasedRegion: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn slice(&self, offset: u64, bytes: u64) -> RegionHandle;
    fn protocol_registration(&self, end: LinkEnd, bytes: u64) -> Registration;
}

struct TypedRegion<T: Transport>(T::Region);

impl<T: Transport> ErasedRegion for TypedRegion<T> {
    fn as_any(&self) -> &dyn Any {
        &self.0
    }

    fn slice(&self, offset: u64, bytes: u64) -> RegionHandle {
        RegionHandle::new::<T>(T::slice_region(self.0, offset, bytes))
    }

    fn protocol_registration(&self, end: LinkEnd, bytes: u64) -> Registration {
        T::protocol_registration(self.0, end, bytes)
    }
}

/// Cloneable handle to a locally registered range of any [`Transport`].
#[derive(Clone)]
pub(crate) struct RegionHandle(Arc<dyn ErasedRegion>);

impl RegionHandle {
    /// Wraps a concrete [`Transport::Region`].
    pub(crate) fn new<T: Transport>(region: T::Region) -> Self {
        Self(Arc::new(TypedRegion::<T>(region)))
    }

    /// Narrows the region to `[offset, offset + bytes)`.
    pub(crate) fn slice(&self, offset: u64, bytes: u64) -> Self {
        self.0.slice(offset, bytes)
    }

    /// Encodes the local region as a wire protocol [`Registration`].
    pub(super) fn protocol_registration(&self, end: LinkEnd, bytes: u64) -> Registration {
        self.0.protocol_registration(end, bytes)
    }

    fn downcast<T: Transport>(&self) -> Option<T::Region> {
        self.0.as_any().downcast_ref::<T::Region>().copied()
    }
}

trait ErasedEndpoint: Send + Sync {
    fn transport(&self) -> TransportKind;
    fn post(
        &self,
        network: &Network,
        endpoint: &str,
        local: &RegionHandle,
        transfer: RowTransfer,
    ) -> Result<ActiveTransfer, String>;
}

struct TypedEndpoint<T: Transport>(T::Endpoint);

impl<T: Transport> ErasedEndpoint for TypedEndpoint<T>
where
    Network: TransportAccess<T>,
{
    fn transport(&self) -> TransportKind {
        T::KIND
    }

    fn post(
        &self,
        network: &Network,
        endpoint: &str,
        local: &RegionHandle,
        transfer: RowTransfer,
    ) -> Result<ActiveTransfer, String> {
        let what = match transfer.direction {
            Direction::Read => "READ from",
            Direction::Write => "WRITE into",
        };
        let local_region = local.downcast::<T>().ok_or_else(|| {
            format!(
                "transport mismatch posting a {what} {endpoint}: local and remote registrations \
                 belong to different transports"
            )
        })?;
        let transport = network.transport()?;
        transport
            .post_rows(local_region, &self.0, transfer)
            .map(ActiveTransfer::new::<T>)
            .map_err(|error| format!("posting a {what} {endpoint}: {error}"))
    }
}

/// Type-erased remote RDMA target backed by a concrete [`Transport::Endpoint`].
pub(super) struct RemoteTarget(Box<dyn ErasedEndpoint>);

impl RemoteTarget {
    /// Wraps a concrete [`Transport::Endpoint`].
    pub(super) fn new<T: Transport>(endpoint: T::Endpoint) -> Self
    where
        Network: TransportAccess<T>,
    {
        Self(Box::new(TypedEndpoint::<T>(endpoint)))
    }

    /// The transport that carries transfers against this remote target.
    pub(super) fn transport(&self) -> TransportKind {
        self.0.transport()
    }

    /// Posts a 2D row-strided READ or WRITE between `local` and this target.
    pub(super) fn post(
        &self,
        network: &Network,
        endpoint: &str,
        local: &RegionHandle,
        transfer: RowTransfer,
    ) -> Result<ActiveTransfer, String> {
        self.0.post(network, endpoint, local, transfer)
    }
}

trait ErasedTransfer: Send {
    fn wait(&mut self, expected: Instant, timeout: Duration) -> Result<(), Error>;
    fn settle(&mut self) -> bool;
}

struct TypedTransfer<T: Transport>(T::Transfer);

impl<T: Transport> ErasedTransfer for TypedTransfer<T> {
    fn wait(&mut self, expected: Instant, timeout: Duration) -> Result<(), Error> {
        T::wait(&mut self.0, expected, timeout)
    }

    fn settle(&mut self) -> bool {
        T::settle(&mut self.0)
    }
}

/// Type-erased in-flight RDMA transfer backed by a concrete [`Transport::Transfer`].
pub(crate) struct ActiveTransfer(Box<dyn ErasedTransfer>);

impl ActiveTransfer {
    /// Wraps a concrete [`Transport::Transfer`].
    pub(crate) fn new<T: Transport>(transfer: T::Transfer) -> Self {
        Self(Box::new(TypedTransfer::<T>(transfer)))
    }

    /// Waits until the transfer completes, from `expected` on, bounded by `timeout`. A transfer
    /// whose wait failed may still run: [`ActiveTransfer::settle`] tells whether it stopped.
    pub(crate) fn wait(&mut self, expected: Instant, timeout: Duration) -> Result<(), Error> {
        self.0.wait(expected, timeout)
    }

    /// Reports whether a transfer whose wait failed no longer reads or writes its regions.
    pub(crate) fn settle(&mut self) -> bool {
        self.0.settle()
    }
}

fn nixl_segment(kind: MemoryKind) -> nixl::Segment {
    match kind {
        MemoryKind::Host => nixl::Segment::Host,
        MemoryKind::Device => nixl::Segment::Device,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_handle_slices_and_encodes_protocol_registration_for_both_transports() {
        let nixl_region = RegionHandle::new::<nixl::Agent>(nixl::Region {
            segment: nixl::Segment::Host,
            address: 0x1000,
            len: 4096,
            key: 42,
        });
        let nixl_sliced = nixl_region.slice(0x200, 1024);
        let nixl_reg = nixl_sliced.protocol_registration(LinkEnd::Host, 1024);
        assert_eq!(nixl_reg.key, 42);
        assert_eq!(nixl_reg.address, 0x1200);
        assert_eq!(nixl_reg.bytes, 1024);

        let mooncake_region = RegionHandle::new::<mooncake::Engine>(0x2000);
        let mooncake_sliced = mooncake_region.slice(0x400, 8192);
        let mooncake_reg = mooncake_sliced.protocol_registration(LinkEnd::Host, 8192);
        assert_eq!(mooncake_reg.key, 0);
        assert_eq!(mooncake_reg.address, 0x2400);
        assert_eq!(mooncake_reg.bytes, 8192);
    }
}
