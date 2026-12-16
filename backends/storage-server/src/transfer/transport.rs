//! RDMA transport layer across NIXL and Mooncake Transfer Engine.
//!
//! - [`LoopbackPair`] is statically monomorphized over `T: Transport` for calibration.
//! - [`RegisteredRange`], [`RegionHandle`], [`RemoteTarget`], and [`ActiveTransfer`] are direct
//!   2-variant enums (`Nixl` / `Mooncake`) with zero heap type erasure or dynamic dispatch.

use std::fmt;
use std::time::{Duration, Instant};

use ::storage::protocol::{LinkEnd, Registration, Span};
use ::storage::settings::Transports;
use hlse::kv::Transport as TransportKind;
use serde::{Deserialize, Serialize};

use crate::Error;

use super::mooncake;
use super::network::Network;
use super::nixl;
use super::tcp;
pub(crate) use super::tcp::TcpEndpoint;

/// How a copy from another host's storage reaches this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemotePath {
    /// Another host's device storage of the NVLink fabric, imported by its fabric handle and
    /// copied by the copy engines of the destination's GPU.
    Fabric,
    /// A NIXL READ this host's agent posts through the host's RDMA ports.
    Read,
    /// A READ the Transfer Engine of this host posts through the host's RDMA ports.
    Mooncake,
}

impl RemotePath {
    /// The `storage-server calibrate` CLI flag that measures this remote path.
    pub const fn calibrate_flag(self) -> &'static str {
        match self {
            Self::Fabric => "--fabric",
            Self::Read => "--reads",
            Self::Mooncake => "--mooncake-reads",
        }
    }
}

/// Hardware facts of this host that govern which cross-host [`RemotePath`]s are required during
/// calibration and selected during transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemoteHardware {
    /// Whether this host exposes at least one visible GPU to the Transfer Server.
    pub has_gpus: bool,
    /// Whether every visible GPU on this host supports NVLink fabric handles
    /// (`CU_MEM_HANDLE_TYPE_FABRIC` with an active IMEX channel).
    pub fabric: bool,
}

impl RemoteHardware {
    /// Whether cross-host NIXL reads into GPU device storage on this host use
    /// [`RemotePath::Fabric`]. Shared between [`required_remote_paths`] and
    /// [`select_remote_path`].
    pub const fn fabric_enabled(self) -> bool {
        self.has_gpus && self.fabric
    }
}

/// Whether a registered storage range resides in host DRAM or GPU VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryKind {
    Host,
    Device,
}

/// Number of RDMA descriptors `span` produces after folding contiguous 2D rows.
pub(crate) fn descriptor_count<S, D>(span: &Span<S, D>) -> usize {
    let (rows, _) = span.folded_rows();
    usize::try_from(rows).unwrap_or(usize::MAX)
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
    fn slice_region(region: Self::Region, offset: u64, bytes: u64) -> Result<Self::Region, String>;

    /// Encodes a local [`Self::Region`] as a wire protocol [`Registration`].
    fn protocol_registration(region: Self::Region, end: LinkEnd, bytes: u64) -> Registration;

    /// Exports this endpoint's peer-discovery metadata blob.
    fn export_metadata(&self) -> Result<Vec<u8>, Error>;

    /// Whether two remote endpoints share the same peer/segment and memory segment kind so they
    /// can be combined into a single batched RDMA transfer.
    fn same_target(a: &Self::Endpoint, b: &Self::Endpoint) -> bool;

    /// Posts a 2D row-strided RDMA READ from a remote source endpoint into a local destination.
    fn post_read(
        &self,
        span: Span<&Self::Endpoint, Self::Region>,
    ) -> Result<Self::Transfer, Error> {
        self.post_reads(&[span])
    }

    /// Posts a batch of 2D row-strided RDMA READs sharing compatible remote source endpoints
    /// ([`Self::same_target`]), coalescing adjacent contiguous descriptors.
    fn post_reads(
        &self,
        items: &[Span<&Self::Endpoint, Self::Region>],
    ) -> Result<Self::Transfer, Error>;

    /// Waits until `transfer` completes, from `expected` on, bounded by `timeout`.
    fn wait(
        transfer: &mut Self::Transfer,
        expected: Instant,
        timeout: Duration,
    ) -> Result<(), Error>;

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
            key: self.next_key(),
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

    fn slice_region(region: Self::Region, offset: u64, bytes: u64) -> Result<Self::Region, String> {
        let address = region
            .address
            .checked_add(offset)
            .ok_or_else(|| "NIXL region slice address overflows u64".to_owned())?;
        let len = usize::try_from(bytes)
            .map_err(|_| "NIXL region slice byte length overflows usize".to_owned())?;
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| "NIXL region slice range overflows u64".to_owned())?;
        if end > region.len as u64 {
            return Err(format!(
                "NIXL region slice [{offset}, {end}) exceeds registered region of {} bytes",
                region.len
            ));
        }
        Ok(nixl::Region {
            address,
            len,
            ..region
        })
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

    fn same_target(a: &Self::Endpoint, b: &Self::Endpoint) -> bool {
        a.peer == b.peer && a.region.segment == b.region.segment
    }

    fn post_reads(
        &self,
        items: &[Span<&Self::Endpoint, Self::Region>],
    ) -> Result<Self::Transfer, Error> {
        let Some(first) = items.first() else {
            return Err(Error::NixlArgument(
                "a batched NIXL transfer has at least one item".to_owned(),
            ));
        };
        let copies = build_nixl_batch_descs(items)?;
        self.read(&first.source.peer, &copies)
    }

    fn wait(
        transfer: &mut Self::Transfer,
        expected: Instant,
        timeout: Duration,
    ) -> Result<(), Error> {
        transfer.wait(expected, timeout)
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

    fn slice_region(
        region: Self::Region,
        offset: u64,
        _bytes: u64,
    ) -> Result<Self::Region, String> {
        region
            .checked_add(offset)
            .ok_or_else(|| "Mooncake region slice address overflows u64".to_owned())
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

    fn same_target(a: &Self::Endpoint, b: &Self::Endpoint) -> bool {
        a.segment == b.segment
    }

    fn post_reads(
        &self,
        items: &[Span<&Self::Endpoint, Self::Region>],
    ) -> Result<Self::Transfer, Error> {
        let Some(first) = items.first() else {
            return Err(Error::TransferEngineArgument(
                "a batched Transfer Engine transfer has at least one item".to_owned(),
            ));
        };
        let copies = build_mooncake_batch_descs(items)?;
        self.read(first.source.segment, &copies)
    }

    fn wait(
        transfer: &mut Self::Transfer,
        expected: Instant,
        timeout: Duration,
    ) -> Result<(), Error> {
        transfer.wait(expected, timeout)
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

/// Derives the complete set of [`RemotePath`]s that a deployment serving with `settings` on
/// `hardware` copies over and therefore must calibrate.
///
/// Both calibration (`Calibration::required` / `Calibration::flags`) and runtime copy path
/// selection ([`select_remote_path`]) derive from the same transport, `nixl_transports`, and
/// [`RemoteHardware`] rules so every path a transfer can select is measured upfront. When
/// `settings.nixl_transports == Transports::Rdma`, NVLink fabric bypass is disabled so NIXL READs
/// cross the RDMA network adapter even between two processes of one fabric-capable host.
pub(crate) fn required_remote_paths(
    settings: &::storage::ServerSettings,
    hardware: RemoteHardware,
) -> Vec<RemotePath> {
    if settings.peer_hosts == 0 {
        return Vec::new();
    }
    let mut paths = Vec::with_capacity(3);
    // Cross-host weight derivation and peer migration always use NIXL READ.
    paths.push(remote_path(TransportKind::Nixl));
    for &transport in &settings.handoff_transports {
        let path = remote_path(transport);
        if !paths.contains(&path) {
            paths.push(path);
        }
    }
    if settings.nixl_transports != Transports::Rdma && hardware.fabric_enabled() {
        paths.push(RemotePath::Fabric);
    }
    paths
}

/// Selects the [`RemotePath`] for a single concrete cross-host READ copy using the same
/// transport, `nixl_transports`, and [`RemoteHardware`] rules as [`required_remote_paths`].
///
/// Selection depends strictly on transport, `nixl_transports`, hardware capability, source handle
/// presence, destination device kind, and peer IMEX reachability—never on whether calibration
/// happens to hold a cost entry—so missing calibration data fails explicitly rather than
/// silently degrading.
pub(crate) fn select_remote_path(
    transport: TransportKind,
    nixl_transports: Transports,
    hardware: RemoteHardware,
    source_has_fabric: bool,
    destination_is_device: bool,
    peer_fabric_reachable: bool,
) -> RemotePath {
    if transport == TransportKind::Nixl
        && nixl_transports != Transports::Rdma
        && hardware.fabric_enabled()
        && source_has_fabric
        && destination_is_device
        && peer_fabric_reachable
    {
        RemotePath::Fabric
    } else {
        remote_path(transport)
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
        self.reader.post_read(Span {
            source,
            source_offset: 0,
            destination,
            destination_offset: 0,
            bytes: len as u64,
            rows: 1,
            source_pitch: 0,
            destination_pitch: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn reader_for_test(&self) -> &T {
        &self.reader
    }
}

/// Owned local cross-host registration, deregistered on drop.
pub(crate) enum RegisteredRange {
    Nixl(nixl::Registration),
    Mooncake(mooncake::Registration),
    Tcp(tcp::Registration),
}

impl RegisteredRange {
    /// Returns a copyable handle to the registered local region.
    pub(crate) fn region(&self) -> RegionHandle {
        match self {
            Self::Nixl(registration) => RegionHandle::Nixl(registration.region()),
            Self::Mooncake(registration) => RegionHandle::Mooncake(registration.address()),
            Self::Tcp(registration) => RegionHandle::Tcp(registration.region()),
        }
    }
}

/// Copyable handle to a locally registered cross-host range.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RegionHandle {
    Nixl(nixl::Region),
    Mooncake(u64),
    Tcp(tcp::Region),
}

impl RegionHandle {
    /// Narrows the region to `[offset, offset + bytes)` with overflow and bounds checks.
    pub(crate) fn slice(self, offset: u64, bytes: u64) -> Result<Self, String> {
        match self {
            Self::Nixl(region) => {
                <nixl::Agent as Transport>::slice_region(region, offset, bytes).map(Self::Nixl)
            }
            Self::Mooncake(address) => {
                <mooncake::Engine as Transport>::slice_region(address, offset, bytes)
                    .map(Self::Mooncake)
            }
            Self::Tcp(region) => {
                <tcp::Engine as Transport>::slice_region(region, offset, bytes).map(Self::Tcp)
            }
        }
    }

    /// Encodes the local region as a wire protocol [`Registration`].
    pub(super) fn protocol_registration(self, end: LinkEnd, bytes: u64) -> Registration {
        match self {
            Self::Nixl(region) => {
                <nixl::Agent as Transport>::protocol_registration(region, end, bytes)
            }
            Self::Mooncake(address) => {
                <mooncake::Engine as Transport>::protocol_registration(address, end, bytes)
            }
            Self::Tcp(region) => {
                <tcp::Engine as Transport>::protocol_registration(region, end, bytes)
            }
        }
    }
}

/// Stable identity of one registered remote buffer used to coalesce strided READs that
/// target the same peer registration.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum RemoteSourceKey {
    Nixl {
        peer: String,
        segment: u8,
        address: u64,
        key: u64,
    },
    Mooncake {
        segment: mooncake::SegmentId,
        address: u64,
    },
    Tcp {
        addr: String,
        token: [u8; 32],
        key: u64,
    },
}

/// Remote transfer target endpoint (RDMA, TCP data plane, or fabric-only handle exposure).
#[derive(Clone, Debug)]
pub(super) enum RemoteTarget {
    Nixl(NixlEndpoint),
    Mooncake(MooncakeEndpoint),
    Tcp(TcpEndpoint),
    /// The peer exported NVLink fabric handles directly without registering staging.
    FabricOnly,
}

impl RemoteTarget {
    /// Returns the registered remote buffer identity for coalescing READs, or `None` for
    /// fabric-only exposures that carry no remote buffer registration.
    pub(super) fn source_key(&self) -> Option<RemoteSourceKey> {
        match self {
            Self::Nixl(ep) => Some(RemoteSourceKey::Nixl {
                peer: ep.peer.clone(),
                segment: match ep.region.segment {
                    nixl::Segment::Host => 0,
                    nixl::Segment::Device => 1,
                },
                address: ep.region.address,
                key: ep.region.key,
            }),
            Self::Mooncake(ep) => Some(RemoteSourceKey::Mooncake {
                segment: ep.segment,
                address: ep.address,
            }),
            Self::Tcp(ep) => Some(RemoteSourceKey::Tcp {
                addr: ep.addr.clone(),
                token: ep.token,
                key: ep.key,
            }),
            Self::FabricOnly => None,
        }
    }

    /// The transport that carries transfers against this remote target.
    pub(super) fn transport(&self) -> TransportKind {
        match self {
            Self::Nixl(_) | Self::Tcp(_) | Self::FabricOnly => TransportKind::Nixl,
            Self::Mooncake(_) => TransportKind::Mooncake,
        }
    }

    /// Whether this target uses the built-in TCP data-plane transport.
    pub(super) fn is_tcp(&self) -> bool {
        matches!(self, Self::Tcp(_))
    }

    /// Whether `other` shares the same transport, peer/segment, and memory kind as `self` so both
    /// can be submitted in one batched READ request.
    pub(super) fn same_target(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Nixl(a), Self::Nixl(b)) => <nixl::Agent as Transport>::same_target(a, b),
            (Self::Mooncake(a), Self::Mooncake(b)) => {
                <mooncake::Engine as Transport>::same_target(a, b)
            }
            (Self::Tcp(a), Self::Tcp(b)) => <tcp::Engine as Transport>::same_target(a, b),
            _ => false,
        }
    }

    /// Posts a batch of 2D row-strided READs sharing compatible remote source targets.
    pub(super) fn post_reads(
        &self,
        network: &Network,
        endpoint: &str,
        items: &[Span<&RemoteTarget, RegionHandle>],
    ) -> Result<ActiveTransfer, String> {
        match self {
            Self::FabricOnly => Err(format!(
                "a fabric-only exposure from {endpoint} carries no RDMA staging registration"
            )),
            Self::Nixl(_) => {
                let mut typed = Vec::with_capacity(items.len());
                for item in items {
                    let (Self::Nixl(remote_ep), RegionHandle::Nixl(local_region)) =
                        (item.source, item.destination)
                    else {
                        return Err(format!(
                            "transport mismatch posting a READ from {endpoint}: batched targets \
                             belong to different transports"
                        ));
                    };
                    typed.push(item.with_ends(remote_ep, local_region));
                }
                network
                    .agent()?
                    .post_reads(&typed)
                    .map(ActiveTransfer::Nixl)
                    .map_err(|error| format!("posting a READ from {endpoint}: {error}"))
            }
            Self::Mooncake(_) => {
                let mut typed = Vec::with_capacity(items.len());
                for item in items {
                    let (Self::Mooncake(remote_ep), RegionHandle::Mooncake(local_addr)) =
                        (item.source, item.destination)
                    else {
                        return Err(format!(
                            "transport mismatch posting a READ from {endpoint}: batched targets \
                             belong to different transports"
                        ));
                    };
                    typed.push(item.with_ends(remote_ep, local_addr));
                }
                network
                    .engine()?
                    .post_reads(&typed)
                    .map(ActiveTransfer::Mooncake)
                    .map_err(|error| format!("posting a READ from {endpoint}: {error}"))
            }
            Self::Tcp(_) => {
                let mut typed = Vec::with_capacity(items.len());
                for item in items {
                    let (Self::Tcp(remote_ep), RegionHandle::Tcp(local_region)) =
                        (item.source, item.destination)
                    else {
                        return Err(format!(
                            "transport mismatch posting a READ from {endpoint}: batched targets \
                             belong to different transports"
                        ));
                    };
                    typed.push(item.with_ends(remote_ep, local_region));
                }
                network
                    .tcp_engine()?
                    .post_reads(&typed)
                    .map(ActiveTransfer::Tcp)
                    .map_err(|error| format!("posting a TCP READ from {endpoint}: {error}"))
            }
        }
    }
}

/// In-flight cross-host transfer.
pub(crate) enum ActiveTransfer {
    Nixl(nixl::Transfer),
    Mooncake(mooncake::Batch),
    Tcp(tcp::Transfer),
}

impl ActiveTransfer {
    /// Waits until the transfer completes, from `expected` on, bounded by `timeout`, propagating
    /// shutdown or task cancellation via `wait_slice`. A transfer whose wait failed may still run:
    /// [`ActiveTransfer::settle`] tells whether it stopped.
    pub(crate) fn wait_cancellable(
        &mut self,
        expected: Instant,
        timeout: Duration,
        wait_slice: impl FnMut(Duration) -> crate::timer::WaitAction,
    ) -> Result<(), Error> {
        match self {
            Self::Nixl(transfer) => transfer.wait_cancellable(expected, timeout, wait_slice),
            Self::Mooncake(batch) => batch.wait_cancellable(expected, timeout, wait_slice),
            Self::Tcp(transfer) => transfer.wait_cancellable(expected, timeout, wait_slice),
        }
    }

    /// Reports whether a transfer whose wait failed no longer reads or writes its regions.
    pub(crate) fn settle(&mut self) -> bool {
        match self {
            Self::Nixl(transfer) => matches!(transfer.poll(), Ok(true)),
            Self::Mooncake(batch) => batch.settle(),
            Self::Tcp(transfer) => transfer.settle(),
        }
    }
}

fn nixl_segment(kind: MemoryKind) -> nixl::Segment {
    match kind {
        MemoryKind::Host => nixl::Segment::Host,
        MemoryKind::Device => nixl::Segment::Device,
    }
}

/// Expands a batch of NIXL 2D READ spans into coalesced [`nixl::StridedCopy`] descriptors, folding
/// contiguous 2D rows and merging adjacent contiguous spans sharing the same registered keys.
fn build_nixl_batch_descs(
    items: &[Span<&NixlEndpoint, nixl::Region>],
) -> Result<Vec<nixl::StridedCopy>, Error> {
    let Some(first) = items.first() else {
        return Err(Error::NixlArgument(
            "a batched NIXL transfer has at least one item".to_owned(),
        ));
    };
    let mut copies: Vec<nixl::StridedCopy> = Vec::with_capacity(items.len());

    for item in items {
        if item.source.peer != first.source.peer {
            return Err(Error::NixlArgument(
                "all items in a batched NIXL transfer target one peer".to_owned(),
            ));
        }
        if item.destination.segment != first.destination.segment
            || item.source.region.segment != first.source.region.segment
        {
            return Err(Error::NixlArgument(
                "all items in a batched NIXL transfer share one memory kind per side".to_owned(),
            ));
        }

        let (rows, row_bytes) = item.folded_rows();
        let len = usize::try_from(row_bytes)
            .map_err(|_| Error::NixlArgument("a chunk exceeds the address space".to_owned()))?;
        let local_base = item
            .destination
            .address
            .checked_add(item.destination_offset)
            .ok_or_else(|| Error::NixlArgument("a chunk's local offset overflows".to_owned()))?;
        let remote_base = item
            .source
            .region
            .address
            .checked_add(item.source_offset)
            .ok_or_else(|| Error::NixlArgument("a chunk's remote offset overflows".to_owned()))?;

        for row in 0..rows {
            let local_step = row
                .checked_mul(item.destination_pitch)
                .and_then(|step| local_base.checked_add(step))
                .ok_or_else(|| Error::NixlArgument("a chunk's local row overflows".to_owned()))?;
            let remote_step = row
                .checked_mul(item.source_pitch)
                .and_then(|step| remote_base.checked_add(step))
                .ok_or_else(|| Error::NixlArgument("a chunk's remote row overflows".to_owned()))?;

            let local_row = nixl::Region {
                address: local_step,
                len,
                ..item.destination
            };
            let remote_row = nixl::Region {
                address: remote_step,
                len,
                ..item.source.region
            };
            let desc = nixl::StridedCopy {
                source: remote_row,
                destination: local_row,
            };
            push_coalesced_nixl_desc(&mut copies, desc);
        }
    }
    Ok(copies)
}

fn push_coalesced_nixl_desc(copies: &mut Vec<nixl::StridedCopy>, desc: nixl::StridedCopy) {
    if let Some(last) = copies.last_mut()
        && let Ok(last_src_len) = u64::try_from(last.source.len)
        && let Ok(last_dst_len) = u64::try_from(last.destination.len)
        && last.source.segment == desc.source.segment
        && last.source.key == desc.source.key
        && last.destination.segment == desc.destination.segment
        && last.destination.key == desc.destination.key
        && last.source.address.checked_add(last_src_len) == Some(desc.source.address)
        && last.destination.address.checked_add(last_dst_len) == Some(desc.destination.address)
        && let (Some(src_len), Some(dst_len)) = (
            last.source.len.checked_add(desc.source.len),
            last.destination.len.checked_add(desc.destination.len),
        )
    {
        last.source.len = src_len;
        last.destination.len = dst_len;
        return;
    }
    copies.push(desc);
}

/// Expands a batch of Mooncake Transfer Engine 2D READ spans into coalesced [`mooncake::StridedCopy`]
/// descriptors, folding contiguous 2D rows and merging adjacent contiguous spans.
fn build_mooncake_batch_descs(
    items: &[Span<&MooncakeEndpoint, u64>],
) -> Result<Vec<mooncake::StridedCopy>, Error> {
    let Some(first) = items.first() else {
        return Err(Error::TransferEngineArgument(
            "a batched Transfer Engine transfer has at least one item".to_owned(),
        ));
    };
    let mut copies: Vec<mooncake::StridedCopy> = Vec::with_capacity(items.len());

    for item in items {
        if item.source.segment != first.source.segment {
            return Err(Error::TransferEngineArgument(
                "all items in a batched Transfer Engine transfer target one segment".to_owned(),
            ));
        }
        let (rows, row_bytes) = item.folded_rows();
        let local_base = item
            .destination
            .checked_add(item.destination_offset)
            .ok_or_else(|| {
                Error::TransferEngineArgument("a chunk's local offset overflows".to_owned())
            })?;
        let remote_base = item
            .source
            .address
            .checked_add(item.source_offset)
            .ok_or_else(|| {
                Error::TransferEngineArgument("a chunk's remote offset overflows".to_owned())
            })?;

        for row in 0..rows {
            let local_step = row
                .checked_mul(item.destination_pitch)
                .and_then(|step| local_base.checked_add(step))
                .ok_or_else(|| {
                    Error::TransferEngineArgument("a chunk's local row overflows".to_owned())
                })?;
            let remote_step = row
                .checked_mul(item.source_pitch)
                .and_then(|step| remote_base.checked_add(step))
                .ok_or_else(|| {
                    Error::TransferEngineArgument("a chunk's remote row overflows".to_owned())
                })?;
            let desc = mooncake::StridedCopy {
                local: local_step,
                remote: remote_step,
                len: row_bytes,
            };
            if let Some(last) = copies.last_mut()
                && last.local.checked_add(last.len) == Some(desc.local)
                && last.remote.checked_add(last.len) == Some(desc.remote)
                && let Some(merged_len) = last.len.checked_add(desc.len)
            {
                last.len = merged_len;
            } else {
                copies.push(desc);
            }
        }
    }
    Ok(copies)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_handle_slices_and_encodes_protocol_registration_for_both_transports() {
        let nixl_region = RegionHandle::Nixl(nixl::Region {
            segment: nixl::Segment::Host,
            address: 0x1000,
            len: 4096,
            key: 42,
        });
        let nixl_sliced = nixl_region.slice(0x200, 1024).unwrap();
        let nixl_reg = nixl_sliced.protocol_registration(LinkEnd::Host, 1024);
        assert_eq!(nixl_reg.key, 42);
        assert_eq!(nixl_reg.address, 0x1200);
        assert_eq!(nixl_reg.bytes, 1024);
        assert!(nixl_region.slice(u64::MAX, 1).is_err());
        assert!(nixl_region.slice(4096, 1).is_err());

        let mooncake_region = RegionHandle::Mooncake(0x2000);
        let mooncake_sliced = mooncake_region.slice(0x400, 8192).unwrap();
        let mooncake_reg = mooncake_sliced.protocol_registration(LinkEnd::Host, 8192);
        assert_eq!(mooncake_reg.key, 0);
        assert_eq!(mooncake_reg.address, 0x2400);
        assert_eq!(mooncake_reg.bytes, 8192);
        assert!(mooncake_region.slice(u64::MAX, 1).is_err());
    }

    #[test]
    fn build_nixl_batch_descs_folds_contiguous_2d_and_coalesces_across_pieces() {
        let local = nixl::Region {
            segment: nixl::Segment::Device,
            address: 0x10_0000,
            len: 0x10_0000,
            key: 11,
        };
        let remote_a = NixlEndpoint {
            peer: "peer-0".to_owned(),
            region: nixl::Region {
                segment: nixl::Segment::Device,
                address: 0x20_0000,
                len: 0x10_0000,
                key: 22,
            },
        };
        let remote_b = NixlEndpoint {
            peer: "peer-0".to_owned(),
            region: nixl::Region {
                segment: nixl::Segment::Device,
                address: 0x20_0000,
                len: 0x10_0000,
                key: 23,
            },
        };

        // Piece 0: contiguous 2D (4 rows × 4 KiB, pitch == row_bytes) -> folds to 16 KiB.
        // Piece 1: contiguous right after Piece 0 -> coalesces into a single 24 KiB descriptor!
        // Piece 2: non-contiguous gap -> stays separate in the same batch.
        // Piece 3: different remote key -> stays separate in the same batch.
        let items = [
            Span {
                source: &remote_a,
                source_offset: 0,
                destination: local,
                destination_offset: 0,
                bytes: 4096,
                rows: 4,
                source_pitch: 4096,
                destination_pitch: 4096,
            },
            Span {
                source: &remote_a,
                source_offset: 16_384,
                destination: local,
                destination_offset: 16_384,
                bytes: 8192,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            },
            Span {
                source: &remote_a,
                source_offset: 65_536,
                destination: local,
                destination_offset: 32_768,
                bytes: 4096,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            },
            Span {
                source: &remote_b,
                source_offset: 69_632,
                destination: local,
                destination_offset: 36_864,
                bytes: 4096,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            },
        ];

        let descs = build_nixl_batch_descs(&items).unwrap();
        assert_eq!(descs.len(), 3);
        assert_eq!(descs[0].source.address, 0x20_0000);
        assert_eq!(descs[0].destination.address, 0x10_0000);
        assert_eq!(descs[0].source.len, 24_576);
        assert_eq!(descs[0].source.key, 22);
        assert_eq!(descs[1].source.address, 0x20_0000 + 65_536);
        assert_eq!(descs[1].destination.address, 0x10_0000 + 32_768);
        assert_eq!(descs[1].source.len, 4096);
        assert_eq!(descs[2].source.key, 23);

        // Mismatched peer is rejected cleanly.
        let other_peer = NixlEndpoint {
            peer: "peer-1".to_owned(),
            region: remote_a.region,
        };
        let bad_peer = [items[0], items[1].with_ends(&other_peer, local)];
        assert!(build_nixl_batch_descs(&bad_peer).is_err());
    }

    #[test]
    fn build_mooncake_batch_descs_folds_and_coalesces_contiguous_spans() {
        let ep = MooncakeEndpoint {
            segment: 7,
            address: 0x40_0000,
        };
        let items = [
            Span {
                source: &ep,
                source_offset: 0,
                destination: 0x30_0000,
                destination_offset: 0,
                bytes: 2048,
                rows: 3,
                source_pitch: 2048,
                destination_pitch: 2048,
            },
            Span {
                source: &ep,
                source_offset: 6144,
                destination: 0x30_0000,
                destination_offset: 6144,
                bytes: 2048,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            },
            Span {
                source: &ep,
                source_offset: 16_384,
                destination: 0x30_0000,
                destination_offset: 16_384,
                bytes: 4096,
                rows: 1,
                source_pitch: 0,
                destination_pitch: 0,
            },
        ];

        let descs = build_mooncake_batch_descs(&items).unwrap();
        assert_eq!(
            descs,
            vec![
                mooncake::StridedCopy {
                    local: 0x30_0000,
                    remote: 0x40_0000,
                    len: 8192,
                },
                mooncake::StridedCopy {
                    local: 0x30_0000 + 16_384,
                    remote: 0x40_0000 + 16_384,
                    len: 4096,
                },
            ]
        );
    }

    #[test]
    fn required_and_selected_remote_paths_agree_across_settings_and_hardware() {
        let no_gpu = RemoteHardware {
            has_gpus: false,
            fabric: true,
        };
        let gpu_no_fabric = RemoteHardware {
            has_gpus: true,
            fabric: false,
        };
        let gpu_fabric = RemoteHardware {
            has_gpus: true,
            fabric: true,
        };

        // Single-host deployments require no remote path regardless of hardware or transports.
        let single = ::storage::ServerSettings {
            handoff_transports: vec![TransportKind::Nixl, TransportKind::Mooncake],
            ..::storage::ServerSettings::default()
        };
        assert!(required_remote_paths(&single, gpu_fabric).is_empty());

        // Multi-host NIXL without fabric: only `Read`.
        let multi_nixl = ::storage::ServerSettings {
            peer_hosts: 1,
            ..::storage::ServerSettings::default()
        };
        assert_eq!(
            required_remote_paths(&multi_nixl, gpu_no_fabric),
            vec![RemotePath::Read]
        );
        assert_eq!(
            select_remote_path(
                TransportKind::Nixl,
                Transports::Selected,
                gpu_no_fabric,
                true,
                true,
                true,
            ),
            RemotePath::Read
        );

        // Multi-host NIXL (`Transports::Selected`) with fabric-capable GPUs: `Read` + `Fabric`,
        // and device reads with a fabric handle select `Fabric` (host reads stay on `Read`).
        assert_eq!(
            required_remote_paths(&multi_nixl, gpu_fabric),
            vec![RemotePath::Read, RemotePath::Fabric]
        );
        assert_eq!(
            select_remote_path(
                TransportKind::Nixl,
                Transports::Selected,
                gpu_fabric,
                true,
                true,
                true,
            ),
            RemotePath::Fabric
        );
        assert_eq!(
            select_remote_path(
                TransportKind::Nixl,
                Transports::Selected,
                gpu_fabric,
                true,
                false,
                true,
            ),
            RemotePath::Read
        );

        // Explicit `Transports::Rdma` forbids NVLink fabric bypass on fabric-capable GPUs in both
        // calibration requirements and runtime path selection so READs cross the RDMA adapter.
        let multi_rdma = ::storage::ServerSettings {
            peer_hosts: 1,
            nixl_transports: Transports::Rdma,
            ..::storage::ServerSettings::default()
        };
        assert_eq!(
            required_remote_paths(&multi_rdma, gpu_fabric),
            vec![RemotePath::Read]
        );
        assert_eq!(
            select_remote_path(
                TransportKind::Nixl,
                Transports::Rdma,
                gpu_fabric,
                true,
                true,
                true,
            ),
            RemotePath::Read
        );

        // Host without GPUs never enables fabric even if `fabric` flag is set.
        assert_eq!(
            required_remote_paths(&multi_nixl, no_gpu),
            vec![RemotePath::Read]
        );
        assert_eq!(
            select_remote_path(
                TransportKind::Nixl,
                Transports::Selected,
                no_gpu,
                true,
                true,
                true,
            ),
            RemotePath::Read
        );

        // Multi-host Mooncake handoffs require `Mooncake` alongside `Read` (and `Fabric` when
        // GPUs support fabric under `Transports::Selected`), and Mooncake copies select `Mooncake`
        // even when a fabric handle exists on the source.
        let multi_mooncake = ::storage::ServerSettings {
            peer_hosts: 2,
            handoff_transports: vec![TransportKind::Mooncake],
            ..::storage::ServerSettings::default()
        };
        assert_eq!(
            required_remote_paths(&multi_mooncake, gpu_no_fabric),
            vec![RemotePath::Read, RemotePath::Mooncake]
        );
        assert_eq!(
            required_remote_paths(&multi_mooncake, gpu_fabric),
            vec![RemotePath::Read, RemotePath::Mooncake, RemotePath::Fabric]
        );
        assert_eq!(
            select_remote_path(
                TransportKind::Mooncake,
                Transports::Selected,
                gpu_fabric,
                true,
                true,
                true,
            ),
            RemotePath::Mooncake
        );
    }
}
