//! RDMA transport layer across NIXL and Mooncake Transfer Engine.
//!
//! - [`LoopbackPair`] is statically monomorphized over `T: Transport` for calibration.
//! - [`RegisteredRange`], [`RegionHandle`], [`RemoteTarget`], and [`ActiveTransfer`] are direct
//!   2-variant enums (`Nixl` / `Mooncake`) with zero heap type erasure or dynamic dispatch.

use std::fmt;
use std::time::{Duration, Instant};

use ::storage::protocol::{LinkEnd, Registration};
use ::storage::settings::Transports;
use hlse::kv::Transport as TransportKind;
use serde::{Deserialize, Serialize};

use crate::Error;

use super::mooncake;
use super::network::Network;
use super::nixl;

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

/// A transport-agnostic 2D row-strided RDMA READ between a local and remote registration.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowTransfer {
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
            local_offset: 0,
            local_pitch: 0,
            remote_offset: 0,
            remote_pitch: 0,
            row_bytes: len as u64,
            rows: 1,
        }
    }

    /// Folds a 2D transfer whose rows are strictly contiguous on both sides
    /// (`rows > 1 && local_pitch == row_bytes && remote_pitch == row_bytes`) into a single
    /// contiguous row when `rows * row_bytes` does not overflow.
    pub(crate) fn folded_rows(self) -> (u64, u64) {
        if self.rows > 1
            && self.row_bytes > 0
            && self.local_pitch == self.row_bytes
            && self.remote_pitch == self.row_bytes
            && let Some(total) = self.rows.checked_mul(self.row_bytes)
        {
            return (1, total);
        }
        (self.rows, self.row_bytes)
    }

    /// Number of RDMA descriptors this transfer produces after folding contiguous 2D rows.
    pub(crate) fn descriptor_count(self) -> usize {
        let (rows, _) = self.folded_rows();
        usize::try_from(rows).unwrap_or(usize::MAX)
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

    /// Whether two remote endpoints share the same peer/segment and memory segment kind so they
    /// can be combined into a single batched RDMA transfer.
    fn same_target(a: &Self::Endpoint, b: &Self::Endpoint) -> bool;

    /// Posts a 2D row-strided RDMA READ between `local` and `remote`.
    fn post_rows(
        &self,
        local: Self::Region,
        remote: &Self::Endpoint,
        transfer: RowTransfer,
    ) -> Result<Self::Transfer, Error> {
        self.post_batch(&[(local, remote, transfer)])
    }

    /// Posts a batch of 2D row-strided RDMA READs sharing compatible remote endpoints
    /// ([`Self::same_target`]), coalescing adjacent contiguous descriptors.
    fn post_batch(
        &self,
        items: &[(Self::Region, &Self::Endpoint, RowTransfer)],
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

    fn same_target(a: &Self::Endpoint, b: &Self::Endpoint) -> bool {
        a.peer == b.peer && a.region.segment == b.region.segment
    }

    fn post_batch(
        &self,
        items: &[(Self::Region, &Self::Endpoint, RowTransfer)],
    ) -> Result<Self::Transfer, Error> {
        let Some((_, first_remote, _)) = items.first() else {
            return Err(Error::NixlArgument(
                "a batched NIXL transfer has at least one item".to_owned(),
            ));
        };
        let copies = build_nixl_batch_descs(items)?;
        self.read(&first_remote.peer, &copies)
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

    fn same_target(a: &Self::Endpoint, b: &Self::Endpoint) -> bool {
        a.segment == b.segment
    }

    fn post_batch(
        &self,
        items: &[(Self::Region, &Self::Endpoint, RowTransfer)],
    ) -> Result<Self::Transfer, Error> {
        let Some((_, first_remote, _)) = items.first() else {
            return Err(Error::TransferEngineArgument(
                "a batched Transfer Engine transfer has at least one item".to_owned(),
            ));
        };
        let copies = build_mooncake_batch_descs(items)?;
        self.read(first_remote.segment, &copies)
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
/// selection ([`select_remote_path`]) derive from the same transport and [`RemoteHardware`] rules
/// so every path a transfer can select is measured upfront.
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
    if hardware.fabric_enabled() {
        paths.push(RemotePath::Fabric);
    }
    paths
}

/// Selects the [`RemotePath`] for a single concrete cross-host READ copy using the same transport
/// and [`RemoteHardware`] rules as [`required_remote_paths`].
///
/// Selection depends strictly on transport, hardware capability, source handle presence,
/// destination device kind, and peer IMEX reachability—never on whether calibration happens to
/// hold a cost entry—so missing calibration data fails explicitly rather than silently degrading.
pub(crate) fn select_remote_path(
    transport: TransportKind,
    hardware: RemoteHardware,
    source_has_fabric: bool,
    destination_is_device: bool,
    peer_fabric_reachable: bool,
) -> RemotePath {
    if transport == TransportKind::Nixl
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
        self.reader
            .post_rows(destination, source, RowTransfer::contiguous_read(len))
    }
}

/// Owned local RDMA registration, deregistered on drop.
pub(crate) enum RegisteredRange {
    Nixl(nixl::Registration),
    Mooncake(mooncake::Registration),
}

impl RegisteredRange {
    /// Returns a copyable handle to the registered local region.
    pub(crate) fn region(&self) -> RegionHandle {
        match self {
            Self::Nixl(registration) => RegionHandle::Nixl(registration.region()),
            Self::Mooncake(registration) => RegionHandle::Mooncake(registration.address()),
        }
    }
}

/// Copyable handle to a locally registered RDMA range.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RegionHandle {
    Nixl(nixl::Region),
    Mooncake(u64),
}

impl RegionHandle {
    /// Narrows the region to `[offset, offset + bytes)`.
    pub(crate) fn slice(self, offset: u64, bytes: u64) -> Self {
        match self {
            Self::Nixl(region) => Self::Nixl(<nixl::Agent as Transport>::slice_region(
                region, offset, bytes,
            )),
            Self::Mooncake(address) => Self::Mooncake(
                <mooncake::Engine as Transport>::slice_region(address, offset, bytes),
            ),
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
        }
    }
}

/// Remote RDMA target endpoint.
#[derive(Clone, Debug)]
pub(super) enum RemoteTarget {
    Nixl(NixlEndpoint),
    Mooncake(MooncakeEndpoint),
}

impl RemoteTarget {
    /// The transport that carries transfers against this remote target.
    pub(super) fn transport(&self) -> TransportKind {
        match self {
            Self::Nixl(_) => TransportKind::Nixl,
            Self::Mooncake(_) => TransportKind::Mooncake,
        }
    }

    /// Whether `other` shares the same transport, peer/segment, and memory kind as `self` so both
    /// can be submitted in one batched RDMA request.
    pub(super) fn same_target(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Nixl(a), Self::Nixl(b)) => <nixl::Agent as Transport>::same_target(a, b),
            (Self::Mooncake(a), Self::Mooncake(b)) => {
                <mooncake::Engine as Transport>::same_target(a, b)
            }
            _ => false,
        }
    }

    /// Posts a batch of 2D row-strided RDMA READs sharing compatible targets.
    pub(super) fn post_batch(
        &self,
        network: &Network,
        endpoint: &str,
        items: &[(RegionHandle, &RemoteTarget, RowTransfer)],
    ) -> Result<ActiveTransfer, String> {
        match self {
            Self::Nixl(_) => {
                let mut typed = Vec::with_capacity(items.len());
                for &(local, remote, transfer) in items {
                    let (RegionHandle::Nixl(local_region), Self::Nixl(remote_ep)) = (local, remote)
                    else {
                        return Err(format!(
                            "transport mismatch posting a READ from {endpoint}: batched targets \
                             belong to different transports"
                        ));
                    };
                    typed.push((local_region, remote_ep, transfer));
                }
                network
                    .agent()?
                    .post_batch(&typed)
                    .map(ActiveTransfer::Nixl)
                    .map_err(|error| format!("posting a READ from {endpoint}: {error}"))
            }
            Self::Mooncake(_) => {
                let mut typed = Vec::with_capacity(items.len());
                for &(local, remote, transfer) in items {
                    let (RegionHandle::Mooncake(local_addr), Self::Mooncake(remote_ep)) =
                        (local, remote)
                    else {
                        return Err(format!(
                            "transport mismatch posting a READ from {endpoint}: batched targets \
                             belong to different transports"
                        ));
                    };
                    typed.push((local_addr, remote_ep, transfer));
                }
                network
                    .engine()?
                    .post_batch(&typed)
                    .map(ActiveTransfer::Mooncake)
                    .map_err(|error| format!("posting a READ from {endpoint}: {error}"))
            }
        }
    }
}

/// In-flight RDMA transfer.
pub(crate) enum ActiveTransfer {
    Nixl(nixl::Transfer),
    Mooncake(mooncake::Batch),
}

impl ActiveTransfer {
    /// Waits until the transfer completes, from `expected` on, bounded by `timeout`. A transfer
    /// whose wait failed may still run: [`ActiveTransfer::settle`] tells whether it stopped.
    pub(crate) fn wait(&mut self, expected: Instant, timeout: Duration) -> Result<(), Error> {
        match self {
            Self::Nixl(transfer) => transfer.wait(expected, timeout),
            Self::Mooncake(batch) => batch.wait(expected, timeout),
        }
    }

    /// Reports whether a transfer whose wait failed no longer reads or writes its regions.
    pub(crate) fn settle(&mut self) -> bool {
        match self {
            Self::Nixl(transfer) => matches!(transfer.poll(), Ok(true)),
            Self::Mooncake(batch) => batch.settle(),
        }
    }
}

fn nixl_segment(kind: MemoryKind) -> nixl::Segment {
    match kind {
        MemoryKind::Host => nixl::Segment::Host,
        MemoryKind::Device => nixl::Segment::Device,
    }
}

/// Expands a batch of NIXL 2D transfers into coalesced [`nixl::CopyDesc`] descriptors, folding
/// contiguous 2D rows and merging adjacent contiguous spans sharing the same registered keys.
fn build_nixl_batch_descs(
    items: &[(nixl::Region, &NixlEndpoint, RowTransfer)],
) -> Result<Vec<nixl::CopyDesc>, Error> {
    let Some(&(first_local, first_remote, _)) = items.first() else {
        return Err(Error::NixlArgument(
            "a batched NIXL transfer has at least one item".to_owned(),
        ));
    };
    let mut copies: Vec<nixl::CopyDesc> = Vec::with_capacity(items.len());

    for &(local, remote, transfer) in items {
        if remote.peer != first_remote.peer {
            return Err(Error::NixlArgument(
                "all items in a batched NIXL transfer target one peer".to_owned(),
            ));
        }
        if local.segment != first_local.segment
            || remote.region.segment != first_remote.region.segment
        {
            return Err(Error::NixlArgument(
                "all items in a batched NIXL transfer share one memory kind per side".to_owned(),
            ));
        }

        let (rows, row_bytes) = transfer.folded_rows();
        let len = usize::try_from(row_bytes)
            .map_err(|_| Error::NixlArgument("a chunk exceeds the address space".to_owned()))?;
        let local_base = local
            .address
            .checked_add(transfer.local_offset)
            .ok_or_else(|| Error::NixlArgument("a chunk's local offset overflows".to_owned()))?;
        let remote_base = remote
            .region
            .address
            .checked_add(transfer.remote_offset)
            .ok_or_else(|| Error::NixlArgument("a chunk's remote offset overflows".to_owned()))?;

        for row in 0..rows {
            let local_step = row
                .checked_mul(transfer.local_pitch)
                .and_then(|step| local_base.checked_add(step))
                .ok_or_else(|| Error::NixlArgument("a chunk's local row overflows".to_owned()))?;
            let remote_step = row
                .checked_mul(transfer.remote_pitch)
                .and_then(|step| remote_base.checked_add(step))
                .ok_or_else(|| Error::NixlArgument("a chunk's remote row overflows".to_owned()))?;

            let local_row = nixl::Region {
                address: local_step,
                len,
                ..local
            };
            let remote_row = nixl::Region {
                address: remote_step,
                len,
                ..remote.region
            };
            let desc = nixl::CopyDesc {
                source: remote_row,
                destination: local_row,
            };
            push_coalesced_nixl_desc(&mut copies, desc);
        }
    }
    Ok(copies)
}

fn push_coalesced_nixl_desc(copies: &mut Vec<nixl::CopyDesc>, desc: nixl::CopyDesc) {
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

/// Expands a batch of Mooncake Transfer Engine 2D transfers into coalesced [`mooncake::CopyDesc`]
/// descriptors, folding contiguous 2D rows and merging adjacent contiguous spans.
fn build_mooncake_batch_descs(
    items: &[(u64, &MooncakeEndpoint, RowTransfer)],
) -> Result<Vec<mooncake::CopyDesc>, Error> {
    let Some(&(_, first_remote, _)) = items.first() else {
        return Err(Error::TransferEngineArgument(
            "a batched Transfer Engine transfer has at least one item".to_owned(),
        ));
    };
    let mut copies: Vec<mooncake::CopyDesc> = Vec::with_capacity(items.len());

    for &(local, remote, transfer) in items {
        if remote.segment != first_remote.segment {
            return Err(Error::TransferEngineArgument(
                "all items in a batched Transfer Engine transfer target one segment".to_owned(),
            ));
        }
        let (rows, row_bytes) = transfer.folded_rows();
        let local_base = local.checked_add(transfer.local_offset).ok_or_else(|| {
            Error::TransferEngineArgument("a chunk's local offset overflows".to_owned())
        })?;
        let remote_base = remote
            .address
            .checked_add(transfer.remote_offset)
            .ok_or_else(|| {
                Error::TransferEngineArgument("a chunk's remote offset overflows".to_owned())
            })?;

        for row in 0..rows {
            let local_step = row
                .checked_mul(transfer.local_pitch)
                .and_then(|step| local_base.checked_add(step))
                .ok_or_else(|| {
                    Error::TransferEngineArgument("a chunk's local row overflows".to_owned())
                })?;
            let remote_step = row
                .checked_mul(transfer.remote_pitch)
                .and_then(|step| remote_base.checked_add(step))
                .ok_or_else(|| {
                    Error::TransferEngineArgument("a chunk's remote row overflows".to_owned())
                })?;
            let desc = mooncake::CopyDesc {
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
        let nixl_sliced = nixl_region.slice(0x200, 1024);
        let nixl_reg = nixl_sliced.protocol_registration(LinkEnd::Host, 1024);
        assert_eq!(nixl_reg.key, 42);
        assert_eq!(nixl_reg.address, 0x1200);
        assert_eq!(nixl_reg.bytes, 1024);

        let mooncake_region = RegionHandle::Mooncake(0x2000);
        let mooncake_sliced = mooncake_region.slice(0x400, 8192);
        let mooncake_reg = mooncake_sliced.protocol_registration(LinkEnd::Host, 8192);
        assert_eq!(mooncake_reg.key, 0);
        assert_eq!(mooncake_reg.address, 0x2400);
        assert_eq!(mooncake_reg.bytes, 8192);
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
            (
                local,
                &remote_a,
                RowTransfer {
                    local_offset: 0,
                    local_pitch: 4096,
                    remote_offset: 0,
                    remote_pitch: 4096,
                    row_bytes: 4096,
                    rows: 4,
                },
            ),
            (
                local,
                &remote_a,
                RowTransfer {
                    local_offset: 16_384,
                    local_pitch: 0,
                    remote_offset: 16_384,
                    remote_pitch: 0,
                    row_bytes: 8192,
                    rows: 1,
                },
            ),
            (
                local,
                &remote_a,
                RowTransfer {
                    local_offset: 32_768,
                    local_pitch: 0,
                    remote_offset: 65_536,
                    remote_pitch: 0,
                    row_bytes: 4096,
                    rows: 1,
                },
            ),
            (
                local,
                &remote_b,
                RowTransfer {
                    local_offset: 36_864,
                    local_pitch: 0,
                    remote_offset: 69_632,
                    remote_pitch: 0,
                    row_bytes: 4096,
                    rows: 1,
                },
            ),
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
        let bad_peer = [items[0], (local, &other_peer, items[1].2)];
        assert!(build_nixl_batch_descs(&bad_peer).is_err());
    }

    #[test]
    fn build_mooncake_batch_descs_folds_and_coalesces_contiguous_spans() {
        let ep = MooncakeEndpoint {
            segment: 7,
            address: 0x40_0000,
        };
        let items = [
            (
                0x30_0000,
                &ep,
                RowTransfer {
                    local_offset: 0,
                    local_pitch: 2048,
                    remote_offset: 0,
                    remote_pitch: 2048,
                    row_bytes: 2048,
                    rows: 3,
                },
            ),
            (
                0x30_0000,
                &ep,
                RowTransfer {
                    local_offset: 6144,
                    local_pitch: 0,
                    remote_offset: 6144,
                    remote_pitch: 0,
                    row_bytes: 2048,
                    rows: 1,
                },
            ),
            (
                0x30_0000,
                &ep,
                RowTransfer {
                    local_offset: 16_384,
                    local_pitch: 0,
                    remote_offset: 16_384,
                    remote_pitch: 0,
                    row_bytes: 4096,
                    rows: 1,
                },
            ),
        ];

        let descs = build_mooncake_batch_descs(&items).unwrap();
        assert_eq!(
            descs,
            vec![
                mooncake::CopyDesc {
                    local: 0x30_0000,
                    remote: 0x40_0000,
                    len: 8192,
                },
                mooncake::CopyDesc {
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
            select_remote_path(TransportKind::Nixl, gpu_no_fabric, true, true, true),
            RemotePath::Read
        );

        // Multi-host NIXL with fabric-capable GPUs: `Read` + `Fabric`, and device reads with a
        // fabric handle select `Fabric` (host reads stay on `Read`).
        assert_eq!(
            required_remote_paths(&multi_nixl, gpu_fabric),
            vec![RemotePath::Read, RemotePath::Fabric]
        );
        assert_eq!(
            select_remote_path(TransportKind::Nixl, gpu_fabric, true, true, true),
            RemotePath::Fabric
        );
        assert_eq!(
            select_remote_path(TransportKind::Nixl, gpu_fabric, true, false, true),
            RemotePath::Read
        );
        // Host without GPUs never enables fabric even if `fabric` flag is set.
        assert_eq!(
            required_remote_paths(&multi_nixl, no_gpu),
            vec![RemotePath::Read]
        );
        assert_eq!(
            select_remote_path(TransportKind::Nixl, no_gpu, true, true, true),
            RemotePath::Read
        );

        // Multi-host Mooncake handoffs require `Mooncake` alongside `Read` (and `Fabric` when
        // GPUs support fabric), and Mooncake copies select `Mooncake` even when a fabric handle
        // exists on the source.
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
            select_remote_path(TransportKind::Mooncake, gpu_fabric, true, true, true),
            RemotePath::Mooncake
        );
    }
}
