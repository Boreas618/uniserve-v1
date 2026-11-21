//! Shared transport abstractions across NIXL and Mooncake Transfer Engine.
//!
//! Unifies the common concepts shared by both RDMA transports so `storage`, `contexts`,
//! `network`, `threads`, and `calibration` operate over one transport-agnostic contract:
//!
//! - [`PerTransport`] stores per-transport state without duplicated `nixl` / `mooncake` fields.
//! - [`LocalRegion`] and [`RemoteRegistration`] represent locally registered host/device ranges.
//! - [`RemoteEndpoint`] names a remote peer's registered range.
//! - [`RowTransfer`] describes a 2D row-strided READ or WRITE posted as a [`Flight`].
//! - [`wait_poll`] implements the shared bounded exponential-backoff completion wait used by both
//!   [`nixl::Transfer::wait`] and [`mooncake::Batch::wait`].
//! - [`LoopbackPair`] drives RDMA calibration reads over either transport with identical timing.

use std::time::{Duration, Instant};

use ::storage::protocol::{LinkEnd, Registration};
use ::storage::settings::Transports;
use evoserve::kv::Transport;

use crate::Error;

use super::calibration::RemotePath;
use super::mooncake;
use super::network::Direction;
use super::nixl;
use super::storage::nixl_key;

/// Whether a registered memory range resides in host DRAM or GPU VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryKind {
    Host,
    Device,
}

/// Container holding one value per RDMA transport (`Transport::Nixl` and `Transport::Mooncake`).
#[derive(Debug, Default)]
pub(super) struct PerTransport<T> {
    nixl: T,
    mooncake: T,
}

impl<T> PerTransport<T> {
    /// Returns the entry for `transport`.
    pub(super) fn get(&self, transport: Transport) -> &T {
        match transport {
            Transport::Nixl => &self.nixl,
            Transport::Mooncake => &self.mooncake,
        }
    }

    /// Returns a mutable reference to the entry for `transport`.
    pub(super) fn get_mut(&mut self, transport: Transport) -> &mut T {
        match transport {
            Transport::Nixl => &mut self.nixl,
            Transport::Mooncake => &mut self.mooncake,
        }
    }

    /// Returns `true` if `predicate` holds for either transport's entry.
    pub(super) fn any(&self, mut predicate: impl FnMut(&T) -> bool) -> bool {
        predicate(&self.nixl) || predicate(&self.mooncake)
    }

    /// Maps both transport entries into a two-element array `[nixl, mooncake]`.
    pub(super) fn map_both<U>(&mut self, mut f: impl FnMut(&mut T) -> U) -> [U; 2] {
        [f(&mut self.nixl), f(&mut self.mooncake)]
    }
}

/// An owned RDMA registration of local host or device storage, deregistered on drop.
pub(crate) enum RemoteRegistration {
    Nixl(nixl::Registration),
    Mooncake(mooncake::Registration),
}

impl RemoteRegistration {
    /// Returns the copyable address/key descriptor for this registration.
    pub(crate) fn region(&self) -> LocalRegion {
        match self {
            Self::Nixl(registration) => LocalRegion::Nixl(registration.region()),
            Self::Mooncake(registration) => LocalRegion::Mooncake(registration.address()),
        }
    }
}

/// Copyable handle to a locally registered memory range for one transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LocalRegion {
    Nixl(nixl::Region),
    Mooncake(u64),
}

impl LocalRegion {
    /// Converts this local registration into the protocol [`Registration`] exposed to peers.
    pub(super) fn protocol_registration(self, end: LinkEnd, bytes: u64) -> Registration {
        match self {
            Self::Nixl(region) => Registration {
                end,
                key: region.key,
                address: region.address,
                bytes: region.len as u64,
                // The server fills in fabric handles from its own allocation records.
                fabric: None,
            },
            Self::Mooncake(address) => Registration {
                end,
                // Mooncake Transfer Engine names a registered range by address alone.
                key: 0,
                address,
                bytes,
                fabric: None,
            },
        }
    }
}

/// How this process's transfers reach a region of another host, by the transport its span takes.
pub(super) enum RemoteEndpoint {
    /// The NIXL agent that registered it, and the range as this agent's transfers name it.
    Nixl { peer: String, region: nixl::Region },
    /// The Transfer Engine segment that registered it and the range's first byte in that process.
    Mooncake {
        segment: mooncake::SegmentId,
        address: u64,
    },
}

impl RemoteEndpoint {
    /// The transport that carries transfers against this remote endpoint.
    pub(super) fn transport(&self) -> Transport {
        match self {
            Self::Nixl { .. } => Transport::Nixl,
            Self::Mooncake { .. } => Transport::Mooncake,
        }
    }
}

/// A transport-agnostic 2D row-strided READ or WRITE between a local and remote registration.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowTransfer {
    pub(super) direction: Direction,
    pub(super) local_offset: u64,
    pub(super) local_pitch: u64,
    pub(super) remote_offset: u64,
    pub(super) remote_pitch: u64,
    pub(super) row_bytes: u64,
    pub(super) rows: u64,
}

/// A posted RDMA transfer in flight over either NIXL or Mooncake Transfer Engine.
pub(crate) enum Flight {
    Nixl(nixl::Transfer),
    Mooncake(mooncake::Batch),
}

impl Flight {
    /// Waits until the transfer completes, from `expected` on, bounded by `timeout`. A transfer
    /// whose wait failed may still run: [`Flight::settle`] tells whether it stopped.
    pub(crate) fn wait(&mut self, expected: Instant, timeout: Duration) -> Result<(), Error> {
        match self {
            Self::Nixl(transfer) => transfer.wait(expected, timeout),
            Self::Mooncake(batch) => batch.wait(expected, timeout),
        }
    }

    /// Whether the transport shows that a transfer whose wait failed reads and writes its
    /// regions no more: a NIXL transfer only once its status reports it complete, since a
    /// failed NIXL request may keep operations of other descriptors in flight and its release
    /// does not wait for them; a Transfer Engine batch once the engine frees it, which it does
    /// only after every transfer of the batch ended.
    pub(crate) fn settle(&mut self) -> bool {
        match self {
            Self::Nixl(transfer) => matches!(transfer.poll(), Ok(true)),
            Self::Mooncake(batch) => batch.settle(),
        }
    }
}

/// Polls an in-flight RDMA transfer with bounded exponential backoff from `expected` until
/// completion or timeout past `max(now, expected)`.
///
/// Both NIXL 1.5.1 and Mooncake Transfer Engine expose polling-only completion C APIs; this
/// helper is the single shared completion-wait implementation for both transports.
pub(crate) fn wait_poll<F>(expected: Instant, timeout: Duration, poll: F) -> Result<(), Error>
where
    F: FnMut() -> Result<bool, Error>,
{
    let deadline = Instant::now().max(expected) + timeout;
    // Nothing cancels the wait: only the poll's end, or the timeout, ends it.
    crate::timer::poll_until(expected, deadline, None, poll).map_err(|err| match err {
        crate::timer::PollError::Inner(error) => error,
        crate::timer::PollError::TimedOut | crate::timer::PollError::Cancelled => {
            Error::TransferTimeout { timeout }
        }
    })
}

/// The calibrated [`RemotePath`] corresponding to a cross-host [`Transport`].
pub(crate) fn remote_path(transport: Transport) -> RemotePath {
    match transport {
        Transport::Nixl => RemotePath::Read,
        Transport::Mooncake => RemotePath::Mooncake,
    }
}

/// A local `(source, reader)` loopback pair for timing RDMA READs during host calibration.
pub(crate) struct LoopbackPair {
    /// Declared before `endpoints` so source registrations deregister before agents/engines drop.
    source_registrations: Vec<RemoteRegistration>,
    endpoints: LoopbackEndpoints,
}

enum LoopbackEndpoints {
    Nixl {
        source: nixl::Agent,
        reader: nixl::Agent,
    },
    Mooncake {
        source: mooncake::Engine,
        reader: mooncake::Engine,
    },
}

/// Connected peer handle for a [`LoopbackPair`]'s reader targeting its source.
pub(crate) enum LoopbackPeer {
    Nixl(String),
    Mooncake(mooncake::SegmentId),
}

impl LoopbackPair {
    /// Creates two RDMA endpoints (`source` and `reader`) on this host for `transport`.
    pub(crate) fn new(transport: Transport) -> Result<Self, Error> {
        let endpoints = match transport {
            Transport::Nixl => {
                let backend = nixl::Backend::of_host(Transports::Rdma)?;
                let source = nixl::Agent::new(&nixl::agent_name()?, &backend)?;
                let reader = nixl::Agent::new(&nixl::agent_name()?, &backend)?;
                LoopbackEndpoints::Nixl { source, reader }
            }
            Transport::Mooncake => {
                let host = crate::host_name()?;
                let topology = mooncake::Topology::of_host()?;
                let source = mooncake::Engine::new(&host, &topology)?;
                let reader = mooncake::Engine::new(&host, &topology)?;
                LoopbackEndpoints::Mooncake { source, reader }
            }
        };
        Ok(Self {
            source_registrations: Vec::new(),
            endpoints,
        })
    }

    /// Registers a source memory range on the source endpoint, retaining its registration for
    /// the lifetime of `self`.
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
    ) -> Result<LocalRegion, Error> {
        let registration = match &self.endpoints {
            LoopbackEndpoints::Nixl { source, .. } => {
                let region = nixl::Region {
                    segment: nixl_segment(kind),
                    address,
                    len,
                    key: nixl_key(),
                };
                // SAFETY: forwarded from caller.
                RemoteRegistration::Nixl(unsafe {
                    source.register(region, nixl::Access::ReadWrite)
                }?)
            }
            LoopbackEndpoints::Mooncake { source, .. } => {
                // SAFETY: forwarded from caller.
                RemoteRegistration::Mooncake(unsafe { source.register(address, len) }?)
            }
        };
        let region = registration.region();
        self.source_registrations.push(registration);
        Ok(region)
    }

    /// Connects the reader endpoint to the source endpoint after all source ranges are
    /// registered.
    pub(crate) fn connect(&self) -> Result<LoopbackPeer, Error> {
        match &self.endpoints {
            LoopbackEndpoints::Nixl { source, reader } => {
                let peer = reader.load_peer(&source.metadata()?)?;
                Ok(LoopbackPeer::Nixl(peer))
            }
            LoopbackEndpoints::Mooncake { source, reader } => {
                let segment = reader.open(source.name())?;
                Ok(LoopbackPeer::Mooncake(segment))
            }
        }
    }

    /// Registers a destination memory range on the reader endpoint.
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
    ) -> Result<RemoteRegistration, Error> {
        match &self.endpoints {
            LoopbackEndpoints::Nixl { reader, .. } => {
                let region = nixl::Region {
                    segment: nixl_segment(kind),
                    address,
                    len,
                    key: nixl_key(),
                };
                // SAFETY: forwarded from caller.
                Ok(RemoteRegistration::Nixl(unsafe {
                    reader.register(region, nixl::Access::ReadWrite)
                }?))
            }
            LoopbackEndpoints::Mooncake { reader, .. } => {
                // SAFETY: forwarded from caller.
                Ok(RemoteRegistration::Mooncake(unsafe {
                    reader.register(address, len)
                }?))
            }
        }
    }

    /// Posts a single contiguous RDMA READ of `len` bytes from `source` into `destination`.
    pub(crate) fn read(
        &self,
        peer: &LoopbackPeer,
        source: LocalRegion,
        destination: LocalRegion,
        len: usize,
    ) -> Result<Flight, Error> {
        match (&self.endpoints, peer, source, destination) {
            (
                LoopbackEndpoints::Nixl { reader, .. },
                LoopbackPeer::Nixl(peer),
                LocalRegion::Nixl(source),
                LocalRegion::Nixl(destination),
            ) => {
                let span = nixl::Span {
                    source: nixl::Region { len, ..source },
                    destination: nixl::Region { len, ..destination },
                };
                Ok(Flight::Nixl(reader.read(peer, &[span])?))
            }
            (
                LoopbackEndpoints::Mooncake { reader, .. },
                LoopbackPeer::Mooncake(segment),
                LocalRegion::Mooncake(remote),
                LocalRegion::Mooncake(local),
            ) => {
                let span = mooncake::Span {
                    local,
                    remote,
                    len: len as u64,
                };
                Ok(Flight::Mooncake(reader.read(*segment, &[span])?))
            }
            _ => Err(Error::Calibration(
                "mismatched transport endpoints during loopback RDMA calibration".into(),
            )),
        }
    }
}

pub(super) fn nixl_segment(kind: MemoryKind) -> nixl::Segment {
    match kind {
        MemoryKind::Host => nixl::Segment::Host,
        MemoryKind::Device => nixl::Segment::Device,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_transport_routes_and_inspects_both_transports() {
        let mut table: PerTransport<Vec<u32>> = PerTransport::default();
        assert!(!table.any(|items| !items.is_empty()));

        table.get_mut(Transport::Nixl).push(1);
        assert!(table.any(|items| !items.is_empty()));
        assert_eq!(table.get(Transport::Nixl), &[1]);
        assert!(table.get(Transport::Mooncake).is_empty());

        table.get_mut(Transport::Mooncake).push(2);
        let cleared = table.map_both(Vec::pop);
        assert_eq!(cleared, [Some(1), Some(2)]);
        assert!(!table.any(|items| !items.is_empty()));
    }

    #[test]
    fn local_region_builds_protocol_registration_for_both_transports() {
        let nixl_reg = LocalRegion::Nixl(nixl::Region {
            segment: nixl::Segment::Host,
            address: 0x1000,
            len: 4096,
            key: 42,
        })
        .protocol_registration(LinkEnd::Host, 4096);
        assert_eq!(nixl_reg.key, 42);
        assert_eq!(nixl_reg.address, 0x1000);
        assert_eq!(nixl_reg.bytes, 4096);

        let mooncake_reg = LocalRegion::Mooncake(0x2000).protocol_registration(LinkEnd::Host, 8192);
        assert_eq!(mooncake_reg.key, 0);
        assert_eq!(mooncake_reg.address, 0x2000);
        assert_eq!(mooncake_reg.bytes, 8192);
    }

    #[test]
    fn wait_poll_handles_completion_and_timeout() {
        let now = Instant::now();
        let mut polls = 0;
        wait_poll(now, Duration::from_secs(1), || {
            polls += 1;
            Ok(polls >= 2)
        })
        .unwrap();
        assert_eq!(polls, 2);

        let err = wait_poll(now, Duration::from_millis(5), || Ok(false)).unwrap_err();
        assert!(matches!(err, Error::TransferTimeout { .. }));
    }
}
