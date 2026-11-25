//! A rank's mapping of its part of one host region of its host's Storage Server.
//!
//! The host regions of the buffer pool are the Storage Server's memory: one memfd per region and
//! rank index, which holds the rank's part of every unit at the same index, unit `u` at byte
//! `u × bytes` (`storage::protocol::Request::HostPart`). Ranks of one index share the part, in
//! every epoch that names the region. The KV cache maps its part of each cache group's host
//! region, one page a unit, and the media memory its parts of the encoder and latent regions;
//! each maps it here, writable and registered for device copies, and addresses its units
//! through it. The buffer pool decides which units hold what; the rank copies.
//!
//! The mapping is writable over every unit, the units of published blocks among them: the rank
//! stores into the units the pool hands it through the same registration it loads published
//! blocks through, and a device's copies write a registered range whatever the mapping allows.
//! The pool's accounting, not memory protection, keeps a published unit unwritten
//! (`storage-server`'s `server::sessions`, which states what read-only units would take).

use std::sync::Arc;

use platform::{DeviceAttribute, DeviceId};

use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::client::StorageClient;

/// The host NUMA node closest to `device`, on which a part the device copies to and from lies,
/// so the copies cross no link between nodes; `None` when the device does not state one.
pub(crate) fn numa_node(device: DeviceId) -> Option<u32> {
    device
        .attribute(DeviceAttribute::HostNumaId)
        .ok()
        .and_then(|node| u32::try_from(node).ok())
}

/// The pages a pool of request state holds when the requests in flight hold `running` pages:
/// theirs and as many again for preempted requests waiting to resume.
///
/// A request that resumes is admitted before every request that starts, so the requests still
/// to resume hold at most what the latest preemption stored, and an epoch on trial stores its
/// own while the epoch it succeeds keeps its pages for a rollback.
pub(crate) fn resuming_pages(running: u64) -> u64 {
    2 * running
}

/// The rank's part of one host region, mapped into the rank and registered with its device.
pub(crate) struct HostPart {
    /// The region's name in the session's layout, which errors name.
    region: String,
    storage: Arc<Storage>,
    /// How many units the part holds.
    units: u32,
    /// The bytes of one unit of the part.
    bytes: u64,
}

impl HostPart {
    /// Takes part `part` of the host region `region` at the rank's host's Storage Server, `bytes`
    /// of every unit, and maps it registered with `device`: the part of the rank's index in its
    /// worker group (`StorageClient::host_part`). The server creates the part on `numa_node` at
    /// the first request of the index, and returns the part it holds otherwise, at its size.
    ///
    /// # Errors
    ///
    /// When the server refuses the part (no open session states the region, or the parts'
    /// bytes of a unit exceed the region's unit size), the part holds no unit, or its storage
    /// cannot be mapped.
    pub(crate) fn map(
        client: &StorageClient,
        device: DeviceId,
        region: &str,
        part: u32,
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<Self> {
        let (units, descriptor) = client.host_part(region, part, bytes, numa_node)?;
        if units == 0 {
            return Err(Error::Resource(
                "the rank's part of a host region holds no unit",
            ));
        }

        let length = u64::from(units)
            .checked_mul(bytes)
            .and_then(|length| usize::try_from(length).ok())
            .ok_or(Error::Resource(
                "a rank's part of a host region exceeds the address space",
            ))?;
        let storage = Storage::map_host(descriptor, length, device, true)?;
        tracing::info!(
            region,
            units,
            bytes,
            numa_node,
            "mapped the rank's part of a host region"
        );

        Ok(Self {
            region: region.to_owned(),
            storage,
            units,
            bytes,
        })
    }

    /// The host address of the `bytes` from byte `offset` of the part, which a device copy reads
    /// or writes.
    ///
    /// # Errors
    ///
    /// When the range lies outside the part.
    pub(crate) fn range(&self, offset: u64, bytes: u64) -> Result<u64> {
        let length = u64::from(self.units) * self.bytes;
        if offset.checked_add(bytes).is_none_or(|end| end > length) {
            return Err(Error::Invalid(format!(
                "{bytes} bytes from byte {offset} lie outside the rank's part of host region {} \
                 of {length} bytes",
                self.region
            )));
        }
        Ok(self.storage.address() + offset)
    }

    /// A part of `units` units of `bytes` each in a memfd of this process's own, mapped and
    /// registered with `device` as [`Self::map`] maps the Storage Server's: what a test of the
    /// host tier's copies copies through.
    #[cfg(test)]
    pub(crate) fn local(device: DeviceId, units: u32, bytes: u64) -> Result<Self> {
        let length = u64::from(units) * bytes;
        let memfd = rustix::fs::memfd_create("host-part", rustix::fs::MemfdFlags::CLOEXEC)
            .map_err(|error| Error::transport_source("creating a host part", error))?;
        rustix::fs::ftruncate(&memfd, length)
            .map_err(|error| Error::transport_source("sizing a host part", error))?;
        let storage = Storage::map_host(memfd, length as usize, device, true)?;

        Ok(Self {
            region: "local".to_owned(),
            storage,
            units,
            bytes,
        })
    }
}

/// The host encoder region: the size of its units, how many units a group's outputs take, and the
/// digest of its layout.
pub(crate) mod encoders {
    /// The unit encoding, as the layout digest describes it beside the unit's bytes: units encoded
    /// otherwise are described otherwise, and so are another layout.
    const PAGE_ENCODING: &str = "an output's bytes, its rows in order, over consecutive units";

    /// The bytes of one unit of a rank's part, which the region's statement (`Region::unit_bytes`),
    /// its layout digest and every rank's mapping read.
    pub(crate) const PAGE_BYTES: u64 = 256 << 10;

    /// The units the region holds for one worker group of `request_slots` slots whose largest
    /// outputs per request take `largest` bytes.
    pub(crate) fn pool_pages(largest: &[u64], request_slots: usize) -> u64 {
        let request: u64 = largest.iter().map(|bytes| bytes.div_ceil(PAGE_BYTES)).sum();
        super::resuming_pages(request_slots as u64 * request)
    }

    /// The digest of the byte layout of the region's units: the unit encoding and the unit's bytes.
    pub(crate) fn layout() -> [u8; 32] {
        let mut digest = ::storage::key::Digest::new(b"evoserve-encoder-page-layout");
        digest.text(PAGE_ENCODING);
        digest.number(PAGE_BYTES);
        digest.finish()
    }
}
