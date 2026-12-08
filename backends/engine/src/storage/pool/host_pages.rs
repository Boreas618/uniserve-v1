//! A rank's mapping of its part of one host region of its host's Storage Server.
//!
//! The host regions of the buffer pool are the Storage Server's memory: one memfd per region and
//! rank index, which holds the rank's part of every unit at the same index, unit `u` at byte
//! `u × bytes` (`storage::protocol::Request::HostPart`). Ranks of one index share the part, in
//! every epoch that names the region. The KV cache maps its part of each context class's host
//! region, one block a unit (the block's pages on the rank, back to back), here, writable and
//! registered for device copies, and addresses its units
//! through it. The buffer pool decides which units hold what; the rank copies.
//!
//! A process maps each part it copies with once, whatever number of its ranks copy with it
//! ([`HostParts`]): ranks of one index in several worker groups of one process (each one-rank
//! group of a data-parallel deployment, which all copy with part 0) share one mapping and one
//! registration. The registration is portable (`platform::HostRegistration`), page-locked for
//! every device's context of the process, so a rank copies through a mapping another rank of
//! its process registered.
//!
//! The mapping is writable over every unit, the units of published blocks among them: the rank
//! stores into the units the pool hands it through the same registration it loads published
//! blocks through, and a device's copies write a registered range whatever the mapping allows.
//! The pool's accounting, not memory protection, keeps a published unit unwritten
//! (`storage-server`'s `server::sessions`, which states what read-only units would take).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use platform::{DeviceAttribute, DeviceId};

use crate::error::{Error, Result};
use crate::storage::allocation::{Storage, gcd_u64};
use crate::storage::client::StorageClient;

/// The host NUMA node closest to `device`, on which a part the device copies to and from lies,
/// so the copies cross no link between nodes; `None` when the device does not state one.
pub(crate) fn numa_node(device: DeviceId) -> Option<u32> {
    device
        .attribute(DeviceAttribute::HostNumaId)
        .ok()
        .and_then(|node| u32::try_from(node).ok())
}

/// The host OS page size in bytes (`sysconf(_SC_PAGESIZE)`), used to align incremental
/// `cuMemHostRegister_v2` slice boundaries so consecutive registrations never share a page.
pub(crate) fn os_page_size() -> u64 {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(size).ok().filter(|&n| n > 0).unwrap_or(4096)
}

/// Smallest unit count `>= active_units` (clamped to `limit`) whose byte boundary
/// `units * part_bytes` lands on an OS page boundary, ensuring every single block `u < units`
/// sits strictly inside one `cuMemHostRegister_v2` slice without crossing a registration boundary.
pub(crate) fn page_aligned_units(
    active_units: u32,
    limit: u32,
    part_bytes: u64,
    page_size: u64,
) -> u32 {
    if active_units == 0 || limit == 0 {
        return 0;
    }
    let clamped = active_units.min(limit);
    if clamped == limit || part_bytes == 0 || page_size <= 1 {
        return clamped;
    }
    let stride = page_size / gcd_u64(part_bytes, page_size);
    let rounded = u64::from(clamped)
        .checked_next_multiple_of(stride)
        .unwrap_or(u64::from(limit));
    u32::try_from(rounded.min(u64::from(limit))).unwrap_or(limit)
}

/// Target unit count to register on an already-mapped [`HostPart`]: `Some(active)` extends
/// registration through `active`, whereas `None` (full-part [`HostParts::map`]) extends through
/// every unit of the part so a prior prefix mapping never leaves suffix units unregistered.
const fn target_register_units(active_units: Option<u32>, total_units: u32) -> u32 {
    match active_units {
        Some(active) => active,
        None => total_units,
    }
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
    /// When `active_units` is `Some`, only that page-aligned prefix is registered upfront via
    /// [`page_aligned_units`]; when `None`, all `limit` units are registered at once.
    ///
    /// # Errors
    ///
    /// When the server refuses the part (no open session states the region, or the parts'
    /// bytes of a unit exceed the region's unit size), the part holds no unit, or its storage
    /// cannot be mapped.
    pub(crate) fn map_prefix(
        client: &StorageClient,
        device: DeviceId,
        region: &str,
        part: u32,
        bytes: u64,
        active_units: Option<u32>,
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
        let registered_units = match active_units {
            Some(active) => page_aligned_units(active.max(1), units, bytes, os_page_size()),
            None => units,
        };
        let register_len = u64::from(registered_units)
            .checked_mul(bytes)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or(Error::Resource(
                "registered host region prefix exceeds the address space",
            ))?;
        let unit_bytes = usize::try_from(bytes)
            .map_err(|_| Error::Resource("a host region unit size exceeds the address space"))?;
        let storage =
            Storage::map_host_prefix(&descriptor, length, register_len, unit_bytes, device, true)?;
        tracing::info!(
            region,
            limit_units = units,
            registered_units,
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

    /// Extends page-locked registration of this part to cover at least `active_units` (aligned via
    /// [`page_aligned_units`] and capped at `self.units`), pinning only the newly added suffix.
    pub(crate) fn register_through(&self, active_units: u32) -> Result<()> {
        if active_units == 0 {
            return Ok(());
        }
        let target_units = page_aligned_units(active_units, self.units, self.bytes, os_page_size());
        let target_bytes = u64::from(target_units)
            .checked_mul(self.bytes)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or(Error::Resource(
                "registered host region prefix exceeds the address space",
            ))?;
        self.storage.register_host_through(target_bytes)
    }

    /// The base host address of this part's mapping, used to qualify host-tier pages in traces.
    pub(crate) fn base(&self) -> u64 {
        self.storage.address()
    }

    /// The host address of the `bytes` from byte `offset` of the part, which a device copy reads
    /// or writes.
    ///
    /// # Errors
    ///
    /// When the range lies outside the part or past its currently registered prefix.
    pub(crate) fn range(&self, offset: u64, bytes: u64) -> Result<platform::Lease> {
        let length = u64::from(self.units) * self.bytes;
        if offset.checked_add(bytes).is_none_or(|end| end > length) {
            return Err(Error::Invalid(format!(
                "{bytes} bytes from byte {offset} lie outside the rank's part of host region {} \
                 of {length} bytes",
                self.region
            )));
        }
        self.storage.host_lease(offset, bytes)
    }
}

/// One part's place in [`HostParts`]: its mapping once one succeeded, behind a lock of its own.
type Slot = Arc<Mutex<Option<Arc<HostPart>>>>;

/// The parts of host regions one process maps, by region name and part index, each mapped and
/// registered once (module documentation).
///
/// Ownership is explicit (not a process-global static): callers within the same process that share
/// host-region mappings across startup rank opening and live host-tier attachment must pass a
/// shared `Arc<HostParts>` so each `(region, part)` is mapped and page-locked once.
///
/// Ranks map their parts on threads of their own: the first to ask for a part maps it while
/// later askers of that part wait for it, and parts of other names or indices map at the same
/// time. A part whose mapping failed is mapped again by its next asker. A part stays mapped while
/// the registry or a rank holds it.
#[derive(Default)]
pub(crate) struct HostParts {
    /// Each part's slot by `(region, part)`, filled once its mapping succeeded. A slot has a lock
    /// of its own, so a mapping, which registers every byte of the part, holds no other part's.
    parts: Mutex<BTreeMap<(String, u32), Slot>>,
}

impl HostParts {
    /// The process's mapping of part `part` of host region `region`, `bytes` of every unit,
    /// mapped through `client` and registered with `device` by [`HostPart::map_prefix`] when no
    /// rank of the process mapped it before.
    ///
    /// # Errors
    ///
    /// A part the process mapped with other bytes of a unit, or [`HostPart::map_prefix`]'s errors.
    pub(crate) fn map(
        &self,
        client: &StorageClient,
        device: DeviceId,
        (region, part): (&str, u32),
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<Arc<HostPart>> {
        self.map_prefix(client, device, (region, part), bytes, None, numa_node)
    }

    /// Maps `(region, part)` registering only `active_units` (`Some`) or the full region (`None`);
    /// if already mapped by this process, extends its page-locked prefix through `active_units`
    /// (or the full part when `active_units` is `None`).
    pub(crate) fn map_prefix(
        &self,
        client: &StorageClient,
        device: DeviceId,
        (region, part): (&str, u32),
        bytes: u64,
        active_units: Option<u32>,
        numa_node: Option<u32>,
    ) -> Result<Arc<HostPart>> {
        let slot = {
            let mut parts = service::lock(&self.parts);
            Arc::clone(parts.entry((region.to_owned(), part)).or_default())
        };

        let mut slot = service::lock(&slot);
        if let Some(held) = slot.as_ref() {
            if held.bytes != bytes {
                return Err(Error::Invalid(format!(
                    "part {part} of host region {region} is mapped with {} bytes of a unit, \
                     and asked for with {bytes}",
                    held.bytes
                )));
            }
            held.register_through(target_register_units(active_units, held.units))?;
            return Ok(Arc::clone(held));
        }

        let held = Arc::new(HostPart::map_prefix(
            client,
            device,
            region,
            part,
            bytes,
            active_units,
            numa_node,
        )?);
        *slot = Some(Arc::clone(&held));
        Ok(held)
    }

    /// Drops the process's cached mapping entry for `(region, part)` when a temporary switch-time
    /// host region detaches, allowing its pinned host memfd to unmap once the last rank drops it.
    pub(crate) fn remove(&self, region: &str, part: u32) {
        let slot = service::lock(&self.parts).remove(&(region.to_owned(), part));
        if let Some(slot) = slot {
            service::lock(&slot).take();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_aligned_units_rounds_up_to_os_page_boundary_and_clamps() {
        assert_eq!(page_aligned_units(0, 64, 6144, 4096), 0);
        assert_eq!(page_aligned_units(5, 0, 6144, 4096), 0);
        // 6 KiB unit with 4 KiB OS page -> stride = 4096 / gcd(6144, 4096) = 2 units (12 KiB).
        assert_eq!(page_aligned_units(1, 64, 6144, 4096), 2);
        assert_eq!(page_aligned_units(2, 64, 6144, 4096), 2);
        assert_eq!(page_aligned_units(3, 64, 6144, 4096), 4);
        // Rounding past `limit` clamps cleanly to `limit`.
        assert_eq!(page_aligned_units(3, 3, 6144, 4096), 3);
        assert_eq!(page_aligned_units(5, 5, 1024, 4096), 5);
        assert_eq!(page_aligned_units(1, 3, 1024, 4096), 3);
    }

    #[test]
    fn target_register_units_extends_prefix_cache_hits_to_full_part_when_unbounded() {
        assert_eq!(target_register_units(Some(8), 128), 8);
        assert_eq!(target_register_units(None, 128), 128);
    }
}
