//! The host tier of the rank's arena: the host regions its pages are copied through.
//!
//! A class whose pages have host copies copies them through a host region of the buffer pool,
//! the deployment's on the host: the Storage Server keeps one memfd per rank index, the rank's
//! part of every unit, which every epoch that names the region maps. The rank takes its part of
//! each such region from its process's mappings, writable and registered for device copies once
//! per process however many of its ranks copy with it ([`HostParts`]). The buffer pool
//! names a host copy of a page as a page of the region, `(region, offset, bytes)` in the rank's
//! part, which holds the device page's bytes as they are: a host page is the device page,
//! byte for byte.

use std::collections::BTreeMap;
use std::sync::Arc;

use platform::{DeviceId, Stream};
use storage::runtime::Page;

use crate::error::{Error, Result};
use crate::memory::client::StorageClient;
use crate::memory::host_pages::{self, HostPart, HostParts};

/// The rank's parts of the classes' host regions, by region name, and the stream their copies
/// run on.
pub(crate) struct HostTier {
    /// Each region's part, by the region's name: the process's mapping, which other ranks of the
    /// process of the same index share.
    parts: BTreeMap<String, Arc<HostPart>>,
    /// The region each class copies its pages through, by name, in class order.
    classes: Vec<Option<String>>,
    /// The region number of each part, once the buffer pool numbered it.
    numbers: BTreeMap<u32, String>,
    /// The copy stream: page copies run on it beside the forwards on a batch's stream.
    stream: Stream,
}

impl HostTier {
    /// Takes part `part` (the rank's index in its worker group) of each host region of `regions`
    /// (by class: the region's name and the bytes of one unit of the rank's part, `None` for a
    /// class with no host copy) from the process's mappings `mapped`, which map a part at the
    /// rank's host's Storage Server through `client`, registered with `device`, when no rank of
    /// the process mapped it before. The copies run on `stream`.
    ///
    /// # Errors
    ///
    /// The server's refusal of a part, a part of no unit, or a part the process mapped with
    /// other bytes of a unit.
    pub(crate) fn map(
        (mapped, client): (&HostParts, &StorageClient),
        device: DeviceId,
        (regions, part): (&[Option<(&str, u64)>], u32),
        stream: Stream,
    ) -> Result<Self> {
        // A part the device's rank index creates lies on the host NUMA node closest to the
        // device, so the copies between them cross no link between nodes.
        let numa_node = host_pages::numa_node(device);

        let mut parts = BTreeMap::new();
        for (name, bytes) in regions.iter().flatten() {
            if parts.contains_key(*name) {
                continue;
            }
            let held = mapped.map(client, device, (name, part), *bytes, numa_node)?;
            parts.insert((*name).to_owned(), held);
        }

        Ok(Self {
            parts,
            classes: regions
                .iter()
                .map(|region| region.map(|(name, _)| name.to_owned()))
                .collect(),
            numbers: BTreeMap::new(),
            stream,
        })
    }

    /// States the numbers the buffer pool gave the classes' host regions, in class order
    /// (`super::CacheRegions::host`).
    pub(crate) fn numbered(&mut self, regions: &[Option<u8>]) {
        for (name, region) in self.classes.iter().zip(regions) {
            if let (Some(name), Some(region)) = (name, region) {
                self.numbers.insert(u32::from(*region), name.clone());
            }
        }
    }

    /// The copy stream.
    pub(crate) fn stream(&self) -> &Stream {
        &self.stream
    }

    /// The base host address of the part backing `page`'s region (0 if unmapped), used to qualify
    /// host-tier pages in traces so ranks do not collide on region numbers.
    pub(crate) fn base(&self, page: &Page) -> u64 {
        self.numbers
            .get(&page.arena)
            .and_then(|name| self.parts.get(name))
            .map_or(0, |part| part.base())
    }

    /// The lease of `page`, a page of a region whose part the tier maps: page-locked host
    /// memory.
    ///
    /// # Errors
    ///
    /// A region the tier maps no part of, or a page outside the part.
    pub(crate) fn address(&self, page: &Page) -> Result<platform::Lease> {
        let part = self
            .numbers
            .get(&page.arena)
            .and_then(|name| self.parts.get(name))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "a copy names region {}, whose host part the arena does not map",
                    page.arena
                ))
            })?;
        part.range(page.offset, page.bytes)
    }
}
