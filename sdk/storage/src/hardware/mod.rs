//! Hardware plugins: what a host's platform says about the structure of its copy paths, which
//! no single measurement of one path states.
//!
//! A copy manifest is planned against measured rates ([`crate::manifest::Request`]): each link's
//! bandwidth, each end's egress, ingress and duplex, the fixed cost of a task, all timed by the
//! host's calibration when its Storage Server starts. Those rates are generic: every host has
//! links and ends. What differs between platforms is which links share hardware with links of
//! *other* ends. On GB200 the two GPUs of a superchip reach their Grace's memory over one
//! chip-to-chip interconnect, so a copy from GPU 0 into host storage and one from host storage
//! into GPU 1 compete for one budget although they share no end. A planner that sees only links
//! and ends would plan a spill of both GPUs to host storage at twice the rate the Grace carries.
//!
//! A plugin states that structure, and nothing else:
//!
//! - which links form a [`Pool`]: links that share one rate across ends, which the calibration
//!   then times by copying over all of them at once, so the rate the planner uses is always a
//!   measured one ([`Hardware::pools`]);
//! - the row widths at which the calibration times pitched copies, at which the platform's copy
//!   engines go from descriptor-bound to link-bound ([`Hardware::row_widths`]);
//! - its platform's name, and whether its statement was checked against measurements of the
//!   platform ([`Platform::validated`]).
//!
//! A plugin is chosen by the product name every GPU of the host reports ([`plugin`]), and the
//! planner never sees it: the calibration records the pools it measured, the Transfer Server
//! reports them, and every manifest reads them from the host's listing like any other measured
//! rate. A host whose GPUs no plugin describes has no pool beyond its links and ends, and its
//! listing names no platform.

mod gb200;
mod gb300;

pub use gb200::Gb200;
pub use gb300::Gb300;

use crate::transfer::{Link, LinkEnd, Platform, Pool, PoolKind};
use crate::{Error, Result};

/// One GPU of a host, as a plugin describes the host by it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    pub uuid: [u8; 16],
    /// The product name the driver reports (`NVIDIA GB200`).
    pub product: String,
    /// The host NUMA node closest to it: on a Grace platform, the memory of the Grace it is
    /// attached to.
    pub numa_node: Option<u32>,
}

/// The structure of one platform's copy paths.
pub trait Hardware: Sync {
    /// The platform this plugin describes.
    fn platform(&self) -> Platform;

    /// Whether a GPU reporting the product name `product` belongs to this platform.
    fn describes(&self, product: &str) -> bool;

    /// The pools the links among `gpus` and host storage form, each with its links.
    fn pools(&self, gpus: &[Gpu]) -> Vec<Pool>;

    /// The row widths, in bytes and increasing, at which the calibration times pitched copies
    /// on each class of links ([`crate::transfer::RowBandwidth`]).
    fn row_widths(&self) -> &'static [u64];
}

/// Every plugin, in the order [`plugin`] asks them.
pub const PLUGINS: [&dyn Hardware; 2] = [&Gb200, &Gb300];

/// The plugin of the platform every GPU of `gpus` belongs to; `None` when no plugin describes
/// them (and for a host without GPUs).
///
/// # Errors
///
/// Fails when the GPUs belong to different platforms, or some belong to one a plugin describes
/// and others to none: one host's pools are one platform's.
pub fn plugin(gpus: &[Gpu]) -> Result<Option<&'static dyn Hardware>> {
    let mut chosen: Option<&'static dyn Hardware> = None;
    let mut undescribed: Option<&str> = None;
    for gpu in gpus {
        match PLUGINS.iter().find(|plugin| plugin.describes(&gpu.product)) {
            Some(found) => match chosen {
                Some(earlier) if earlier.platform() != found.platform() => {
                    return Err(Error::Manifest(format!(
                        "the host's GPUs are of two platforms, {} and {}",
                        earlier.platform().name,
                        found.platform().name
                    )));
                }
                _ => chosen = Some(*found),
            },
            None => undescribed = Some(&gpu.product),
        }
    }
    match (chosen, undescribed) {
        (Some(chosen), Some(product)) => Err(Error::Manifest(format!(
            "the host's GPUs are of the {} platform and of {product}, which no plugin describes",
            chosen.platform().name
        ))),
        (chosen, _) => Ok(chosen),
    }
}

/// The pools of a host whose GPUs reach host storage over the chip-to-chip interconnect of the
/// Grace their NUMA node names: per Grace, every copy between its memory and its GPUs, both
/// directions; per GPU, its copies into and out of host storage together. A GPU of no NUMA node
/// is attached to no Grace the driver names, and only its own port is pooled.
///
/// Host storage is one end of the protocol ([`LinkEnd::Host`]); the Transfer Server places a
/// GPU's host staging on that GPU's NUMA node, so the link between a GPU and host storage is the
/// link to its own Grace, and a Grace's pool is the links of its GPUs.
pub(crate) fn grace_pools(gpus: &[Gpu]) -> Vec<Pool> {
    let both = |gpu: &Gpu| {
        let device = LinkEnd::Device { gpu: gpu.uuid };
        [
            Link {
                source: LinkEnd::Host,
                destination: device.clone(),
            },
            Link {
                source: device,
                destination: LinkEnd::Host,
            },
        ]
    };
    let mut nodes: Vec<u32> = gpus.iter().filter_map(|gpu| gpu.numa_node).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let mut pools: Vec<Pool> = nodes
        .into_iter()
        .map(|numa_node| Pool {
            kind: PoolKind::Grace { numa_node },
            links: gpus
                .iter()
                .filter(|gpu| gpu.numa_node == Some(numa_node))
                .flat_map(both)
                .collect(),
        })
        .collect();
    pools.extend(gpus.iter().map(|gpu| Pool {
        kind: PoolKind::C2c { gpu: gpu.uuid },
        links: both(gpu).to_vec(),
    }));
    pools
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(index: u8, product: &str, numa_node: Option<u32>) -> Gpu {
        Gpu {
            uuid: [index; 16],
            product: product.to_owned(),
            numa_node,
        }
    }

    #[test]
    fn a_host_takes_the_plugin_of_its_platform() {
        let gb200 = [
            gpu(0, "NVIDIA GB200", Some(0)),
            gpu(1, "NVIDIA GB200", Some(0)),
        ];
        assert_eq!(plugin(&gb200).unwrap().unwrap().platform().name, "GB200");
        let gb300 = [gpu(0, "NVIDIA GB300", Some(0))];
        let chosen = plugin(&gb300).unwrap().unwrap().platform();
        assert_eq!(chosen.name, "GB300");
        assert!(
            !chosen.validated,
            "no measurement has checked the GB300 plugin"
        );
        assert!(
            plugin(&[gpu(0, "NVIDIA H100 80GB HBM3", Some(0))])
                .unwrap()
                .is_none()
        );
        assert!(plugin(&[]).unwrap().is_none());
    }

    #[test]
    fn a_host_of_two_platforms_is_refused() {
        let mixed = [
            gpu(0, "NVIDIA GB200", Some(0)),
            gpu(1, "NVIDIA GB300", Some(1)),
        ];
        assert!(plugin(&mixed).is_err());
        let partly = [
            gpu(0, "NVIDIA GB200", Some(0)),
            gpu(1, "NVIDIA H100 80GB HBM3", Some(1)),
        ];
        assert!(plugin(&partly).is_err());
    }

    #[test]
    fn each_grace_pools_the_host_links_of_its_two_gpus() {
        // A GB200 compute tray: two superchips, each a Grace (its NUMA node) and two GPUs.
        let gpus: Vec<Gpu> = (0..4)
            .map(|index| gpu(index, "NVIDIA GB200", Some(u32::from(index / 2))))
            .collect();
        let pools = Gb200.pools(&gpus);
        let grace: Vec<&Pool> = pools
            .iter()
            .filter(|pool| matches!(pool.kind, PoolKind::Grace { .. }))
            .collect();
        assert_eq!(grace.len(), 2);
        for (node, pool) in grace.iter().enumerate() {
            assert_eq!(
                pool.kind,
                PoolKind::Grace {
                    numa_node: node as u32
                }
            );
            // Both directions of both GPUs of the superchip, and no other link.
            assert_eq!(pool.links.len(), 4);
            for link in &pool.links {
                let gpu = match (&link.source, &link.destination) {
                    (LinkEnd::Host, LinkEnd::Device { gpu })
                    | (LinkEnd::Device { gpu }, LinkEnd::Host) => gpu[0],
                    other => panic!("a Grace pools no link {other:?}"),
                };
                assert_eq!(u32::from(gpu / 2), node as u32);
            }
        }
        let ports = pools
            .iter()
            .filter(|pool| matches!(pool.kind, PoolKind::C2c { .. }))
            .count();
        assert_eq!(ports, 4);
    }
}
