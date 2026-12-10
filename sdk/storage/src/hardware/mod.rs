//! Host interconnect topology derived directly from OS NUMA affinity.
//!
//! A copy manifest is planned against measured rates ([`crate::manifest::Request`]): each link's
//! bandwidth, each end's egress, ingress and duplex, the fixed cost of a task, and each shared
//! host-interconnect pool's aggregate bandwidth — all timed by the host's calibration when its
//! Storage Server starts.
//!
//! Rather than matching GPU product-name strings against chip-specific plugins, shared host
//! pools are derived directly from the OS-reported NUMA affinity of each GPU:
//! - GPUs sharing a host NUMA node share one [`PoolKind::HostNode`] budget covering all host
//!   transfers touching that node in either direction;
//! - each GPU also has a per-device bidirectional [`PoolKind::HostPort`] pool covering its own
//!   host-to-device and device-to-host transfers together.

use crate::transfer::{Link, LinkEnd, Platform, Pool, PoolKind};

/// One GPU of a host, described by its driver UUID, reported product name, and OS NUMA node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    pub uuid: [u8; 16],
    /// The product name reported by the device driver.
    pub product: String,
    /// The host NUMA node closest to this GPU, as reported by the OS/driver topology.
    pub numa_node: Option<u32>,
}

/// Derives the platform descriptor from a homogeneous set of GPUs.
///
/// Returns `None` when `gpus` is empty or contains GPUs with empty or differing product names.
/// Always initializes [`Platform::validated`] to `false`; the host marks it `true` only after
/// startup calibration actually measures this machine's links, ends, and pools.
pub fn platform(gpus: &[Gpu]) -> Option<Platform> {
    let first = gpus.first()?;
    if first.product.is_empty() {
        return None;
    }
    if gpus.iter().any(|gpu| gpu.product != first.product) {
        return None;
    }
    Some(Platform {
        name: first.product.clone(),
        validated: false,
    })
}

/// Derives shared host-interconnect [`Pool`]s directly from OS NUMA affinity.
///
/// - For every distinct NUMA node attached to one or more GPUs, produces a [`PoolKind::HostNode`]
///   pool containing both directions of every host link for GPUs on that node.
/// - For every GPU, produces a [`PoolKind::HostPort`] pool containing both directions of that
///   GPU's host link.
pub fn host_link_pools(gpus: &[Gpu]) -> Vec<Pool> {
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
            kind: PoolKind::HostNode { numa_node },
            links: gpus
                .iter()
                .filter(|gpu| gpu.numa_node == Some(numa_node))
                .flat_map(both)
                .collect(),
        })
        .collect();
    pools.extend(gpus.iter().map(|gpu| Pool {
        kind: PoolKind::HostPort { gpu: gpu.uuid },
        links: both(gpu).to_vec(),
    }));
    pools
}

/// Generates an increasing geometric ladder of pitched-copy calibration row widths (factor 4x)
/// spanning `[min_bytes, max_bytes]`.
pub fn row_widths(min_bytes: u64, max_bytes: u64) -> Vec<u64> {
    if min_bytes == 0 || max_bytes < min_bytes {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut width = min_bytes;
    while width <= max_bytes {
        out.push(width);
        match width.checked_mul(4) {
            Some(next) if next > width => width = next,
            _ => break,
        }
    }
    if out.last().copied() != Some(max_bytes) {
        out.push(max_bytes);
    }
    out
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
    fn platform_reflects_homogeneous_gpu_products_without_name_tables() {
        let homogeneous = [
            gpu(0, "Accelerator X", Some(0)),
            gpu(1, "Accelerator X", Some(0)),
        ];
        assert_eq!(
            platform(&homogeneous),
            Some(Platform {
                name: "Accelerator X".to_owned(),
                validated: false,
            })
        );
        let mixed = [
            gpu(0, "Accelerator X", Some(0)),
            gpu(1, "Accelerator Y", Some(1)),
        ];
        assert!(platform(&mixed).is_none());
        assert!(platform(&[]).is_none());
    }

    #[test]
    fn host_link_pools_group_gpus_by_os_numa_affinity() {
        let gpus: Vec<Gpu> = (0..4)
            .map(|index| gpu(index, "Generic GPU", Some(u32::from(index / 2))))
            .collect();
        let pools = host_link_pools(&gpus);
        let nodes: Vec<&Pool> = pools
            .iter()
            .filter(|pool| matches!(pool.kind, PoolKind::HostNode { .. }))
            .collect();
        assert_eq!(nodes.len(), 2);
        for (node, pool) in nodes.iter().enumerate() {
            assert_eq!(
                pool.kind,
                PoolKind::HostNode {
                    numa_node: node as u32
                }
            );
            assert_eq!(pool.links.len(), 4);
            for link in &pool.links {
                let gpu = match (&link.source, &link.destination) {
                    (LinkEnd::Host, LinkEnd::Device { gpu })
                    | (LinkEnd::Device { gpu }, LinkEnd::Host) => gpu[0],
                    other => panic!("host node pools no link {other:?}"),
                };
                assert_eq!(u32::from(gpu / 2), node as u32);
            }
        }
        let ports = pools
            .iter()
            .filter(|pool| matches!(pool.kind, PoolKind::HostPort { .. }))
            .count();
        assert_eq!(ports, 4);
    }

    #[test]
    fn geometric_row_widths_cover_bounds() {
        assert_eq!(
            row_widths(256, 4 << 20),
            vec![
                256,
                1 << 10,
                4 << 10,
                16 << 10,
                64 << 10,
                256 << 10,
                1 << 20,
                4 << 20
            ]
        );
        assert!(row_widths(0, 1024).is_empty());
        assert!(row_widths(2048, 1024).is_empty());
    }
}
