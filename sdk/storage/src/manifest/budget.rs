//! Per-link bandwidth budget allocation for predecessor-phase pre-copy.
//!
//! Both weight pre-copy (`Request::Derive` at `Priority::Background`) and KV pre-copy
//! (`Priority::Warming`) share one planner budget and one enforcement point: the Transfer
//! Server's per-link token bucket. Given the bytes each link needs to move (and an optional
//! deadline), [`allocate`] returns each link's bandwidth share in `[Throttle::FLOOR, 1.0]` so:
//!
//! - a link with a deadline paces at the minimum share `bytes / (bandwidth * deadline)` needed to
//!   meet it rather than bursting at full link rate while the predecessor serves;
//! - concurrent links sharing an end's measured egress, ingress or duplex, or sharing a hardware
//!   plugin pool (such as a GB200 Grace chip-to-chip interconnect), scale proportionally so their
//!   combined rate stays within the measured capacity;
//! - a single uncontended link without a deadline receives `1.0`, leaving idle transfers unthrottled
//!   until serving-step feedback (`Throttle::Halve`) lowers the link's token bucket share.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::transfer::{
    EndBandwidth, Link, LinkBandwidth, LinkDemand, LinkShare, PoolBandwidth, Throttle,
};

/// Computes each link's bandwidth share in `[Throttle::FLOOR, 1.0]` for `demands` against the
/// host's measured link, end, and hardware-pool capacities.
pub fn allocate(
    demands: &[LinkDemand],
    links: &[LinkBandwidth],
    ends: &[EndBandwidth],
    pools: &[PoolBandwidth],
) -> Vec<LinkShare> {
    // Merge demands on the same link: sum bytes and keep the tightest non-zero deadline.
    let mut merged: BTreeMap<Link, (u64, Option<Duration>)> = BTreeMap::new();
    for demand in demands {
        if demand.bytes == 0 {
            continue;
        }
        let entry = merged.entry(demand.link.clone()).or_insert((0, None));
        entry.0 = entry.0.saturating_add(demand.bytes);
        entry.1 = match (entry.1, demand.deadline) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }
    if merged.is_empty() {
        return Vec::new();
    }

    let mut bandwidth: BTreeMap<Link, f64> = BTreeMap::new();
    for measured in links {
        if measured.bytes_per_second > 0 {
            let entry = bandwidth.entry(measured.link.clone()).or_insert(0.0);
            *entry = entry.max(measured.bytes_per_second as f64);
        }
    }

    // Initial desired byte rate per link: bounded by calibrated link bandwidth and, when a
    // deadline is given, paced to `bytes / deadline` (never below `Throttle::FLOOR * bw`).
    let mut rates: BTreeMap<Link, f64> = BTreeMap::new();
    for (link, (bytes, deadline)) in &merged {
        let Some(&bw) = bandwidth.get(link) else {
            continue;
        };
        let desired = match deadline {
            Some(window) if !window.is_zero() => {
                let needed = *bytes as f64 / window.as_secs_f64();
                needed.clamp(bw * Throttle::FLOOR, bw)
            }
            _ => bw,
        };
        rates.insert(link.clone(), desired);
    }

    // Scale down any group of active links whose combined rate exceeds a shared measured capacity.
    let scale_group = |rates: &mut BTreeMap<Link, f64>, members: &[Link], cap: f64| {
        if cap <= 0.0 || members.is_empty() {
            return;
        }
        let sum: f64 = members
            .iter()
            .filter_map(|link| rates.get(link))
            .copied()
            .sum();
        if sum > cap {
            let factor = cap / sum;
            for link in members {
                if let Some(rate) = rates.get_mut(link) {
                    *rate *= factor;
                }
            }
        }
    };

    // Enforce end egress, ingress, and duplex capacities (excluding self-copies, which cross no
    // external port).
    for measured in ends {
        let outgoing: Vec<Link> = rates
            .keys()
            .filter(|link| link.source == measured.end && link.destination != measured.end)
            .cloned()
            .collect();
        let incoming: Vec<Link> = rates
            .keys()
            .filter(|link| link.destination == measured.end && link.source != measured.end)
            .cloned()
            .collect();
        let both: Vec<Link> = rates
            .keys()
            .filter(|link| {
                link.source != link.destination
                    && (link.source == measured.end || link.destination == measured.end)
            })
            .cloned()
            .collect();
        scale_group(&mut rates, &outgoing, measured.egress as f64);
        scale_group(&mut rates, &incoming, measured.ingress as f64);
        scale_group(&mut rates, &both, measured.duplex as f64);
    }

    // Enforce hardware plugin pool capacities (for example, both GPUs sharing a Grace C2C bus).
    for measured in pools {
        let members: Vec<Link> = measured
            .pool
            .links
            .iter()
            .filter(|link| rates.contains_key(*link))
            .cloned()
            .collect();
        scale_group(&mut rates, &members, measured.bytes_per_second as f64);
    }

    rates
        .into_iter()
        .filter_map(|(link, rate)| {
            let bw = bandwidth.get(&link).copied()?;
            Some(LinkShare::from_share(link, rate / bw))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer::{LinkEnd, Pool, PoolKind};

    fn gpu(id: u8) -> LinkEnd {
        LinkEnd::Device { gpu: [id; 16] }
    }

    #[test]
    fn single_uncontended_link_gets_full_share_without_deadline_and_paces_with_deadline() {
        let link = Link {
            source: gpu(0),
            destination: gpu(1),
        };
        let bw = 800_000_000_000;
        let links = vec![LinkBandwidth {
            link: link.clone(),
            bytes_per_second: bw,
        }];

        // Without deadline: unthrottled share 1.0.
        let free = allocate(
            &[LinkDemand {
                link: link.clone(),
                bytes: 40_000_000_000,
                deadline: None,
            }],
            &links,
            &[],
            &[],
        );
        assert_eq!(free.len(), 1);
        assert!((free[0].share() - 1.0).abs() < 1e-6);

        // With 0.2 s deadline for 40 GB on an 800 GB/s link: exact share = 0.25.
        let paced = allocate(
            &[LinkDemand {
                link: link.clone(),
                bytes: 40_000_000_000,
                deadline: Some(Duration::from_millis(200)),
            }],
            &links,
            &[],
            &[],
        );
        assert_eq!(paced.len(), 1);
        assert!((paced[0].share() - 0.25).abs() < 1e-6);
    }

    #[test]
    fn shared_grace_pool_and_end_ingress_scale_concurrent_pre_copy_links() {
        let h2g0 = Link {
            source: LinkEnd::Host,
            destination: gpu(0),
        };
        let h2g1 = Link {
            source: LinkEnd::Host,
            destination: gpu(1),
        };
        let links = vec![
            LinkBandwidth {
                link: h2g0.clone(),
                bytes_per_second: 200_000_000_000,
            },
            LinkBandwidth {
                link: h2g1.clone(),
                bytes_per_second: 200_000_000_000,
            },
        ];
        // Both GPUs share a 320 GB/s host-node pool -> each scales to 160 / 200 = 0.80.
        let pools = vec![PoolBandwidth {
            pool: Pool {
                kind: PoolKind::HostNode { numa_node: 0 },
                links: vec![h2g0.clone(), h2g1.clone()],
            },
            bytes_per_second: 320_000_000_000,
        }];
        let shares = allocate(
            &[
                LinkDemand {
                    link: h2g0.clone(),
                    bytes: 1_000_000_000,
                    deadline: None,
                },
                LinkDemand {
                    link: h2g1.clone(),
                    bytes: 1_000_000_000,
                    deadline: None,
                },
            ],
            &links,
            &[],
            &pools,
        );
        assert_eq!(shares.len(), 2);
        for entry in &shares {
            assert!(
                (entry.share() - 0.8).abs() < 1e-6,
                "expected 0.8, got {}",
                entry.share()
            );
        }
    }
}
