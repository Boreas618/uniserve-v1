//! The helper that sends this node's reports to the cluster directory on the leader node's
//! Storage Server.
//!
//! The server's loop never waits on another host: it hands each period's reports to a thread of
//! its own, which keeps one connection to the leader's server per deployment, as a peer of the
//! deployment that proved its peer secret, and sends each report there
//! ([`Request::Holdings`](::storage::protocol::Request::Holdings)). A report that cannot be
//! sent (the leader's server is not reachable, ended or restarted) drops the connection, and the
//! next period's report connects again; the leader's directory forgot the node when the
//! connection closed, and that report states it again. A thread behind on its reports sends only
//! the latest of each deployment: each replaces the one before at the leader anyway.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::io;
use std::sync::mpsc;

use ::storage::Client;
use ::storage::protocol::{Holding, PeerSecret};

/// One node's report of one deployment, with the deployment's peer secret, which the
/// connection that carries it proves.
pub(crate) struct Report {
    pub(crate) deployment: String,
    pub(crate) node: String,
    pub(crate) tiers: Vec<Holding>,
    pub(crate) secret: PeerSecret,
}

/// The reports for the leader's server at an endpoint.
type Batch = (String, Vec<Report>);

/// The handle of the reporting thread, which ends once the handle drops.
pub(crate) struct Reporter {
    sender: mpsc::Sender<Batch>,
}

impl Reporter {
    /// Starts the thread.
    ///
    /// # Errors
    ///
    /// Fails when the thread cannot be made.
    pub(crate) fn start() -> io::Result<Self> {
        let (sender, batches) = mpsc::channel::<Batch>();
        std::thread::Builder::new()
            .name("hlse-directory-reports".into())
            .spawn(move || send_reports(&batches))?;
        Ok(Self { sender })
    }

    /// Sends `reports` to the server at `leader`.
    pub(crate) fn send(&self, leader: String, reports: Vec<Report>) {
        let _ = self.sender.send((leader, reports));
    }
}

/// Deterministic 128-bit digest plus total key count of a deployment's reported tier holdings.
type TiersDigest = (usize, u64, u64);

/// Open peer connection to a leader's directory, paired with the endpoint and last sent digest.
struct LeaderLink {
    leader: String,
    client: Client,
    last_digest: Option<TiersDigest>,
}

/// Computes a deterministic 128-bit digest of `tiers` so the background reporter skips re-sending
/// identical multi-megabyte [`Request::Holdings`] snapshots over an open leader connection.
fn tiers_digest(tiers: &[Holding]) -> TiersDigest {
    let mut total_keys: usize = 0;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x1000_0000_01b3;
    for holding in tiers {
        let tier_tag = match holding.tier {
            ::storage::runtime::Medium::Device => 1u64,
            ::storage::runtime::Medium::Host => 2u64,
            ::storage::runtime::Medium::Remote => 3u64,
        };
        total_keys = total_keys.saturating_add(holding.keys.len());
        h1 = (h1 ^ tier_tag ^ holding.capacity ^ (holding.keys.len() as u64))
            .wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(13) ^ holding.capacity ^ (holding.keys.len() as u64);
        for key in &holding.keys {
            let mut w0 = [0u8; 8];
            let mut w1 = [0u8; 8];
            let mut w2 = [0u8; 8];
            let mut w3 = [0u8; 8];
            w0.copy_from_slice(&key.0[0..8]);
            w1.copy_from_slice(&key.0[8..16]);
            w2.copy_from_slice(&key.0[16..24]);
            w3.copy_from_slice(&key.0[24..32]);
            let a = u64::from_ne_bytes(w0) ^ u64::from_ne_bytes(w2).rotate_left(17);
            let b = u64::from_ne_bytes(w1) ^ u64::from_ne_bytes(w3).rotate_left(29);
            h1 = (h1 ^ a).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.rotate_left(7) ^ b;
        }
    }
    (total_keys, h1, h2)
}

/// The thread's loop: every batch that arrived, the latest report of each deployment, on the
/// connection of that deployment to its leader.
fn send_reports(batches: &mpsc::Receiver<Batch>) {
    let mut connected: BTreeMap<String, LeaderLink> = BTreeMap::new();
    while let Ok(first) = batches.recv() {
        // The latest report of each deployment for the latest leader.
        let mut leader = first.0;
        let mut latest: BTreeMap<String, Report> = BTreeMap::new();
        for (to, reports) in std::iter::once((leader.clone(), first.1)).chain(batches.try_iter()) {
            if to != leader {
                latest.clear();
                leader = to;
            }
            for report in reports {
                latest.insert(report.deployment.clone(), report);
            }
        }

        connected.retain(|_, link| link.leader == leader);
        for report in latest.into_values() {
            let digest = tiers_digest(&report.tiers);
            let link = match connected.entry(report.deployment.clone()) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    match Client::connect_peer(&leader, &report.deployment, &report.secret) {
                        Ok(client) => entry.insert(LeaderLink {
                            leader: leader.clone(),
                            client,
                            last_digest: None,
                        }),
                        Err(error) => {
                            tracing::debug!(%error, leader, "the directory's leader is not reached");
                            continue;
                        }
                    }
                }
            };
            if link.last_digest == Some(digest) {
                continue;
            }
            let deployment = report.deployment.clone();
            let sent = link
                .client
                .report_holdings(report.deployment, report.node, report.tiers);
            if let Err(error) = sent {
                tracing::debug!(%error, leader, "a report to the directory's leader failed");
                connected.remove(&deployment);
            } else {
                link.last_digest = Some(digest);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::storage::protocol::Key;
    use ::storage::runtime::Medium;

    #[test]
    fn tiers_digest_matches_identical_and_detects_key_or_capacity_changes() {
        let mut k1 = [0u8; 32];
        k1[0] = 1;
        let mut k2 = [0u8; 32];
        k2[31] = 2;
        let a = vec![Holding {
            tier: Medium::Device,
            keys: vec![Key(k1), Key(k2)],
            capacity: 64,
        }];
        let b = a.clone();
        assert_eq!(tiers_digest(&a), tiers_digest(&b));

        let mut k2_changed = k2;
        k2_changed[31] = 3;
        let c = vec![Holding {
            tier: Medium::Device,
            keys: vec![Key(k1), Key(k2_changed)],
            capacity: 64,
        }];
        assert_ne!(tiers_digest(&a), tiers_digest(&c));

        let d = vec![Holding {
            tier: Medium::Device,
            keys: vec![Key(k1), Key(k2)],
            capacity: 128,
        }];
        assert_ne!(tiers_digest(&a), tiers_digest(&d));
    }
}
