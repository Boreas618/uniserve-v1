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
            .name("evoserve-directory-reports".into())
            .spawn(move || send_reports(&batches))?;
        Ok(Self { sender })
    }

    /// Sends `reports` to the server at `leader`.
    pub(crate) fn send(&self, leader: String, reports: Vec<Report>) {
        let _ = self.sender.send((leader, reports));
    }
}

/// The thread's loop: every batch that arrived, the latest report of each deployment, on the
/// connection of that deployment to its leader.
fn send_reports(batches: &mpsc::Receiver<Batch>) {
    let mut connected: BTreeMap<String, (String, Client)> = BTreeMap::new();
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

        connected.retain(|_, (at, _)| *at == leader);
        for report in latest.into_values() {
            let client = match connected.entry(report.deployment.clone()) {
                Entry::Occupied(entry) => &mut entry.into_mut().1,
                Entry::Vacant(entry) => {
                    match Client::connect_peer(&leader, &report.deployment, &report.secret) {
                        Ok(client) => &mut entry.insert((leader.clone(), client)).1,
                        Err(error) => {
                            tracing::debug!(%error, leader, "the directory's leader is not reached");
                            continue;
                        }
                    }
                }
            };
            let deployment = report.deployment.clone();
            let sent = client.report_holdings(report.deployment, report.node, report.tiers);
            if let Err(error) = sent {
                tracing::debug!(%error, leader, "a report to the directory's leader failed");
                connected.remove(&deployment);
            }
        }
    }
}
