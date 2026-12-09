//! The cluster directory: which pages each node of a deployment holds
//! on its device and host tiers, and which pages Mooncake Store holds.
//!
//! Every Storage Server reports its own node every `storage_config.directory_period_ms`: it
//! reads what its buffer pools hold (`BufferPool::holdings`) and records it in its own directory,
//! and, on every node but the leader's, also sends it to the leader node's server
//! (`storage_config.directory`, [`Request::Holdings`]) from a helper thread ([`report`]). The
//! leader's server so holds the deployment's whole view, which routing prefix hits read from
//! ([`Request::Hits`]).
//!
//! A node's report replaces what the directory held of that node, and the directory forgets a
//! node whose reporting connection closed; nothing is written to disk, and a server that
//! restarts or reconnects states its node again with its next report. Which pages Mooncake Store
//! holds is not the directory's to keep: the store's master owns its objects. When routing needs
//! the store's hits (`kv_cache_config.mooncake.events`), the server that holds the directory
//! subscribes to the master's object events, stored and removed, and keeps only which keys the
//! store holds ([`events`]), as Dynamo's router indexes a shared tier.
//!
//! Everything here is a belief that may lag the tiers: the authoritative state of a page is its
//! holder's, and every request by key is responded to by the holder's own index, so a stale entry
//! costs only reuse, never a wrong page.
//!
//! [`Request::Holdings`]: ::storage::protocol::Request::Holdings
//! [`Request::Hits`]: ::storage::protocol::Request::Hits

mod events;
mod report;

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd};
use std::time::Duration;

use ::storage::protocol::{Hits, Holding, Key, NodeHits};
use ::storage::runtime::Medium;

use crate::ClientId;
use crate::timer::Timer;

pub(crate) use events::ObjectShape;
use events::Store;

/// The bit of a key's tiers in a node's index: its device caches and its host tier.
const DEVICE: u8 = 1;
const HOST: u8 = 2;

/// The cluster directory of every deployment this server serves, its reporting and its
/// subscription to Mooncake's object events.
pub(crate) struct Directory {
    /// This host's name, which its own node is known by.
    node: String,
    /// Per deployment, what each node reported.
    views: HashMap<String, View>,
    /// Which keys Mooncake Store holds, as its master's events stated them.
    store: Store,
    /// Fires every period: this node's report.
    timer: Timer,
    period: Duration,
    /// The leader node's server this node reports to; `None` on the leader's node.
    leader: Option<String>,
    /// The helper that sends this node's reports to the leader's server, started at the first.
    reporter: Option<report::Reporter>,
    /// The subscription to the master's events, on the server that holds the directory.
    subscription: Option<events::Subscription>,
    /// Whether this server's local node holdings need refreshing before serving `Request::Hits`
    /// when this server holds the directory itself (`leader.is_none()`).
    local_stale: bool,
}

/// One deployment's view: each node's report, by host name.
#[derive(Default)]
struct View {
    nodes: BTreeMap<String, Node>,
}

/// Fast identity hasher for 32-byte cryptographic [`Key`] digests, reading the first 8 bytes
/// directly instead of running SipHash-1-3 across every byte of hundreds of thousands of keys.
#[derive(Default, Clone, Copy)]
struct KeyBuildHasher;

#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 8 {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[..8]);
            self.0 = u64::from_ne_bytes(buf);
        } else {
            let mut v = self.0;
            for &b in bytes {
                v = v.rotate_left(8) ^ u64::from(b);
            }
            self.0 = v;
        }
    }
}

impl BuildHasher for KeyBuildHasher {
    type Hasher = KeyHasher;

    fn build_hasher(&self) -> Self::Hasher {
        KeyHasher::default()
    }
}

/// What one node reported: stored lazily as raw [`Holding`] tiers until the first [`Directory::hits`]
/// query inspects it, so periodic `Request::Holdings` arrivals never spend main-loop CPU building
/// a 200K+ entry hash table when no routing query reads it.
enum NodeIndex {
    Pending(Vec<Holding>),
    Indexed(HashMap<Key, u8, KeyBuildHasher>),
}

/// What one node reported.
struct Node {
    /// The connection the report came on; `None` for this server's own node.
    from: Option<ClientId>,
    /// Each key the node holds, with the tiers it holds it on (materialized lazily on hit query).
    index: NodeIndex,
}

impl Node {
    fn new(from: Option<ClientId>, tiers: Vec<Holding>) -> Self {
        Self {
            from,
            index: NodeIndex::Pending(tiers),
        }
    }

    /// Materializes the hash index from `Pending` tiers on demand.
    fn index(&mut self) -> &HashMap<Key, u8, KeyBuildHasher> {
        if matches!(self.index, NodeIndex::Pending(_)) {
            let NodeIndex::Pending(tiers) =
                std::mem::replace(&mut self.index, NodeIndex::Pending(Vec::new()))
            else {
                unreachable!()
            };
            let capacity = tiers
                .iter()
                .map(|holding| holding.keys.len())
                .max()
                .unwrap_or(0);
            let mut map: HashMap<Key, u8, KeyBuildHasher> =
                HashMap::with_capacity_and_hasher(capacity, KeyBuildHasher);
            for holding in tiers {
                let bit = match holding.tier {
                    Medium::Device => DEVICE,
                    Medium::Host => HOST,
                    Medium::Remote => continue,
                };
                for key in holding.keys {
                    *map.entry(key).or_default() |= bit;
                }
            }
            self.index = NodeIndex::Indexed(map);
        }
        match &self.index {
            NodeIndex::Indexed(map) => map,
            NodeIndex::Pending(_) => unreachable!(),
        }
    }

    /// Whether this report arrived on `client`'s connection.
    fn is_from(&self, client: ClientId) -> bool {
        self.from == Some(client)
    }

    /// The leading keys of `chain` the node holds on the tier of `bit`.
    fn leading(&mut self, chain: &[Key], bit: u8) -> u32 {
        let index = self.index();
        let held = chain
            .iter()
            .take_while(|key| index.get(*key).is_some_and(|tiers| tiers & bit != 0))
            .count();
        u32::try_from(held).unwrap_or(u32::MAX)
    }
}

impl Directory {
    /// The directory of a server serving with `settings` on the host `node`: reporting every
    /// period from now on, and subscribed to the master's events when the server holds the
    /// directory and the connector names the master's publisher.
    ///
    /// # Errors
    ///
    /// Fails when the timer or the subscription's thread cannot be made.
    pub(crate) fn new(node: String, settings: &::storage::Settings) -> io::Result<Self> {
        let period = settings.server.directory_period();
        let timer = Timer::new()?;
        timer.arm(period)?;
        let leader = settings.server.directory.as_ref().map(ToString::to_string);
        let events = settings
            .connector
            .as_ref()
            .and_then(|connector| connector.events.as_ref());
        let subscription = match (&leader, events) {
            (None, Some(endpoint)) => Some(events::Subscription::start(endpoint.to_string())?),
            _ => None,
        };
        Ok(Self {
            node,
            views: HashMap::new(),
            store: Store::default(),
            timer,
            period,
            leader,
            reporter: None,
            subscription,
            local_stale: true,
        })
    }

    /// Whether this server reports periodically to a remote leader's directory.
    pub(crate) fn has_leader(&self) -> bool {
        self.leader.is_some()
    }

    /// Marks the local node's directory view stale so the next `Request::Hits` refreshes it.
    pub(crate) fn mark_local_stale(&mut self) {
        self.local_stale = true;
    }

    /// Whether the local node's directory view should be refreshed before serving `Request::Hits`.
    pub(crate) fn needs_local_refresh(&self) -> bool {
        self.local_stale
    }

    /// Records this server's own node holdings locally without forwarding to a remote leader.
    pub(crate) fn record_local(&mut self, holdings: Vec<(String, Vec<Holding>)>) {
        self.local_stale = false;
        for (deployment, tiers) in holdings {
            let node = self.node.clone();
            self.record(&deployment, node, None, tiers);
        }
    }

    /// Serve with `settings` from now on: the next report goes to the leader they name, at the
    /// period they state. The subscription stays as the server started it: a change of the
    /// connector's settings starts a new server.
    pub(crate) fn configure(&mut self, settings: &::storage::ServerSettings) {
        self.leader = settings.directory.as_ref().map(ToString::to_string);
        let period = settings.directory_period();
        if period != self.period {
            self.period = period;
            if let Err(error) = self.timer.arm(period) {
                tracing::warn!(%error, "the directory's period is not armed");
            }
        }
    }

    /// The descriptors the server's loop waits on: the period's timer and the subscription's
    /// wake.
    pub(crate) fn descriptors(&self) -> impl Iterator<Item = BorrowedFd<'_>> {
        let wake = self
            .subscription
            .as_ref()
            .map(|subscription| subscription.wake());
        std::iter::once(self.timer.as_fd()).chain(wake)
    }

    /// Whether the period came, armed for the next: the node reports now.
    pub(crate) fn due(&mut self) -> bool {
        if !self.timer.fired() {
            return false;
        }
        if let Err(error) = self.timer.arm(self.period) {
            tracing::warn!(%error, "the directory's period is not armed again");
        }
        true
    }

    /// This node's report of what it holds of each deployment (`holdings`): recorded in this
    /// server's own directory, and sent to the leader's server when this node is not the
    /// leader's, over a connection that proves each deployment's peer secret (`secret_of`); a
    /// deployment whose secret no head stated yet is reported once one does.
    pub(crate) fn report(
        &mut self,
        holdings: Vec<(String, Vec<Holding>)>,
        mut secret_of: impl FnMut(&str) -> Option<storage::protocol::PeerSecret>,
    ) {
        if let Some(leader) = &self.leader {
            // Move `holdings` straight to the background reporter without cloning or building a
            // local hash table on follower nodes; if `Request::Hits` is ever queried locally,
            // `local_stale` triggers an on-demand refresh.
            let reports = holdings
                .into_iter()
                .filter_map(|(deployment, tiers)| {
                    let secret = secret_of(&deployment)?;
                    Some(report::Report {
                        deployment,
                        node: self.node.clone(),
                        tiers,
                        secret,
                    })
                })
                .collect();
            let reporter = match &mut self.reporter {
                Some(reporter) => Some(reporter),
                None => match report::Reporter::start() {
                    Ok(reporter) => Some(self.reporter.insert(reporter)),
                    Err(error) => {
                        tracing::warn!(%error, "the directory's reporter does not start");
                        None
                    }
                },
            };
            if let Some(reporter) = reporter {
                reporter.send(leader.clone(), reports);
            }
            self.local_stale = true;
            return;
        }
        self.local_stale = false;
        for (deployment, tiers) in holdings {
            let node = self.node.clone();
            self.record(&deployment, node, None, tiers);
        }
    }

    /// Records `tiers` as what `node` holds of `deployment`'s pages, reported on the connection
    /// `from` (`None` for this server's own node), replacing what the node reported before.
    pub(crate) fn record(
        &mut self,
        deployment: &str,
        node: String,
        from: Option<ClientId>,
        tiers: Vec<Holding>,
    ) {
        let view = self.views.entry(deployment.to_owned()).or_default();
        view.nodes.insert(node, Node::new(from, tiers));
    }

    /// The connection `client` closed: the nodes it reported are forgotten until they report
    /// again.
    pub(crate) fn gone(&mut self, client: ClientId) {
        for view in self.views.values_mut() {
            view.nodes.retain(|_, node| !node.is_from(client));
        }
    }

    /// The master's events that arrived, applied to what the directory knows of Mooncake Store.
    pub(crate) fn take_events(&mut self) {
        let Some(subscription) = &self.subscription else {
            return;
        };
        for (sequence, events) in subscription.drain() {
            self.store.apply(sequence, &events);
        }
    }

    /// How much of each of `chains` every node of `deployment` holds on each tier, and Mooncake
    /// Store ([`Request::Hits`](::storage::protocol::Request::Hits)), filtering store hits by the
    /// deployment's host-region `shape_groups` when known so cross-TP/dtype objects never collide.
    pub(crate) fn hits(
        &mut self,
        deployment: &str,
        chains: &[Vec<Key>],
        shape_groups: &[Vec<ObjectShape>],
    ) -> Vec<Hits> {
        let view = self.views.get_mut(deployment);
        let store = &self.store;
        if let Some(view) = view {
            chains
                .iter()
                .map(|chain| Hits {
                    nodes: view
                        .nodes
                        .iter_mut()
                        .map(|(name, node)| NodeHits {
                            node: name.clone(),
                            device: node.leading(chain, DEVICE),
                            host: node.leading(chain, HOST),
                        })
                        .collect(),
                    store: store.leading_matching(chain, shape_groups),
                })
                .collect()
        } else {
            chains
                .iter()
                .map(|chain| Hits {
                    nodes: Vec::new(),
                    store: store.leading_matching(chain, shape_groups),
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(byte: u8) -> Key {
        Key([byte; 32])
    }

    fn holding(tier: Medium, keys: &[u8]) -> Holding {
        Holding {
            tier,
            keys: keys.iter().copied().map(key).collect(),
            capacity: 16,
        }
    }

    fn directory() -> Directory {
        Directory::new("leader".into(), &::storage::Settings::default()).unwrap()
    }

    /// A chain's hit on a node is its leading keys the node holds on each tier: a key past a
    /// gap counts for nothing, as a prefix past a missing page is computed.
    #[test]
    fn a_hit_is_the_leading_pages_a_node_holds_on_each_tier() {
        let mut directory = directory();
        directory.record(
            "d",
            "a".into(),
            Some(7),
            vec![
                holding(Medium::Device, &[1, 2]),
                holding(Medium::Host, &[1, 2, 3, 5]),
            ],
        );
        let chain: Vec<Key> = [1, 2, 3, 4, 5].into_iter().map(key).collect();
        let hits = directory.hits("d", &[chain], &[]);
        assert_eq!(
            hits,
            [Hits {
                nodes: vec![NodeHits {
                    node: "a".into(),
                    device: 2,
                    host: 3,
                }],
                store: 0,
            }]
        );
    }

    /// A node's next report replaces what it reported before, and a closed connection forgets
    /// the nodes it reported while the server's own node stays.
    #[test]
    fn a_report_replaces_its_node_and_a_closed_connection_forgets_it() {
        let mut directory = directory();
        directory.record(
            "d",
            "a".into(),
            Some(7),
            vec![holding(Medium::Host, &[1, 2])],
        );
        directory.record("d", "a".into(), Some(7), vec![holding(Medium::Host, &[9])]);
        directory.report(
            vec![("d".into(), vec![holding(Medium::Device, &[1])])],
            |deployment| (deployment == "d").then_some(storage::protocol::PeerSecret([1; 32])),
        );
        let chain = vec![key(1), key(2)];
        let hit = |directory: &mut Directory| {
            directory.hits("d", std::slice::from_ref(&chain), &[])[0]
                .nodes
                .iter()
                .map(|node| (node.node.clone(), node.device, node.host))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            hit(&mut directory),
            [("a".to_owned(), 0, 0), ("leader".to_owned(), 1, 0)]
        );

        directory.gone(7);
        assert_eq!(hit(&mut directory), [("leader".to_owned(), 1, 0)]);
    }

    /// Recorded holdings materialize lazily on the first `hits` query, survive repeated queries
    /// and replacements cleanly, and follower nodes defer local indexing until explicitly
    /// refreshed.
    #[test]
    fn lazy_indexing_and_follower_local_refresh_preserve_exact_hits() {
        let mut leader = directory();
        leader.record(
            "d",
            "peer-1".into(),
            Some(11),
            vec![
                holding(Medium::Device, &[1, 2, 3]),
                holding(Medium::Host, &[1, 2, 3, 4]),
            ],
        );
        let chain: Vec<Key> = [1, 2, 3, 4, 5].into_iter().map(key).collect();
        // First query materializes the hash index; second query reuses it identically.
        for _ in 0..2 {
            let hits = leader.hits("d", std::slice::from_ref(&chain), &[]);
            assert_eq!(
                hits,
                [Hits {
                    nodes: vec![NodeHits {
                        node: "peer-1".into(),
                        device: 3,
                        host: 4,
                    }],
                    store: 0,
                }]
            );
        }
        // Replacing the node's report resets lazy state and yields the updated prefix lengths.
        leader.record(
            "d",
            "peer-1".into(),
            Some(11),
            vec![holding(Medium::Device, &[1])],
        );
        let updated = leader.hits("d", std::slice::from_ref(&chain), &[]);
        assert_eq!(
            updated,
            [Hits {
                nodes: vec![NodeHits {
                    node: "peer-1".into(),
                    device: 1,
                    host: 0,
                }],
                store: 0,
            }]
        );

        // Follower node with a configured leader skips local indexing during periodic `report()`
        // and marks itself stale so on-demand `record_local()` refreshes before `hits()`.
        let mut settings = ::storage::Settings::default();
        settings.server.directory = Some("127.0.0.1:1".parse().unwrap());
        let mut follower = Directory::new("worker-1".into(), &settings).unwrap();
        assert!(follower.has_leader());
        follower.report(
            vec![("d".into(), vec![holding(Medium::Device, &[1, 2])])],
            |_| None,
        );
        assert!(follower.needs_local_refresh());
        follower.record_local(vec![("d".into(), vec![holding(Medium::Device, &[1, 2])])]);
        assert!(!follower.needs_local_refresh());
        let local_hits = follower.hits("d", std::slice::from_ref(&chain), &[]);
        assert_eq!(
            local_hits,
            [Hits {
                nodes: vec![NodeHits {
                    node: "worker-1".into(),
                    device: 2,
                    host: 0,
                }],
                store: 0,
            }]
        );
    }
}
