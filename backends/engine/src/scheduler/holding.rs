//! The requests holding each shared block, by group: counts kept from the machine's tables,
//! reading again only the tables that may have changed, so that what a step reads of them costs
//! nothing per row and block of the requests that did not change.
//!
//! The serving machine's tables are the truth: a group's running request holds the shared
//! block of every `Shared` cell of its table. Counting them by walking every running request's
//! table costs a step of the scheduler the rows times their blocks (a batch of 64 requests on a
//! 125k-token prefix: about 500k cells, some 8 ms), and every step lends `pick` each group's room,
//! which counts the cached blocks no running request holds. So the counts are kept per group,
//! with each request's own contribution, and a request's table is read again only when it may
//! have changed: when the machine gave an output that names it or took an input that names it
//! ([`Holding::touch`]), when it started or stopped running, or moved to another group. An input
//! that may change any table without naming its request (a change of declarations, a lost
//! batch, a migration's or a load's end) reads every table again ([`Holding::touch_all`]).

use std::collections::{HashMap, HashSet};

use evoserve_core::contexts::{Cell, RequestState};
use evoserve_core::serving::Serving;

use super::RequestId;

/// A shared block's identity in the counts: its key's digest.
type Digest = [u8; 32];

/// The running requests holding each shared block, per group, with what each request adds.
#[derive(Default)]
pub(super) struct Holding {
    /// Per counted request: its group and the digests of its table's `Shared` cells, as last
    /// read.
    requests: HashMap<RequestId, (usize, Vec<Digest>)>,
    /// Per group: the running requests holding each block.
    counts: Vec<HashMap<Digest, u32>>,
    /// The requests whose tables may have changed since they were last read.
    touched: HashSet<RequestId>,
    /// Whether any table may have changed without its request being named.
    all: bool,
}

impl Holding {
    /// Request `id`'s table may have changed.
    pub(super) fn touch(&mut self, id: RequestId) {
        self.touched.insert(id);
    }

    /// Any table may have changed.
    pub(super) fn touch_all(&mut self) {
        self.all = true;
    }

    /// Brings the counts to the machine's tables: each running request is counted in its
    /// group with its table's shared cells, read again when it was touched, is new, or moved;
    /// a request that no longer runs is counted nowhere.
    pub(super) fn settle(&mut self, serving: &Serving) {
        let tables = serving.contexts().requests();
        let mut running: HashSet<RequestId> = HashSet::new();
        for (id, slot) in serving.held() {
            let Some(table) = tables.get(slot) else {
                continue;
            };
            if table.state != RequestState::Running {
                continue;
            }
            let id = RequestId(id);
            running.insert(id);
            let fresh = match self.requests.get(&id) {
                Some((group, _)) => *group != table.group || self.all || self.touched.contains(&id),
                None => true,
            };
            if !fresh {
                continue;
            }
            let digests: Vec<Digest> = table
                .tab
                .iter()
                .flatten()
                .filter_map(|cell| match cell {
                    Cell::Shared(key) => Some(key.0),
                    _ => None,
                })
                .collect();
            if let Some((group, before)) = self.requests.remove(&id) {
                Self::count(&mut self.counts, group, &before, false);
            }
            Self::count(&mut self.counts, table.group, &digests, true);
            self.requests.insert(id, (table.group, digests));
        }
        let counts = &mut self.counts;
        self.requests.retain(|id, (group, digests)| {
            let keep = running.contains(id);
            if !keep {
                Self::count(counts, *group, digests, false);
            }
            keep
        });
        self.touched.clear();
        self.all = false;
    }

    /// The running requests of group `index` that hold each block, as last settled.
    pub(super) fn counts(&self, index: usize) -> Option<&HashMap<Digest, u32>> {
        self.counts.get(index)
    }

    /// Adds (`up`) or takes away `digests` from group `group`'s counts.
    fn count(counts: &mut Vec<HashMap<Digest, u32>>, group: usize, digests: &[Digest], up: bool) {
        if counts.len() <= group {
            counts.resize_with(group + 1, HashMap::new);
        }
        let map = &mut counts[group];
        for digest in digests {
            if up {
                *map.entry(*digest).or_default() += 1;
            } else if let Some(count) = map.get_mut(digest) {
                *count -= 1;
                if *count == 0 {
                    map.remove(digest);
                }
            }
        }
    }
}
