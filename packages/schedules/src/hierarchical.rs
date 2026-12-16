//! Hierarchical scheduling: a schedule whose children are schedules (Goyal, Guo and Vin, "A
//! Hierarchical CPU Scheduler for Multimedia Operating Systems", OSDI 1996). It decides nothing
//! about a request itself: it divides each decision it is lent between the schedules mounted at
//! its child paths and answers with the union of their picks.
//!
//! A decision is divided into parts, one per child. Each part is the child's candidates (the
//! requests of its class and the groups it owns, split from the decision's with
//! `Candidates::partition`) and its share of the budget (split with `Budget::split_off`); the part
//! is lent on to the schedule mounted at the child's path (`hlse::interface::mounted`). Every
//! candidate is in at most one part, so two children never pick the same request or group, and
//! the parts' budgets never add up to more than the whole.
//!
//! Two divisions are offered:
//!
//! - **By role** ([`Division::Role`]): prompts compute on prefill groups and the tokens after
//!   them on decode groups, each role scheduled by a child of its own. Of two groups or more,
//!   `prefill_share` of the groups (clamped to `[1, groups - 1]`) prefill and the others decode; a request that has generated no
//!   token is the prefill child's, a waiting continuation (which arrives with the tokens it
//!   generated) the decode child's, and a running request the child of the group that holds it.
//!   A request that generated its first token on a prefill group migrates to the decode child's
//!   batch of the fewest requests with one token, and the base moves its contexts there. As
//!   `disaggregation` and `pd_schedule` do, it relies on the leader's routing decision for
//!   migration, whose groups are the replicas, and on a step of one group per scheduler, where no
//!   running request changes group.
//! - **By tenant** ([`Division::Tenant`]): the requests of each tenant, named by the isolation key
//!   of their cache (the request's `isolation_key`, which a client's `cache_salt` sets), are
//!   decided by the child of that tenant, and every other request by the child of the rest. Of as
//!   many groups as children or more, group `i` is child `i mod children`'s.
//!
//! A decision of fewer groups than children (one group per scheduler at a step) is divided in
//! time instead: the step's groups go to one child, in turn from step to step among the children
//! that have requests of the step, with the requests of its class; the others' requests wait for
//! their turn, a step later.
//!
//! In a shortage, the child that owns the short group (in a time division, the one whose turn the
//! last step was) is lent every candidate. A waiting request is rejected by the child of its class.
//! A child mounted nowhere, or whose call fails, answers nothing.
//!
//! Its soft state (whose turn it is) and its children's are checkpointed to the schedule that
//! replaces it (`Schedule::save`, `Schedule::restore`).

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;

use hlse::decision::{Candidates, Pick};
use hlse::interface;
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{Batch, Block, Budget, Group, Schedule, Shortage, Victim};

use crate::checkpoint::{self, checkpoint_state};
use crate::roles::{self, Role, RoleOrder, RoleSplit};

/// The child path of the prefill groups' schedule in [`Division::role`].
pub const PREFILL: &str = "schedule/prefill";

/// The child path of the decode groups' schedule in [`Division::role`].
pub const DECODE: &str = "schedule/decode";

/// The extra field of a request that names its tenant: the isolation key of its cache.
pub const ISOLATION_KEY: &str = "isolation_key";

/// Magic tag for [`Hierarchical`] soft-state checkpoint snapshots; wire version is derived
/// automatically from [`HierarchicalCheckpoint`]'s structural [`checkpoint::Schema::FINGERPRINT`].
const CHECKPOINT_MAGIC: [u8; 4] = *b"HIER";

/// How a decision is divided between the children.
#[derive(Clone, Debug)]
pub enum Division {
    /// Prompts on prefill groups, decided by the schedule mounted at `prefill`, and the tokens
    /// after them on decode groups, decided by the one mounted at `decode`. `prefill_share`
    /// controls the fraction of groups assigned to prefill when `groups >= 2`, clamped to
    /// `[1, groups - 1]`.
    Role {
        prefill: String,
        decode: String,
        prefill_share: f64,
    },
    /// The requests of each tenant (an isolation key, in decimal) decided by the schedule mounted
    /// at its path, every other request by the one mounted at `others`.
    Tenant {
        tenants: Vec<(String, String)>,
        others: String,
    },
}

impl Division {
    /// By role, the children at [`PREFILL`] and [`DECODE`], with explicit finite `prefill_share`
    /// (`[0.0, 1.0]`).
    ///
    /// # Panics
    ///
    /// Panics if `prefill_share` is non-finite or outside `[0.0, 1.0]`.
    pub fn role(prefill_share: f64) -> Self {
        roles::assert_share("Division::role prefill_share", prefill_share);
        Self::Role {
            prefill: PREFILL.to_owned(),
            decode: DECODE.to_owned(),
            prefill_share,
        }
    }

    /// The child paths, in the order of their parts.
    fn paths(&self) -> Vec<&str> {
        match self {
            Self::Role {
                prefill, decode, ..
            } => vec![prefill, decode],
            Self::Tenant { tenants, others } => tenants
                .iter()
                .map(|(_, path)| path.as_str())
                .chain([others.as_str()])
                .collect(),
        }
    }
}

/// Which part a candidate belongs to in one decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// The child of this index.
    Part(usize),
    /// A running request migrating from a prefill group to the decode child's groups.
    Migrate,
    /// No part of this decision: it waits for its child's turn.
    Waits,
}

/// A schedule of schedules.
#[derive(Debug)]
pub struct Hierarchical {
    division: Division,
    /// Static placement order of prefill vs. decode groups under [`Division::Role`].
    order: RoleOrder,
    /// The child a decision of fewer groups than children goes to next. Soft state.
    turn: usize,
    /// Round-robin tie-breaking cursor across equally loaded decode groups receiving migrations.
    migrate_turn: usize,
    /// The child the last such decision went to, which a shortage of its group is lent to.
    last: usize,
    /// How many groups the last step lent, which a shortage names one of.
    groups: usize,
}

checkpoint_state! {
    /// The soft state the schedule saves: its turns and each child's own, by path.
    struct HierarchicalCheckpoint {
        turn: u64,
        migrate_turn: u64,
        children: Vec<(String, Vec<u8>)>,
    }
}

impl Hierarchical {
    /// The schedule of `division`.
    ///
    /// # Panics
    ///
    /// Panics if `division` is [`Division::Role`] with a non-finite or out-of-range
    /// `prefill_share` (`[0.0, 1.0]`).
    pub fn new(division: Division) -> Self {
        if let Division::Role { prefill_share, .. } = &division {
            roles::assert_share("Division::Role prefill_share", *prefill_share);
        }
        Self {
            division,
            order: RoleOrder::PrefillFirst,
            turn: 0,
            migrate_turn: 0,
            last: 0,
            groups: 0,
        }
    }

    /// Configures whether prefill groups occupy the leading or trailing slice under
    /// [`Division::Role`] (no-op for [`Division::Tenant`]).
    pub fn with_order(mut self, order: RoleOrder) -> Self {
        self.order = order;
        self
    }

    /// How many children divide a decision.
    fn children(&self) -> usize {
        self.division.paths().len()
    }

    /// Whether a decision of `groups` groups is divided in time: fewer groups than children.
    fn in_time(&self, groups: usize) -> bool {
        groups < self.children()
    }

    /// The child that owns group `group` of `groups`, when the decision is divided in space.
    fn owner(&self, group: usize, groups: usize) -> usize {
        match self.division {
            Division::Role { prefill_share, .. } => RoleSplit::from_share(groups, prefill_share)
                .with_order(self.order)
                .owner(group)
                .part(),
            Division::Tenant { .. } => group % self.children(),
        }
    }

    /// The part of `request`'s class, for its kind of request alone: its role or its tenant.
    fn kind(&self, request: &Request) -> usize {
        match &self.division {
            Division::Role { .. } => Role::of(request).part(),
            Division::Tenant { tenants, .. } => {
                let key = request.extra(ISOLATION_KEY);
                tenants
                    .iter()
                    .position(|(tenant, _)| key.as_deref() == Some(tenant.as_str()))
                    .unwrap_or(tenants.len())
            }
        }
    }

    /// The class of `request` in a decision over `lent_groups` (within a `total_groups`-wide
    /// group-ID space) whose time division, if any, goes to `turn`.
    fn class(
        &self,
        request: &Request,
        lent_groups: &[usize],
        total_groups: usize,
        turn: Option<usize>,
    ) -> Class {
        let kind = self.kind(request);
        if let Some(held) = request.group()
            && !lent_groups.contains(&held)
        {
            // A running request whose home group is currently busy (absent from the lent groups)
            // cannot run on another group in this step.
            return Class::Waits;
        }
        if let Some(turn) = turn {
            return match kind == turn {
                true => Class::Part(turn),
                false => Class::Waits,
            };
        }
        match request.group() {
            // A running request is the child's of the group that holds it; one that generated its
            // first token on a prefill group migrates to decode.
            Some(held) if held < total_groups => match self.division {
                Division::Role { prefill_share, .. } => {
                    let roles =
                        RoleSplit::from_share(total_groups, prefill_share).with_order(self.order);
                    if roles.migrates(held, Role::of(request)) {
                        Class::Migrate
                    } else {
                        Class::Part(roles.owner(held).part())
                    }
                }
                Division::Tenant { .. } => Class::Part(self.owner(held, total_groups)),
            },
            Some(_) => Class::Waits,
            None => Class::Part(kind),
        }
    }

    /// The child a decision of fewer groups than children goes to: the next in turn of those
    /// with requests of the decision, `None` when none has any.
    fn next_turn(&mut self, kinds: &[usize]) -> Option<usize> {
        let children = self.children();
        let turn = (0..children)
            .map(|offset| (self.turn + offset) % children)
            .find(|child| kinds.contains(child))?;
        self.turn = turn + 1;
        self.last = turn;
        Some(turn)
    }
}

/// `candidates` divided into `parts` parts by `class`, which names each candidate's part, if any;
/// a candidate of no part is in none.
fn divide<'s, T>(
    candidates: Candidates<'s, T>,
    parts: usize,
    mut class: impl FnMut(&T) -> Option<usize>,
) -> Vec<Candidates<'s, T>> {
    let mut divided = Vec::with_capacity(parts);
    let mut rest = candidates;
    for part in 0..parts {
        let (mine, others) = rest.partition(|view| class(view) == Some(part));
        divided.push(mine);
        rest = others;
    }
    divided
}

/// `budget` divided into one part per weight, each in proportion to its weight; the last takes
/// what the others leave.
fn shares(budget: Budget, weights: &[usize]) -> Vec<Budget> {
    let total = weights.iter().sum::<usize>().max(1) as u64;
    let (tokens, requests) = (u64::from(budget.tokens), u64::from(budget.requests));
    let mut divided = Vec::with_capacity(weights.len());
    let mut rest = budget;
    for (index, &weight) in weights.iter().enumerate() {
        if index + 1 == weights.len() {
            divided.push(rest);
            break;
        }
        let share = |of: u64| u32::try_from(of * weight as u64 / total).unwrap_or(u32::MAX);
        let mut part = rest;
        rest = part.split_off(share(tokens), share(requests));
        divided.push(part);
    }
    divided
}

impl Hierarchical {
    fn pick_with<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
        mut dispatch: impl FnMut(
            &str,
            Candidates<'s, Request>,
            Candidates<'s, Group>,
            Budget,
        ) -> Vec<Batch<'s>>,
    ) -> Vec<Batch<'s>> {
        let paths: Vec<String> = self
            .division
            .paths()
            .into_iter()
            .map(str::to_owned)
            .collect();
        let children = paths.len();
        let count = groups.len();
        let lent_groups: Vec<usize> = groups.iter().map(Group::id).collect();
        // Keep the deployment's total group count monotonic across partial lent subsets (when one
        // or more groups, including the highest-numbered group, are currently busy) so spatial
        // role ownership never shifts or degenerates into time division.
        let max_id = lent_groups
            .iter()
            .copied()
            .chain(requests.iter().filter_map(Request::group))
            .max();
        let total_groups = self.groups.max(max_id.map_or(0, |id| id + 1)).max(count);
        self.groups = total_groups;

        // Each request's class, read once: a view's fields cross the module boundary.
        let mut turn = None;
        if self.in_time(total_groups) {
            let kinds: Vec<usize> = requests
                .iter()
                .filter(|request| {
                    request
                        .group()
                        .is_none_or(|held| lent_groups.contains(&held))
                })
                .map(|request| self.kind(request))
                .collect();
            turn = self.next_turn(&kinds);
            if turn.is_none() {
                return Vec::new();
            }
        }
        let classes: HashMap<u64, Class> = requests
            .iter()
            .map(|request| {
                (
                    request.id().0,
                    self.class(request, &lent_groups, total_groups, turn),
                )
            })
            .collect();
        let class_of = |request: &Request| classes.get(&request.id().0).copied();

        // Migrating requests are the schedule's own part, one token each, out of the budget
        // before the children's shares.
        let mut requests = divide(requests, children + 1, |request| match class_of(request) {
            Some(Class::Part(part)) => Some(part),
            Some(Class::Migrate) => Some(children),
            _ => None,
        });
        let migrating = requests.pop().map(Candidates::split).unwrap_or_default();
        let mut reserved = budget;
        let budget = reserved.split_off(
            u32::try_from(migrating.len()).unwrap_or(u32::MAX),
            u32::try_from(migrating.len()).unwrap_or(u32::MAX),
        );

        // Every group goes to the child whose turn it is, or to its owner.
        let groups = divide(groups, children, |group| match turn {
            Some(turn) => Some(turn),
            None => Some(self.owner(group.id(), total_groups)),
        });
        let weights: Vec<usize> = groups.iter().map(Candidates::len).collect();
        let budgets = shares(budget, &weights);

        let decode_part = Role::Decode.part();
        let mut idle_decode_batches: Vec<(usize, u32, Batch<'s>)> = Vec::new();
        let mut answer: Vec<Vec<Batch<'s>>> = Vec::with_capacity(children);
        for (part, (((path, requests), groups), budget)) in paths
            .iter()
            .zip(requests)
            .zip(groups)
            .zip(budgets)
            .enumerate()
        {
            if groups.is_empty() {
                answer.push(Vec::new());
                continue;
            }
            // When migrating requests target the decode pool, preserve idle decode groups as empty
            // candidate batches instead of letting `dispatch` consume and drop them when the decode
            // child has no requests, no remaining budget, or idle groups alongside active ones.
            if part == decode_part && !migrating.is_empty() {
                let budget_empty = budget.tokens == 0 || budget.requests == 0;
                let has_waiting = requests.iter().any(|request| request.group().is_none());
                if requests.is_empty() || budget_empty {
                    for (pick, group) in groups.split() {
                        idle_decode_batches.push((group.load(), group.free(), Batch::new(pick)));
                    }
                    answer.push(Vec::new());
                    continue;
                }
                if !has_waiting {
                    let active_ids: HashSet<usize> =
                        requests.iter().filter_map(Request::group).collect();
                    let (active_groups, idle_groups) =
                        groups.partition(|group| active_ids.contains(&group.id()));
                    for (pick, group) in idle_groups.split() {
                        idle_decode_batches.push((group.load(), group.free(), Batch::new(pick)));
                    }
                    if active_groups.is_empty() {
                        answer.push(Vec::new());
                    } else {
                        answer.push(dispatch(path, requests, active_groups, budget));
                    }
                    continue;
                }
            }
            answer.push(dispatch(path, requests, groups, budget));
        }

        // Migrating requests join the least-loaded decode batch (preferring idle decode groups,
        // then roomier free space, then round-robin `migrate_turn`), within the reserved budget.
        if let Some(decode) = answer.get_mut(decode_part) {
            let mut candidates: Vec<(usize, u32, Batch<'s>)> =
                Vec::with_capacity(decode.len() + idle_decode_batches.len());
            for batch in decode.drain(..) {
                let load = batch.work.len();
                candidates.push((load, 0, batch));
            }
            candidates.extend(idle_decode_batches);

            let total = candidates.len();
            let mut left = reserved.tokens.min(reserved.requests);
            for (pick, _) in migrating {
                if left == 0 || total == 0 {
                    break;
                }
                let Some(chosen) = (0..total).min_by_key(|&idx| {
                    let (load, free, _) = &candidates[idx];
                    (
                        *load,
                        Reverse(*free),
                        roles::tie_order(total, self.migrate_turn, idx),
                    )
                }) else {
                    break;
                };
                left -= 1;
                candidates[chosen].0 += 1;
                candidates[chosen].2.push(pick, NonZeroU32::MIN);
                self.migrate_turn = chosen + 1;
            }
            decode.extend(
                candidates
                    .into_iter()
                    .map(|(_, _, batch)| batch)
                    .filter(|batch| !batch.work.is_empty()),
            );
        }

        answer.into_iter().flatten().collect()
    }
}

impl Schedule for Hierarchical {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        self.pick_with(
            requests,
            groups,
            budget,
            |path, requests, groups, budget| {
                interface::mounted::<dyn Schedule, _>(path, |child| {
                    child.pick(requests, groups, budget)
                })
                .unwrap_or_default()
            },
        )
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        let child = match self.in_time(self.groups) {
            true => self.last,
            false => self.owner(shortage.group(), self.groups),
        };
        let Some(path) = self
            .division
            .paths()
            .get(child)
            .map(|path| (*path).to_owned())
        else {
            return Vec::new();
        };
        interface::mounted::<dyn Schedule, _>(&path, |child| {
            child.preempt(requests, blocks, shortage)
        })
        .unwrap_or_default()
    }

    fn reject<'s>(&mut self, requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        let paths: Vec<String> = self
            .division
            .paths()
            .into_iter()
            .map(str::to_owned)
            .collect();
        let kinds: HashMap<u64, usize> = requests
            .iter()
            .map(|request| (request.id().0, self.kind(request)))
            .collect();
        let parts = divide(requests, paths.len(), |request| {
            kinds.get(&request.id().0).copied()
        });

        let mut rejected = Vec::new();
        for (path, requests) in paths.iter().zip(parts) {
            if requests.is_empty() {
                continue;
            }
            let picks = interface::mounted::<dyn Schedule, _>(path, |child| child.reject(requests));
            rejected.extend(picks.unwrap_or_default());
        }
        rejected
    }
}

impl hlse::Checkpointable for Hierarchical {
    fn save(&mut self) -> Vec<u8> {
        let children = self
            .division
            .paths()
            .into_iter()
            .map(|path| {
                let saved = interface::mounted::<dyn Schedule, _>(path, |child| child.save());
                (path.to_owned(), saved.unwrap_or_default())
            })
            .collect();
        let state = HierarchicalCheckpoint {
            turn: self.turn as u64,
            migrate_turn: self.migrate_turn as u64,
            children,
        };
        checkpoint::encode(CHECKPOINT_MAGIC, &state)
    }

    fn restore(&mut self, state: Vec<u8>) {
        let Some(state) = checkpoint::decode::<HierarchicalCheckpoint>(CHECKPOINT_MAGIC, &state)
        else {
            return;
        };
        let (Ok(turn), Ok(migrate_turn)) = (
            usize::try_from(state.turn),
            usize::try_from(state.migrate_turn),
        ) else {
            return;
        };
        self.turn = turn;
        self.migrate_turn = migrate_turn;
        for (path, saved) in state.children {
            if self.division.paths().contains(&path.as_str()) {
                let _ = interface::mounted::<dyn Schedule, _>(&path, |child| child.restore(saved));
            }
        }
    }
}

/// Registers `Hierarchical` of `division` at `"schedule"`.
pub fn register(division: Division) {
    register_with_order(division, RoleOrder::PrefillFirst);
}

/// Registers `Hierarchical` of `division` with explicit [`RoleOrder`] at `"schedule"`.
pub fn register_with_order(division: Division, order: RoleOrder) {
    register::policy::schedule(Hierarchical::new(division).with_order(order));
}

/// Registers `schedule` at the child path `path`, where a [`Hierarchical`] mounted above it lends
/// it the decisions of its part.
pub fn register_child(path: &str, schedule: impl Schedule + 'static) {
    register::policy::schedule_at(path, schedule);
}

#[cfg(test)]
mod tests {
    use hlse::decision::Brand;
    use hlse::request::RequestId;

    use super::*;

    fn budget(tokens: u32, requests: u32) -> Budget {
        Budget {
            tokens,
            requests,
            buckets: Vec::new(),
        }
    }

    #[test]
    fn shares_follow_the_weights_and_add_up_to_the_whole() {
        let divided = shares(budget(1000, 9), &[1, 2]);
        let amounts: Vec<(u32, u32)> = divided.iter().map(|b| (b.tokens, b.requests)).collect();
        assert_eq!(amounts, [(333, 3), (667, 6)]);
    }

    #[test]
    fn a_division_puts_each_candidate_in_at_most_one_part() {
        let parts: Vec<Vec<u64>> = Brand::new(|brand| {
            let views = (0..6)
                .map(|id| Request::new(RequestId(id), None))
                .collect::<Vec<_>>();
            let divided = divide(brand.candidates(views), 2, |request| {
                match request.id().0 % 3 {
                    2 => None,
                    part => Some(part as usize),
                }
            });
            divided
                .into_iter()
                .map(|part| part.iter().map(|request| request.id().0).collect())
                .collect()
        });
        assert_eq!(parts, [vec![0, 3], vec![1, 4]]);
    }

    #[test]
    fn groups_are_owned_by_role_or_in_turn_by_tenant() {
        let role = Hierarchical::new(Division::role(0.5));
        let owners: Vec<usize> = (0..4).map(|group| role.owner(group, 4)).collect();
        assert_eq!(owners, [0, 0, 1, 1]);
        assert!(role.in_time(1));
        assert!(!role.in_time(2));

        let skewed = Hierarchical::new(Division::role(0.25));
        let skewed_owners: Vec<usize> = (0..4).map(|group| skewed.owner(group, 4)).collect();
        assert_eq!(skewed_owners, [0, 1, 1, 1]);

        let tenants = Hierarchical::new(Division::Tenant {
            tenants: vec![("7".to_owned(), "schedule/a".to_owned())],
            others: "schedule/others".to_owned(),
        });
        let owners: Vec<usize> = (0..3).map(|group| tenants.owner(group, 3)).collect();
        assert_eq!(owners, [0, 1, 0]);
    }

    #[test]
    fn a_step_of_one_group_goes_to_the_children_with_requests_in_turn() {
        let mut role = Hierarchical::new(Division::role(0.5));
        assert_eq!(role.next_turn(&[0, 1]), Some(0));
        assert_eq!(role.next_turn(&[0, 1]), Some(1));
        assert_eq!(role.next_turn(&[0]), Some(0));
        assert_eq!(role.next_turn(&[1]), Some(1));
        assert_eq!(role.next_turn(&[]), None);
    }

    #[test]
    fn zero_groups_and_boundary_shares_are_well_defined() {
        let zero = Hierarchical::new(Division::role(0.0));
        assert!(zero.in_time(0));
        assert_eq!(zero.owner(0, 0), 0);
        assert_eq!(zero.owner(0, 1), 0);
        let owners: Vec<usize> = (0..4).map(|group| zero.owner(group, 4)).collect();
        assert_eq!(owners, [0, 1, 1, 1]);

        let full = Hierarchical::new(Division::role(1.0));
        let owners: Vec<usize> = (0..4).map(|group| full.owner(group, 4)).collect();
        assert_eq!(owners, [0, 0, 0, 1]);
    }

    #[test]
    fn partial_lent_groups_keep_real_group_ids_and_park_busy_group_requests() {
        let mut base = hlse_testing::Base::default();
        base.record(
            10,
            hlse_testing::Record {
                pending: 1,
                generated: 1,
                group: Some(0),
                ..hlse_testing::Record::default()
            },
        );
        base.record(
            11,
            hlse_testing::Record {
                pending: 1,
                generated: 1,
                group: Some(3),
                ..hlse_testing::Record::default()
            },
        );
        base.run(|| {
            let role = Hierarchical::new(Division::role(0.5));
            // 4-group deployment where Group 0 is busy: lent groups carry real IDs [1, 2, 3].
            let lent = [1, 2, 3];
            let total = 4;
            // Request homed on busy Group 0 must wait rather than route to a child or migrate.
            let busy_req = Request::new(RequestId(10), Some(0));
            assert_eq!(role.class(&busy_req, &lent, total, None), Class::Waits);
            // Request homed on lent Group 3 (`id == 3 >= lent.len()`) must route to Decode
            // (part 1), not stall in `Class::Waits`.
            let decode_req = Request::new(RequestId(11), Some(3));
            assert_eq!(role.class(&decode_req, &lent, total, None), Class::Part(1));
            // Even in time-division mode (`turn = Some(0)`), a running request on an absent group
            // must stay in `Class::Waits`.
            assert_eq!(role.class(&busy_req, &[1], 2, Some(0)), Class::Waits);
        });
    }

    #[test]
    fn partial_lent_groups_preserve_spatial_roles_and_never_flip_to_time_division() {
        let mut base = hlse_testing::Base::default();
        // Waiting prefill arrival (`generated == 0, group == None`).
        base.record(
            1,
            hlse_testing::Record {
                pending: 8,
                generated: 0,
                group: None,
                ..hlse_testing::Record::default()
            },
        );
        // Prefill-finished request still sitting on Group 0 (`generated == 1`, wants Decode).
        base.record(
            2,
            hlse_testing::Record {
                pending: 1,
                generated: 1,
                group: Some(0),
                ..hlse_testing::Record::default()
            },
        );
        // Running decode request on Group 1.
        base.record(
            3,
            hlse_testing::Record {
                pending: 1,
                generated: 1,
                group: Some(1),
                ..hlse_testing::Record::default()
            },
        );
        // Running decode request on Group 2 (for 3-group test).
        base.record(
            4,
            hlse_testing::Record {
                pending: 1,
                generated: 1,
                group: Some(2),
                ..hlse_testing::Record::default()
            },
        );
        // Running decode request on Group 3 (for 4-group test).
        base.record(
            5,
            hlse_testing::Record {
                pending: 1,
                generated: 1,
                group: Some(3),
                ..hlse_testing::Record::default()
            },
        );

        let run_step = |role: &mut Hierarchical,
                        req_views: Vec<Request>,
                        group_ids: &[usize]|
         -> Vec<(String, Vec<usize>, Vec<u64>)> {
            Brand::new(|brand| {
                let reqs = brand.candidates(req_views);
                let groups = brand.candidates(
                    group_ids
                        .iter()
                        .map(|&id| Group::new(id, 64, Vec::new()))
                        .collect(),
                );
                let mut dispatched: Vec<(String, Vec<usize>, Vec<u64>)> = Vec::new();
                let _ = role.pick_with(reqs, groups, budget(64, 8), |path, c_reqs, c_groups, _| {
                    dispatched.push((
                        path.to_owned(),
                        c_groups.iter().map(Group::id).collect(),
                        c_reqs.iter().map(|r| r.id().0).collect(),
                    ));
                    Vec::new()
                });
                dispatched
            })
        };

        base.run(|| {
            // 1. 2-group spatial PD (`0 = Prefill`, `1 = Decode`):
            let mut pd2 = Hierarchical::new(Division::role(0.5));
            let initial = run_step(
                &mut pd2,
                vec![
                    Request::new(RequestId(1), None),
                    Request::new(RequestId(3), Some(1)),
                ],
                &[0, 1],
            );
            assert_eq!(pd2.groups, 2);
            assert_eq!(
                initial,
                vec![
                    (PREFILL.to_owned(), vec![0], vec![1]),
                    (DECODE.to_owned(), vec![1], vec![3]),
                ]
            );

            // Group 0 busy, only Decode Group 1 lent (`count = 1 < children = 2`): must stay
            // spatial so Decode Group 1 is NEVER handed to Prefill for waiting request 1.
            let only_decode = run_step(
                &mut pd2,
                vec![
                    Request::new(RequestId(1), None),
                    Request::new(RequestId(2), Some(0)),
                    Request::new(RequestId(3), Some(1)),
                ],
                &[1],
            );
            assert_eq!(pd2.groups, 2);
            assert_eq!(only_decode, vec![(DECODE.to_owned(), vec![1], vec![3])]);

            // Group 1 busy, only Prefill Group 0 lent (`count = 1`): must NOT shrink `self.groups`
            // to 1 or hand Prefill Group 0 to Decode; request 2 (`generated = 1` on Group 0) is
            // `Class::Migrate` (waits for Decode) rather than decoded on Group 0.
            let only_prefill = run_step(
                &mut pd2,
                vec![
                    Request::new(RequestId(1), None),
                    Request::new(RequestId(2), Some(0)),
                    Request::new(RequestId(3), Some(1)),
                ],
                &[0],
            );
            assert_eq!(pd2.groups, 2);
            assert_eq!(only_prefill, vec![(PREFILL.to_owned(), vec![0], vec![1])]);

            // Cold-start 2-group PD where Group 1 is already busy with request 3 on the very first
            // `pick` (`self.groups == 0`, `lent = [0]`): `request.group() == Some(1)` keeps
            // `total_groups == 2` spatial immediately.
            let mut pd2_cold = Hierarchical::new(Division::role(0.5));
            let cold = run_step(
                &mut pd2_cold,
                vec![
                    Request::new(RequestId(1), None),
                    Request::new(RequestId(3), Some(1)),
                ],
                &[0],
            );
            assert_eq!(pd2_cold.groups, 2);
            assert_eq!(cold, vec![(PREFILL.to_owned(), vec![0], vec![1])]);

            // 2. 3-group PD (`0.5`: `[0, 1] = Prefill`, `[2] = Decode`) when highest Group 2 is
            // busy: `self.groups` stays 3 so Group 1 does NOT flip from Prefill to Decode.
            let mut pd3 = Hierarchical::new(Division::role(0.5));
            let _ = run_step(&mut pd3, vec![Request::new(RequestId(1), None)], &[0, 1, 2]);
            assert_eq!(pd3.groups, 3);
            let pd3_busy_top = run_step(
                &mut pd3,
                vec![
                    Request::new(RequestId(1), None),
                    Request::new(RequestId(4), Some(2)),
                ],
                &[0, 1],
            );
            assert_eq!(pd3.groups, 3);
            assert_eq!(
                pd3_busy_top,
                vec![(PREFILL.to_owned(), vec![0, 1], vec![1])]
            );
            assert_eq!(pd3.owner(1, pd3.groups), Role::Prefill.part());

            // 3. 4-group PD (`0.75`: `[0, 1, 2] = Prefill`, `[3] = Decode`) when highest Group 3
            // is busy: `self.groups` stays 4 so Group 2 does NOT flip to Decode.
            let mut pd4 = Hierarchical::new(Division::role(0.75));
            let _ = run_step(
                &mut pd4,
                vec![Request::new(RequestId(1), None)],
                &[0, 1, 2, 3],
            );
            assert_eq!(pd4.groups, 4);
            let pd4_busy_top = run_step(
                &mut pd4,
                vec![
                    Request::new(RequestId(1), None),
                    Request::new(RequestId(5), Some(3)),
                ],
                &[0, 1, 2],
            );
            assert_eq!(pd4.groups, 4);
            assert_eq!(
                pd4_busy_top,
                vec![(PREFILL.to_owned(), vec![0, 1, 2], vec![1])]
            );
            assert_eq!(pd4.owner(2, pd4.groups), Role::Prefill.part());
        });
    }

    #[test]
    #[should_panic(expected = "prefill_share")]
    fn division_role_rejects_nan() {
        let _ = Division::role(f64::NAN);
    }

    #[test]
    #[should_panic(expected = "prefill_share")]
    fn division_role_rejects_infinity() {
        let _ = Division::role(f64::INFINITY);
    }

    #[test]
    #[should_panic(expected = "prefill_share")]
    fn division_role_rejects_negative() {
        let _ = Division::role(-0.25);
    }

    #[test]
    #[should_panic(expected = "prefill_share")]
    fn hierarchical_new_rejects_out_of_range_struct_variant() {
        let _ = Hierarchical::new(Division::Role {
            prefill: PREFILL.to_owned(),
            decode: DECODE.to_owned(),
            prefill_share: 1.25,
        });
    }

    /// Regression for the P0 `Hierarchical(Division::Role)` idle-decode-pool deadlock:
    /// 1. When the decode pool is completely idle (0 decode requests) and the first prefilled
    ///    requests produce their first token (`Class::Migrate`), `pick_with` must place them on
    ///    the idle decode groups directly instead of dropping them when `dispatch` returns empty.
    /// 2. Under `Router::route`-style 1-request budget (`budget.requests == 1`) where `reserved`
    ///    consumes the sole request slot, migrating requests still land on idle decode groups and
    ///    rotate evenly across all 4 GPUs of Unit 1 (`4..8`).
    /// 3. Under `RoleOrder::DecodeFirst`, Unit 1 decodes migrate cleanly onto idle Unit 0 (`0..4`).
    #[test]
    fn role_division_migrates_into_idle_decode_pool_without_deadlock_and_supports_decode_first() {
        let mut base = hlse_testing::Base::default();
        for id in 1..=4u64 {
            base.record(
                id,
                hlse_testing::Record {
                    pending: 1,
                    generated: 1,
                    group: Some((id - 1) as usize),
                    ..hlse_testing::Record::default()
                },
            );
        }
        // Request 10 is already decoding on decode group 4 (used in subtest 3).
        base.record(
            10,
            hlse_testing::Record {
                pending: 1,
                generated: 5,
                group: Some(4),
                ..hlse_testing::Record::default()
            },
        );

        base.run(|| {
            // 1. Idle decode pool (`4..8` have 0 requests): all 4 migrating requests off Unit 0
            //    (`0..4`) must land evenly on `4, 5, 6, 7` even when child dispatch returns empty.
            let mut p0_d1 = Hierarchical::new(Division::role(0.5));
            let batches = Brand::new(|brand| {
                let reqs = brand.candidates(
                    (1..=4u64)
                        .map(|id| Request::new(RequestId(id), Some((id - 1) as usize)))
                        .collect(),
                );
                let groups = brand.candidates(
                    (0..8usize)
                        .map(|id| Group::new(id, 4096, Vec::new()))
                        .collect(),
                );
                p0_d1
                    .pick_with(reqs, groups, budget(64, 8), |_, _, _, _| Vec::new())
                    .into_iter()
                    .map(|batch| {
                        (
                            brand.integer(batch.group),
                            batch
                                .work
                                .into_iter()
                                .map(|w| (brand.integer(w.request), w.tokens.get()))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>()
            });
            let mut dest_groups: Vec<usize> = batches.iter().map(|(g, _)| *g).collect();
            dest_groups.sort_unstable();
            assert_eq!(
                dest_groups,
                [4, 5, 6, 7],
                "all 4 migrating requests must land evenly on idle decode pool 4..8, got {batches:?}"
            );

            // 2. Single-request `Router::route` Stage-2 probe (`budget.requests == 1`) rotates
            //    round-robin across `4, 5, 6, 7`.
            let mut single_dests = Vec::new();
            for id in 1..=4u64 {
                let dest = Brand::new(|brand| {
                    let reqs =
                        brand.candidates(vec![Request::new(RequestId(id), Some((id - 1) as usize))]);
                    let groups = brand.candidates(
                        (0..8usize)
                            .map(|g| Group::new(g, 4096, Vec::new()))
                            .collect(),
                    );
                    let out = p0_d1.pick_with(reqs, groups, budget(64, 1), |_, _, _, _| Vec::new());
                    assert_eq!(out.len(), 1);
                    brand.integer(out.into_iter().next().unwrap().group)
                });
                single_dests.push(dest);
            }
            single_dests.sort_unstable();
            assert_eq!(single_dests, [4, 5, 6, 7]);

            // 3. Decode group 4 busy with request 10, decode groups 5..8 idle: migrating request 1
            //    must prefer an idle decode group (5..8) rather than piling onto busy group 4.
            let mut busy_vs_idle = Hierarchical::new(Division::role(0.5));
            let placed_for_1 = Brand::new(|brand| {
                let reqs = brand.candidates(vec![
                    Request::new(RequestId(1), Some(0)),
                    Request::new(RequestId(10), Some(4)),
                ]);
                let groups = brand.candidates(
                    (0..8usize)
                        .map(|g| {
                            if g == 4 {
                                Group::with_load(g, 4096, 1, vec![Request::new(RequestId(10), Some(4))])
                            } else {
                                Group::new(g, 4096, Vec::new())
                            }
                        })
                        .collect(),
                );
                let out = busy_vs_idle.pick_with(reqs, groups, budget(64, 8), |path, c_reqs, c_groups, _| {
                    if path == DECODE {
                        let mut batches: Vec<Batch<'_>> =
                            c_groups.split().into_iter().map(|(p, _)| Batch::new(p)).collect();
                        for (r_pick, _) in c_reqs.split() {
                            batches[0].push(r_pick, NonZeroU32::MIN);
                        }
                        batches
                    } else {
                        Vec::new()
                    }
                });
                out.into_iter()
                    .find_map(|b| {
                        let g = brand.integer(b.group);
                        b.work
                            .into_iter()
                            .any(|w| brand.integer(w.request) == 0)
                            .then_some(g)
                    })
                    .expect("migrating request 1 must be placed")
            });
            assert!(
                (5..8).contains(&placed_for_1),
                "migrating request must prefer idle decode group 5..8 over busy group 4, got {placed_for_1}"
            );

            // 4. `RoleOrder::DecodeFirst` swaps Unit 0 (`0..4` = Decode) and Unit 1 (`4..8` = Prefill).
            let mut d0_p1 = Hierarchical::new(Division::role(0.5)).with_order(RoleOrder::DecodeFirst);
            let swapped_dest = Brand::new(|brand| {
                let reqs = brand.candidates(vec![Request::new(RequestId(10), Some(4))]);
                let groups = brand.candidates(
                    (0..8usize)
                        .map(|g| Group::new(g, 4096, Vec::new()))
                        .collect(),
                );
                let out = d0_p1.pick_with(reqs, groups, budget(64, 8), |_, _, _, _| Vec::new());
                assert_eq!(out.len(), 1);
                brand.integer(out.into_iter().next().unwrap().group)
            });
            assert!(
                swapped_dest < 4,
                "DecodeFirst must migrate Unit 1 decode onto idle Unit 0 (0..4), got {swapped_dest}"
            );
        });
    }
}
