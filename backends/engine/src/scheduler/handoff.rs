//! Cross-epoch migration, lending, in-place adoption, and shared-prefix handoff tracking.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use proto::request::{Event, RequestId};
use storage::Key;
use storage::runtime::{self, OwnerId};

use super::{Scheduler, prefix_seed, serving};

/// Sorted, disjoint, non-adjacent half-open `[start, end)` block-position ranges per context class,
/// replacing per-block `BTreeSet`s so contiguous `Take`, `Import`, and pre-copy runs stay O(1) per
/// run rather than O(blocks * log(blocks)).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::scheduler) struct BlockRanges {
    by_class: BTreeMap<u8, Vec<(u32, u32)>>,
}

impl BlockRanges {
    /// Inserts the half-open block range `[start, start + count)` for `class`, coalescing adjacent
    /// or overlapping intervals.
    pub(in crate::scheduler) fn insert_range(&mut self, class: u8, start: u32, count: u32) {
        if count == 0 {
            return;
        }
        let end = start.saturating_add(count);
        if end <= start {
            return;
        }
        let ranges = self.by_class.entry(class).or_default();
        if let Some(last) = ranges.last_mut() {
            if last.1 < start {
                ranges.push((start, end));
                return;
            }
            if last.1 == start {
                last.1 = end;
                return;
            }
        } else {
            ranges.push((start, end));
            return;
        }
        let idx = ranges.partition_point(|&(_, r_end)| r_end < start);
        let mut merged_start = start;
        let mut merged_end = end;
        let mut j = idx;
        while j < ranges.len() && ranges[j].0 <= merged_end {
            merged_start = merged_start.min(ranges[j].0);
            merged_end = merged_end.max(ranges[j].1);
            j += 1;
        }
        ranges.splice(idx..j, std::iter::once((merged_start, merged_end)));
    }

    /// Merges every range of `other` into `self`.
    pub(in crate::scheduler) fn merge_from(&mut self, other: &Self) {
        for (&class, ranges) in &other.by_class {
            for &(start, end) in ranges {
                self.insert_range(class, start, end.saturating_sub(start));
            }
        }
    }

    /// Whether `(class, pos)` lies within any stored range.
    pub(in crate::scheduler) fn contains(&self, class: u8, pos: u32) -> bool {
        let Some(ranges) = self.by_class.get(&class) else {
            return false;
        };
        let idx = ranges.partition_point(|&(_, end)| end <= pos);
        ranges
            .get(idx)
            .is_some_and(|&(start, end)| start <= pos && pos < end)
    }

    /// Removes a single position `(class, pos)` if present, returning whether it was removed.
    pub(in crate::scheduler) fn remove_pos(&mut self, class: u8, pos: u32) -> bool {
        let Some(ranges) = self.by_class.get_mut(&class) else {
            return false;
        };
        let idx = ranges.partition_point(|&(_, end)| end <= pos);
        let Some(&(start, end)) = ranges.get(idx) else {
            return false;
        };
        if pos < start || pos >= end {
            return false;
        }
        if start == pos && pos.saturating_add(1) == end {
            ranges.remove(idx);
            if ranges.is_empty() {
                self.by_class.remove(&class);
            }
        } else if start == pos {
            ranges[idx].0 = pos.saturating_add(1);
        } else if pos.saturating_add(1) == end {
            ranges[idx].1 = pos;
        } else {
            ranges[idx].1 = pos;
            ranges.insert(idx + 1, (pos.saturating_add(1), end));
        }
        true
    }

    /// Returns the maximal runs `(class, at, count)` within `[first, end)` of `class` that `self`
    /// does not cover.
    pub(in crate::scheduler) fn lacking(
        &self,
        class: u8,
        first: u32,
        end: u32,
    ) -> Vec<(u8, u32, u32)> {
        if first >= end {
            return Vec::new();
        }
        let Some(ranges) = self.by_class.get(&class) else {
            return vec![(class, first, end - first)];
        };
        let mut runs = Vec::new();
        let mut cursor = first;
        let idx = ranges.partition_point(|&(_, r_end)| r_end <= first);
        for &(r_start, r_end) in &ranges[idx..] {
            if r_start >= end {
                break;
            }
            if r_start > cursor {
                runs.push((class, cursor, r_start - cursor));
            }
            cursor = cursor.max(r_end);
            if cursor >= end {
                break;
            }
        }
        if cursor < end {
            runs.push((class, cursor, end - cursor));
        }
        runs
    }

    /// Iterates every stored contiguous run as `(class, at, count)`.
    pub(in crate::scheduler) fn runs(&self) -> impl Iterator<Item = (u8, u32, u32)> + '_ {
        self.by_class.iter().flat_map(|(&class, ranges)| {
            ranges
                .iter()
                .map(move |&(start, end)| (class, start, end.saturating_sub(start)))
        })
    }

    /// Iterates the half-open `[start, end)` block ranges stored for `class`.
    pub(in crate::scheduler) fn class_runs(
        &self,
        class: u8,
    ) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.by_class
            .get(&class)
            .into_iter()
            .flat_map(|ranges| ranges.iter().copied())
    }

    /// Per-class count of covered block positions.
    pub(in crate::scheduler) fn class_counts(&self) -> impl Iterator<Item = (u8, u64)> + '_ {
        self.by_class.iter().map(|(&class, ranges)| {
            let count: u64 = ranges
                .iter()
                .map(|&(start, end)| u64::from(end.saturating_sub(start)))
                .sum();
            (class, count)
        })
    }

    /// Total number of block positions covered across all classes.
    pub(in crate::scheduler) fn len(&self) -> usize {
        self.by_class
            .values()
            .flat_map(|ranges| ranges.iter())
            .map(|&(start, end)| end.saturating_sub(start) as usize)
            .sum()
    }

    /// Whether no positions are covered.
    pub(in crate::scheduler) fn is_empty(&self) -> bool {
        self.by_class.is_empty()
    }

    /// Removes all stored ranges.
    pub(in crate::scheduler) fn clear(&mut self) {
        self.by_class.clear();
    }

    /// The positions both `self` and `other` contain.
    pub(in crate::scheduler) fn intersection(&self, other: &Self) -> Self {
        let mut both = Self::default();
        for (&class, ranges) in &self.by_class {
            let Some(others) = other.by_class.get(&class) else {
                continue;
            };
            // Both lists are sorted and disjoint: one merge walk over them finds every overlap.
            let (mut i, mut j) = (0, 0);
            while i < ranges.len() && j < others.len() {
                let (start, end) = ranges[i];
                let (other_start, other_end) = others[j];
                let overlap_start = start.max(other_start);
                let overlap_end = end.min(other_end);
                if overlap_start < overlap_end {
                    both.insert_range(class, overlap_start, overlap_end - overlap_start);
                }
                if end <= other_end {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }
        both
    }

    /// Whether `self` covers every block position contained in `target`.
    pub(in crate::scheduler) fn covers(&self, target: &Self) -> bool {
        target.by_class.iter().all(|(&class, ranges)| {
            ranges
                .iter()
                .all(|&(start, end)| self.lacking(class, start, end).is_empty())
        })
    }
}

/// Shared room-gated `Request::Import` transfer state for cross-replica handoffs and intra-engine
/// group migrations, keeping both on one arena-room accounting, dual-arena expansion,
/// `Completion::Shortage` parking/retry, and lease-timeout state machine.
pub(in crate::scheduler) struct ImportTransfer {
    pub(super) request: runtime::Request,
    pub(super) began: Instant,
    pub(super) submitted_at: Option<Instant>,
    pub(super) shortage_wait: bool,
    /// Exact per-size-class page demand across target arenas (`group.regions(class)[0]`).
    pub(super) places: serving::Places,
    /// Exact byte needs per target arena (`group.regions(class)[0]`, never `joint_usage`).
    pub(super) needs: HashMap<u32, u64>,
    /// Available bytes (`capacity - held`) per target arena captured at `Request::Import`
    /// submission so `import_short` only fast-retries when `Completion::Shortage { rollback_pages }`
    /// strictly increased net room (e.g. reclaiming unheld `imported_sources`), preventing
    /// livelock when rollback merely undoes this attempt's own tentative pages.
    pub(super) submitted_avail: Vec<(u32, u64)>,
}

/// Lifecycle stage of an intra-engine group migration (`Migrate`).
pub(in crate::scheduler) enum MoveStage {
    /// Waiting for `Request::Lend` of the old owner on the source group to take effect. The
    /// request keeps its old owner, home group, and live strays until the lend succeeds.
    Lending,
    /// The old owner is lent and tracked in `exec.detaching`, but the target group has no free
    /// open slot yet (`held >= open_slots`), e.g. because its slot region shrank or an active
    /// follower had to be detached while `Request::Lend` was in flight. Keyed under `from` until a
    /// target slot frees (`flush_waiting_move_slots`), the lend lease expires, or the request ends.
    WaitingSlot { began: Instant },
    /// The old owner is lent and held in `exec.detaching` until the import reaches a final
    /// outcome; the new owner is attached on the target group and its `Request::Import` runs
    /// through the shared [`ImportTransfer`] room/shortage/retry machine.
    Importing(Box<ImportTransfer>),
    /// The import landed and the old owner's source-group slot has been released; copied shared
    /// blocks are committing on the target group (`blocks.publishes` tracks their keys only here).
    Committing,
}

/// Lifecycle stage of a cross-layout prefix-seeding helper owner on the target scheduler.
pub(in crate::scheduler) enum SeedStage {
    Importing,
    /// `Request::Import` landed; waiting for all sibling seed owners to finish importing before
    /// submitting `Request::Commit` so `BufferPool::has_inflight_import_reuse` is guaranteed false.
    Imported,
    Committing {
        remaining: usize,
    },
    Done,
}

/// Unique identity of a streaming follow's lender: `(normalized_remote_endpoint, session, owner)`.
pub(in crate::scheduler) type FollowKey = (Option<String>, u32, u64);

/// Origin of a streaming follower holder in `HandoffState::imports`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::scheduler) enum FollowOrigin {
    /// Cross-replica (P/D) streaming follow initiated by `Message::Follow`.
    CrossReplica,
    /// Intra-engine multi-group streaming follow initiated on multi-chunk prefill admission.
    IntraGroup,
    /// Config-switch epoch-update pre-copy initiated by `Message::Precopy`.
    Precopy,
}

/// What follows the pool's answer to the zero-page import that returns a standing lend
/// ([`ImportPhase::Returning`]).
pub(in crate::scheduler) enum AfterReturn {
    /// The request's import was given up before it was submitted (cancelled, expired, or it can
    /// never fit): it fails in `Serving`, and the request computes its positions here on the
    /// owner it keeps.
    Fail(hlse_core::serving::Import),
    /// The request imports none of the positions its lend holds (`Output::Return`): `Serving`
    /// asks the model for its next step, on the owner it keeps.
    Resume(hlse_core::serving::Return),
    /// The import's owner was attached for the return alone, on behalf of a request that holds
    /// no owner: it is detached, which frees its slot row. The lend is kept until the pool
    /// answered: a return whose owner the pool did not attach is owed still.
    Detach(proto::request::Lend),
}

impl AfterReturn {
    /// The request whose owner submitted the return, when one did.
    pub(in crate::scheduler) fn request(&self) -> Option<RequestId> {
        match self {
            Self::Fail(token) => Some(token.request()),
            Self::Resume(token) => Some(token.request()),
            Self::Detach(_) => None,
        }
    }
}

/// Role-specific lifecycle phase of a [`PendingImport`] entry in `HandoffState::imports`.
pub(in crate::scheduler) enum ImportPhase {
    /// Streaming follower holder copying (and optionally zero-copy pinning for seeded config-switch
    /// prefixes) a running lender's committed blocks via a single `Request::Import { follow: true }`
    /// until a continuation/group-move adopts it, shortage abandons it, or cancellation detaches it.
    Following {
        origin: FollowOrigin,
        /// Remote Storage Server TCP endpoint (normalized: `None` when same host).
        endpoint: Option<String>,
        /// Whether a `Request::Import { follow: true }` is currently open on the pool.
        follow_active: bool,
        /// Ranges already covered by the currently open `Request::Import { follow: true }`
        /// (cleared when `follow_active` becomes `false`), so a second `Message::Precopy` reuses
        /// the live open follow instead of deadlocking on `pending_follow`.
        covered_by_follow: BlockRanges,
        /// Number of in-flight zero-copy `Request::Pin` chunks for seeded prefix blocks
        /// (`FollowOrigin::Precopy` only).
        pinning_pending: usize,
        /// Initial committed blocks listed by `Owners` whose arrival satisfies `Message::Precopy`
        /// readiness (`FollowOrigin::Precopy` only; empty for P/D and intra-group follow).
        precopy_target: BlockRanges,
        /// Unseeded, short-pin fallback, and open-ended follow ranges queued for the single
        /// `Request::Import { follow: true }` launched once all zero-copy `Request::Pin` chunks on
        /// this holder have settled (`FollowOrigin::Precopy` only).
        pending_follow: Vec<(u8, u32, u32)>,
        /// Creation timestamp for stale follower cleanup.
        created_at: Instant,
    },
    /// Cross-layout prefix-seeding helper owner importing and committing one shared prefix.
    Seed {
        prefix: prefix_seed::PinnedSharedPrefix,
        stage: SeedStage,
        imported_blocks: u64,
        committed_blocks: u64,
    },
    /// Continuation taking committed blocks in place (`Request::Take`) before its `Request::Import`.
    Adopting {
        token: hlse_core::serving::Import,
        takes: usize,
        named: u64,
    },
    /// Cross-replica / P/D / epoch-switch continuation import (`Output::Import`).
    Handoff {
        token: hlse_core::serving::Import,
        transfer: ImportTransfer,
    },
    /// Zero-page `Request::Import { tables: Vec::new(), follow: false }` in flight solely to
    /// return a lender's standing lend; `then` is what the pool's answer is followed by.
    Returning { then: AfterReturn },
    /// Intra-engine group migration (`Output::Migrate`) moving a request from `from_home` to
    /// `home`.
    Moving {
        migrate: hlse_core::serving::Migrate,
        from_home: usize,
        /// Positions the new owner imports: `(class, first block, blocks)`.
        tables: Vec<(u8, u32, u32)>,
        /// Copied shared blocks to commit once imported, `(class, position, key, identity)`, in
        /// the order of `Migrate::copied`. Registered in `blocks.publishes` only once
        /// `Request::Commit` is actually submitted.
        commits: Vec<(u8, u32, Key, Option<Option<usize>>)>,
        stage: MoveStage,
    },
}

/// One active import record in the scheduler's single `OwnerId`-keyed import table, covering
/// pre-copy holders, cross-layout prefix seeding, in-place adoption, cross-replica handoffs, and
/// intra-engine group migrations.
pub(in crate::scheduler) struct PendingImport {
    /// The importing (holder, seed helper, continuation borrower, or target-group) owner.
    pub(in crate::scheduler) owner: OwnerId,
    /// Target worker-group index on this scheduler.
    pub(in crate::scheduler) home: usize,
    /// Source `(session, owner)` read by this import, when applicable.
    pub(in crate::scheduler) lender: Option<(u32, OwnerId)>,
    /// Block positions already held by `owner` (from pre-copy, in-place `Take`, or import).
    pub(in crate::scheduler) held: BlockRanges,
    /// Workflow-specific lifecycle phase.
    pub(in crate::scheduler) phase: ImportPhase,
}

impl PendingImport {
    pub(super) fn is_following(&self) -> bool {
        matches!(self.phase, ImportPhase::Following { .. })
    }

    pub(super) fn is_precopy(&self) -> bool {
        matches!(
            self.phase,
            ImportPhase::Following {
                origin: FollowOrigin::Precopy,
                ..
            }
        )
    }

    pub(super) fn is_follow_active(&self) -> bool {
        matches!(
            self.phase,
            ImportPhase::Following {
                follow_active: true,
                ..
            }
        )
    }

    /// Whether this streaming follower holder still has in-flight pool operations (`follow: true`
    /// import, zero-copy `Pin` chunks, or queued `pending_follow` ranges) that must settle before
    /// a continuation adopts its `OwnerId`.
    pub(super) fn is_follow_in_flight(&self) -> bool {
        match &self.phase {
            ImportPhase::Following {
                follow_active,
                pinning_pending,
                pending_follow,
                ..
            } => *follow_active || *pinning_pending > 0 || !pending_follow.is_empty(),
            _ => false,
        }
    }

    pub(super) fn is_precopy_waiting(&self) -> bool {
        match &self.phase {
            ImportPhase::Following {
                origin: FollowOrigin::Precopy,
                follow_active,
                pinning_pending,
                precopy_target,
                pending_follow,
                ..
            } => {
                *pinning_pending > 0
                    || !pending_follow.is_empty()
                    || (*follow_active && !self.held.covers(precopy_target))
            }
            _ => false,
        }
    }

    pub(super) fn follow_key(&self) -> Option<FollowKey> {
        let (session, owner) = self.lender?;
        let ImportPhase::Following { endpoint, .. } = &self.phase else {
            return None;
        };
        Some((endpoint.clone(), session, owner.0))
    }

    pub(super) fn is_adopting(&self) -> bool {
        matches!(self.phase, ImportPhase::Adopting { takes, .. } if takes > 0)
    }

    pub(super) fn transfer(&self) -> Option<&ImportTransfer> {
        match &self.phase {
            ImportPhase::Handoff { transfer, .. } => Some(transfer),
            ImportPhase::Moving {
                stage: MoveStage::Importing(transfer),
                ..
            } => Some(transfer),
            _ => None,
        }
    }

    pub(super) fn transfer_mut(&mut self) -> Option<&mut ImportTransfer> {
        match &mut self.phase {
            ImportPhase::Handoff { transfer, .. } => Some(transfer),
            ImportPhase::Moving {
                stage: MoveStage::Importing(transfer),
                ..
            } => Some(transfer),
            _ => None,
        }
    }

    pub(super) fn transfer_request_id(&self) -> Option<RequestId> {
        match &self.phase {
            ImportPhase::Handoff { token, .. } => Some(token.request()),
            ImportPhase::Moving {
                migrate,
                stage: MoveStage::Importing(_),
                ..
            } => Some(migrate.request()),
            _ => None,
        }
    }
}

/// Active lend metadata stored in [`HandoffState::standing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StandingLend {
    /// Request whose committed positions this standing lend carries.
    pub(super) request: RequestId,
    /// Index of the worker group whose slot row the pool keeps until the lend ends.
    pub(super) home: usize,
    /// Whether this lend was issued for a cross-epoch drain (`true`) rather than a same-epoch
    /// P/D handoff (`false`). Reclaim bounds wait only on same-epoch P/D handoff lends so
    /// cross-epoch drain lends borrowed by a successor waiting on this GPU can never AB-BA
    /// deadlock reclaim.
    pub(super) drain: bool,
    /// Whether this scheduler already submitted `Request::Detach` to end this standing lend
    /// (preventing duplicate `Detach` submissions if multiple cancellations arrive before
    /// `Completion::Done`).
    pub(super) detaching: bool,
}

/// Cross-epoch handoff, pre-copy, in-place adoption, prefix seeding, and cross-group move state.
pub(super) struct HandoffState {
    /// `Migratable` terminals waiting for their owner's commits to finish before leaving.
    pub(super) migrations: HashMap<RequestId, (OwnerId, Event)>,
    /// The machine's `Lend` of each owner whose lend the pool has not answered.
    pub(super) lending: HashMap<OwnerId, hlse_core::serving::Lend>,
    /// Single `OwnerId`-keyed table tracking every active import workflow: pre-copy holders,
    /// cross-layout prefix seeding, in-place adoption, cross-replica handoffs, and intra-engine
    /// group moves.
    pub(super) imports: HashMap<OwnerId, PendingImport>,
    /// The owners this scheduler lent whose lends still stand (a drain's lends and P/D lends),
    /// each with the index of the group whose slot row the pool keeps for it until the lend ends:
    /// its importer returns it, its lease passes, or this scheduler detaches the owner. These
    /// rows count in [`Scheduler::group_slot_demand`], so no owner is attached to a row the pool
    /// has not freed.
    pub(super) standing: HashMap<OwnerId, StandingLend>,
    /// Verified request-granular handover & terminal-holding state machine (`core/src/handoff.rs`).
    pub(super) handover: hlse_core::handoff::RequestHandover,
    /// Pure I/O reply channels for active handovers (state lives strictly in `handover`).
    pub(super) handover_channels: HashMap<RequestId, serving::HandoverChannels>,
    /// Physical layout metadata (home group and shared published blocks) for standing lends
    /// (protocol state lives strictly in `handover`).
    pub(super) lent_meta: HashMap<OwnerId, serving::LentMeta>,
    /// `Migratable` terminal event payloads held at the command of `handover`.
    pub(super) held_terminals: HashMap<RequestId, Event>,
    /// The swap-outs whose copies the workers carry out, by the number of their `SwapOut`, which
    /// the copies' `Finish` names.
    pub(super) swap_copies: HashMap<u64, OwnerId>,
    /// Event-driven waiters for in-flight evictions in borrowed/non-relocatable slots
    /// (`Message::WaitRelocateClear`), woken from `handle_freed`.
    pub(super) relocate_waits: HashMap<u32, Vec<serving::RelocateWait>>,
    /// Standing lends from pre-attach rejected/cancelled requests waiting for a free worker-group
    /// slot so a transient zero-page `Attach` + `Import { tables: [] }` + `Detach` can return them
    /// without ever overbooking `group.slots`.
    pub(super) pending_returns: std::collections::VecDeque<proto::request::Lend>,
    /// Deadline after `Resume` to release unconsumed pre-copy holders.
    pub(super) holders_until: Option<Instant>,
    /// Positions already held by a continuation's owner before `Import` (pre-copy + in-place).
    pub(super) adopted: HashMap<OwnerId, BlockRanges>,
    /// Continuation owners whose in-place `Request::Take` adoption pass has already completed.
    pub(super) adoptions_done: HashSet<OwnerId>,
    /// Blocks a continuation's owner took in place from its lent owner (`(class, position)`).
    pub(super) in_place: HashMap<OwnerId, BlockRanges>,
    /// Full appended blocks already mounted with `Block::committed = true` by `BufferPool::imported`
    /// (streaming pre-copy follows and completed handoff imports), so `seal_blocks` skips
    /// redundant `Request::Seal` traffic for them while still sealing newly decoded private blocks.
    pub(super) already_sealed: HashMap<OwnerId, BlockRanges>,
    /// Verified config-switch pre-copy state machine (`core/src/handoff.rs`).
    pub(super) precopy_gate: hlse_core::handoff::PrecopyGate,
    /// Pure I/O reply channel and start timestamp for an active pre-copy (phase lives strictly in
    /// `precopy_gate`).
    pub(super) precopy_handle: Option<serving::PrecopyHandle>,
    /// Lenders whose streaming follow was abandoned due to target shortage (`noFollow` in
    /// `KvPlane.tla`): never re-followed; falls back cleanly to final `Import`.
    pub(super) abandoned_follows: HashSet<FollowKey>,
    /// Active predecessor-side shared-prefix pin operation (`Message::PinSharedPrefixes`).
    pub(super) prefix_pin: Option<prefix_seed::PrefixPin>,
    /// Active target-side cross-layout shared-prefix seeding (`Message::SeedSharedPrefixes`).
    pub(super) prefix_seed: Option<prefix_seed::PrefixSeed>,
    /// Monotonic generation id assigned to each `PrefixSeed` so stale post-seed `Request::List`
    /// replies from an earlier aborted seed cannot complete a newer seed.
    prefix_seed_seq: u64,
    /// Transports the session's Storage Server uses to cross hosts during handoffs.
    pub(super) transports: Vec<runtime::TransportCode>,
    /// Scheduler's session identifier with the buffer pool.
    pub(super) session: u32,
    /// Whether the agreed buffer-pool runtime version supports `Request::Seal`.
    pub(super) can_seal: bool,
}

impl HandoffState {
    pub(super) fn new(
        transports: Vec<runtime::TransportCode>,
        session: u32,
        can_seal: bool,
    ) -> Self {
        Self {
            migrations: HashMap::new(),
            lending: HashMap::new(),
            imports: HashMap::new(),
            standing: HashMap::new(),
            handover: hlse_core::handoff::RequestHandover::new(),
            handover_channels: HashMap::new(),
            lent_meta: HashMap::new(),
            held_terminals: HashMap::new(),
            swap_copies: HashMap::new(),
            relocate_waits: HashMap::new(),
            pending_returns: std::collections::VecDeque::new(),
            holders_until: None,
            adopted: HashMap::new(),
            adoptions_done: HashSet::new(),
            in_place: HashMap::new(),
            already_sealed: HashMap::new(),
            precopy_gate: hlse_core::handoff::PrecopyGate::new(),
            precopy_handle: None,
            abandoned_follows: HashSet::new(),
            prefix_pin: None,
            prefix_seed: None,
            prefix_seed_seq: 0,
            transports,
            session,
            can_seal,
        }
    }

    /// Allocates a fresh non-zero generation id for a target-side `PrefixSeed`.
    pub(super) fn next_prefix_seed_id(&mut self) -> u64 {
        self.prefix_seed_seq = self.prefix_seed_seq.wrapping_add(1).max(1);
        self.prefix_seed_seq
    }

    /// Whether any streaming follower holder currently lives in `imports`.
    pub(super) fn has_holders(&self) -> bool {
        self.imports.values().any(PendingImport::is_following)
    }

    /// Finds the streaming follower holder matching `(endpoint, session, lent)`.
    pub(super) fn follower_owner_for(
        &self,
        endpoint: Option<&str>,
        session: u32,
        lent: u64,
    ) -> Option<OwnerId> {
        let target = Some((session, OwnerId(lent)));
        self.imports.values().find_map(|entry| {
            let ImportPhase::Following {
                endpoint: entry_ep, ..
            } = &entry.phase
            else {
                return None;
            };
            (entry.lender == target && entry_ep.as_deref() == endpoint).then_some(entry.owner)
        })
    }

    /// Finds the same-host streaming follower holder copying `(session, lent)`.
    pub(super) fn holder_owner_for(&self, session: u32, lent: u64) -> Option<OwnerId> {
        self.follower_owner_for(None, session, lent)
    }

    /// Whether any room-gated `Handoff` or `Moving(Importing)` transfer is active in `imports`.
    pub(super) fn has_pending_transfers(&self) -> bool {
        self.imports
            .values()
            .any(|entry| entry.transfer().is_some())
    }

    /// Whether any intra-engine group migration is parked in `MoveStage::WaitingSlot`.
    pub(super) fn has_waiting_move_slots(&self) -> bool {
        self.imports.values().any(|entry| {
            matches!(
                entry.phase,
                ImportPhase::Moving {
                    stage: MoveStage::WaitingSlot { .. },
                    ..
                }
            )
        })
    }

    /// Finds the target-group owner of an active intra-engine move matching either its new owner
    /// or its source lender `owner`.
    pub(super) fn move_owner_matching(&self, owner: OwnerId) -> Option<OwnerId> {
        if self
            .imports
            .get(&owner)
            .is_some_and(|entry| matches!(entry.phase, ImportPhase::Moving { .. }))
        {
            return Some(owner);
        }
        let source = Some((self.session, owner));
        self.imports.values().find_map(|entry| {
            (matches!(entry.phase, ImportPhase::Moving { .. }) && entry.lender == source)
                .then_some(entry.owner)
        })
    }

    /// Finds the active import entry in `imports` belonging to `request` across all
    /// request-owned phases (`Adopting`, `Handoff`, a request's `Returning`, and `Moving`).
    pub(super) fn request_import_owner(&self, request: RequestId) -> Option<OwnerId> {
        self.imports.values().find_map(|entry| match &entry.phase {
            ImportPhase::Adopting { token, .. } | ImportPhase::Handoff { token, .. }
                if token.request() == request =>
            {
                Some(entry.owner)
            }
            ImportPhase::Returning { then } if then.request() == Some(request) => Some(entry.owner),
            ImportPhase::Moving { migrate, .. } if migrate.request() == request => {
                Some(entry.owner)
            }
            _ => None,
        })
    }
}

impl Scheduler {
    /// The slot rows of group `index` the pool keeps for owners this scheduler lent, until
    /// their lends end ([`HandoffState::standing`]).
    pub(in crate::scheduler) fn lent_rows(&self, index: usize) -> u32 {
        let rows = self
            .handoff
            .standing
            .values()
            .filter(|entry| entry.home == index)
            .count();
        u32::try_from(rows).unwrap_or(u32::MAX)
    }

    /// Total slot rows currently held (`groups[index].held`), the rows the pool keeps for this
    /// scheduler's standing lends ([`Scheduler::lent_rows`]), plus any in-flight intra-engine
    /// migrations (`MoveStage::Lending` or `MoveStage::WaitingSlot`) committed to attach onto
    /// `index` once their `Request::Lend` completes and a slot opens (excluding `Lending`
    /// migrations that already have an attached intra-group follower holder on `index` counted in
    /// `groups[index].held`).
    pub(in crate::scheduler) fn group_slot_demand(&self, index: usize) -> u32 {
        let held = self.groups[index]
            .held
            .saturating_add(self.lent_rows(index));
        let pending_unfollowed = self
            .handoff
            .imports
            .values()
            .filter(|entry| {
                entry.home == index
                    && match entry.phase {
                        ImportPhase::Moving {
                            stage: MoveStage::WaitingSlot { .. },
                            ..
                        } => true,
                        ImportPhase::Moving {
                            stage: MoveStage::Lending,
                            ..
                        } => entry.lender.is_none_or(|(session, from)| {
                            !self.handoff.imports.values().any(|f| {
                                f.home == index
                                    && f.is_following()
                                    && f.lender == Some((session, from))
                            })
                        }),
                        _ => false,
                    }
            })
            .count();
        held.saturating_add(u32::try_from(pending_unfollowed).unwrap_or(u32::MAX))
    }
}

#[cfg(test)]
mod tests {
    use super::BlockRanges;

    #[test]
    fn block_ranges_coalesces_splits_and_computes_lacking_runs() {
        let mut ranges = BlockRanges::default();
        assert!(ranges.is_empty());
        assert_eq!(ranges.lacking(0, 0, 10), vec![(0, 0, 10)]);

        // Insert disjoint `(class, first, count)` intervals and bridge them out of order.
        ranges.insert_range(0, 2, 3);
        ranges.insert_range(0, 7, 3);
        ranges.insert_range(0, 5, 2);
        assert_eq!(ranges.runs().collect::<Vec<_>>(), vec![(0, 2, 8)]);
        assert_eq!(ranges.lacking(0, 0, 12), vec![(0, 0, 2), (0, 10, 2)]);
        assert!(ranges.contains(0, 2));
        assert!(ranges.contains(0, 9));
        assert!(!ranges.contains(0, 10));

        // Removing a middle position splits the run cleanly; removing boundaries trims it.
        assert!(ranges.remove_pos(0, 5));
        assert!(!ranges.remove_pos(0, 5));
        assert_eq!(
            ranges.runs().collect::<Vec<_>>(),
            vec![(0, 2, 3), (0, 6, 4)]
        );
        assert!(ranges.remove_pos(0, 2));
        assert!(ranges.remove_pos(0, 9));
        assert_eq!(
            ranges.runs().collect::<Vec<_>>(),
            vec![(0, 3, 2), (0, 6, 3)]
        );
        assert_eq!(
            ranges.lacking(0, 0, 10),
            vec![(0, 0, 3), (0, 5, 1), (0, 9, 1)]
        );

        // Removing the single element of a 1-wide run deletes the run completely.
        ranges.insert_range(1, 42, 1);
        assert_eq!(
            ranges
                .runs()
                .filter(|&(c, _, _)| c == 1)
                .collect::<Vec<_>>(),
            vec![(1, 42, 1)]
        );
        assert!(ranges.remove_pos(1, 42));
        assert_eq!(ranges.runs().filter(|&(c, _, _)| c == 1).count(), 0);
    }
}
