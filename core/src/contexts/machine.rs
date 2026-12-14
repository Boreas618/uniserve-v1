//! The machine's transition ([`Machine::take`], [`Machine::next`]) and its read-only accessors.
//!
//! `Contexts` composes into the serving machine, which turns each [`Output`] into the effect
//! token its backend performs; the engine reaches the serving machine only.

use vstd::prelude::*;

use crate::machine::Machine;

#[cfg(verus_keep_ghost)]
use super::safety::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

impl Contexts {
    /// Queues `out`; the state is otherwise unchanged.
    pub(super) fn emit(&mut self, out: Output)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_stutter(*old(self), *final(self)),
    {
        self.outputs.push_back(out);
        proof {
            assert(self.config_wf());
            lemma_shared_inv_frame(*old(self), *self);
            assert(self.req_inv());
            assert(self.step_inv()) by {
                reveal(Contexts::step_inv);
            };
            assert(self.content_inv()) by {
                reveal(Contexts::content_inv);
            };
            assert(self.retained_inv()) by {
                reveal(Contexts::retained_inv);
            };
            assert(self.snap_inv()) by {
                reveal(Contexts::snap_inv);
            };
            lemma_id_index_frame(*old(self), *self);
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
    }
}

impl Contexts {
    /// The next output, in the order the machine produced them ([`Machine::next`]): taking it
    /// changes nothing but the output queue.
    pub(crate) fn take_output(&mut self) -> (res: Option<Output>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_stutter(*old(self), *final(self)),
    {
        let out = self.outputs.pop_front();
        proof {
            assert(self.config_wf());
            lemma_shared_inv_frame(*old(self), *self);
            assert(self.req_inv());
            assert(self.step_inv()) by {
                reveal(Contexts::step_inv);
            };
            assert(self.content_inv()) by {
                reveal(Contexts::content_inv);
            };
            assert(self.retained_inv()) by {
                reveal(Contexts::retained_inv);
            };
            assert(self.snap_inv()) by {
                reveal(Contexts::snap_inv);
            };
            lemma_id_index_frame(*old(self), *self);
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
        out
    }
}

impl Machine for Contexts {
    type Input = Input;
    type Output = Output;

    /// Machine inductive invariant preserved across every transition.
    open spec fn inv(&self) -> bool {
        self.wf()
    }

    /// 1-to-1 specification transition relation (`Contexts.tla` `Next`, or a refusal that
    /// changes nothing but the output queue).
    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        spec_stutter(pre, post) || match input {
            Input::AddRequest(req) => spec_add_request(
                pre,
                post,
                req.home,
                req.prompt@,
                req.inputs@,
                req.salt@,
                req.skip_reading_prefix_cache,
                req.no_write,
            ),
            Input::Admit { request } => spec_admit(pre, post, request),
            Input::Pick { request, bound } => spec_pick(pre, post, request, bound),
            Input::Import { request, through } => spec_import(pre, post, request, through),
            Input::Placed { request, through } => spec_placed(pre, post, request, through),
            Input::Short { request } => spec_short(pre, post, request),
            Input::Forward { request, tokens } => spec_forward(pre, post, request, tokens@),
            Input::Commit { request, snapshots, adopted } => {
                spec_commit(pre, post, request, snapshots@, adopted@)
            },
            Input::Discard { request } => spec_discard(pre, post, request),
            Input::Withdraw { request } => spec_withdraw(pre, post, request),
            Input::KeepTail { request } => spec_keep_tail(pre, post, request),
            Input::Preempt { request } => spec_preempt(pre, post, request),
            Input::Reclaim { block } => spec_reclaim(pre, post, block),
            Input::Learned { group, block, key } =>
                spec_learned(pre, post, group, block, key.spec_view(), key.spec_digest()),
            Input::Fault { group } => spec_fault(pre, post, group),
            Input::Replace { computation, decls } => spec_replace(pre, post, computation, decls_view(decls)),
            Input::SetPublishing { publishing } => spec_set_publishing(pre, post, publishing),
            Input::SetFenced { group, key, fenced } => spec_set_fenced(pre, post, group, key, fenced),
            Input::MoveGroup { request, group } => spec_move(pre, post, request, group),
            Input::Forget { request } => spec_forget(pre, post, request),
            Input::Store { group, block } => spec_store(pre, post, group, block),
            Input::Load { group, block, digest } => spec_load(pre, post, group, block, digest),
            Input::Demote { block } => spec_demote(pre, post, block),
            Input::TierLearned { key } => spec_tier_learned(pre, post, key.spec_view(), key.spec_digest()),
            Input::TierEvict { digest } => spec_tier_evict(pre, post, digest),
        }
    }

    /// Applies one input.
    fn take(&mut self, input: Input)
    {
        let ghost input_spec = input;
        match input {
            Input::AddRequest(req) => self.add_request(req),
            Input::Admit { request } => self.admit(request),
            Input::Pick { request, bound } => self.pick(request, bound),
            Input::Import { request, through } => self.import(request, through),
            Input::Placed { request, through } => self.placed(request, through),
            Input::Short { request } => self.short(request),
            Input::Forward { request, tokens } => self.forward(request, tokens),
            Input::Commit { request, snapshots, adopted } => {
                self.commit(request, snapshots, adopted)
            },
            Input::Discard { request } => self.discard(request),
            Input::Withdraw { request } => self.withdraw(request),
            Input::KeepTail { request } => self.keep_tail(request),
            Input::Preempt { request } => self.preempt(request),
            Input::Reclaim { block } => self.reclaim(block),
            Input::Learned { group, block, key } => self.learned(group, block, key),
            Input::Fault { group } => self.fault(group),
            Input::Replace { computation, decls } => self.replace(computation, decls),
            Input::SetPublishing { publishing } => self.set_publishing(publishing),
            Input::SetFenced { group, key, fenced } => self.set_fenced(group, key, fenced),
            Input::MoveGroup { request, group } => self.move_group(request, group),
            Input::Forget { request } => self.forget(request),
            Input::Store { group, block } => self.store(group, block),
            Input::Load { group, block, digest } => self.load(group, block, digest),
            Input::Demote { block } => self.demote(block),
            Input::TierLearned { key } => self.tier_learned(key),
            Input::TierEvict { digest } => self.tier_evict(digest),
        }
    }

    /// The next output, in the order the machine produced them.
    fn next(&mut self) -> Option<Output>
    {
        self.take_output()
    }
}

} // verus!

// ---------------------------------------------------------------------------
// Read-only accessors (plain Rust: read by tests, trace export and the serving machine)
// ---------------------------------------------------------------------------

impl Contexts {
    /// Creates a machine for `groups` groups over the declarations `decls` (see
    /// [`Contexts::try_new`]).
    ///
    /// # Panics
    ///
    /// Panics if a dimension is `0`, a declaration is one the layer cannot run (an overwritten
    /// context with `ahead`, `after` or `content`, a `content` context with `after`, or `after`
    /// above `1`), or size arithmetic overflows.
    pub fn new(
        block_size: usize,
        max_len: usize,
        max_bound: usize,
        max_in_flight: usize,
        decls: Vec<ContextDecl>,
        groups: usize,
        computation: crate::key::Key,
    ) -> Self {
        match Self::try_new(
            block_size,
            max_len,
            max_bound,
            max_in_flight,
            decls,
            groups,
            computation,
        ) {
            Some(m) => m,
            None => panic!("invalid Contexts parameters"),
        }
    }

    /// Block size in positions.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Maximum sequence length.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Maximum position advance per in-flight step (`Contexts.tla` `MaxBound`).
    pub fn max_bound(&self) -> usize {
        self.max_bound
    }

    /// Maximum concurrent steps in flight per request (`Contexts.tla` `MaxInFlight`).
    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    /// The largest `ahead` a declaration may state.
    pub fn max_ahead(&self) -> usize {
        self.max_ahead
    }

    /// Block indices per context.
    pub fn num_indices(&self) -> usize {
        self.num_indices
    }

    /// The current computation digest.
    pub fn computation(&self) -> crate::key::Key {
        self.computation
    }

    /// Whether commits and `KeepTail` publish filled blocks into the shared catalogue.
    pub fn publishing(&self) -> bool {
        self.publishing
    }

    /// The context declarations.
    pub fn decls(&self) -> &[ContextDecl] {
        &self.decls
    }

    /// Every request slot.
    pub fn requests(&self) -> &[Request] {
        &self.reqs
    }

    /// The number of groups.
    pub fn groups(&self) -> usize {
        self.shared.len()
    }

    /// Zero-allocation iterator over the shared blocks group `group` knows, by digest
    /// (empty for an unknown group).
    pub fn shared_blocks(
        &self,
        group: usize,
    ) -> impl ExactSizeIterator<Item = (crate::key::Key, &Shared)> + '_ {
        let (keys, vals) = match self.shared.get(group) {
            Some(map) => (map.keys(), map.vals()),
            None => (&[][..], &[][..]),
        };
        keys.iter().zip(vals.iter()).map(|(k, v)| (*k, v))
    }

    /// Number of shared blocks currently tracked in `group` (`0` for an unknown group).
    pub fn shared_block_count(&self, group: usize) -> usize {
        self.shared.get(group).map_or(0, |map| map.keys().len())
    }

    /// Dense-index lookup of the shared-block entry at `index` in `group`.
    ///
    /// Because [`DenseMap::remove`] swaps the last entry into the removed index and inserts append
    /// at the end, scanning backwards from `shared_block_count(group)` down to `0` across
    /// incremental turns visits every pre-existing entry without cloning the map.
    pub fn shared_block_at(
        &self,
        group: usize,
        index: usize,
    ) -> Option<(crate::key::Key, &Shared)> {
        let map = self.shared.get(group)?;
        let key = *map.keys().get(index)?;
        let shared = map.vals().get(index)?;
        Some((key, shared))
    }

    /// O(1) lookup of the shared-block entry for `digest` in `group`.
    pub fn shared_entry(&self, group: usize, digest: &crate::key::Key) -> Option<&Shared> {
        self.shared.get(group).and_then(|map| map.get(digest))
    }

    /// Number of running-request table cells in `group` holding the shared block under `digest`
    /// (O(1) lookup against the verified exact holder index).
    pub fn holder_count(&self, group: usize, digest: &crate::key::Key) -> usize {
        self.held
            .get(group)
            .and_then(|map| map.get(digest).copied())
            .map(|cnt| usize::try_from(cnt).unwrap_or(usize::MAX))
            .unwrap_or(0)
    }

    /// Number of named (`id.is_some()`) shared blocks of the current computation and context
    /// `ctx` in `group` with zero running-request holders (O(1) lookup).
    pub fn unheld_named_count(&self, group: usize, ctx: usize) -> usize {
        self.unheld_named
            .get(group)
            .and_then(|map| map.get(&(self.computation, ctx)).copied())
            .unwrap_or(0)
    }

    /// Zero-allocation iterator over the blocks the host tier holds, by digest.
    pub fn tier_blocks(&self) -> impl ExactSizeIterator<Item = (crate::key::Key, &Shared)> + '_ {
        self.tier
            .keys()
            .iter()
            .zip(self.tier.vals().iter())
            .map(|(k, v)| (*k, v))
    }

    /// O(1) membership check for `digest` in the host tier catalogue.
    pub fn has_tier_block(&self, digest: &crate::key::Key) -> bool {
        self.tier.contains_key(digest)
    }

    /// Computes the snapshot digest of overwritten context `ctx` at block-aligned depth `k`
    /// (`0 <= k < req.chain.len()`) directly from request `slot`'s already-maintained chain
    /// without re-hashing the prompt tokens.
    pub fn snapshot_digest(&self, slot: usize, ctx: usize, k: usize) -> Option<crate::key::Key> {
        let chain_k = self.reqs.get(slot)?.chain.get(k)?;
        Some(super::keys::final_digest(
            self.computation,
            ctx,
            KeyForm::Snapshot,
            chain_k,
            &[],
        ))
    }

    /// Number of steps currently in flight for `request` (`0` if out of range).
    pub fn in_flight(&self, request: usize) -> usize {
        self.reqs.get(request).map_or(0, |r| r.steps.len())
    }

    /// Positions reserved through by the steps of running `request` (`Contexts.tla` `Upper`).
    pub fn upper(&self, request: usize) -> usize {
        match self.reqs.get(request) {
            Some(r) if r.state == RequestState::Running => {
                r.n + r.steps.iter().map(|s| s.bound).sum::<usize>()
            }
            _ => 0,
        }
    }

    /// Device committed position for running `request` (`Contexts.tla` `DevN`).
    pub fn dev_n(&self, request: usize) -> usize {
        match self.reqs.get(request) {
            Some(r) if r.state == RequestState::Running => r
                .steps
                .iter()
                .take_while(|s| s.forwarded)
                .last()
                .map_or(r.n, |s| s.committed_pos),
            _ => 0,
        }
    }

    /// Device token record for `request` (`Contexts.tla` `DevRec`): the record and the tokens
    /// every step that ran left past it.
    pub fn dev_rec(&self, request: usize) -> Option<Vec<Token>> {
        let r = self.reqs.get(request)?;
        let mut rec = r.rec.clone();
        for s in r.steps.iter().take_while(|s| s.forwarded) {
            rec.extend_from_slice(&s.out);
        }
        Some(rec)
    }

    /// The executable state's size in machine words: what a request's record, chain, cells and
    /// steps hold, and every shared block the layer knows.
    pub fn footprint(&self) -> usize {
        let word = core::mem::size_of::<usize>();
        let cell = core::mem::size_of::<Cell>().div_ceil(word);
        let key = core::mem::size_of::<crate::key::Key>().div_ceil(word);
        let requests: usize = self
            .reqs
            .iter()
            .map(|r| {
                r.rec.capacity().div_ceil(2)
                    + r.chain.capacity() * key
                    + r.tab.iter().map(|row| row.capacity() * cell).sum::<usize>()
                    + r.live.capacity()
                    + r.steps
                        .iter()
                        .map(|s| 8 + s.out.capacity().div_ceil(2))
                        .sum::<usize>()
            })
            .sum();
        let shared: usize = self
            .shared
            .iter()
            .map(|m| m.len() * (key + core::mem::size_of::<Shared>().div_ceil(word)))
            .sum();
        requests + shared
    }

    /// Checks the executable part of the invariant against the current state: the shape of
    /// every request, C2 (Retained), C5 (a held shared block is one its group knows), C6
    /// (Placement), C9 (Reserved), C12 (Released), C13 (Filled) but for its published key,
    /// C14 (Windowed), the chain of every step that ran, and the uniqueness of the identities the
    /// buffer pool named. The ghost parts (contents, `ever` and `pubs`) are Verus's to prove.
    ///
    /// # Errors
    ///
    /// Describes the first violation found.
    pub fn check(&self) -> Result<(), String> {
        let b = self.block_size;
        let nc = self.decls.len();

        let mut ids = std::collections::BTreeSet::new();
        for (g, map) in self.shared.iter().enumerate() {
            for (digest, entry) in map.iter() {
                if let Some(id) = entry.id
                    && !ids.insert(id)
                {
                    return Err(format!("block id {id} named twice (group {g}, {digest:?})"));
                }
            }
        }

        for (r, req) in self.reqs.iter().enumerate() {
            if req.tab.len() != nc
                || req.live.len() != nc
                || req.tab.iter().any(|row| row.len() != self.num_indices)
            {
                return Err(format!("request {r} has malformed tables"));
            }
            if req.state != RequestState::Free && req.chain.len() != req.rec.len() / b + 1 {
                return Err(format!("request {r} chain does not cover its record"));
            }

            // C12: a request that is not running holds no step and no cell.
            if req.state != RequestState::Running {
                if req.n != 0 || !req.steps.is_empty() {
                    return Err(format!("request {r} is not running but holds steps (C12)"));
                }
                if req.tab.iter().flatten().any(|cell| *cell != Cell::Empty)
                    || req.live.iter().any(|live| *live)
                {
                    return Err(format!("request {r} is not running but holds cells (C12)"));
                }
                continue;
            }

            let Some(map) = self.shared.get(req.group) else {
                return Err(format!("request {r} is in unknown group {}", req.group));
            };
            if req.n >= req.rec.len() || req.n >= self.max_len {
                return Err(format!(
                    "request {r} committed position {} out of range",
                    req.n
                ));
            }
            if req.steps.len() > self.max_in_flight {
                return Err(format!("request {r} has too many steps in flight"));
            }
            let upper = req.n + req.steps.iter().map(|s| s.bound).sum::<usize>();
            if upper > self.max_len {
                return Err(format!("request {r} reserves past max_len"));
            }

            // Steps: the ones that ran and the placed ones are prefixes (C6: a step that ran was
            // placed), and each step that ran continues from the one before it.
            let mut prev_n = req.n;
            let mut prev_len = req.rec.len();
            let mut ran = true;
            let mut placed = true;
            for (j, step) in req.steps.iter().enumerate() {
                if step.bound == 0 || step.bound > self.max_len {
                    return Err(format!("request {r} step {j} has bound {}", step.bound));
                }
                if (step.forwarded && !ran) || (step.placed && !placed) {
                    return Err(format!("request {r} step {j} out of order"));
                }
                if step.forwarded && !step.placed {
                    return Err(format!("request {r} step {j} ran unplaced (C6)"));
                }
                ran &= step.forwarded;
                placed &= step.placed;

                if step.forwarded {
                    let len = prev_len + step.out.len();
                    if step.base != prev_n
                        || step.top != step.base + step.bound
                        || step.committed_pos <= step.base
                        || step.committed_pos > step.top
                        || step.committed_pos >= len
                    {
                        return Err(format!("request {r} step {j} malformed"));
                    }
                    prev_n = step.committed_pos;
                    prev_len = len;
                } else if !step.out.is_empty() {
                    return Err(format!("request {r} step {j} has tokens before it ran"));
                }
            }

            for (c, decl) in self.decls.iter().enumerate() {
                let reach = upper + if req.steps.is_empty() { 0 } else { decl.ahead };
                let append = decl.kind == Kind::Append;
                if req.live[c] == append {
                    return Err(format!("request {r} context {c} private value mismatch"));
                }

                for (k, cell) in req.tab[c].iter().enumerate() {
                    match cell {
                        Cell::Empty => {
                            if append && k * b < reach && (k + 1) * b > req.n {
                                return Err(format!("request {r} ({c}, {k}) unreserved (C9)"));
                            }
                        }
                        Cell::Own => {
                            if !append || k * b >= reach {
                                return Err(format!(
                                    "request {r} ({c}, {k}) private past its reservation (C12)"
                                ));
                            }
                            // A private block within the committed positions (a duplicate a
                            // commit kept, or a block of a request that writes nothing) is one
                            // the window still reads (C13, C14). That a duplicate's key is
                            // published is the ghost part (`pubs`), Verus's to prove.
                            let w = decl.window;
                            if (k + 1) * b <= req.n && w > 0 && (k + 1) * b + w <= req.n {
                                return Err(format!(
                                    "request {r} ({c}, {k}) private and passed by its window (C13)"
                                ));
                            }
                        }
                        Cell::Shared(d) => {
                            if !map.contains_key(d) {
                                return Err(format!(
                                    "request {r} ({c}, {k}) holds a block its group lacks (C5)"
                                ));
                            }
                            if append && (k + 1) * b > req.n {
                                return Err(format!(
                                    "request {r} ({c}, {k}) shares uncommitted positions"
                                ));
                            }
                            if append && decl.window > 0 && (k + 1) * b + decl.window <= req.n {
                                return Err(format!(
                                    "request {r} ({c}, {k}) holds a block its window passed (C14)"
                                ));
                            }
                        }
                    }
                }

                // C2: every committed position the window reads is mapped.
                if append {
                    for i in 0..req.n {
                        let reads = decl.window == 0 || i + decl.window >= req.n;
                        if reads && req.tab[c][i / b] == Cell::Empty {
                            return Err(format!("request {r} context {c} lost position {i} (C2)"));
                        }
                    }
                }
            }
        }

        // Cross-check the O(1) reverse block-id, holder-count, and unheld-named indices against
        // the authoritative tables.
        if self.by_id.len() != ids.len() {
            return Err(format!(
                "by_id index len {} != named shared blocks {}",
                self.by_id.len(),
                ids.len()
            ));
        }
        for (g, map) in self.shared.iter().enumerate() {
            for (digest, entry) in map.iter() {
                if let Some(id) = entry.id
                    && self.by_id.get(&id) != Some(&(g, *digest))
                {
                    return Err(format!("by_id mismatch for block {id} in group {g}"));
                }
            }
        }
        let mut expected_held: Vec<std::collections::HashMap<crate::key::Key, u128>> =
            vec![std::collections::HashMap::new(); self.shared.len()];
        for req in &self.reqs {
            if req.state != RequestState::Running {
                continue;
            }
            for row in &req.tab {
                for cell in row {
                    if let Cell::Shared(d) = cell {
                        *expected_held[req.group].entry(*d).or_default() += 1;
                    }
                }
            }
        }
        for (g, expected) in expected_held.iter().enumerate() {
            if self.held[g].len() != expected.len() {
                return Err(format!(
                    "group {g} held len {} != expected {}",
                    self.held[g].len(),
                    expected.len()
                ));
            }
            for (d, &cnt) in expected {
                if self.held[g].get(d).copied() != Some(cnt) {
                    return Err(format!("group {g} holder count mismatch for {d:?}"));
                }
            }
            let mut expected_unheld: std::collections::HashMap<(crate::key::Key, usize), usize> =
                std::collections::HashMap::new();
            for (d, entry) in self.shared[g].iter() {
                if entry.id.is_some() && !expected.contains_key(d) {
                    *expected_unheld
                        .entry((entry.computation, entry.ctx))
                        .or_default() += 1;
                }
            }
            for (&(computation, ctx), &cnt) in &expected_unheld {
                let got = self.unheld_named[g]
                    .get(&(computation, ctx))
                    .copied()
                    .unwrap_or(0);
                if got != cnt {
                    return Err(format!(
                        "group {g} computation {computation:?} ctx {ctx} unheld_named {got} != expected {cnt}"
                    ));
                }
            }
            for (&(computation, ctx), &cnt) in self.unheld_named[g].iter() {
                if cnt == 0
                    || cnt
                        != expected_unheld
                            .get(&(computation, ctx))
                            .copied()
                            .unwrap_or(0)
                {
                    return Err(format!(
                        "group {g} computation {computation:?} ctx {ctx} extra unheld_named {cnt}"
                    ));
                }
            }
            for ctx in 0..self.decls.len() {
                let expected_cur = expected_unheld
                    .get(&(self.computation, ctx))
                    .copied()
                    .unwrap_or(0);
                if self.unheld_named_count(g, ctx) != expected_cur {
                    return Err(format!(
                        "group {g} ctx {ctx} unheld_named_count {} != expected {expected_cur}",
                        self.unheld_named_count(g, ctx)
                    ));
                }
            }
            let expected_tails = self.shared[g]
                .iter()
                .filter(|(_, e)| e.form == KeyForm::Tail)
                .count();
            if self.tail_count.get(g).copied() != Some(expected_tails) {
                return Err(format!(
                    "group {g} tail_count {:?} != expected {expected_tails}",
                    self.tail_count.get(g)
                ));
            }
        }
        if self.free_hint > self.reqs.len() {
            return Err(format!(
                "free_hint {} > reqs len {}",
                self.free_hint,
                self.reqs.len()
            ));
        }
        for (i, req) in self.reqs.iter().take(self.free_hint).enumerate() {
            if req.state == RequestState::Free {
                return Err(format!(
                    "free_hint {} skipped free slot {i}",
                    self.free_hint
                ));
            }
        }
        Ok(())
    }
}
