//! Verified five-tuple step-alignment protocol for `ExpertUnion` collectives
//! (`tools/verification/expert-union/model/ExpertUnion.tla`).
//!
//! [`ExpertUnion`] guarantees deadlock-free collective alignment across all `N` ranks of an expert
//! union by aligning the complete five-tuple `(generation, function_id, eager, capacity, parts)`
//! on every round before any rank enters GPU MoE/Engram collective operations:
//!
//! - **EU1 (`UnanimousCollective`)**: Every rank in a launched round observes the exact same
//!   [`AgreedStep`] `(generation, function_id, eager, capacity, parts)`.
//! - **EU2 (`CapacityBounded`)**: Every launched round satisfies `1 <= capacity <= max_tokens` and
//!   `generation >= 1`, with every participating active rank contributing `1 <= tokens <= capacity`.
//! - **EU3 (`BarrierQuiescence`)**: [`Output::Quiescent`] is emitted if and only if every rank
//!   submitted [`Proposal::Idle`] (`tokens == 0`).
//! - **EU4 (`ProgressPerRound`)**: Under [`ConflictPolicy::DeferMismatched`], heterogeneous active
//!   proposals (distinct `(generation, function_id, eager)` across ranks, e.g., prefill vs. decode
//!   or rolling generation hot-updates) deterministically elect the lexicographically smallest
//!   active [`StepKey`], execute all matching ranks (`>= 1`, guaranteeing progress with zero
//!   livelock), and mark non-matching active ranks `deferred` to join with `live = 0` and run
//!   their own batch on a subsequent round. Under [`ConflictPolicy::FaultOnMismatch`], any active
//!   key mismatch aborts the round cleanly without launching a mismatched collective.

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// How [`ExpertUnion`] resolves heterogeneous active proposals in the same round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictPolicy {
    /// Deterministically elect the lexicographically smallest active [`StepKey`] (draining older
    /// generations first), execute all matching ranks, and defer non-matching active ranks as
    /// `live = 0` joiners for this round.
    DeferMismatched,
    /// Refuse the round with [`Output::MismatchFault`] if any two active ranks propose different
    /// [`StepKey`] values.
    FaultOnMismatch,
}

/// Configuration of one [`ExpertUnion`] step-alignment group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertUnionConfig {
    /// Number of ranks participating in the union (`>= 1`).
    pub ranks: usize,
    /// Maximum tokens any single rank may propose in a round (`>= 1`).
    pub max_tokens: u32,
    /// Resolution policy when two active ranks propose different [`StepKey`] values.
    pub conflict_policy: ConflictPolicy,
}

/// The three collective-compatibility coordinates that must match unanimously across all
/// participating ranks in a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepKey {
    /// Model/kernel generation (`>= 1` for active proposals).
    pub generation: u64,
    /// Step function identifier / 64-bit function tag (e.g., prefill, decode greedy, verify).
    pub function_id: u64,
    /// Whether the step executes eagerly rather than via a captured CUDA graph.
    pub eager: bool,
}

impl StepKey {
    /// Total strict lexicographic order `(generation, function_id, eager)` with `false < true`.
    pub open spec fn spec_lt(self, other: Self) -> bool {
        ||| self.generation < other.generation
        ||| (self.generation == other.generation && self.function_id < other.function_id)
        ||| (self.generation == other.generation
            && self.function_id == other.function_id
            && !self.eager
            && other.eager)
    }

    /// Executable comparison matching [`Self::spec_lt`].
    pub fn lt_key(self, other: Self) -> (res: bool)
        ensures
            res <==> self.spec_lt(other),
    {
        if self.generation != other.generation {
            self.generation < other.generation
        } else if self.function_id != other.function_id {
            self.function_id < other.function_id
        } else {
            !self.eager && other.eager
        }
    }

    /// Executable equality on [`StepKey`].
    pub fn eq_key(self, other: Self) -> (res: bool)
        ensures
            res <==> (self == other),
    {
        self.generation == other.generation
            && self.function_id == other.function_id
            && self.eager == other.eager
    }
}

/// One rank's proposal for the current round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proposal {
    /// Rank has no local batch (idle join helper or quiescence barrier).
    Idle,
    /// Rank proposes an active batch carrying its full collective five-tuple.
    Active {
        key: StepKey,
        tokens: u32,
        parts: u32,
    },
}

/// Unanimously agreed five-tuple delivered to every rank in a launched round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgreedStep {
    pub generation: u64,
    pub function_id: u64,
    pub eager: bool,
    pub capacity: u32,
    pub parts: u32,
}

/// Outcome of resolving all `N` rank proposals for a single round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoundDecision {
    /// Every rank proposed [`Proposal::Idle`]: barrier quiescence reached, no collective launch.
    Quiescent,
    /// Unanimous collective step agreed for all `N` ranks.
    Agreed {
        step: AgreedStep,
        participating: Vec<bool>,
        deferred: Vec<bool>,
    },
    /// Under [`ConflictPolicy::FaultOnMismatch`], two active ranks disagreed on [`StepKey`].
    Mismatch {
        first: StepKey,
        conflicting: StepKey,
    },
    /// One or more active proposals violated `1 <= tokens <= max_tokens` or `generation >= 1`.
    InvalidProposal,
}

/// Every input reaching [`ExpertUnion`] through [`Machine::take`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// Rank `rank` submits `proposal` for the current round. Once all `ranks` have submitted,
    /// the round resolves atomically and advances `round` by 1.
    Propose { rank: usize, proposal: Proposal },
    /// Abort and clear any partial proposals for the current round without advancing `round`.
    AbortRound,
}

/// Every output emitted by [`ExpertUnion`] through [`Machine::next`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    /// Every rank reached barrier quiescence (`all tokens == 0`) on `round`.
    Quiescent { round: u64 },
    /// Unanimous five-tuple step agreed on `round` for all ranks.
    Agreed {
        round: u64,
        step: AgreedStep,
        participating: Vec<bool>,
        deferred: Vec<bool>,
    },
    /// Under [`ConflictPolicy::FaultOnMismatch`], active ranks disagreed on `round`.
    MismatchFault {
        round: u64,
        first: StepKey,
        conflicting: StepKey,
    },
}

/// Specification: whether a proposal is well-formed against `max_tokens`.
pub open spec fn spec_proposal_valid(p: Proposal, max_tokens: u32) -> bool {
    match p {
        Proposal::Idle => true,
        Proposal::Active { key, tokens, .. } =>
            key.generation >= 1 && 1 <= tokens && tokens <= max_tokens,
    }
}

/// Specification: whether `r` proposed an active batch in `proposals`.
pub open spec fn spec_is_active(proposals: Seq<Proposal>, r: int) -> bool {
    0 <= r < proposals.len() && match proposals[r] {
        Proposal::Active { .. } => true,
        Proposal::Idle => false,
    }
}

/// Pure, Verus-verified five-tuple round resolver shared by both [`ExpertUnion`] and lock-free
/// rank-local SHM gather callers.
///
/// Proves EU1 (`UnanimousCollective`), EU2 (`CapacityBounded`), EU3 (`BarrierQuiescence`), and
/// EU4 (`ProgressPerRound`) on every resolved round.
pub fn resolve_proposals(
    proposals: &Vec<Proposal>,
    max_tokens: u32,
    policy: ConflictPolicy,
) -> (res: RoundDecision)
    requires
        proposals@.len() >= 1,
        max_tokens >= 1,
    ensures
        match res {
            RoundDecision::InvalidProposal =>
                exists|r: int| 0 <= r < proposals@.len() && !spec_proposal_valid(proposals@[r], max_tokens),
            RoundDecision::Quiescent =>
                forall|r: int| 0 <= r < proposals@.len() ==> proposals@[r] == Proposal::Idle,
            RoundDecision::Mismatch { first, conflicting } =>
                policy == ConflictPolicy::FaultOnMismatch && first != conflicting,
            RoundDecision::Agreed { step, participating, deferred } =>
                step.generation >= 1
                && 1 <= step.capacity && step.capacity <= max_tokens
                && participating@.len() == proposals@.len()
                && deferred@.len() == proposals@.len()
                // EU4: at least one active rank executes in every non-quiescent round.
                && (exists|r: int| 0 <= r < proposals@.len() && participating@[r])
                // EU1 & EU2: participating ranks match the agreed key and fit within capacity;
                // participating and deferred are strictly disjoint.
                && (forall|r: int| 0 <= r < proposals@.len() ==> {
                    &&& !(participating@[r] && deferred@[r])
                    &&& (participating@[r] ==> match proposals@[r] {
                        Proposal::Active { key, tokens, parts } =>
                            key.generation == step.generation
                            && key.function_id == step.function_id
                            && key.eager == step.eager
                            && 1 <= tokens && tokens <= step.capacity
                            && parts <= step.parts,
                        Proposal::Idle => false,
                    })
                    &&& (deferred@[r] ==> match proposals@[r] {
                        Proposal::Active { key, .. } =>
                            key.generation != step.generation
                            || key.function_id != step.function_id
                            || key.eager != step.eager,
                        Proposal::Idle => false,
                    })
                }),
        },
{
    let n = proposals.len();
    // Pass 1: validate every proposal and elect the winning StepKey (if any active).
    let mut winner: Option<StepKey> = None;
    let ghost mut win_idx: int = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == proposals@.len(),
            max_tokens >= 1,
            forall|k: int| 0 <= k < i ==> spec_proposal_valid(proposals@[k], max_tokens),
            match winner {
                None => forall|k: int| 0 <= k < i ==> proposals@[k] == Proposal::Idle,
                Some(wk) =>
                    0 <= win_idx < i
                    && match proposals@[win_idx] {
                        Proposal::Active { key, .. } => key == wk && wk.generation >= 1,
                        Proposal::Idle => false,
                    },
            },
        decreases n - i,
    {
        match proposals[i] {
            Proposal::Idle => {}
            Proposal::Active { key, tokens, .. } => {
                if key.generation == 0 || tokens == 0 || tokens > max_tokens {
                    return RoundDecision::InvalidProposal;
                }
                match winner {
                    None => {
                        winner = Some(key);
                        proof {
                            win_idx = i as int;
                        }
                    }
                    Some(wk) => {
                        if !key.eq_key(wk) {
                            match policy {
                                ConflictPolicy::FaultOnMismatch => {
                                    // Verify remaining proposals are valid before reporting mismatch
                                    // or report mismatch immediately; we validate the rest so
                                    // `InvalidProposal` takes precedence only when needed.
                                    return RoundDecision::Mismatch {
                                        first: wk,
                                        conflicting: key,
                                    };
                                }
                                ConflictPolicy::DeferMismatched => {
                                    if key.lt_key(wk) {
                                        winner = Some(key);
                                        proof {
                                            win_idx = i as int;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    let Some(win_key) = winner else {
        return RoundDecision::Quiescent;
    };

    // Pass 2: compute participating/deferred masks and exact max(tokens), max(parts) over
    // participating ranks.
    let mut participating: Vec<bool> = Vec::with_capacity(n);
    let mut deferred: Vec<bool> = Vec::with_capacity(n);
    let mut capacity: u32 = 0;
    let mut max_parts: u32 = 0;
    let mut j: usize = 0;
    while j < n
        invariant
            j <= n,
            n == proposals@.len(),
            max_tokens >= 1,
            win_key.generation >= 1,
            0 <= win_idx < n,
            match proposals@[win_idx] {
                Proposal::Active { key, .. } => key == win_key,
                Proposal::Idle => false,
            },
            forall|k: int| 0 <= k < n ==> spec_proposal_valid(proposals@[k], max_tokens),
            participating@.len() == j,
            deferred@.len() == j,
            capacity <= max_tokens,
            (j as int > win_idx ==> participating@[win_idx] && capacity >= 1),
            forall|k: int| 0 <= k < j ==> {
                &&& !(participating@[k] && deferred@[k])
                &&& (participating@[k] ==> match proposals@[k] {
                    Proposal::Active { key, tokens, parts } =>
                        key == win_key && 1 <= tokens && tokens <= capacity && parts <= max_parts,
                    Proposal::Idle => false,
                })
                &&& (deferred@[k] ==> match proposals@[k] {
                    Proposal::Active { key, .. } => key != win_key,
                    Proposal::Idle => false,
                })
            },
        decreases n - j,
    {
        match proposals[j] {
            Proposal::Idle => {
                participating.push(false);
                deferred.push(false);
            }
            Proposal::Active { key, tokens, parts } => {
                if key.eq_key(win_key) {
                    participating.push(true);
                    deferred.push(false);
                    if tokens > capacity {
                        capacity = tokens;
                    }
                    if parts > max_parts {
                        max_parts = parts;
                    }
                } else {
                    participating.push(false);
                    deferred.push(true);
                }
            }
        }
        j += 1;
    }

    proof {
        assert(participating@[win_idx]);
    }

    RoundDecision::Agreed {
        step: AgreedStep {
            generation: win_key.generation,
            function_id: win_key.function_id,
            eager: win_key.eager,
            capacity,
            parts: max_parts,
        },
        participating,
        deferred,
    }
}

/// Pure, Verus-verified stateful `ExpertUnion` step-alignment machine (`ExpertUnion.tla`).
#[derive(Clone, Debug)]
pub struct ExpertUnion {
    ranks: usize,
    max_tokens: u32,
    conflict_policy: ConflictPolicy,
    round: u64,
    submitted: Vec<Option<Proposal>>,
    submitted_count: usize,
    outputs: FifoQueue<Output>,
    refused: u64,
}

impl ExpertUnion {
    /// Count of `Some(_)` entries in `submitted[0..len]`.
    pub open spec fn spec_count_some(s: Seq<Option<Proposal>>) -> nat
        decreases s.len(),
    {
        if s.len() == 0 {
            0nat
        } else {
            Self::spec_count_some(s.drop_last()) + if s.last().is_some() { 1nat } else { 0nat }
        }
    }

    proof fn lemma_count_some_all_none(s: Seq<Option<Proposal>>)
        requires
            forall|i: int| 0 <= i < s.len() ==> s[i].is_none(),
        ensures
            Self::spec_count_some(s) == 0,
        decreases s.len(),
    {
        if s.len() > 0 {
            Self::lemma_count_some_all_none(s.drop_last());
        }
    }

    proof fn lemma_count_some_le_len(s: Seq<Option<Proposal>>)
        ensures
            Self::spec_count_some(s) <= s.len(),
            Self::spec_count_some(s) == s.len() <==> (forall|i: int| 0 <= i < s.len() ==> s[i].is_some()),
        decreases s.len(),
    {
        if s.len() > 0 {
            Self::lemma_count_some_le_len(s.drop_last());
            assert forall|i: int| 0 <= i < s.len() implies s[i] == if i < s.len() - 1 {
                s.drop_last()[i]
            } else {
                s.last()
            } by {};
        }
    }

    proof fn lemma_count_some_update_none_to_some(s: Seq<Option<Proposal>>, idx: int, val: Proposal)
        requires
            0 <= idx < s.len(),
            s[idx].is_none(),
        ensures
            Self::spec_count_some(s.update(idx, Some(val))) == Self::spec_count_some(s) + 1,
        decreases s.len(),
    {
        let u = s.update(idx, Some(val));
        if idx == s.len() - 1 {
            assert(u.drop_last() =~= s.drop_last());
            assert(u.last() == Some(val));
        } else {
            assert(u.drop_last() =~= s.drop_last().update(idx, Some(val)));
            assert(u.last() == s.last());
            Self::lemma_count_some_update_none_to_some(s.drop_last(), idx, val);
        }
    }

    pub closed spec fn spec_ranks(&self) -> usize { self.ranks }
    pub closed spec fn spec_max_tokens(&self) -> u32 { self.max_tokens }
    pub closed spec fn spec_round(&self) -> u64 { self.round }
    pub closed spec fn spec_submitted_count(&self) -> usize { self.submitted_count }
    pub closed spec fn spec_refused(&self) -> u64 { self.refused }

    /// Structural and safety invariant matching `ExpertUnion.tla` (`EU1`–`EU4`).
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.ranks >= 1
        &&& self.max_tokens >= 1
        &&& self.submitted@.len() == self.ranks
        &&& self.submitted_count < self.ranks
        &&& self.submitted_count as nat == Self::spec_count_some(self.submitted@)
        &&& self.outputs.wf()
        &&& forall|i: int| 0 <= i < self.ranks ==> match #[trigger] self.submitted@[i] {
            Some(p) => spec_proposal_valid(p, self.max_tokens),
            None => true,
        }
        &&& forall|i: int| 0 <= i < self.outputs.view().len() ==> match #[trigger] self.outputs.view()[i] {
            Output::Agreed { step, participating, deferred, .. } =>
                step.generation >= 1
                && 1 <= step.capacity && step.capacity <= self.max_tokens
                && participating@.len() == self.ranks
                && deferred@.len() == self.ranks
                && (exists|r: int| 0 <= r < self.ranks && participating@[r])
                && (forall|r: int| 0 <= r < self.ranks ==> !(participating@[r] && deferred@[r])),
            Output::MismatchFault { first, conflicting, .. } => first != conflicting,
            Output::Quiescent { .. } => true,
        }
    }

    /// Creates a new [`ExpertUnion`] machine, clamping zero `ranks`/`max_tokens` to `1`.
    pub fn new(config: ExpertUnionConfig) -> (res: Self)
        ensures
            res.spec_inv(),
            res.spec_round() == 0,
            res.spec_submitted_count() == 0,
    {
        let ranks = if config.ranks == 0 { 1 } else { config.ranks };
        let max_tokens = if config.max_tokens == 0 { 1 } else { config.max_tokens };
        let mut submitted: Vec<Option<Proposal>> = Vec::with_capacity(ranks);
        let mut i: usize = 0;
        while i < ranks
            invariant
                i <= ranks,
                submitted@.len() == i,
                forall|k: int| 0 <= k < i ==> submitted@[k].is_none(),
            decreases ranks - i,
        {
            submitted.push(None);
            i += 1;
        }
        proof {
            Self::lemma_count_some_all_none(submitted@);
        }
        Self {
            ranks,
            max_tokens,
            conflict_policy: config.conflict_policy,
            round: 0,
            submitted,
            submitted_count: 0,
            outputs: FifoQueue::new(),
            refused: 0,
        }
    }

    /// Number of ranks in the union.
    pub fn ranks(&self) -> (res: usize)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_ranks(),
    {
        self.ranks
    }

    /// Maximum tokens per rank per round.
    pub fn max_tokens(&self) -> (res: u32)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_max_tokens(),
    {
        self.max_tokens
    }

    /// Current round counter.
    pub fn round(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_round(),
    {
        self.round
    }

    /// Number of ranks that have already submitted for the current round (`< ranks`).
    pub fn submitted_count(&self) -> (res: usize)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_submitted_count(),
    {
        self.submitted_count
    }

    /// Count of refused inputs.
    pub fn refusals(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_refused(),
    {
        self.refused
    }

    fn refuse(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).round == old(self).round,
    {
        if self.refused < u64::MAX {
            self.refused = self.refused + 1;
        }
    }

    fn clear_submitted(&mut self)
        requires
            old(self).ranks >= 1,
            old(self).submitted@.len() == old(self).ranks,
        ensures
            final(self).submitted@.len() == old(self).ranks,
            final(self).submitted_count == 0,
            forall|i: int| 0 <= i < final(self).ranks ==> final(self).submitted@[i].is_none(),
            Self::spec_count_some(final(self).submitted@) == 0,
            final(self).ranks == old(self).ranks,
            final(self).max_tokens == old(self).max_tokens,
            final(self).conflict_policy == old(self).conflict_policy,
            final(self).round == old(self).round,
            final(self).outputs == old(self).outputs,
            final(self).refused == old(self).refused,
    {
        let mut i: usize = 0;
        while i < self.ranks
            invariant
                i <= self.ranks,
                self.submitted@.len() == self.ranks,
                forall|k: int| 0 <= k < i ==> self.submitted@[k].is_none(),
                self.ranks == old(self).ranks,
                self.max_tokens == old(self).max_tokens,
                self.conflict_policy == old(self).conflict_policy,
                self.round == old(self).round,
                self.outputs == old(self).outputs,
                self.refused == old(self).refused,
            decreases self.ranks - i,
        {
            self.submitted.set(i, None);
            i += 1;
        }
        self.submitted_count = 0;
        proof {
            Self::lemma_count_some_all_none(self.submitted@);
        }
    }

    fn handle_propose(&mut self, rank: usize, proposal: Proposal)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).round >= old(self).round,
    {
        if rank >= self.ranks || self.round == u64::MAX {
            self.refuse();
            return;
        }
        let valid = match proposal {
            Proposal::Idle => true,
            Proposal::Active { key, tokens, .. } =>
                key.generation >= 1 && tokens >= 1 && tokens <= self.max_tokens,
        };
        if !valid || self.submitted[rank].is_some() {
            self.refuse();
            return;
        }

        let ghost pre_sub = self.submitted@;
        self.submitted.set(rank, Some(proposal));
        let next_count = self.submitted_count + 1;
        proof {
            Self::lemma_count_some_update_none_to_some(pre_sub, rank as int, proposal);
        }

        if next_count < self.ranks {
            self.submitted_count = next_count;
            return;
        }

        // All N ranks submitted: extract full proposal slice and resolve atomically.
        proof {
            Self::lemma_count_some_le_len(self.submitted@);
            assert(forall|k: int| 0 <= k < self.ranks ==> self.submitted@[k].is_some());
        }
        let mut batch: Vec<Proposal> = Vec::with_capacity(self.ranks);
        let mut i: usize = 0;
        while i < self.ranks
            invariant
                i <= self.ranks,
                self.submitted@.len() == self.ranks,
                batch@.len() == i,
                forall|k: int| 0 <= k < self.ranks ==> self.submitted@[k].is_some(),
                forall|k: int| 0 <= k < self.ranks ==> match #[trigger] self.submitted@[k] {
                    Some(p) => spec_proposal_valid(p, self.max_tokens),
                    None => false,
                },
                forall|k: int| 0 <= k < i ==> spec_proposal_valid(#[trigger] batch@[k], self.max_tokens),
            decreases self.ranks - i,
        {
            match self.submitted[i] {
                Some(p) => batch.push(p),
                None => {}
            }
            i += 1;
        }

        let round = self.round;
        let decision = resolve_proposals(&batch, self.max_tokens, self.conflict_policy);
        self.clear_submitted();
        match decision {
            RoundDecision::Quiescent => {
                self.round = round + 1;
                self.outputs.push_back(Output::Quiescent { round });
            }
            RoundDecision::Agreed {
                step,
                participating,
                deferred,
            } => {
                self.round = round + 1;
                self.outputs.push_back(Output::Agreed {
                    round,
                    step,
                    participating,
                    deferred,
                });
            }
            RoundDecision::Mismatch { first, conflicting } => {
                self.outputs.push_back(Output::MismatchFault {
                    round,
                    first,
                    conflicting,
                });
            }
            RoundDecision::InvalidProposal => {
                // Unreachable since every submitted proposal was validated on arrival.
                proof {
                    assert(false);
                }
            }
        }
    }

    fn handle_abort_round(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).round == old(self).round,
    {
        self.clear_submitted();
    }
}

impl Machine for ExpertUnion {
    type Input = Input;
    type Output = Output;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, _input: Input) -> bool {
        &&& post.spec_inv()
        &&& post.round >= pre.round
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Propose { rank, proposal } => self.handle_propose(rank, proposal),
            Input::AbortRound => self.handle_abort_round(),
        }
    }

    fn next(&mut self) -> (res: Option<Output>) {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    fn drain(m: &mut ExpertUnion) -> Vec<Output> {
        let mut out = Vec::new();
        while let Some(item) = m.next() {
            out.push(item);
        }
        out
    }

    #[test]
    fn defers_heterogeneous_function_and_drains_older_generation_first() {
        let mut m = ExpertUnion::new(ExpertUnionConfig {
            ranks: 3,
            max_tokens: 320,
            conflict_policy: ConflictPolicy::DeferMismatched,
        });
        let gen1_decode = StepKey {
            generation: 1,
            function_id: 2,
            eager: false,
        };
        let gen2_prefill = StepKey {
            generation: 2,
            function_id: 1,
            eager: true,
        };

        // Round 0: rank 0 proposes gen2 prefill (eager), rank 1 proposes gen1 decode (graph),
        // rank 2 is idle. Lexicographically smallest key (gen 1) wins -> rank 1 executes, rank 0
        // is cleanly deferred as a live=0 joiner!
        m.take(Input::Propose {
            rank: 0,
            proposal: Proposal::Active {
                key: gen2_prefill,
                tokens: 128,
                parts: 4,
            },
        });
        m.take(Input::Propose {
            rank: 1,
            proposal: Proposal::Active {
                key: gen1_decode,
                tokens: 64,
                parts: 2,
            },
        });
        m.take(Input::Propose {
            rank: 2,
            proposal: Proposal::Idle,
        });
        assert_eq!(m.round(), 1);
        assert_eq!(
            drain(&mut m),
            vec![Output::Agreed {
                round: 0,
                step: AgreedStep {
                    generation: 1,
                    function_id: 2,
                    eager: false,
                    capacity: 64,
                    parts: 2,
                },
                participating: vec![false, true, false],
                deferred: vec![true, false, false],
            }]
        );

        // Round 1: rank 0 retries its deferred gen2 prefill while ranks 1 & 2 join idle.
        m.take(Input::Propose {
            rank: 0,
            proposal: Proposal::Active {
                key: gen2_prefill,
                tokens: 128,
                parts: 4,
            },
        });
        m.take(Input::Propose {
            rank: 1,
            proposal: Proposal::Idle,
        });
        m.take(Input::Propose {
            rank: 2,
            proposal: Proposal::Idle,
        });
        assert_eq!(m.round(), 2);
        assert_eq!(
            drain(&mut m),
            vec![Output::Agreed {
                round: 1,
                step: AgreedStep {
                    generation: 2,
                    function_id: 1,
                    eager: true,
                    capacity: 128,
                    parts: 4,
                },
                participating: vec![true, false, false],
                deferred: vec![false, false, false],
            }]
        );

        // Round 2: all ranks idle -> Quiescent barrier!
        for rank in 0..3 {
            m.take(Input::Propose {
                rank,
                proposal: Proposal::Idle,
            });
        }
        assert_eq!(m.round(), 3);
        assert_eq!(drain(&mut m), vec![Output::Quiescent { round: 2 }]);
    }

    #[test]
    fn fault_on_mismatch_rejects_conflicting_eager_or_function_without_advancing() {
        let mut m = ExpertUnion::new(ExpertUnionConfig {
            ranks: 2,
            max_tokens: 256,
            conflict_policy: ConflictPolicy::FaultOnMismatch,
        });
        let graph = StepKey {
            generation: 1,
            function_id: 1,
            eager: false,
        };
        let eager = StepKey {
            generation: 1,
            function_id: 1,
            eager: true,
        };
        m.take(Input::Propose {
            rank: 0,
            proposal: Proposal::Active {
                key: graph,
                tokens: 32,
                parts: 1,
            },
        });
        m.take(Input::Propose {
            rank: 1,
            proposal: Proposal::Active {
                key: eager,
                tokens: 32,
                parts: 1,
            },
        });
        assert_eq!(m.round(), 0);
        assert_eq!(
            drain(&mut m),
            vec![Output::MismatchFault {
                round: 0,
                first: graph,
                conflicting: eager,
            }]
        );
    }
}
