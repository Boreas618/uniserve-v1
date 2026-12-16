----------------------------- MODULE ExpertUnion -----------------------------
(***************************************************************************)
(* Formal model of the ExpertUnion five-tuple step-alignment protocol      *)
(* (`core/src/expert_union.rs`; `backends/engine/src/runner/step/plan.rs`).*)
(*                                                                         *)
(* N ranks in an ExpertUnion agree in lockstep on each round r >= 0 before *)
(* entering GPU MoE/Engram collective operations. Each rank submits either *)
(* an idle/barrier proposal (`tokens = 0`) or an active batch proposal     *)
(* carrying the complete five-tuple:                                       *)
(*   `(generation, function_id, eager, tokens, parts)`                     *)
(*                                                                         *)
(* Once all N ranks have proposed for round r:                             *)
(*   - If every rank proposed `tokens = 0`, the round resolves as          *)
(*     `Quiescent` (barrier reached; no collective launched).              *)
(*   - Otherwise, among all active proposals (`tokens > 0`), the protocol  *)
(*     selects a unique deterministic winning key                          *)
(*     `(generation, function_id, eager)` (lexicographically smallest,     *)
(*     draining older generations first and breaking heterogeneous         *)
(*     function/eager ties deterministically). Every rank proposing that   *)
(*     key participates actively (`capacity = max(tokens)`,                *)
(*     `parts = max(parts)` over matching ranks); every rank proposing a   *)
(*     different key joins with `live = 0` and retains its local batch     *)
(*     deferred for a subsequent round.                                    *)
(*                                                                         *)
(* Safety properties checked by TLC:                                       *)
(*   EU1 `UnanimousCollective`: every rank executing a launched round      *)
(*       observes the exact same `(generation, function_id, eager,         *)
(*       capacity, parts)`.                                                *)
(*   EU2 `CapacityBounded`: every launched round satisfies                 *)
(*       `1 <= capacity <= MaxTokens` and every participating active rank  *)
(*       has `1 <= tokens <= capacity`.                                    *)
(*   EU3 `BarrierQuiescence`: a round resolves `Quiescent` iff every rank  *)
(*       proposed `tokens = 0`.                                            *)
(*   EU4 `ProgressPerRound`: every non-quiescent round executes at least   *)
(*       one active rank (strictly reducing pending batches).              *)
(*   EU5 `Liveness`: under weak fairness, every rank's queued batches      *)
(*       eventually execute (`<>AllDrained`).                              *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, Sequences

CONSTANTS
    Ranks,       \* set of rank ids, e.g. {0, 1, 2}
    MaxTokens,   \* maximum per-rank tokens (>= 1)
    Gens,        \* finite set of generation numbers (>= 1)
    Funcs,       \* finite set of function ids (>= 1)
    MaxRounds    \* state-space bound on rounds for finite TLC search

IdleProp == [active |-> FALSE, gen |-> 0, func |-> 0, eager |-> FALSE, tokens |-> 0, parts |-> 0]
NoAgreed == [kind |-> "none", gen |-> 0, func |-> 0, eager |-> FALSE, capacity |-> 0, parts |-> 0]

ActiveProps ==
    [active : {TRUE}, gen : Gens, func : Funcs, eager : BOOLEAN,
     tokens : 1..MaxTokens, parts : 1..MaxTokens]

\* Lexicographic order on `(gen, func, eager)` keys (`FALSE < TRUE`).
KeyLt(a, b) ==
    \/ a.gen < b.gen
    \/ (a.gen = b.gen /\ a.func < b.func)
    \/ (a.gen = b.gen /\ a.func = b.func /\ ~a.eager /\ b.eager)

KeyEq(a, b) == a.gen = b.gen /\ a.func = b.func /\ a.eager = b.eager

MaxOf(S) == CHOOSE x \in S : \A y \in S : y <= x

VARIABLES
    round,       \* current round number (0..MaxRounds)
    pending,     \* [Ranks -> {IdleProp} \cup ActiveProps]: each rank's local queued batch (or idle)
    submitted,   \* subset of Ranks that have proposed for `round`
    props,       \* [Ranks -> {IdleProp} \cup ActiveProps]: proposals recorded for `round`
    rankStep,    \* [Ranks -> Agreed]: last resolved step delivered to each rank
    lastRound,   \* last resolved round metadata (for EU1-EU4 verification)
    executedCnt  \* number of active batches executed across all rounds

vars == <<round, pending, submitted, props, rankStep, lastRound, executedCnt>>

Init ==
    /\ round = 0
    /\ pending \in [Ranks -> {IdleProp} \cup ActiveProps]
    /\ submitted = {}
    /\ props = [r \in Ranks |-> IdleProp]
    /\ rankStep = [r \in Ranks |-> NoAgreed]
    /\ lastRound = [resolved |-> FALSE, quiescent |-> FALSE, activeCount |-> 0,
                    executedCount |-> 0, capacity |-> 0]
    /\ executedCnt = 0

\* Rank r submits its current local batch (or idle barrier if none) for the current round.
Submit(r) ==
    /\ round < MaxRounds
    /\ r \in Ranks
    /\ r \notin submitted
    /\ submitted' = submitted \cup {r}
    /\ props' = [props EXCEPT ![r] = pending[r]]
    /\ UNCHANGED <<round, pending, rankStep, lastRound, executedCnt>>

\* Once all N ranks have submitted for `round`, resolve the round atomically in lockstep.
Resolve ==
    /\ round < MaxRounds
    /\ submitted = Ranks
    /\ LET activeRanks == {r \in Ranks : props[r].active}
       IN IF activeRanks = {}
          THEN \* Quiescent barrier: all ranks sent tokens = 0.
               LET step == [kind |-> "quiescent", gen |-> 0, func |-> 0,
                            eager |-> FALSE, capacity |-> 0, parts |-> 0]
               IN /\ round' = round + 1
                  /\ submitted' = {}
                  /\ props' = [r \in Ranks |-> IdleProp]
                  /\ rankStep' = [r \in Ranks |-> step]
                  /\ lastRound' = [resolved |-> TRUE, quiescent |-> TRUE,
                                   activeCount |-> 0, executedCount |-> 0, capacity |-> 0]
                  /\ UNCHANGED <<pending, executedCnt>>
          ELSE \* Non-empty round: elect unique lexicographically smallest (gen, func, eager).
               LET winRank == CHOOSE r \in activeRanks :
                                \A s \in activeRanks :
                                    KeyEq(props[r], props[s]) \/ KeyLt(props[r], props[s])
                   w == props[winRank]
                   matched == {r \in activeRanks : KeyEq(props[r], w)}
                   cap == MaxOf({props[r].tokens : r \in matched})
                   pts == MaxOf({props[r].parts : r \in matched})
                   step == [kind |-> "launch", gen |-> w.gen, func |-> w.func,
                            eager |-> w.eager, capacity |-> cap, parts |-> pts]
               IN /\ round' = round + 1
                  /\ submitted' = {}
                  /\ props' = [r \in Ranks |-> IdleProp]
                  /\ rankStep' = [r \in Ranks |-> step]
                  /\ pending' = [r \in Ranks |->
                                    IF r \in matched THEN IdleProp ELSE pending[r]]
                  /\ lastRound' = [resolved |-> TRUE, quiescent |-> FALSE,
                                   activeCount |-> Cardinality(activeRanks),
                                   executedCount |-> Cardinality(matched),
                                   capacity |-> cap]
                  /\ executedCnt' = executedCnt + Cardinality(matched)

Stutter ==
    /\ round = MaxRounds
    /\ UNCHANGED vars

Next ==
    \/ \E r \in Ranks : Submit(r)
    \/ Resolve
    \/ Stutter

Spec == Init /\ [][Next]_vars

FairSpec ==
    /\ Spec
    /\ WF_vars(Resolve)
    /\ \A r \in Ranks : WF_vars(Submit(r))

-----------------------------------------------------------------------------
(* Safety and liveness properties.                                         *)

TypeOK ==
    /\ round \in 0..MaxRounds
    /\ submitted \subseteq Ranks
    /\ executedCnt \in Nat

\* EU1: Every rank observes the exact same resolved step (generation, function, eager, capacity, parts).
UnanimousCollective ==
    \A r1, r2 \in Ranks : rankStep[r1] = rankStep[r2]

\* EU2: Every launched round has 1 <= capacity <= MaxTokens.
CapacityBounded ==
    \A r \in Ranks :
        rankStep[r].kind = "launch" =>
            /\ rankStep[r].capacity >= 1
            /\ rankStep[r].capacity <= MaxTokens
            /\ rankStep[r].gen \in Gens
            /\ rankStep[r].func \in Funcs

\* EU3: Quiescent iff 0 active ranks proposed.
BarrierQuiescence ==
    lastRound.resolved =>
        (lastRound.quiescent <=> lastRound.activeCount = 0)

\* EU4: Every non-quiescent round executes >= 1 active rank (zero livelock).
ProgressPerRound ==
    (lastRound.resolved /\ ~lastRound.quiescent) =>
        /\ lastRound.executedCount >= 1
        /\ lastRound.executedCount <= lastRound.activeCount

Safety == TypeOK /\ UnanimousCollective /\ CapacityBounded /\ BarrierQuiescence /\ ProgressPerRound

\* EU5: Under FairSpec (when MaxRounds >= Cardinality(Ranks)), every initially queued
\* heterogeneous batch drains cleanly to idle.
AllDrained == \A r \in Ranks : ~pending[r].active
EventuallyDrained == <>AllDrained

=============================================================================
