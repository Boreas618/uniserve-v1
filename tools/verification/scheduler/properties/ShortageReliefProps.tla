-------------------------- MODULE ShortageReliefProps --------------------------
(***************************************************************************)
(* Properties and reachability witnesses of `ShortageRelief`:              *)
(*                                                                         *)
(*   SR1 `NoFalsePreempt`: no Relieve preempts or yields a running request *)
(*       while unheld + in-flight relief supply already covers the         *)
(*       outstanding claims plus its own lack.                             *)
(*   SR2 `CreditConservative`: relief credit stays scoped to unanswered    *)
(*       Grows and never exceeds the net freed-minus-claimed balance.      *)
(*   SR3 `EvictChunked`: every Evict request in `sq` is non-empty and at   *)
(*       most `EvictChunk` keys.                                           *)
(*   SR4 `NoDupEvict`: every unheld cached block is evicted at most once;  *)
(*       `unheld`, `pendingEvicts`, and all Evict batches in `sq` are      *)
(*       pairwise disjoint subsets of `cached`.                            *)
(*   SR5 `Progress`: every request in the concurrent wave reaches `done`   *)
(*       under `FairSpec`.                                                 *)
(***************************************************************************)
EXTENDS ShortageRelief

AllReqs ==
    [t : {"grow"}, r : Reqs]
    \cup [t : {"evict"}, keys : SUBSET Blocks]
    \cup [t : {"release"}, r : Reqs]

TypeOK ==
    /\ free \in 0..Units
    /\ cached \subseteq Blocks
    /\ unheld \subseteq Blocks
    /\ pendingEvicts \subseteq Blocks
    /\ sq \in Seq(AllReqs)
    /\ shortAns \subseteq Reqs
    /\ st \in [Reqs -> {"run", "grow", "short", "yield", "placed", "releasing", "preempted", "done"}]
    /\ inflight \in [Reqs -> BOOLEAN]
    /\ batched \subseteq Reqs
    /\ credited \in [Reqs -> Nat]
    /\ totalFreed \in Nat
    /\ totalRelieved \in Nat
    /\ claimedSinceDrain \in Nat
    /\ falsePreempt \in BOOLEAN
    /\ creditHits \in Nat
    /\ multiChunk \in BOOLEAN
    /\ yieldPreempts \in Nat

\* SR1: no false preemption while unheld + in-flight relief covers the deficit.
NoFalsePreempt == ~falsePreempt

\* SR2: credit stays scoped to unanswered Grows and bounded by net surplus.
CreditConservative ==
    /\ totalRelieved <= totalFreed
    /\ \A r \in Reqs : st[r] # "grow" => credited[r] = 0
    /\ \A r \in Reqs : st[r] = "grow" => credited[r] <= totalFreed - totalRelieved

\* SR3: every Evict submission is non-empty and bounded by EvictChunk.
EvictChunked ==
    \A i \in 1..Len(sq) :
        sq[i].t = "evict" =>
            Cardinality(sq[i].keys) >= 1 /\ Cardinality(sq[i].keys) <= EvictChunk

\* SR4: no duplicate eviction; unheld, pendingEvicts, and queued Evict batches
\* are pairwise disjoint subsets of `cached`.
NoDupEvict ==
    /\ unheld \subseteq cached
    /\ pendingEvicts \subseteq cached
    /\ unheld \cap pendingEvicts = {}
    /\ \A i \in 1..Len(sq) :
          sq[i].t = "evict" =>
             /\ sq[i].keys \subseteq cached
             /\ sq[i].keys \cap unheld = {}
             /\ sq[i].keys \cap pendingEvicts = {}
    /\ \A i, j \in 1..Len(sq) :
          i # j /\ sq[i].t = "evict" /\ sq[j].t = "evict" =>
             sq[i].keys \cap sq[j].keys = {}

\* Unit conservation across pool free units, cached blocks, and request holds.
UnitsConserved ==
    free + Cardinality(cached)
      + SumReqs(LAMBDA r : st[r] \in {"run", "grow", "short", "yield", "releasing"}, LAMBDA r : Held[r])
      + SumReqs(LAMBDA r : st[r] = "placed", LAMBDA r : Held[r] + Lack[r])
    = Units

Safety == NoFalsePreempt /\ CreditConservative /\ EvictChunked /\ NoDupEvict /\ UnitsConserved

\* SR5: liveness under FairSpec (checked by `LIVE=1 tlc.sh`).
Progress == \A r \in Reqs : <>(st[r] = "done")

-----------------------------------------------------------------------------
(* Reachability witnesses (each violated by TLC under the design).         *)

NoCreditHit == creditHits = 0
NoMultiChunkEvict == ~multiChunk
NoYieldPreempt == yieldPreempts = 0
NoAllDone == \E r \in Reqs : st[r] # "done"

=============================================================================
