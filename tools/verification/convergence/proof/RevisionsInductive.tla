------------------------- MODULE RevisionsInductive -------------------------
(***************************************************************************)
(* The inductive invariant of `Revisions` under no hazard (`Design`):      *)
(* `IndInv` holds initially, is preserved by every step of `Next`, and     *)
(* implies C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`)    *)
(* and `TypeOK`.                                                           *)
(***************************************************************************)
EXTENDS RevisionsSafety

Design == Hazards = {}

Sizes == MaxRevision \in Nat

RevResults == {"converging", "converged", "rolled_back", "abandoned"}
EndPhases == {"committed", "rolled_back", "abandoned"}

DaemonShape(x) ==
    x = [active |-> x.active, u |-> x.u, ended |-> x.ended, unavailable |-> x.unavailable,
         retire |-> x.retire, recs |-> x.recs, trial |-> x.trial, cur |-> x.cur, revs |-> x.revs,
         asked |-> x.asked, ticket |-> x.ticket, cont |-> x.cont, retention |-> x.retention,
         refusals |-> x.refusals]

TypeInv ==
    /\ TypeOK
    /\ DaemonShape(d)
    /\ d.active = FALSE
    /\ d.cur \in 0..MaxRevision
    /\ DOMAIN d.revs \subseteq 1..MaxRevision
    /\ \A n \in DOMAIN d.revs : d.revs[n] \in [result : RevResults]
    /\ d.ended \in Seq((1..MaxRevision) \X EndPhases)

IndInv ==
    /\ TypeInv
    /\ CurrentConverged
    /\ CurrentCommitted
    /\ ServesCurrent
=============================================================================
