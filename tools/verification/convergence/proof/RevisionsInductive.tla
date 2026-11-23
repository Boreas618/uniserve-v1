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
    /\ d.active \in BOOLEAN
    /\ d.cur \in 0..MaxRevision
    /\ DOMAIN d.revs \subseteq 1..MaxRevision
    /\ \A n \in DOMAIN d.revs : d.revs[n] \in [result : RevResults]
    /\ d.ended \in Seq((1..MaxRevision) \X EndPhases)

\* The update in flight: its revision and phase; the update of `current` in flight is committed.
FlightInv ==
    /\ d.active => d.u.n \in 1..MaxRevision /\ d.u.phase \in {"trial", "committed"}
    /\ d.active /\ d.cur # 0 /\ d.u.n = d.cur => d.u.phase = "committed"

IndInv ==
    /\ TypeInv
    /\ FlightInv
    /\ CurrentConverged
    /\ CurrentCommitted
    /\ ServesCurrent
=============================================================================
