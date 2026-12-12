------------------------- MODULE RevisionsInductive -------------------------
(***************************************************************************)
(* The inductive invariant of `Revisions` under no hazard (`Design`):      *)
(* `IndInv` holds initially, is preserved by every step of `Next`, and     *)
(* implies C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`)    *)
(* and `TypeOK`. `CurrentCommitted` is stated over the ghost `failed`,     *)
(* which `FailedInv` ties to the daemon's ends.                            *)
(***************************************************************************)
EXTENDS RevisionsSafety

Design == Hazards = {}

Sizes == MaxRevision \in Nat

RevResults == {"converging", "converged", "rolled_back", "abandoned"}
EndPhases == {"committed", "rolled_back", "abandoned"}

DaemonShape(x) ==
    x = [active |-> x.active, u |-> x.u, ended |-> x.ended, unavailable |-> x.unavailable,
         retire |-> x.retire, held |-> x.held, recs |-> x.recs, trial |-> x.trial, cur |-> x.cur,
         revs |-> x.revs, asked |-> x.asked, ticket |-> x.ticket, cont |-> x.cont,
         retention |-> x.retention, retirement |-> x.retirement, refusals |-> x.refusals]

TypeInv ==
    /\ TypeOK
    /\ DaemonShape(d)
    /\ d.active \in BOOLEAN
    /\ d.cur \in 0..MaxRevision
    /\ DOMAIN d.revs \subseteq 1..MaxRevision
    /\ \A n \in DOMAIN d.revs : d.revs[n] \in [result : RevResults]
    /\ d.ended \in Seq((0..MaxRevision) \X EndPhases)

\* The update in flight: its revision and phase; the update of `current` in flight is committed.
FlightInv ==
    /\ d.active => d.u.n \in 1..MaxRevision /\ d.u.phase \in {"trial", "committed"}
    /\ d.active /\ d.cur # 0 /\ d.u.n = d.cur => d.u.phase = "committed"

\* The ghost of the failed updates is what the daemon's ends state of the revisions' updates
\* (under `Design` the daemon keeps every end), and `current`'s update did not fail.
FailedInv == failed = {n \in 1..MaxRevision : UpdateFailed(d, n)}
CommittedEnds == d.cur # 0 => ~UpdateFailed(d, d.cur)

IndInv ==
    /\ TypeInv
    /\ FlightInv
    /\ CurrentConverged
    /\ CommittedEnds
    /\ FailedInv
    /\ ServesCurrent
=============================================================================
