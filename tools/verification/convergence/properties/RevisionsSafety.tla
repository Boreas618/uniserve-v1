--------------------------- MODULE RevisionsSafety ---------------------------
(***************************************************************************)
(* C1, revisions: `current` names only a stored, converged revision        *)
(* (`CurrentConverged`) whose update neither rolled back nor was abandoned *)
(* (`CurrentCommitted`); the deployment executes the stored package of     *)
(* `current`, a start after a crash included (`ServesCurrent`).            *)
(***************************************************************************)
EXTENDS Revisions

TypeOK ==
    /\ serves \in 0..MaxRevision
    /\ leader \in BOOLEAN

CurrentConverged ==
    d.cur # 0 => /\ d.cur \in DOMAIN d.revs
                 /\ d.revs[d.cur].result = "converged"

CurrentCommitted == d.cur # 0 => ~UpdateFailed(d, d.cur)

ServesCurrent == leader => serves = d.cur
=============================================================================
