--------------------------- MODULE RevisionsSafety ---------------------------
(***************************************************************************)
(* C1, revisions: `current` names only a stored, converged revision        *)
(* (`CurrentConverged`) whose update neither rolled back nor was abandoned *)
(* (`CurrentCommitted`); the deployment executes the stored package of     *)
(* `current`, a start after a crash included (`ServesCurrent`). A change   *)
(* ends unconverged only while no other committed update is in flight: it  *)
(* waits for that update to end (`WaitsForCommitted`).                    *)
(*                                                                         *)
(* C11, a committed revision is never reverted: `current` only moves to a *)
(* later revision, across a leader's crash and a handover of the leader   *)
(* role alike (`CurrentKept`).                                             *)
(***************************************************************************)
EXTENDS Revisions

TypeOK ==
    /\ serves \in 0..MaxRevision
    /\ leader \in BOOLEAN
    /\ failed \subseteq 1..MaxRevision

CurrentConverged ==
    d.cur # 0 => /\ d.cur \in DOMAIN d.revs
                 /\ d.revs[d.cur].result = "converged"

\* Stated over the ghost of every failed update, which no bound of the daemon's ends trims.
CurrentCommitted == d.cur # 0 => d.cur \notin failed

ServesCurrent == leader => serves = d.cur

WaitsForCommitted ==
    [][\A n \in DOMAIN d.revs :
         (d.revs[n].result = "converging" /\ n \in DOMAIN d'.revs /\ d'.revs[n].result = "rolled_back")
            => ~(d.active /\ d.u.n # n /\ d.u.phase = "committed")]_vars

CurrentKept == [][d'.cur >= d.cur]_vars
=============================================================================
