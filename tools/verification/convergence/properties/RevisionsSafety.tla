--------------------------- MODULE RevisionsSafety ---------------------------
(***************************************************************************)
(* C1, revisions: `current` names only a converged revision whose lock is  *)
(* written (`CurrentConverged`); the module revisions the lock of          *)
(* `current` and of a converging revision name are on disk                 *)
(* (`LocksOnDisk`); the deployment executes only installed module          *)
(* revisions (`RunsOnDisk`), and, with no change converging, exactly what  *)
(* `current`'s lock names, a start after a crash included (`RunsCurrent`). *)
(***************************************************************************)
EXTENDS Revisions

TypeOK ==
    /\ store \subseteq Modules /\ runs \subseteq Modules /\ fixed \subseteq Modules
    /\ leader \in BOOLEAN

CurrentConverged ==
    d.cur # 0 => /\ d.cur \in DOMAIN d.revs
                 /\ d.revs[d.cur].result = "converged"
                 /\ d.revs[d.cur].locked

LocksOnDisk ==
    \A n \in ({d.cur} \cup Converging) \cap DOMAIN locks : locks[n] \subseteq store

RunsOnDisk == leader => runs \subseteq store

RunsCurrent ==
    leader /\ Converging = {} /\ d.cur # 0 /\ d.cur \in DOMAIN locks => runs = locks[d.cur]
=============================================================================
