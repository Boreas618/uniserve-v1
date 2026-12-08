------------------------------ MODULE Revisions ------------------------------
(***************************************************************************)
(* The deployment's revisions on disk under a leader that may crash at any *)
(* step: the state directory (`backends/daemon/src/package/revision.rs`,   *)
(* as `backends/daemon/src/supervision/service/mod.rs` drives it).                      *)
(*                                                                         *)
(* A change writes its revision (its package in `source/`), and its update *)
(* (`Updater.tla`, abstracted here to the phase it is in and how it ended) *)
(* commits or does not; a change whose update committed, while the update  *)
(* is still in flight or once it ended, or that took effect without one,   *)
(* converges, which makes it `current`, and the deployment serves its      *)
(* package; one that did not ends, and `current` stays. A leader that      *)
(* starts again abandons the revision that converged and starts the        *)
(* deployment from the stored package of `current`. The state directory    *)
(* may prune revisions but `current` and the converging one. The revision  *)
(* steps are `Updater.tla`'s (`Step`), so the implementation is checked    *)
(* against the same steps.                                                 *)
(***************************************************************************)
EXTENDS Updater

CONSTANT MaxRevision    \* the revisions the model writes

VARIABLES
    d,          \* the leader daemon's state (`Updater.tla`), of which the revisions and the
                \* ended updates matter here
    serves,     \* the revision whose stored package the deployment executes, 0 for none
    leader,     \* whether the leader daemon runs
    failed      \* ghost: the updates that rolled back or were abandoned, as they ended

vars == <<d, serves, leader, failed>>

Converging == {n \in DOMAIN d.revs : d.revs[n].result = "converging"}

Newest(ns) == CHOOSE x \in ns : \A y \in ns : y <= x

Init ==
    /\ d = InitDaemon([e \in {} |-> 0])
    /\ serves = 0
    /\ leader = TRUE
    /\ failed = {}

\* A change (a `PUT`, a controller's output, or a start of another package) writes the next
\* revision.
Begin ==
    LET next == IF DOMAIN d.revs = {} THEN d.cur + 1 ELSE Newest(DOMAIN d.revs) + 1
    IN /\ leader /\ Converging = {} /\ next <= MaxRevision
       /\ d' = Step(d, [k |-> "begin", rev |-> next])
       /\ UNCHANGED <<serves, leader, failed>>

\* The change's update is in flight, on trial or committed (abstracted: `Updater.tla` states
\* how it gets there); a committed update stays committed.
Moves(phase) ==
    /\ leader /\ Converging # {}
    /\ LET n == CHOOSE x \in Converging : TRUE
       IN /\ ~\E k \in DOMAIN d.ended : d.ended[k][1] = n
          /\ ~d.active \/ (d.u.n = n /\ d.u.phase # "committed")
          /\ d' = [d EXCEPT !.active = TRUE, !.u = [NoUpdate EXCEPT !.n = n, !.phase = phase]]
    /\ UNCHANGED <<serves, leader, failed>>

\* The change's update ends, the one in flight if any (abstracted: `Updater.tla` states how):
\* a committed one commits.
Ends(phase) ==
    /\ leader /\ (d.active \/ Converging # {})
    /\ LET n == IF d.active THEN d.u.n ELSE CHOOSE x \in Converging : TRUE
       IN /\ ~\E k \in DOMAIN d.ended : d.ended[k][1] = n
          /\ d.active /\ d.u.phase = "committed" => phase = "committed"
          /\ d' = [d EXCEPT !.ended = KeepEnds(Append(@, <<n, phase>>)), !.active = FALSE,
                            !.u = NoUpdate]
          /\ failed' = IF phase = "committed" THEN failed ELSE failed \cup {n}
    /\ UNCHANGED <<serves, leader>>

\* An update no revision names, numbered 0 here (a recovery the leader starts by itself), ends
\* while none is in flight; it ends among the revisions' updates in the daemon's ends.
Recover ==
    /\ leader /\ ~d.active
    /\ Len(SelectSeq(d.ended, LAMBDA e : e[1] = 0)) < 1
    /\ d' = [d EXCEPT !.ended = KeepEnds(Append(@, <<0, "committed">>))]
    /\ UNCHANGED <<serves, leader, failed>>

\* A change that took effect without an update, or whose update committed, converges: the
\* deployment serves its package.
Converge ==
    /\ leader /\ Converging # {}
    /\ LET n == CHOOSE x \in Converging : TRUE
           input == [k |-> "converged", rev |-> n]
       IN /\ Allowed(d, input)
          /\ d' = Step(d, input)
          /\ serves' = n
    /\ UNCHANGED <<leader, failed>>

\* A change whose update did not commit, or that was refused, ends; `current` stays. A change is
\* refused only while an update that has not committed is in flight (`EndAllowed`).
End ==
    /\ leader /\ Converging # {}
    /\ LET n == CHOOSE x \in Converging : TRUE
           input == [k |-> "ended", rev |-> n, outcome |-> "rolled_back"]
       IN /\ Allowed(d, input)
          /\ d' = Step(d, input)
    /\ UNCHANGED <<serves, leader, failed>>

\* The directory prunes a revision that is neither `current` nor converging.
Discard(n) ==
    /\ n \in DOMAIN d.revs
    /\ n # d.cur \/ "PruneCurrent" \in Hazards
    /\ n \notin Converging
    /\ d' = [d EXCEPT !.revs = [x \in DOMAIN @ \ {n} |-> @[x]]]
    /\ UNCHANGED <<serves, leader, failed>>

Crash ==
    /\ leader
    /\ leader' = FALSE
    /\ UNCHANGED <<d, serves, failed>>

\* A leader that starts again abandons the revision that converged and starts the stored
\* package of `current`; with no revision current, nothing serves until a change converges.
\* The update in flight went with the leader. `StartNewest` starts the newest stored revision
\* instead.
Restart ==
    /\ ~leader
    /\ leader' = TRUE
    /\ UNCHANGED failed
    /\ LET d1 == [Step(d, [k |-> "abandon"]) EXCEPT !.active = FALSE, !.u = NoUpdate]
       IN IF d.cur = 0 THEN /\ d' = d1 /\ serves' = 0
          ELSE LET n == IF "StartNewest" \in Hazards THEN Newest(DOMAIN d1.revs) ELSE d1.cur
                   input == [k |-> "start", rev |-> n]
               IN /\ Allowed(d1, input)
                  /\ d' = Step(d1, input)
                  /\ serves' = n

Next ==
    \/ Begin \/ Converge \/ End \/ Crash \/ Restart \/ Recover
    \/ \E phase \in {"trial", "committed"} : Moves(phase)
    \/ \E phase \in {"committed", "rolled_back", "abandoned"} : Ends(phase)
    \/ \E n \in 1..MaxRevision : Discard(n)

Spec == Init /\ [][Next]_vars
=============================================================================
