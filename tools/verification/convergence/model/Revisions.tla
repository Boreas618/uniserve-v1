------------------------------ MODULE Revisions ------------------------------
(***************************************************************************)
(* The deployment's revisions on disk under a leader that may crash at any *)
(* step: the state directory (`crates/daemon/src/policy/revision.rs`, as   *)
(* `crates/daemon/src/http/node.rs` drives it) and the Build Server's      *)
(* store of module revisions, which the revisions' locks name.             *)
(*                                                                         *)
(* A change writes its revision, fixes its modules among the installed     *)
(* ones (`latest` resolves to any of them), and its update (`Updater.tla`, *)
(* abstracted here to how it ended) commits or does not; a committed       *)
(* change locks its modules and converges, which makes it `current`; one   *)
(* that did not ends, and `current` stays. A leader that starts again      *)
(* abandons the revision that converged and starts the deployment from     *)
(* `current` with its lock. The store installs revisions and may collect   *)
(* those no lock of `current` or of a converging revision names; the state *)
(* directory may prune revisions but `current` and the converging one.     *)
(* The revision steps are `Updater.tla`'s (`Step`), so the implementation  *)
(* is checked against the same steps.                                      *)
(***************************************************************************)
EXTENDS Updater

CONSTANTS
    Modules,        \* the module revisions the Build Server may install
    MaxRevision     \* the revisions the model writes

VARIABLES
    d,          \* the leader daemon's state (`Updater.tla`), of which the revisions and the
                \* ended updates matter here
    locks,      \* the modules each revision's lock names
    fixed,      \* the modules the revision that converges fixed, while one converges
    store,      \* the module revisions installed at the Build Server
    runs,       \* the module revisions the deployment executes
    leader      \* whether the leader daemon runs

vars == <<d, locks, fixed, store, runs, leader>>

Converging == {n \in DOMAIN d.revs : d.revs[n].result = "converging"}

Init ==
    /\ d = InitDaemon([e \in {} |-> 0])
    /\ locks = [n \in {} |-> {}]
    /\ fixed = {}
    /\ store \in (SUBSET Modules) \ {{}}
    /\ runs = {}
    /\ leader = TRUE

Install(m) ==
    /\ m \notin store
    /\ store' = store \cup {m}
    /\ UNCHANGED <<d, locks, fixed, runs, leader>>

\* The Build Server collects a module revision that no lock of `current` or of a converging
\* revision names and that the converging change did not fix: a change locks its modules only
\* once it converged, so until then the revisions it fixed are named by no lock.
Collect(m) ==
    /\ m \in store
    /\ \/ "UnpinnedCollect" \in Hazards
       \/ /\ \A n \in ({d.cur} \cup Converging) \cap DOMAIN locks : m \notin locks[n]
          /\ m \notin fixed \/ "LockedOnly" \in Hazards
    /\ store' = store \ {m}
    /\ UNCHANGED <<d, locks, fixed, runs, leader>>

\* A change (a `PUT`, a program's output, or a start of another package) writes the next
\* revision and fixes its modules among the installed ones.
Begin ==
    LET n == IF DOMAIN d.revs = {} THEN d.cur + 1
             ELSE CHOOSE x \in DOMAIN d.revs : \A y \in DOMAIN d.revs : y <= x
        next == n + (IF DOMAIN d.revs = {} THEN 0 ELSE 1)
    IN /\ leader /\ Converging = {} /\ next <= MaxRevision
       /\ \E mods \in (SUBSET store) \ {{}} :
             /\ d' = Step(d, [k |-> "begin", rev |-> next], {})
             /\ fixed' = mods
       /\ UNCHANGED <<locks, store, runs, leader>>

\* The change's update ends (abstracted: `Updater.tla` states how).
Ends(phase) ==
    /\ leader /\ Converging # {}
    /\ LET n == CHOOSE x \in Converging : TRUE
       IN /\ ~\E k \in DOMAIN d.ended : d.ended[k][1] = n
          /\ d' = [d EXCEPT !.ended = Append(@, <<n, phase>>)]
    /\ UNCHANGED <<locks, fixed, store, runs, leader>>

\* A change that took effect without an update, or whose update committed, locks the modules
\* it fixed, then converges: the deployment runs them.
Lock ==
    /\ leader /\ Converging # {}
    /\ LET n == CHOOSE x \in Converging : TRUE
       IN /\ ~d.revs[n].locked
          /\ ~UpdateFailed(d, n)
          /\ d' = Step(d, [k |-> "lock", rev |-> n], {})
          /\ locks' = [x \in DOMAIN locks \cup {n} |-> IF x = n THEN fixed ELSE locks[x]]
    /\ UNCHANGED <<fixed, store, runs, leader>>

Converge ==
    /\ leader /\ Converging # {}
    /\ LET n == CHOOSE x \in Converging : TRUE
           input == [k |-> "converged", rev |-> n]
       IN /\ Allowed(d, input)
          /\ d' = Step(d, input, {})
          /\ runs' = fixed
    /\ fixed' = {}
    /\ UNCHANGED <<locks, store, leader>>

\* A change whose update did not commit, or that was refused, ends; `current` stays.
End ==
    /\ leader /\ Converging # {}
    /\ LET n == CHOOSE x \in Converging : TRUE
       IN d' = Step(d, [k |-> "ended", rev |-> n, outcome |-> "rolled_back"], {})
    /\ fixed' = {}
    /\ UNCHANGED <<locks, store, runs, leader>>

\* The directory prunes a revision that is neither `current` nor converging.
Discard(n) ==
    /\ n \in DOMAIN d.revs
    /\ n # d.cur \/ "PruneCurrent" \in Hazards
    /\ n \notin Converging
    /\ d' = [d EXCEPT !.revs = [x \in DOMAIN @ \ {n} |-> @[x]]]
    /\ locks' = [x \in DOMAIN locks \ {n} |-> locks[x]]
    /\ UNCHANGED <<fixed, store, runs, leader>>

Crash ==
    /\ leader
    /\ leader' = FALSE
    /\ fixed' = {}
    /\ UNCHANGED <<d, locks, store, runs>>

\* A leader that starts again abandons the revision that converged and starts `current` with
\* its lock; with no revision current, nothing serves until a change converges.
Restart ==
    /\ ~leader
    /\ leader' = TRUE
    /\ LET d1 == Step(d, [k |-> "abandon"], {})
       IN IF d.cur = 0 THEN /\ d' = d1 /\ runs' = {}
          ELSE /\ Allowed(d1, [k |-> "start", rev |-> d.cur, locked |-> d1.revs[d.cur].locked])
               /\ d' = d1
               /\ IF "ResolveAtStart" \in Hazards
                  THEN runs' \in (SUBSET store) \ {{}}
                  ELSE runs' = locks[d.cur]
    /\ UNCHANGED <<locks, fixed, store>>

Next ==
    \/ \E m \in Modules : Install(m) \/ Collect(m)
    \/ Begin \/ Lock \/ Converge \/ End \/ Crash \/ Restart
    \/ \E phase \in {"committed", "rolled_back", "abandoned"} : Ends(phase)
    \/ \E n \in 1..MaxRevision : Discard(n)

Spec == Init /\ [][Next]_vars
=============================================================================
