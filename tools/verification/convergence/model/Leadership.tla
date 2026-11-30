----------------------------- MODULE Leadership -----------------------------
(***************************************************************************)
(* The leader role over a deployment's nodes, and its planned handover,    *)
(* under daemons that may crash at any step: the revisions of             *)
(* `Revisions.tla` kept by whichever node leads.                           *)
(*                                                                         *)
(* The leader is the first entry of the `hosts` of the package it serves.  *)
(* A change whose package names another node first converges only by the  *)
(* handover: once nothing of an update is in flight (its update ended      *)
(* committed, or it has none), the leader stops acting (`handing`, a role  *)
(* its state directory records before anything is sent) and sends its     *)
(* state (the updater, the epochs' records, the revisions with the change  *)
(* converging, the request records and the leases it granted) to that     *)
(* node. The target takes it by writing it into its own state directory   *)
(* with the change converged, which makes it the leader of record in one   *)
(* write: from then on its `current` names a package whose `hosts` name it *)
(* first, so a start after its crash starts it as the leader. Or it       *)
(* refuses, recording the refusal. The handing node ends once it learns   *)
(* the target took its state, and resumes, the change ended, once it      *)
(* learns the target did not: by the target's refusal, or by the target  *)
(* running again without the state, which a target's crash loses with its *)
(* connection. It never resumes on silence, since the target may still    *)
(* take the state in transit.                                              *)
(*                                                                         *)
(* A crash ends a daemon and its memory; its state directory stays. A     *)
(* leader that starts again abandons the converging revision and starts    *)
(* the stored package of `current` (`Revisions.tla`'s `Restart`); a        *)
(* handing node that starts again stays handing and asks its target, and  *)
(* if it resumes it starts that way too; a member starts again as a       *)
(* member. An ended node keeps nothing of the deployment: its state       *)
(* directory is removed with it.                                           *)
(*                                                                         *)
(* Hazards: `KeepApplying`, the leader goes on acting after it sent its    *)
(* state; `ResumeUnasked`, a handing node resumes without its target's     *)
(* answer.                                                                 *)
(***************************************************************************)
EXTENDS Revisions

CONSTANT Nodes      \* the deployment's nodes, by their place in `hosts`; the least leads at first

VARIABLES
    roles,      \* each node's role, as its state directory records it:
                \* "leader", "member", "handing" or "ended"
    down,       \* the nodes whose daemon does not run
    first,      \* the node each revision's package names first in `hosts`, 0 before it begins
    handoff,    \* the handed state on its way to its target: [to, rev, d], `to` 0 for none
    answer,     \* the target's answer to the last handover, as its state directory records it:
                \* [rev, k] with k "none", "taken" or "refused"
    lost        \* the handing nodes that started again since they handed: their memory is gone

leadershipVars == <<roles, down, first, handoff, answer, lost>>
lvars == <<vars, leadershipVars>>

Initial == CHOOSE x \in Nodes : \A y \in Nodes : x <= y
NoHandoff == [to |-> 0, rev |-> 0, d |-> InitDaemon([e \in {} |-> 0])]
NextRevision == IF DOMAIN d.revs = {} THEN d.cur + 1 ELSE Newest(DOMAIN d.revs) + 1

\* A node acts as the leader: it applies packages and routes requests.
Leads(x) == roles[x] = "leader" /\ x \notin down
\* Whether a leader runs (`Revisions.tla`'s `leader`), from the roles and the running daemons.
Running(rs, ds) == \E x \in Nodes \ ds : rs[x] = "leader"

LInit ==
    /\ Init
    /\ roles = [x \in Nodes |-> IF x = Initial THEN "leader" ELSE "member"]
    /\ down = {}
    /\ first = [n \in 1..MaxRevision |-> 0]
    /\ handoff = NoHandoff
    /\ answer = [rev |-> 0, k |-> "none"]
    /\ lost = {}

(***************************************************************************)
(* The leader's steps of `Revisions.tla`, each taken by a node that leads. *)
(* A change names the node its package names first: the leader, or a      *)
(* member, to which the change hands the leadership.                       *)
(***************************************************************************)
LBegin(x) ==
    /\ roles[x] \in {"leader", "member"}
    /\ NextRevision <= MaxRevision
    /\ Begin
    /\ first' = [first EXCEPT ![NextRevision] = x]
    /\ UNCHANGED <<roles, down, handoff, answer, lost>>

\* A change converges on the leader its package names first; one that names another node
\* converges only as that node takes the leader's state (`Take`).
LConverge ==
    /\ Converging # {}
    /\ Leads(first[CHOOSE x \in Converging : TRUE])
    /\ Converge
    /\ UNCHANGED leadershipVars

RolesKept(A) == A /\ UNCHANGED leadershipVars

(***************************************************************************)
(* The handover.                                                           *)
(***************************************************************************)
\* The leader `x` hands over to the member `y` its change names first, once the change's update
\* ended committed or it has none and no update is in flight. It records `handing` before it
\* sends, and stops acting. Hazard `KeepApplying`: it goes on acting.
Freeze(x, y) ==
    /\ Leads(x) /\ x # y /\ roles[y] = "member" /\ y \notin down
    /\ Converging # {}
    /\ LET n == CHOOSE z \in Converging : TRUE
       IN /\ first[n] = y
          /\ ~d.active
          /\ Allowed(d, [k |-> "converged", rev |-> n])
          /\ handoff' = [to |-> y, rev |-> n, d |-> d]
          /\ answer' = [rev |-> n, k |-> "none"]
    /\ IF "KeepApplying" \in Hazards
       THEN UNCHANGED <<roles, leader>>
       ELSE /\ roles' = [roles EXCEPT ![x] = "handing"]
            /\ leader' = Running(roles', down)
    /\ UNCHANGED <<d, serves, failed, down, first, lost>>

\* The target takes the handed state: it writes it into its state directory with the change
\* converged, `current` naming it, and leads from then on, serving that package.
Take(y) ==
    /\ handoff.to = y /\ y \notin down /\ roles[y] = "member"
    /\ LET input == [k |-> "converged", rev |-> handoff.rev]
       IN /\ Allowed(handoff.d, input)
          /\ d' = Step(handoff.d, input)
          /\ serves' = handoff.rev
    /\ roles' = [roles EXCEPT ![y] = "leader"]
    /\ leader' = TRUE
    /\ handoff' = NoHandoff
    /\ answer' = [answer EXCEPT !.k = "taken"]
    /\ UNCHANGED <<failed, down, first, lost>>

\* The target refuses the handed state (it cannot bind the leader's listeners, or it does not
\* read the state's format), and records the refusal.
Refuse(y) ==
    /\ handoff.to = y /\ y \notin down /\ roles[y] = "member"
    /\ handoff' = NoHandoff
    /\ answer' = [answer EXCEPT !.k = "refused"]
    /\ UNCHANGED <<vars, roles, down, first, lost>>

\* The handing node learns its target took its state: it ends with its node's processes, and its
\* state directory with it.
Handed(x) ==
    /\ roles[x] = "handing" /\ x \notin down /\ answer.k = "taken"
    /\ roles' = [roles EXCEPT ![x] = "ended"]
    /\ lost' = lost \ {x}
    /\ UNCHANGED <<vars, down, first, handoff, answer>>

\* What a leader that starts again does (`Revisions.tla`'s `Restart`): it abandons the converging
\* revision and starts the stored package of `current`.
StartFrom(dd) ==
    LET d1 == [Step(dd, [k |-> "abandon"]) EXCEPT !.active = FALSE, !.u = NoUpdate]
    IN IF dd.cur = 0 THEN [d |-> d1, serves |-> 0, ok |-> TRUE]
       ELSE LET input == [k |-> "start", rev |-> d1.cur]
            IN [d |-> Step(d1, input), serves |-> d1.cur, ok |-> Allowed(d1, input)]

\* The handing node learns its target did not take its state: the target refused it, or runs
\* again without it (its crash lost the state with its connection), so nothing in transit can
\* make it lead. The handing node leads again and the change ends; one whose daemon started
\* again since it handed starts the deployment from `current`, the change abandoned. Hazard
\* `ResumeUnasked`: it resumes on its target's silence, while the state may be in transit.
Resume(x) ==
    /\ roles[x] = "handing" /\ x \notin down
    /\ answer.k # "taken"
    /\ \/ answer.k = "refused"
       \/ handoff.to = 0 /\ first[answer.rev] \notin down
       \/ "ResumeUnasked" \in Hazards
    /\ roles' = [roles EXCEPT ![x] = "leader"]
    /\ leader' = TRUE
    /\ lost' = lost \ {x}
    /\ IF x \in lost
       THEN LET s == StartFrom(d)
            IN s.ok /\ d' = s.d /\ serves' = s.serves
       ELSE LET input == [k |-> "ended", rev |-> answer.rev, outcome |-> "rolled_back"]
            IN Allowed(d, input) /\ d' = Step(d, input) /\ UNCHANGED serves
    /\ UNCHANGED <<failed, down, first, handoff, answer>>

(***************************************************************************)
(* Crashes and starts.                                                     *)
(***************************************************************************)
\* A daemon ends at any step; its state directory stays. A target's crash loses the state in
\* transit to it with its connection.
CrashNode(x) ==
    /\ x \notin down /\ roles[x] # "ended"
    /\ down' = down \cup {x}
    /\ leader' = Running(roles, down')
    /\ handoff' = IF handoff.to = x THEN NoHandoff ELSE handoff
    /\ UNCHANGED <<d, serves, failed, roles, first, answer, lost>>

\* A daemon starts again from its state directory: a leader as `Revisions.tla`'s `Restart` does, a
\* handing node still handing (it asks its target), a member as a member.
RestartNode(x) ==
    /\ x \in down
    /\ down' = down \ {x}
    /\ IF roles[x] = "leader"
       THEN LET s == StartFrom(d)
            IN /\ s.ok /\ d' = s.d /\ serves' = s.serves
               /\ leader' = TRUE
               /\ UNCHANGED lost
       ELSE /\ lost' = IF roles[x] = "handing" THEN lost \cup {x} ELSE lost
            /\ UNCHANGED <<d, serves, leader>>
    /\ UNCHANGED <<failed, roles, first, handoff, answer>>

LNext ==
    \/ \E x \in Nodes : LBegin(x)
    \/ LConverge
    \/ RolesKept(End) \/ RolesKept(Recover)
    \/ \E phase \in {"trial", "committed"} : RolesKept(Moves(phase))
    \/ \E phase \in {"committed", "rolled_back", "abandoned"} : RolesKept(Ends(phase))
    \/ \E n \in 1..MaxRevision : RolesKept(Discard(n))
    \/ \E x, y \in Nodes : Freeze(x, y)
    \/ \E x \in Nodes : Take(x) \/ Refuse(x) \/ Handed(x) \/ Resume(x) \/ CrashNode(x) \/ RestartNode(x)

LSpec == LInit /\ [][LNext]_lvars
=============================================================================
