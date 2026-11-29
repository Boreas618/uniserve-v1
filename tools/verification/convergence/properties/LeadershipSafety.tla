--------------------------- MODULE LeadershipSafety ---------------------------
(***************************************************************************)
(* C9, one leader: at most one node leads at any time, across a planned   *)
(* handover and a crash of either side during it (`OneLeader`); the       *)
(* leadership is never lost, one node leading or one handing it over      *)
(* (`Authority`); a node leads only while `current` names a package whose *)
(* `hosts` name it first (`LeaderStated`).                                 *)
(*                                                                         *)
(* C1 and C11 (`RevisionsSafety.tla`) hold across the handover: the       *)
(* target's take converges the change in the state it was handed.         *)
(***************************************************************************)
EXTENDS Leadership, RevisionsSafety

LeadershipTypeOK ==
    /\ roles \in [Nodes -> {"leader", "member", "handing", "ended"}]
    /\ down \subseteq Nodes
    /\ first \in [1..MaxRevision -> Nodes \cup {0}]
    /\ handoff.to \in Nodes \cup {0}
    /\ answer.k \in {"none", "taken", "refused"}
    /\ lost \subseteq Nodes
    /\ leader = Running(roles, down)

OneLeader == Cardinality({x \in Nodes : roles[x] = "leader"}) <= 1

Authority == \E x \in Nodes : roles[x] \in {"leader", "handing"}

LeaderStated == \A x \in Nodes : roles[x] = "leader" => d.cur = 0 \/ first[d.cur] = x
=============================================================================
