---------------------------- MODULE HandoverSafety ----------------------------
(***************************************************************************)
(* What the planned handover guarantees of the deployment it moves, over  *)
(* `Handover.tla`, beside every property of `ConvergenceSafety.tla`        *)
(* (requests routed only to started epochs, C4; a request under way keeps  *)
(* its epoch or migrates, E3; replicas switch one at a time, E4; every     *)
(* block a request reads holds what its key names and a request under way *)
(* holds its page in its epoch's storage, C3).                            *)
(*                                                                         *)
(* C9, one leader: at most one daemon acts as the leader, applying        *)
(* packages and routing requests (`OneLeader`), and one daemon leads or   *)
(* hands the leadership over (`Authority`).                               *)
(*                                                                         *)
(* C10, nothing left on the old host: once the old node ended, every      *)
(* process it ran is proven ended, no epoch's storage holds a page of its *)
(* host, and the leader asks nothing of it (`OldEmpty`).                  *)
(***************************************************************************)
EXTENDS Handover, ConvergenceSafety

HandoverTypeOK ==
    /\ daemons \in [{Old, New} -> {"leader", "member", "handing", "handed", "ended"}]
    /\ handoff \in {"none", "sent", "taken"}
    /\ took \in [Requests -> {"none", "keep", "migrate", "end"}]
    /\ reaped \subseteq Launches

OneLeader == Cardinality({x \in {Old, New} : daemons[x] = "leader"}) <= 1

Authority == \E x \in {Old, New} : daemons[x] \in {"leader", "handing"}

OldEmpty ==
    daemons[Old] = "ended" =>
        /\ \A l \in Launches : ~OldRuns(l)
        /\ \A k \in DOMAIN pages[Old] : pages[Old][k].owners = {}
        /\ asks[Old] = << >>
=============================================================================
