------------------------------ MODULE MC_Loss -------------------------------
(* Two epochs of one layout over the same device memory, either of whose   *)
(* engines may be lost.                                                    *)
EXTENDS KvInductive, KvP7, TLC

CONSTANTS g1, g2, s1, s2, e1, e2, o1, o2, m

MCSlotGroup == [s \in Slots |-> IF s = s1 THEN g1 ELSE g2]
MCGroupEpoch == [g \in Groups |-> IF g = g1 THEN e1 ELSE e2]
MCOwnerEpoch == [o \in Owners |-> IF o = o1 THEN e1 ELSE e2]
MCGroupMemory == [g \in Groups |-> m]
(* One KV region; every unit has memory of its own and is in the region.     *)
MCUnitRegion == [u \in Units |-> "kv"]
MCUnitChunk == [u \in Units |-> u]
MCGroupRegion == [g \in Groups |-> "kv"]
MCMovable == {}
MCInitialUnits == AllUnits
AllRules == {"R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11"}
NoR8 == AllRules \ {"R8"}

(* The symmetry set (L. Lamport, Specifying Systems, Addison-Wesley, 2002, *)
(* chapter 14, TLC's SYMMETRY): the units' permutations, each with or      *)
(* without the swap of the two sessions with their owner, group and slot  *)
(* row, (o1, g1, s1, e1) with (o2, g2, s2, e2), which maps every constant  *)
(* of this configuration to itself and every behaviour to a behaviour; a  *)
(* group of permutations of the configuration's model values. TLC checks  *)
(* a formula on one state of each class, so a formula checked here is     *)
(* stated alike of either session.                                        *)
Symmetry ==
    {p @@ q : p \in Permutations(Units),
              q \in {[x \in {o1, o2, g1, g2, s1, s2, e1, e2} |-> x],
                     (o1 :> o2) @@ (o2 :> o1) @@ (g1 :> g2) @@ (g2 :> g1)
                       @@ (s1 :> s2) @@ (s2 :> s1) @@ (e1 :> e2) @@ (e2 :> e1)}}

(* Witness: false in some reachable state, which shows that the search     *)
(* reaches the surviving epoch's owner pinning a block the lost epoch      *)
(* committed before its engine was lost.                                   *)
NeverInherited ==
    ~\E k \in Keys, p \in Positions, o, q \in Owners :
        /\ OwnerEpoch[q] \in lost /\ cache[k] # "none" /\ table[o][p] = Shared(cache[k])
        /\ ostate[q] = "gone" /\ ostate[o] = "live"
=============================================================================
