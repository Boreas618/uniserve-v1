-------------------------- MODULE MC_RegionMemory --------------------------
(* A region whose units exist once beside a region of each reader's own    *)
(* memory: group ga's region `one` lies in ga's memory alone, so a block   *)
(* of it is valid and read there whichever group holds it; group gb's      *)
(* region `kv` lies in the memory of the group that reads it. Each group   *)
(* reads the class an owner of the other holds: a crossing brings a block  *)
(* of `kv` to ga's memory, and a block of `one` needs none.                *)
EXTENDS KvInductive, KvP7, TLC

CONSTANTS ga, gb, sa, sb, e1, u1, u2

MCSlotGroup == [s \in Slots |-> IF s = sa THEN ga ELSE gb]
MCGroupEpoch == [g \in Groups |-> e1]
MCOwnerEpoch == [o \in Owners |-> e1]
MCGroupMemory == [g \in Groups |-> g]
MCUnitRegion == [u \in Units |-> IF u = u1 THEN "one" ELSE "kv"]
MCRegionMemory == [r \in {"one"} |-> ga]
MCUnitChunk == [u \in Units |-> u]
MCGroupRegion == [g \in Groups |-> IF g = ga THEN "one" ELSE "kv"]
MCMovable == {}
MCInitialUnits == AllUnits
MCReaders == [g \in Groups |-> IF g = ga THEN {gb} ELSE {ga}]
AllRules == {"R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11"}

(* Witnesses, each false in some reachable state: an owner of gb pins a    *)
(* block of `one`, valid in ga's memory alone; a batch of gb reads it.      *)
(* The pin needs a second owner, attached to ga, to cache the block first:  *)
(* `NeverPinnedAcross` is false with `Owners = {o1, o2}`, while the suite's *)
(* configuration has one owner, whose search completes.                    *)
NeverPinnedAcross ==
    ~\E o \in Owners, p \in Positions :
        /\ ostate[o] = "live" /\ ogroup[o] = gb
        /\ table[o][p].k = "shared" /\ table[o][p].u = u1
NeverReadInRegionMemory ==
    ~\E b \in inflight : b.g = gb /\ \E r \in b.reads : r[2] = u1
=============================================================================
