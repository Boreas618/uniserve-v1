---------------------------- MODULE MC_SwapTake -----------------------------
(* Two worker groups of one epoch over one unit space and one device       *)
(* memory (a layout whose groups address the same GPUs): a lent owner is   *)
(* swapped out to host memory, and another owner of the same session takes *)
(* the lent owner's blocks in place (`Take`, which needs the blocks valid  *)
(* in the taker's memory), imports them from the device or from host       *)
(* memory, or another host's server borrows the lend.                      *)
EXTENDS KvSafety, KvP7, KvP9, TLC

CONSTANTS ga, gb, sa, sb, e1

MCSlotGroup == [s \in Slots |-> IF s = sa THEN ga ELSE gb]
MCGroupEpoch == [g \in Groups |-> e1]
MCOwnerEpoch == [o \in Owners |-> e1]
MCGroupMemory == [g \in Groups |-> "m"]
MCUnitRegion == [u \in Units |-> "kv"]
MCUnitChunk == [u \in Units |-> u]
MCGroupRegion == [g \in Groups |-> "kv"]
MCMovable == {}
MCInitialUnits == AllUnits
AllRules == {"R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11"}

(* Units and owners are interchangeable in this configuration.             *)
Symmetry == Permutations(Units) \cup Permutations(Owners)

(* Witnesses, each false in some reachable state.                          *)
NeverSwapped == ~\E t \in tasks : t.kind = "lend" /\ t.places # {}
(* A state in which a take of a standing lend's blocks may be asked for.    *)
NeverTaken == ~ENABLED (\E o, l \in Owners, ps \in SUBSET Positions : Take(o, l, ps))
=============================================================================
