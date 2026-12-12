------------------------------ MODULE MC_Swap -------------------------------
(* The handover of a request between two epochs through host memory. An    *)
(* owner of epoch e1 is lent; its lend is swapped out to host memory       *)
(* (`SwapOut`), and either imported from host memory by an owner of e2 or *)
(* transferred to e2's session (`Transfer`), whose owner then imports it   *)
(* by the old owner's name (`TransferImport`). Either epoch's engine may   *)
(* be lost, which ends its session. No key is cached here: a swap of a     *)
(* shared block is searched in `MC_SwapTake`.                              *)
EXTENDS KvSafety, KvP7, KvP9, TLC

CONSTANTS ga, gb, sa, sb, e1, e2, o1, o2

MCSlotGroup == [s \in Slots |-> IF s = sa THEN ga ELSE gb]
MCGroupEpoch == [g \in Groups |-> IF g = ga THEN e1 ELSE e2]
MCOwnerEpoch == [o \in Owners |-> IF o = o1 THEN e1 ELSE e2]
MCGroupMemory == [g \in Groups |-> g]
MCUnitRegion == [u \in Units |-> "kv"]
MCUnitChunk == [u \in Units |-> u]
MCGroupRegion == [g \in Groups |-> "kv"]
MCMovable == {}
MCInitialUnits == AllUnits
AllRules == {"R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11"}

(* The units are interchangeable in this configuration; the owners are not *)
(* (each is of its own epoch).                                             *)
Symmetry == Permutations(Units)

(* The fairness of the handover: a lend wholly in host memory that nothing *)
(* reads is transferred, and the importing session returns a transfer's    *)
(* borrow (at its import's end, or without one). No lease of a lend passes *)
(* (no fairness of `GiveBack`): nothing but the transfer ends such a lend.  *)
SwapLiveSpec ==
    /\ Spec
    /\ \A o \in Owners : WF_vars(\E e \in Epochs : Transfer(o, e) /\ UNCHANGED rare)
    /\ \A o \in Owners :
         WF_vars(\E t \in tasks : t.kind = "borrow" /\ t.o = o /\ t.to # NONE /\ ReleaseBorrow(t)
                                  /\ UNCHANGED rare)

(* Witnesses, each false in some reachable state.                          *)
NeverSwapped == ~\E t \in tasks : t.kind = "lend" /\ t.places # {}
NeverTransferred == ~\E t \in tasks : t.kind = "borrow" /\ t.to # NONE
NeverImportedFromTransfer ==
    ~\E b \in tasks, t \in tasks :
        b.kind = "borrow" /\ b.to # NONE /\ t.kind = "import" /\ (t.units \cap b.units) # {}
=============================================================================
