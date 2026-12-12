----------------------------- MODULE MC_Covers -----------------------------
(* Two epochs of two layouts whose KV blocks cover different numbers of    *)
(* request positions, over one unit space: a block of epoch e1 covers two  *)
(* positions and a block of epoch e2 one. An owner of either epoch lends,  *)
(* and an owner of the other imports from the lend: each importing block   *)
(* reads the lent blocks that hold its request positions (`Covers`), one   *)
(* lent block for both blocks of e2 that halve it, and both lent blocks of *)
(* e2 that a block of e1 doubles.                                          *)
EXTENDS KvInductive, KvP7, TLC

CONSTANTS ga, gb, sa, sb, e1, e2, p1, p2, o1, o2

MCSlotGroup == [s \in Slots |-> IF s = sa THEN ga ELSE gb]
MCGroupEpoch == [g \in Groups |-> IF g = ga THEN e1 ELSE e2]
MCOwnerEpoch == [o \in Owners |-> IF o = o1 THEN e1 ELSE e2]
MCGroupMemory == [g \in Groups |-> g]
(* One KV region; every unit has memory of its own and is in the region.     *)
MCUnitRegion == [u \in Units |-> "kv"]
MCUnitChunk == [u \in Units |-> u]
MCGroupRegion == [g \in Groups |-> "kv"]
MCMovable == {}
MCInitialUnits == AllUnits
(* Block p1 of e1 covers positions 0 and 1, block p2 of e1 positions 2 and *)
(* 3; block p1 of e2 covers position 0, block p2 of e2 position 1. Both    *)
(* blocks of e2 read e1's block p1; e1's block p1 reads both blocks of e2, *)
(* and its block p2 holds positions no block of e2 in the model holds.     *)
MCCovers == [x \in Epochs \X Epochs |->
               [p \in Positions |->
                  IF x[1] = x[2] THEN {p}
                  ELSE IF x[1] = e2 THEN {p1}
                  ELSE IF p = p1 THEN {p1, p2} ELSE {}]]
AllRules == {"R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11"}
Without(rule) == AllRules \ {rule}
NoR9 == Without("R9")

(* Units are interchangeable in this configuration.                        *)
Symmetry == Permutations(Units)

(* A request's KV context is appended in position order (`Context::     *)
(* Appended`): an owner holds the block at p2 only with the one at p1, as *)
(* the pool's `Grow` places them. The states this configuration explores. *)
Appended == \A o \in Owners : table[o][p2] # Empty => table[o][p1] # Empty

(* Witnesses, each false in some reachable state: an import of both blocks *)
(* of e2 reads the one lent block of e1 that holds their positions; an     *)
(* import of one block of e1 reads the two lent blocks of e2.               *)
NeverHalves ==
    ~\E t \in tasks : t.kind = "import" /\ Cardinality(t.writes) = 2 /\ Cardinality(Reads(t)) = 1
NeverDoubles ==
    ~\E t \in tasks : t.kind = "import" /\ Cardinality(t.writes) = 1 /\ Cardinality(Reads(t)) = 2
=============================================================================
