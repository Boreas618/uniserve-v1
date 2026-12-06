------------------------ MODULE DualArenaReliefProof ------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `DualArenaRelief` under `Design`        *)
(* (`Hazards = {}`):                                                       *)
(*     Spec => []Safety                                                    *)
(* proving `DualArenaReliefIsolation`, `NoZeroPagePreemption`, and         *)
(* `NoZeroPlacedBusySpin` for arbitrary finite `Reqs`, `RwUnits`,          *)
(* `RoUnits`, and `RoCachedInit <= RoUnits`.                               *)
(***************************************************************************)
EXTENDS DualArenaReliefProps, TLAPS

Design == Hazards = {}

Sizes ==
    /\ IsFiniteSet(Reqs)
    /\ IsDecode \in [Reqs -> BOOLEAN]
    /\ RwUnits \in Nat
    /\ RoUnits \in Nat
    /\ RoCachedInit \in 0..RoUnits
    /\ InitHeldRw \in [Reqs -> 0..RwUnits]

ASSUME DualAssumptions == Design /\ Sizes

IndInv == TypeOK /\ Safety

LEMMA InitInv == Init => IndInv
  BY DualAssumptions
    DEF Init, IndInv, TypeOK, Safety,
        DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, Sizes

LEMMA RelieveStep ==
  ASSUME IndInv, NEW r \in Reqs, NEW v \in Reqs, RelieveRwShortage(r, v)
  PROVE  IndInv'
  <1>1. ~On("EvictRoCacheOnRwShortage")
        /\ ~On("CreditRoEvictToRw")
        /\ ~On("PreemptZeroPageVictim")
    BY DualAssumptions DEF Design, On
  <1>2. heldRw[v] > 0 /\ heldRw[v] \in 0..RwUnits
    BY <1>1, IndInv, RelieveRwShortage(r, v) DEF IndInv, TypeOK, RelieveRwShortage
  <1>3. roCached' = roCached /\ ~badRoEvict' /\ ~badRoCredit' /\ ~badZeroPreempt'
    BY <1>1, <1>2, IndInv, RelieveRwShortage(r, v)
      DEF IndInv, Safety, DualArenaReliefIsolation, NoZeroPagePreemption, RelieveRwShortage
  <1>4. rwFree' \in 0..RwUnits /\ heldRw' \in [Reqs -> 0..RwUnits]
        /\ st' \in [Reqs -> {"ready", "short_wait", "preempted", "done"}]
    BY <1>1, IndInv, DualAssumptions, RelieveRwShortage(r, v)
      DEF IndInv, TypeOK, Sizes, RelieveRwShortage
  <1> QED BY <1>3, <1>4, IndInv, RelieveRwShortage(r, v)
    DEF IndInv, TypeOK, Safety,
        DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, RelieveRwShortage

LEMMA OpenAnswerStep ==
  ASSUME IndInv, NEW p \in 0..2, NEW u \in 0..2, UpdateOpenAnswer(p, u)
  PROVE  IndInv'
  <1>1. ~On("SpinOnZeroPlaced") BY DualAssumptions DEF Design, On
  <1>2. withheldDue' = (p > 0 /\ u > 0) /\ openPlaced' = p /\ openUnplaced' = u
    BY <1>1, UpdateOpenAnswer(p, u) DEF UpdateOpenAnswer
  <1>3. (openPlaced' = 0 => ~withheldDue') /\ ~badZeroSpin'
    BY <1>2, IndInv, UpdateOpenAnswer(p, u)
      DEF IndInv, Safety, NoZeroPlacedBusySpin, UpdateOpenAnswer
  <1> QED BY <1>2, <1>3, IndInv, UpdateOpenAnswer(p, u)
    DEF IndInv, TypeOK, Safety,
        DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, UpdateOpenAnswer

LEMMA NextInv == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv' OBVIOUS
  <1>1. CASE UNCHANGED vars
    BY <1>1, IndInv
      DEF IndInv, TypeOK, Safety,
          DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, vars
  <1>2. CASE \E r \in Reqs : PrefillShortagePark(r)
    BY <1>2, IndInv, DualAssumptions
      DEF PrefillShortagePark, IndInv, TypeOK, Safety,
          DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, Sizes
  <1>3. CASE \E r \in Reqs : DecodeStep(r)
    BY <1>3, IndInv, DualAssumptions
      DEF DecodeStep, IndInv, TypeOK, Safety,
          DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, Sizes
  <1>4. CASE \E r \in Reqs : PrefillFinish(r)
    BY <1>4, IndInv, DualAssumptions
      DEF PrefillFinish, IndInv, TypeOK, Safety,
          DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, Sizes
  <1>5. CASE \E r \in Reqs : Readmit(r)
    BY <1>5, IndInv, DualAssumptions
      DEF Readmit, IndInv, TypeOK, Safety,
          DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, Sizes
  <1>6. CASE \E r \in Reqs, v \in Reqs : RelieveRwShortage(r, v)
    BY <1>6, IndInv, RelieveStep
  <1>7. CASE GrowthArrives
    BY <1>7, IndInv, DualAssumptions
      DEF GrowthArrives, IndInv, TypeOK, Safety,
          DualArenaReliefIsolation, NoZeroPagePreemption, NoZeroPlacedBusySpin, Sizes
  <1>8. CASE \E p \in 0..2, u \in 0..2 : UpdateOpenAnswer(p, u)
    BY <1>8, IndInv, OpenAnswerStep
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF Next

THEOREM SpecSafety == Spec => []Safety
  <1>1. Spec => []IndInv BY InitInv, NextInv, PTL DEF Spec
  <1>2. IndInv => Safety BY DEF IndInv
  <1> QED BY <1>1, <1>2, PTL
=============================================================================
