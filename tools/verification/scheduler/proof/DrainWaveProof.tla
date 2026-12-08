--------------------------- MODULE DrainWaveProof ---------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `DrainWave` (`core/src/serving/{mod,    *)
(* ops,ops/drain,ops/end}.rs`):                                            *)
(*     Spec => [](LendAtMostOnce /\ WaveWidthBound /\ NoExpandDuringDrain  *)
(*                /\ DeadlineFallbackSafe /\ UncordonRestores)             *)
(* under `Design` (`Hazards = {}`) and arbitrary finite `Reqs` and         *)
(* `MaxTime \in Nat`.                                                      *)
(***************************************************************************)
EXTENDS DrainWaveProps, FiniteSetTheorems, TLAPS

ASSUME DrainWaveAssumptions ==
    /\ Hazards = {}
    /\ IsFiniteSet(Reqs)
    /\ MaxTime \in Nat

LEMMA WaveCardType ==
  ASSUME NEW S, S \subseteq Reqs
  PROVE  IsFiniteSet(S) /\ Cardinality(S) \in Nat
  BY DrainWaveAssumptions, FS_Subset, FS_CardinalityType

THEOREM InitInv == Init => DrainWaveIndInv
  BY DrainWaveAssumptions, FS_EmptySet, FS_CardinalityType
  DEF Init, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
      NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores,
      WaveLimit, NONE

THEOREM StepInv == DrainWaveIndInv /\ [Next]_vars => DrainWaveIndInv'
  <1> SUFFICES ASSUME DrainWaveIndInv, [Next]_vars PROVE DrainWaveIndInv' OBVIOUS
  <1>1. CASE UNCHANGED vars
    BY <1>1 DEF vars, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
                NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit
  <1>2. CASE \E dl \in 0..MaxTime, fb \in 0..MaxTime : StartDrain(dl, fb)
    <2> PICK dl \in 0..MaxTime, fb \in 0..MaxTime : StartDrain(dl, fb) BY <1>2
    <2>1. Cardinality(waveActive') = 0 BY FS_EmptySet DEF StartDrain
    <2>2. dl # NONE /\ fb # NONE /\ dl < fb BY DrainWaveAssumptions DEF StartDrain, NONE
    <2>3. TypeOK' BY DrainWaveAssumptions DEF StartDrain, DrainWaveIndInv, TypeOK
    <2>4. LendAtMostOnce' /\ WaveWidthBound' /\ NoExpandDuringDrain'
          /\ DeadlineFallbackSafe' /\ UncordonRestores'
      BY <2>1, <2>2, DrainWaveAssumptions, FS_CardinalityType
      DEF StartDrain, DrainWaveIndInv, LendAtMostOnce, WaveWidthBound,
          NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit
    <2> QED BY <2>2, <2>3, <2>4 DEF StartDrain, DrainWaveIndInv
  <1>3. CASE \E r \in Reqs : StepDecode(r)
    BY <1>3 DEF StepDecode, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
                NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit
  <1>4. CASE \E r \in Reqs : LendWave(r)
    <2> PICK r \in Reqs : LendWave(r) BY <1>4
    <2>1. ~On("DoubleLend") BY DrainWaveAssumptions DEF On
    <2>2. st[r] = "run" /\ r \notin waveActive /\ Cardinality(waveActive) < WaveLimit
      BY <2>1 DEF LendWave
    <2>3. IsFiniteSet(waveActive) /\ Cardinality(waveActive) \in Nat
      BY WaveCardType DEF DrainWaveIndInv, TypeOK
    <2>4. Cardinality(waveActive \cup {r}) = Cardinality(waveActive) + 1
      BY <2>2, <2>3, FS_AddElement
    <2>5. WaveLimit \in Nat /\ Cardinality(waveActive') <= WaveLimit'
      BY <2>2, <2>3, <2>4, DrainWaveAssumptions, FS_CardinalityType DEF LendWave, WaveLimit
    <2>6. lentInDrain[r] = 0
      BY <2>2 DEF DrainWaveIndInv
    <2>7. ~fallbackTriggered
      BY <2>2 DEF DrainWaveIndInv, DeadlineFallbackSafe
    <2> QED BY <2>2, <2>5, <2>6, <2>7, DrainWaveAssumptions
      DEF LendWave, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
          NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit, NONE
  <1>5. CASE \E r \in Reqs : LendReturned(r)
    <2> PICK r \in Reqs : LendReturned(r) BY <1>5
    <2>1. IsFiniteSet(waveActive) /\ Cardinality(waveActive) \in Nat
      BY WaveCardType DEF DrainWaveIndInv, TypeOK
    <2>2. CASE r \in waveActive
      <3>1. Cardinality(waveActive \ {r}) = Cardinality(waveActive) - 1
        BY <2>1, <2>2, FS_RemoveElement
      <3>2. waveDone' = waveDone + 1 /\ WaveLimit \in Nat /\ WaveLimit <= WaveLimit'
        BY <2>2, DrainWaveAssumptions, FS_CardinalityType
        DEF LendReturned, DrainWaveIndInv, TypeOK, WaveLimit
      <3>3. Cardinality(waveActive') <= Cardinality(waveActive) /\ Cardinality(waveActive') \in Nat
        BY <2>1, <3>1, WaveCardType DEF LendReturned, DrainWaveIndInv, TypeOK
      <3>4. TypeOK' /\ LendAtMostOnce' /\ NoExpandDuringDrain'
            /\ DeadlineFallbackSafe' /\ UncordonRestores'
        BY <2>1, <3>2, DrainWaveAssumptions
        DEF LendReturned, DrainWaveIndInv, TypeOK, LendAtMostOnce,
            NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores
      <3>5. WaveWidthBound'
        BY <2>1, <3>2, <3>3, DrainWaveAssumptions, FS_CardinalityType
        DEF LendReturned, DrainWaveIndInv, WaveWidthBound, WaveLimit
      <3> QED BY <3>4, <3>5 DEF LendReturned, DrainWaveIndInv, TypeOK
    <2>3. CASE r \notin waveActive
      <3>1. waveActive' = waveActive /\ waveDone' = waveDone
        BY <2>3 DEF LendReturned
      <3> QED BY <3>1, DrainWaveAssumptions
        DEF LendReturned, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
            NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit
    <2> QED BY <2>2, <2>3
  <1>6. CASE \E r \in Reqs : EndRequest(r)
    <2> PICK r \in Reqs : EndRequest(r) BY <1>6
    <2>1. r \notin waveActive BY DEF EndRequest, DrainWaveIndInv
    <2>2. waveActive' = waveActive BY <2>1 DEF EndRequest
    <2> QED BY <2>2, DrainWaveAssumptions
      DEF EndRequest, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
          NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit
  <1>7. CASE FallbackDrain
    <2>0. ~On("FallbackEarly") BY DrainWaveAssumptions DEF On
    <2>1. TypeOK' BY <1>7, DrainWaveAssumptions DEF FallbackDrain, DrainWaveIndInv, TypeOK
    <2>2. LendAtMostOnce'
      BY <1>7, DrainWaveAssumptions DEF FallbackDrain, DrainWaveIndInv, TypeOK, LendAtMostOnce
    <2>3. WaveWidthBound' /\ NoExpandDuringDrain' /\ DeadlineFallbackSafe' /\ UncordonRestores'
      BY <1>7, <2>0, DrainWaveAssumptions
      DEF FallbackDrain, DrainWaveIndInv, WaveWidthBound, NoExpandDuringDrain,
          DeadlineFallbackSafe, UncordonRestores, WaveLimit, NONE
    <2> QED BY <1>7, <2>1, <2>2, <2>3 DEF FallbackDrain, DrainWaveIndInv, TypeOK
  <1>8. CASE Tick
    BY <1>8, DrainWaveAssumptions
      DEF Tick, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
          NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit, NONE
  <1>9. CASE TryExpand
    <2>1. ~On("ExpandDuringDrain") BY DrainWaveAssumptions DEF On
    <2>2. ~cordoned BY <1>9, <2>1 DEF TryExpand
    <2> QED BY <1>9, <2>2
      DEF TryExpand, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
          NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit
  <1>10. CASE Uncordon
    <2>1. Cardinality(waveActive') = 0 BY <1>10, FS_EmptySet DEF Uncordon
    <2>2. TypeOK' BY <1>10, DrainWaveAssumptions DEF Uncordon, DrainWaveIndInv, TypeOK, NONE
    <2>3. LendAtMostOnce' /\ WaveWidthBound' /\ NoExpandDuringDrain'
          /\ DeadlineFallbackSafe' /\ UncordonRestores'
      BY <1>10, <2>1, DrainWaveAssumptions, FS_CardinalityType
      DEF Uncordon, DrainWaveIndInv, TypeOK, LendAtMostOnce, WaveWidthBound,
          NoExpandDuringDrain, DeadlineFallbackSafe, UncordonRestores, WaveLimit, NONE
    <2> QED BY <1>10, <2>2, <2>3 DEF Uncordon, DrainWaveIndInv
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF Next

THEOREM DrainWaveSafe ==
  Spec => [](LendAtMostOnce /\ WaveWidthBound /\ NoExpandDuringDrain
             /\ DeadlineFallbackSafe /\ UncordonRestores)
  <1>1. Spec => []DrainWaveIndInv BY InitInv, StepInv, PTL DEF Spec
  <1>2. DrainWaveIndInv => (LendAtMostOnce /\ WaveWidthBound /\ NoExpandDuringDrain
                            /\ DeadlineFallbackSafe /\ UncordonRestores)
    BY DEF DrainWaveIndInv
  <1> QED BY <1>1, <1>2, PTL

=============================================================================
