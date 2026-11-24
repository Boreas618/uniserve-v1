---------------------------- MODULE RegistryProof ---------------------------
(***************************************************************************)
(* Shared lemmas, initiation (Init => IndInv), safety implication          *)
(* (IndInv => Safety), and path-resolution theorems for Registry.          *)
(***************************************************************************)
EXTENDS RegistryInductive, FiniteSetTheorems, SequenceTheorems, TLAPS

ASSUME Assumptions == Design /\ Sizes

(***************************************************************************)
(* Path hierarchy and longest-prefix resolution lemmas.                    *)
(***************************************************************************)

LEMMA FiniteMax ==
  ASSUME NEW S, IsFiniteSet(S), S # {}, NEW f \in [S -> Nat]
  PROVE  \E x \in S : \A y \in S : f[y] <= f[x]
  <1> DEFINE P(T) == (T # {}) => \E x \in T : \A y \in T : f[y] <= f[x]
  <1>1. P({})
    OBVIOUS
  <1>2. ASSUME NEW T \in SUBSET S, IsFiniteSet(T), P(T), NEW a \in S \ T
        PROVE  P(T \cup {a})
    <2>1. CASE T = {}
      BY <2>1
    <2>2. CASE T # {}
      <3>1. PICK x \in T : \A y \in T : f[y] <= f[x]
        BY <1>2, <2>2
      <3>2. a \in S /\ x \in S
        BY <1>2, <3>1
      <3>3. f[a] \in Nat /\ f[x] \in Nat
        BY <3>2
      <3>4. CASE f[a] <= f[x]
        BY <3>1, <3>3, <3>4
      <3>5. CASE ~(f[a] <= f[x])
        <4>1. f[x] <= f[a]
          BY <3>3, <3>5
        <4>2. \A y \in T : f[y] <= f[a]
          BY <3>1, <3>3, <4>1
        <4> QED
          BY <4>2
      <3> QED
        BY <3>4, <3>5
    <2> QED
      BY <2>1, <2>2
  <1>3. HIDE DEF P
  <1>4. P(S)
    BY <1>1, <1>2, FS_Induction
  <1> QED
    BY <1>4 DEF P

LEMMA BestPathProp ==
  ASSUME NEW T \in [Paths -> Seq(Impls)], NEW k \in Paths, Resolves(T, k)
  PROVE  IsMostSpecific(T, k, BestPath(T, k))
  <1> DEFINE S == {p \in Paths : k \in Covers[p] /\ Len(T[p]) > 0}
  <1>1. IsFiniteSet(S) /\ S # {}
    BY Assumptions, FS_Subset DEF Sizes, Resolves
  <1>2. [p \in S |-> Depth[p]] \in [S -> Nat]
    BY Assumptions DEF Sizes
  <1>3. \E p \in S : \A q \in S : Depth[q] <= Depth[p]
    <2>1. PICK p \in S : \A q \in S : [x \in S |-> Depth[x]][q] <= [x \in S |-> Depth[x]][p]
      BY <1>1, <1>2, FiniteMax
    <2> QED
      BY <2>1
  <1>4. \E p \in Paths : IsMostSpecific(T, k, p)
    BY <1>3 DEF IsMostSpecific
  <1> QED
    BY <1>4 DEF BestPath

LEMMA BestPathUnique ==
  ASSUME NEW T \in [Paths -> Seq(Impls)], NEW k \in Paths, NEW p \in Paths,
         IsMostSpecific(T, k, p)
  PROVE  p = BestPath(T, k)
  <1>1. Resolves(T, k)
    BY DEF IsMostSpecific, Resolves
  <1>2. DEFINE b == BestPath(T, k)
  <1>3. IsMostSpecific(T, k, b)
    BY <1>1, BestPathProp
  <1>4. b \in Paths /\ k \in Covers[b] /\ Len(T[b]) > 0
    BY <1>3 DEF IsMostSpecific
  <1>5. p \in Paths /\ k \in Covers[p] /\ Len(T[p]) > 0
    BY DEF IsMostSpecific
  <1>6. Depth[p] <= Depth[b] /\ Depth[b] <= Depth[p]
    BY <1>3, <1>4, <1>5 DEF IsMostSpecific
  <1>7. b \in Covers[p] \/ p \in Covers[b]
    BY <1>4, <1>5, Assumptions DEF Sizes
  <1>8. Depth[p] \in Nat /\ Depth[b] \in Nat
    BY <1>4, <1>5, Assumptions DEF Sizes
  <1>9. ASSUME p # b PROVE FALSE
    <2>1. CASE b \in Covers[p]
      BY <1>4, <1>5, <1>6, <1>8, <1>9, <2>1, Assumptions DEF Sizes
    <2>2. CASE p \in Covers[b]
      BY <1>4, <1>5, <1>6, <1>8, <1>9, <2>2, Assumptions DEF Sizes
    <2> QED
      BY <1>7, <2>1, <2>2
  <1> QED
    BY <1>9

LEMMA PopTopProps ==
  ASSUME NEW s \in Seq(Impls), Len(s) > 0
  PROVE  /\ PopTop(s) \in Seq(Impls)
         /\ Len(PopTop(s)) = Len(s) - 1
  BY SubSeqProperties DEF PopTop

(***************************************************************************)
(* Initiation and safety implication.                                      *)
(***************************************************************************)

LEMMA InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>1. TypeOK
    BY Assumptions DEF Init, TypeOK, Sizes, EmptyTable, EmptyHandles, SlotValues, UpdatePhases
  <1>2. RegInv
    BY Assumptions DEF Init, RegInv, Sizes
  <1>3. StepInv
    BY Assumptions DEF Init, StepInv, Sizes
  <1>4. HandleInv
    BY Assumptions DEF Init, HandleInv, EmptyHandles, NoEntry, NoReach, Sizes,
                       R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA InvSafe == IndInv => Safety
  <1> SUFFICES ASSUME IndInv PROVE Safety
    OBVIOUS
  <1>1. R1
    BY DEF IndInv, HandleInv, R1, R1_LentBound, R1_ExtentWithin, R1_ReachValid
  <1>2. R2
    BY DEF IndInv, HandleInv, R2, R2_WriteAccess, R2_NoAlias, R2_ExclusiveWriter, R2_SharedReadOnly
  <1>3. R3
    BY DEF IndInv, StepInv, R3, R3_StepSingleRegistry
  <1>4. R4
    BY DEF IndInv, StepInv, R4, R4_NoRemovedCall
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Safety
=============================================================================
