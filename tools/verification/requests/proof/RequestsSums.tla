---------------------------- MODULE RequestsSums ----------------------------
(***************************************************************************)
(* The sums of the positions steps in flight committed (`PrefixSums`,      *)
(* `CommittedSum` of Requests), stated over sequences related index by     *)
(* index so that `RequestsProof` applies them to `Append`, `Tail` and      *)
(* `EXCEPT`. This module extends `NaturalsInduction` without               *)
(* `SequenceTheorems`, whose local instance of `NaturalsInduction` would   *)
(* otherwise make the recursive-definition theorems name a second copy of  *)
(* their own operators.                                                    *)
(***************************************************************************)
EXTENDS Requests, NaturalsInduction, TLAPS

LEMMA StepsType ==
  ASSUME NEW s \in Seq(StepRecs)
  PROVE  /\ Len(s) \in Nat
         /\ \A i \in 1..Len(s) : s[i] \in StepRecs /\ s[i].committed \in Nat
  <1>1. \E n \in Nat : s \in [1..n -> StepRecs]
    OBVIOUS
  <1> QED
    BY <1>1 DEF StepRecs

LEMMA PrefixSumsDef ==
  ASSUME NEW s \in Seq(StepRecs)
  PROVE  /\ Len(s) \in Nat
         /\ \A n \in 0..Len(s) : PrefixSums(s)[n] \in Nat
         /\ PrefixSums(s)[0] = 0
         /\ \A i \in 1..Len(s) : PrefixSums(s)[i] = PrefixSums(s)[i - 1] + s[i].committed
  <1>0. Len(s) \in Nat
    OBVIOUS
  <1>1. FiniteNatInductiveDefHypothesis(PrefixSums(s), 0, LAMBDA v, i : v + s[i].committed,
                                        0, Len(s))
    BY DEF FiniteNatInductiveDefHypothesis, PrefixSums
  <1>2. FiniteNatInductiveDefConclusion(PrefixSums(s), 0, LAMBDA v, i : v + s[i].committed,
                                        0, Len(s))
    BY <1>0, <1>1, FiniteNatInductiveDef
  <1>3. PrefixSums(s) = [i \in 0..Len(s) |->
                           IF i = 0 THEN 0 ELSE PrefixSums(s)[i - 1] + s[i].committed]
    BY <1>2 DEF FiniteNatInductiveDefConclusion
  <1> DEFINE P(n) == n \in 0..Len(s) => PrefixSums(s)[n] \in Nat
  <1>4. \A n \in Nat : P(n)
    <2>1. P(0)
      BY <1>3
    <2>2. \A n \in Nat : P(n) => P(n + 1)
      <3> SUFFICES ASSUME NEW n \in Nat, P(n), n + 1 \in 0..Len(s)
                   PROVE  PrefixSums(s)[n + 1] \in Nat
        OBVIOUS
      <3>1. s[n + 1].committed \in Nat /\ n \in 0..Len(s)
        BY StepsType
      <3>2. PrefixSums(s)[n + 1] = PrefixSums(s)[n] + s[n + 1].committed
        BY <1>3
      <3> QED
        BY <3>1, <3>2
    <2> HIDE DEF P
    <2> QED
      BY ONLY <2>1, <2>2, NatInduction
  <1> QED
    BY <1>0, <1>3, <1>4

LEMMA SumType ==
  ASSUME NEW s \in Seq(StepRecs)
  PROVE  CommittedSum(s) \in Nat
  BY PrefixSumsDef DEF CommittedSum

LEMMA SumEmpty == CommittedSum(<<>>) = 0
  <1>1. <<>> \in Seq(StepRecs) /\ Len(<<>>) = 0
    OBVIOUS
  <1> QED
    BY <1>1, PrefixSumsDef DEF CommittedSum

\* Steps none of which committed a position sum to none.
LEMMA SumZero ==
  ASSUME NEW s \in Seq(StepRecs), \A i \in 1..Len(s) : s[i].committed = 0
  PROVE  CommittedSum(s) = 0
  <1> DEFINE P(n) == n \in 0..Len(s) => PrefixSums(s)[n] = 0
  <1>0. PrefixSums(s)[0] = 0
        /\ \A i \in 1..Len(s) : PrefixSums(s)[i] = PrefixSums(s)[i - 1] + s[i].committed
    BY PrefixSumsDef
  <1>1. P(0)
    BY <1>0
  <1>2. \A n \in Nat : P(n) => P(n + 1)
    <2> SUFFICES ASSUME NEW n \in Nat, P(n), n + 1 \in 0..Len(s)
                 PROVE  PrefixSums(s)[n + 1] = 0
      OBVIOUS
    <2>1. n \in 0..Len(s) /\ n + 1 \in 1..Len(s)
      OBVIOUS
    <2>2. PrefixSums(s)[n] = 0 /\ s[n + 1].committed = 0
      BY <2>1
    <2>3. PrefixSums(s)[n + 1] = PrefixSums(s)[n] + s[n + 1].committed
      BY <1>0, <2>1
    <2> QED
      BY <2>2, <2>3
  <1>3. \A n \in Nat : P(n)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction
  <1> QED
    BY <1>3, StepsType DEF CommittedSum

\* Steps that committed the same positions, one by one, sum to the same.
LEMMA SumExt ==
  ASSUME NEW s \in Seq(StepRecs), NEW t \in Seq(StepRecs), Len(t) = Len(s),
         \A i \in 1..Len(s) : t[i].committed = s[i].committed
  PROVE  CommittedSum(t) = CommittedSum(s)
  <1> DEFINE P(n) == n \in 0..Len(s) => PrefixSums(t)[n] = PrefixSums(s)[n]
  <1>0. /\ PrefixSums(s)[0] = 0
        /\ \A i \in 1..Len(s) : PrefixSums(s)[i] = PrefixSums(s)[i - 1] + s[i].committed
        /\ PrefixSums(t)[0] = 0
        /\ \A i \in 1..Len(t) : PrefixSums(t)[i] = PrefixSums(t)[i - 1] + t[i].committed
    BY PrefixSumsDef
  <1>1. P(0)
    BY <1>0
  <1>2. \A n \in Nat : P(n) => P(n + 1)
    <2> SUFFICES ASSUME NEW n \in Nat, P(n), n + 1 \in 0..Len(s)
                 PROVE  PrefixSums(t)[n + 1] = PrefixSums(s)[n + 1]
      OBVIOUS
    <2> QED
      BY <1>0
  <1>3. \A n \in Nat : P(n)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction
  <1> QED
    BY <1>3, StepsType DEF CommittedSum

\* A step behind the steps of s adds its committed positions.
LEMMA SumAppend ==
  ASSUME NEW s \in Seq(StepRecs), NEW t \in Seq(StepRecs), Len(t) = Len(s) + 1,
         \A i \in 1..Len(s) : t[i].committed = s[i].committed
  PROVE  CommittedSum(t) = CommittedSum(s) + t[Len(t)].committed
  <1> DEFINE P(n) == n \in 0..Len(s) => PrefixSums(t)[n] = PrefixSums(s)[n]
  <1>0. /\ PrefixSums(s)[0] = 0
        /\ \A i \in 1..Len(s) : PrefixSums(s)[i] = PrefixSums(s)[i - 1] + s[i].committed
        /\ PrefixSums(t)[0] = 0
        /\ \A i \in 1..Len(t) : PrefixSums(t)[i] = PrefixSums(t)[i - 1] + t[i].committed
        /\ Len(s) \in Nat
    BY PrefixSumsDef
  <1>1. P(0)
    BY <1>0
  <1>2. \A n \in Nat : P(n) => P(n + 1)
    <2> SUFFICES ASSUME NEW n \in Nat, P(n), n + 1 \in 0..Len(s)
                 PROVE  PrefixSums(t)[n + 1] = PrefixSums(s)[n + 1]
      OBVIOUS
    <2>1. n \in 0..Len(s) /\ n + 1 \in 1..Len(s) /\ n + 1 \in 1..Len(t)
      BY <1>0
    <2>2. PrefixSums(t)[n] = PrefixSums(s)[n] /\ t[n + 1].committed = s[n + 1].committed
      BY <2>1
    <2>3. /\ PrefixSums(s)[n + 1] = PrefixSums(s)[n] + s[n + 1].committed
          /\ PrefixSums(t)[n + 1] = PrefixSums(t)[n] + t[n + 1].committed
      BY <1>0, <2>1
    <2> QED
      BY <2>2, <2>3
  <1>3. \A n \in Nat : P(n)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction
  <1>4. PrefixSums(t)[Len(s)] = PrefixSums(s)[Len(s)]
    BY <1>0, <1>3
  <1> QED
    BY <1>0, <1>4 DEF CommittedSum

\* Committing c positions of step k, which committed none, adds c.
LEMMA SumUpdate ==
  ASSUME NEW s \in Seq(StepRecs), NEW t \in Seq(StepRecs), Len(t) = Len(s),
         NEW k \in 1..Len(s), s[k].committed = 0,
         \A i \in 1..Len(s) : i # k => t[i].committed = s[i].committed
  PROVE  CommittedSum(t) = CommittedSum(s) + t[k].committed
  <1> DEFINE P(n) == n \in 0..Len(s) =>
                     PrefixSums(t)[n] = PrefixSums(s)[n] + (IF n >= k THEN t[k].committed ELSE 0)
  <1>0. /\ PrefixSums(s)[0] = 0
        /\ \A i \in 1..Len(s) : PrefixSums(s)[i] = PrefixSums(s)[i - 1] + s[i].committed
        /\ PrefixSums(t)[0] = 0
        /\ \A i \in 1..Len(t) : PrefixSums(t)[i] = PrefixSums(t)[i - 1] + t[i].committed
        /\ \A i \in 0..Len(s) : PrefixSums(s)[i] \in Nat
        /\ Len(s) \in Nat
        /\ t[k].committed \in Nat
    BY PrefixSumsDef, StepsType
  <1>1. P(0)
    BY <1>0
  <1>2. \A n \in Nat : P(n) => P(n + 1)
    <2> SUFFICES ASSUME NEW n \in Nat, P(n), n + 1 \in 0..Len(s)
                 PROVE  PrefixSums(t)[n + 1]
                          = PrefixSums(s)[n + 1] + (IF n + 1 >= k THEN t[k].committed ELSE 0)
      OBVIOUS
    <2>1. PrefixSums(t)[n + 1] = PrefixSums(t)[n] + t[n + 1].committed
          /\ PrefixSums(s)[n + 1] = PrefixSums(s)[n] + s[n + 1].committed
      BY <1>0
    <2>2. CASE n + 1 = k
      <3>0. n \in 0..Len(s) /\ n < k /\ PrefixSums(s)[n] \in Nat
        BY <1>0, <2>2
      <3>1. n < k /\ PrefixSums(t)[n] = PrefixSums(s)[n] /\ s[n + 1].committed = 0
        BY <2>2, <3>0
      <3> QED
        BY <1>0, <2>1, <2>2, <3>1
    <2>3. CASE n + 1 # k
      <3>a. n \in 0..Len(s) /\ n + 1 \in 1..Len(s) /\ n + 1 # k
        BY <2>3
      <3>b. PrefixSums(s)[n] \in Nat /\ t[k].committed \in Nat
        BY <1>0, <3>a
      <3>c. t[n + 1].committed = s[n + 1].committed
        BY <3>a
      <3>d. s[n + 1].committed \in Nat
        BY <3>a, StepsType
      <3>e. n + 1 >= k <=> n >= k
        BY <3>a
      <3>0. /\ n \in 0..Len(s) /\ n + 1 \in 1..Len(s)
            /\ PrefixSums(s)[n] \in Nat /\ t[k].committed \in Nat
            /\ t[n + 1].committed = s[n + 1].committed
            /\ (n + 1 >= k <=> n >= k)
            /\ s[n + 1].committed \in Nat
        BY <3>a, <3>b, <3>c, <3>d, <3>e
      <3>1. PrefixSums(t)[n] = PrefixSums(s)[n] + (IF n >= k THEN t[k].committed ELSE 0)
        BY <3>0
      <3> QED
        BY <2>1, <3>0, <3>1
    <2> QED
      BY <2>2, <2>3
  <1>3. \A n \in Nat : P(n)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction
  <1> QED
    BY <1>0, <1>3 DEF CommittedSum

\* The oldest step's committed positions and those of the steps behind it (t).
LEMMA SumTail ==
  ASSUME NEW s \in Seq(StepRecs), NEW t \in Seq(StepRecs), Len(s) >= 1, Len(t) = Len(s) - 1,
         \A i \in 1..Len(t) : t[i].committed = s[i + 1].committed
  PROVE  CommittedSum(s) = s[1].committed + CommittedSum(t)
  <1> DEFINE P(n) == n \in 0..Len(t) =>
                     PrefixSums(s)[n + 1] = s[1].committed + PrefixSums(t)[n]
  <1>0. /\ PrefixSums(s)[0] = 0
        /\ \A i \in 1..Len(s) : PrefixSums(s)[i] = PrefixSums(s)[i - 1] + s[i].committed
        /\ PrefixSums(t)[0] = 0
        /\ \A i \in 1..Len(t) : PrefixSums(t)[i] = PrefixSums(t)[i - 1] + t[i].committed
        /\ \A i \in 0..Len(t) : PrefixSums(t)[i] \in Nat
        /\ Len(s) \in Nat /\ Len(t) \in Nat
        /\ \A i \in 1..Len(s) : s[i].committed \in Nat
    BY PrefixSumsDef, StepsType
  <1>1. P(0)
    BY <1>0
  <1>2. \A n \in Nat : P(n) => P(n + 1)
    <2> SUFFICES ASSUME NEW n \in Nat, P(n), n + 1 \in 0..Len(t)
                 PROVE  PrefixSums(s)[n + 2] = s[1].committed + PrefixSums(t)[n + 1]
      OBVIOUS
    <2>1. PrefixSums(s)[n + 2] = PrefixSums(s)[n + 1] + s[n + 2].committed
      BY <1>0
    <2>2. PrefixSums(t)[n + 1] = PrefixSums(t)[n] + s[n + 2].committed
      BY <1>0
    <2> QED
      BY <1>0, <2>1, <2>2
  <1>3. \A n \in Nat : P(n)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction
  <1> QED
    BY <1>0, <1>3 DEF CommittedSum
=============================================================================
