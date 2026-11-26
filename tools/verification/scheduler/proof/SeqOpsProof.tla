----------------------------- MODULE SeqOpsProof ----------------------------
(***************************************************************************)
(* TLAPS proofs of the sequence, fold, filter, sum, removal and            *)
(* cardinality lemmas in `SeqOps`, kept independent of `KvScheduler` so    *)
(* obligations stay small and fast.                                        *)
(***************************************************************************)
EXTENDS Integers, SeqOps, SequenceTheorems, FiniteSetTheorems, TLAPS

LOCAL NI == INSTANCE NaturalsInduction

-----------------------------------------------------------------------------
(* Bounded left fold `Fold(n, init, F)` over 1..n.                         *)

THEOREM FoldZero ==
  ASSUME NEW init, NEW F(_, _)
  PROVE  Fold(0, init, F) = init
  <1> DEFINE r == [i \in 0..0 |-> init]
  <1>1. r = [i \in 0..0 |-> IF i = 0 THEN init ELSE F(r[i - 1], i)]
    <2>1. DOMAIN r = 0..0 OBVIOUS
    <2>2. \A i \in 0..0 : r[i] = IF i = 0 THEN init ELSE F(r[i - 1], i) OBVIOUS
    <2> QED BY <2>1, <2>2
  <1>2. \A f : f = [i \in 0..0 |-> IF i = 0 THEN init ELSE F(f[i - 1], i)] => f[0] = init
    <2> SUFFICES ASSUME NEW f, f = [i \in 0..0 |-> IF i = 0 THEN init ELSE F(f[i - 1], i)]
                 PROVE  f[0] = init OBVIOUS
    <2>1. 0 \in 0..0 OBVIOUS
    <2> QED BY <2>1
  <1> DEFINE f == CHOOSE g : g = [i \in 0..0 |-> IF i = 0 THEN init ELSE F(g[i - 1], i)]
  <1>3. f = [i \in 0..0 |-> IF i = 0 THEN init ELSE F(f[i - 1], i)] BY <1>1
  <1>4. f[0] = init BY <1>2, <1>3
  <1> QED BY <1>4 DEF Fold

THEOREM FoldStep ==
  ASSUME NEW n \in Nat, NEW init, NEW F(_, _)
  PROVE  Fold(n + 1, init, F) = F(Fold(n, init, F), n + 1)
  <1> DEFINE SF(v, i) == IF i <= n + 1 THEN F(v, i) ELSE init
             h == CHOOSE g : g = [i \in Nat |-> IF i = 0 THEN init ELSE SF(g[i - 1], i)]
  <1>1. NI!NatInductiveDefHypothesis(h, init, SF) BY DEF NI!NatInductiveDefHypothesis
  <1>2. NI!NatInductiveDefConclusion(h, init, SF)
    <2>1. HIDE DEF SF, h
    <2> QED BY ONLY <1>1, NI!NatInductiveDef
  <1>3. h = [i \in Nat |-> IF i = 0 THEN init ELSE SF(h[i - 1], i)]
    BY ONLY <1>2 DEF NI!NatInductiveDefConclusion
  <1>a. HIDE DEF h
  <1>4. \A m \in 0..(n + 1) : Fold(m, init, F) = h[m]
    <2> SUFFICES ASSUME NEW m \in 0..(n + 1) PROVE Fold(m, init, F) = h[m] OBVIOUS
    <2> DEFINE r == [i \in 0..m |-> h[i]]
    <2>1. \A i \in 0..m : r[i] = IF i = 0 THEN init ELSE F(r[i - 1], i)
      <3> SUFFICES ASSUME NEW i \in 0..m PROVE r[i] = IF i = 0 THEN init ELSE F(r[i - 1], i) OBVIOUS
      <3>1. i \in Nat /\ i <= n + 1 /\ r[i] = h[i] OBVIOUS
      <3>2. h[i] = IF i = 0 THEN init ELSE SF(h[i - 1], i)
        <4>1. HIDE DEF SF
        <4> QED BY ONLY <1>3, <3>1
      <3>3. CASE i = 0 BY ONLY <3>1, <3>2, <3>3
      <3>4. CASE i # 0
        <4>1. i - 1 \in 0..m /\ r[i - 1] = h[i - 1] BY <3>1, <3>4
        <4>2. SF(h[i - 1], i) = F(h[i - 1], i) BY ONLY <3>1, <3>4 DEF SF
        <4> QED BY ONLY <3>1, <3>2, <3>4, <4>1, <4>2
      <3> QED BY <3>3, <3>4
    <2>2. r = [i \in 0..m |-> IF i = 0 THEN init ELSE F(r[i - 1], i)]
      <3>1. DOMAIN r = 0..m OBVIOUS
      <3> QED BY ONLY <3>1, <2>1
    <2>3. \A f : f = [i \in 0..m |-> IF i = 0 THEN init ELSE F(f[i - 1], i)] => f[m] = r[m]
      <3> SUFFICES ASSUME NEW f, f = [i \in 0..m |-> IF i = 0 THEN init ELSE F(f[i - 1], i)]
                   PROVE  f[m] = r[m] OBVIOUS
      <3> DEFINE Q(i) == i <= m => f[i] = r[i]
      <3>1. Q(0)
        <4>1. 0 \in 0..m OBVIOUS
        <4>2. f[0] = init BY ONLY <4>1, f = [i \in 0..m |-> IF i = 0 THEN init ELSE F(f[i - 1], i)]
        <4>3. r[0] = init BY ONLY <2>1, <4>1
        <4> QED BY ONLY <4>2, <4>3 DEF Q
      <3>2. \A i \in Nat : Q(i) => Q(i + 1)
        <4> SUFFICES ASSUME NEW i \in Nat, Q(i), i + 1 <= m PROVE f[i + 1] = r[i + 1] BY DEF Q
        <4>1. i \in 0..m /\ i + 1 \in 0..m /\ (i + 1) - 1 = i /\ i + 1 # 0 /\ i <= m OBVIOUS
        <4>2. f[i] = r[i] BY ONLY <4>1, Q(i) DEF Q
        <4>3. f[i + 1] = F(f[i], i + 1) BY ONLY <4>1, f = [ii \in 0..m |-> IF ii = 0 THEN init ELSE F(f[ii - 1], ii)]
        <4>4. r[i + 1] = F(r[i], i + 1) BY ONLY <2>1, <4>1
        <4> QED BY ONLY <4>2, <4>3, <4>4
      <3>3. HIDE DEF Q
      <3>4. \A i \in Nat : Q(i) BY ONLY <3>1, <3>2, NatInduction
      <3> QED BY ONLY <3>4, m \in 0..(n + 1) DEF Q
    <2> DEFINE f == CHOOSE g : g = [i \in 0..m |-> IF i = 0 THEN init ELSE F(g[i - 1], i)]
    <2>4. f = [i \in 0..m |-> IF i = 0 THEN init ELSE F(f[i - 1], i)] BY ONLY <2>2
    <2>5. f[m] = r[m] BY ONLY <2>3, <2>4
    <2>6. r[m] = h[m] OBVIOUS
    <2> QED BY ONLY <2>5, <2>6 DEF Fold
  <1>5. Fold(n, init, F) = h[n] /\ Fold(n + 1, init, F) = h[n + 1] BY ONLY <1>4, n \in Nat
  <1>6. h[n + 1] = F(h[n], n + 1)
    <2>1. n + 1 \in Nat /\ n + 1 # 0 /\ n + 1 <= n + 1 /\ (n + 1) - 1 = n OBVIOUS
    <2>2. h[n + 1] = SF(h[n], n + 1)
      <3>1. HIDE DEF SF
      <3> QED BY ONLY <1>3, <2>1
    <2>3. SF(h[n], n + 1) = F(h[n], n + 1) BY ONLY <2>1 DEF SF
    <2> QED BY ONLY <2>2, <2>3
  <1> QED BY ONLY <1>5, <1>6

THEOREM FoldExt ==
  ASSUME NEW n \in Nat, NEW init, NEW F(_, _), NEW G(_, _),
         \A i \in 1..n : \A v : F(v, i) = G(v, i)
  PROVE  Fold(n, init, F) = Fold(n, init, G)
  <1> DEFINE Q(k) == k <= n => Fold(k, init, F) = Fold(k, init, G)
  <1>1. Q(0)
    <2>1. Fold(0, init, F) = init BY ONLY FoldZero
    <2>2. Fold(0, init, G) = init BY ONLY FoldZero
    <2> QED BY <2>1, <2>2 DEF Q
  <1>2. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= n
                 PROVE  Fold(k + 1, init, F) = Fold(k + 1, init, G) BY DEF Q
    <2>1. k <= n /\ k + 1 \in 1..n OBVIOUS
    <2>2. Fold(k, init, F) = Fold(k, init, G) BY <2>1 DEF Q
    <2>3. Fold(k + 1, init, F) = F(Fold(k, init, F), k + 1) BY ONLY k \in Nat, FoldStep
    <2>4. Fold(k + 1, init, G) = G(Fold(k, init, G), k + 1) BY ONLY k \in Nat, FoldStep
    <2>5. F(Fold(k, init, F), k + 1) = G(Fold(k, init, F), k + 1) BY <2>1
    <2> QED BY <2>2, <2>3, <2>4, <2>5
  <1>3. HIDE DEF Q
  <1>4. \A k \in Nat : Q(k) BY ONLY <1>1, <1>2, NatInduction
  <1> QED BY <1>4 DEF Q

-----------------------------------------------------------------------------
(* Elems helpers.                                                          *)

LEMMA ElemsEmpty == Elems(<<>>) = {}
  BY EmptySeq DEF Elems

LEMMA ElemsAppend ==
  ASSUME NEW S, NEW q \in Seq(S), NEW e \in S
  PROVE  Elems(Append(q, e)) = Elems(q) \cup {e}
  <1>1. Len(q) \in Nat /\ Len(Append(q, e)) = Len(q) + 1
        /\ (\A i \in 1..Len(q) : Append(q, e)[i] = q[i])
        /\ Append(q, e)[Len(q) + 1] = e
    BY LenProperties, AppendProperties
  <1> QED BY <1>1 DEF Elems

LEMMA ElemsConcat ==
  ASSUME NEW S, NEW q1 \in Seq(S), NEW q2 \in Seq(S)
  PROVE  Elems(q1 \o q2) = Elems(q1) \cup Elems(q2)
  <1>1. Len(q1) \in Nat /\ Len(q2) \in Nat /\ Len(q1 \o q2) = Len(q1) + Len(q2)
        /\ (\A i \in 1..Len(q1) : (q1 \o q2)[i] = q1[i])
        /\ (\A i \in (Len(q1) + 1)..(Len(q1) + Len(q2)) : (q1 \o q2)[i] = q2[i - Len(q1)])
    BY LenProperties, ConcatProperties
  <1>2. Elems(q1 \o q2) \subseteq Elems(q1) \cup Elems(q2)
    <2> SUFFICES ASSUME NEW y \in Elems(q1 \o q2) PROVE y \in Elems(q1) \cup Elems(q2) OBVIOUS
    <2>1. PICK i \in 1..Len(q1 \o q2) : (q1 \o q2)[i] = y BY DEF Elems
    <2>2. CASE i <= Len(q1)
      BY <1>1, <2>1, <2>2 DEF Elems
    <2>3. CASE i > Len(q1)
      <3>1. i - Len(q1) \in 1..Len(q2) /\ (q1 \o q2)[i] = q2[i - Len(q1)] BY <1>1, <2>1, <2>3
      <3> QED BY <2>1, <3>1 DEF Elems
    <2> QED BY <1>1, <2>1, <2>2, <2>3
  <1>3. Elems(q1) \subseteq Elems(q1 \o q2)
    <2> SUFFICES ASSUME NEW y \in Elems(q1) PROVE y \in Elems(q1 \o q2) OBVIOUS
    <2>1. PICK i \in 1..Len(q1) : q1[i] = y BY DEF Elems
    <2>2. i \in 1..Len(q1 \o q2) /\ (q1 \o q2)[i] = y BY <1>1, <2>1
    <2> QED BY <2>2 DEF Elems
  <1>4. Elems(q2) \subseteq Elems(q1 \o q2)
    <2> SUFFICES ASSUME NEW y \in Elems(q2) PROVE y \in Elems(q1 \o q2) OBVIOUS
    <2>1. PICK j \in 1..Len(q2) : q2[j] = y BY DEF Elems
    <2>2. Len(q1) + j \in 1..Len(q1 \o q2) /\ Len(q1) + j > Len(q1)
          /\ (Len(q1) + j) - Len(q1) = j BY <1>1, <2>1
    <2>3. (q1 \o q2)[Len(q1) + j] = y BY <1>1, <2>1, <2>2
    <2> QED BY <2>2, <2>3 DEF Elems
  <1> QED BY <1>2, <1>3, <1>4

LEMMA ElemsSubset ==
  ASSUME NEW S, NEW q \in Seq(S)
  PROVE  Elems(q) \subseteq S
  BY ElementOfSeq DEF Elems

LEMMA SubSeqProp ==
  ASSUME NEW S, NEW q \in Seq(S), NEW m \in Int, NEW n \in Int,
         m >= 1, n <= Len(q)
  PROVE  /\ SubSeq(q, m, n) \in Seq(S)
         /\ Elems(SubSeq(q, m, n)) \subseteq Elems(q)
         /\ (m <= n => /\ Len(SubSeq(q, m, n)) = n - m + 1
                       /\ \A i \in 1..(n - m + 1) : SubSeq(q, m, n)[i] = q[m + i - 1])
         /\ (n < m => SubSeq(q, m, n) = <<>>)
  <1>1. Len(q) \in Nat BY LenProperties
  <1>2. CASE n < m
    <2>1. SubSeq(q, m, n) = <<>> BY <1>2, SubSeqEmpty
    <2> QED BY <1>2, <2>1, EmptySeq, ElemsEmpty
  <1>3. CASE m <= n
    <2>1. \A i \in m..n : i \in 1..Len(q) BY <1>1, <1>3
    <2>2. \A i \in m..n : q[i] \in S BY <2>1, ElementOfSeq
    <2>3. SubSeq(q, m, n) \in Seq(S)
          /\ Len(SubSeq(q, m, n)) = n - m + 1
          /\ \A i \in 1..(n - m + 1) : SubSeq(q, m, n)[i] = q[m + i - 1]
      BY <1>3, <2>2, SubSeqProperties
    <2>4. Elems(SubSeq(q, m, n)) \subseteq Elems(q)
      <3> SUFFICES ASSUME NEW y \in Elems(SubSeq(q, m, n)) PROVE y \in Elems(q) OBVIOUS
      <3>1. PICK i \in 1..Len(SubSeq(q, m, n)) : SubSeq(q, m, n)[i] = y BY DEF Elems
      <3>2. i \in 1..(n - m + 1) /\ m + i - 1 \in 1..Len(q) BY <1>1, <1>3, <2>3, <3>1
      <3>3. y = q[m + i - 1] BY <2>3, <3>1, <3>2
      <3> QED BY <3>2, <3>3 DEF Elems
    <2> QED BY <1>3, <2>3, <2>4
  <1> QED BY <1>2, <1>3

-----------------------------------------------------------------------------
(* SumSeq lemmas.                                                          *)

LEMMA SumSeqNat ==
  ASSUME NEW S, NEW q \in Seq(S), NEW F(_), \A x \in S : F(x) \in Nat
  PROVE  SumSeq(q, F) \in Nat
  <1> DEFINE StepF(acc, i) == acc + F(q[i])
             Q(k) == k <= Len(q) => Fold(k, 0, StepF) \in Nat
  <1>1. Len(q) \in Nat BY LenProperties
  <1>2. Q(0)
    <2>1. Fold(0, 0, StepF) = 0 BY ONLY FoldZero
    <2> QED BY <2>1 DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(q)
                 PROVE  Fold(k + 1, 0, StepF) \in Nat BY DEF Q
    <2>1. k <= Len(q) /\ k + 1 \in 1..Len(q) BY <1>1
    <2>2. Fold(k, 0, StepF) \in Nat BY <2>1 DEF Q
    <2>3. q[k + 1] \in S BY <2>1, ElementOfSeq
    <2>4. F(q[k + 1]) \in Nat BY <2>3
    <2>5. Fold(k + 1, 0, StepF) = StepF(Fold(k, 0, StepF), k + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY k \in Nat, FoldStep
    <2> QED BY <2>2, <2>4, <2>5 DEF StepF
  <1>4. HIDE DEF Q
  <1>5. \A k \in Nat : Q(k) BY ONLY <1>2, <1>3, NatInduction
  <1>6. Fold(Len(q), 0, StepF) \in Nat BY <1>1, <1>5 DEF Q
  <1>7. Fold(Len(q), 0, StepF) = SumSeq(q, F)
    <2>1. \A i \in 1..Len(q) : \A v : StepF(v, i) = v + F(q[i]) BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt DEF SumSeq
  <1> QED BY <1>6, <1>7

LEMMA SumSeqEmpty ==
  ASSUME NEW F(_)
  PROVE  SumSeq(<<>>, F) = 0
  <1>1. Len(<<>>) = 0 BY EmptySeq
  <1>2. Fold(0, 0, LAMBDA acc, i : acc + F(<<>>[i])) = 0 BY ONLY FoldZero
  <1> QED BY <1>1, <1>2 DEF SumSeq

LEMMA SumSeqAppend ==
  ASSUME NEW S, NEW q \in Seq(S), NEW e \in S, NEW F(_)
  PROVE  SumSeq(Append(q, e), F) = SumSeq(q, F) + F(e)
  <1>1. Len(q) \in Nat /\ Len(Append(q, e)) = Len(q) + 1
        /\ (\A i \in 1..Len(q) : Append(q, e)[i] = q[i])
        /\ Append(q, e)[Len(q) + 1] = e
    BY LenProperties, AppendProperties
  <1> DEFINE G1(acc, i) == acc + F(Append(q, e)[i])
             G2(acc, i) == acc + F(q[i])
  <1>2. Fold(Len(q) + 1, 0, G1) = G1(Fold(Len(q), 0, G1), Len(q) + 1)
    <2>0. Len(q) \in Nat BY <1>1
    <2>1. HIDE DEF G1
    <2> QED BY ONLY <2>0, FoldStep
  <1>3. Fold(Len(q), 0, G1) = Fold(Len(q), 0, G2)
    <2>0. Len(q) \in Nat BY <1>1
    <2>1. \A i \in 1..Len(q) : \A v : G1(v, i) = G2(v, i) BY <1>1 DEF G1, G2
    <2>2. HIDE DEF G1, G2
    <2> QED BY ONLY <2>0, <2>1, FoldExt
  <1>4. SumSeq(Append(q, e), F) = Fold(Len(q) + 1, 0, G1)
    <2>1. Len(q) + 1 \in Nat BY <1>1
    <2>2. \A i \in 1..(Len(q) + 1) : \A v : v + F(Append(q, e)[i]) = G1(v, i) BY DEF G1
    <2>3. HIDE DEF G1
    <2> QED BY <1>1, <2>1, <2>2, FoldExt DEF SumSeq
  <1>5. SumSeq(q, F) = Fold(Len(q), 0, G2)
    <2>1. \A i \in 1..Len(q) : \A v : v + F(q[i]) = G2(v, i) BY DEF G2
    <2>2. HIDE DEF G2
    <2> QED BY <1>1, <2>1, FoldExt DEF SumSeq
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF G1

LEMMA SumSeqConcat ==
  ASSUME NEW S, NEW q1 \in Seq(S), NEW q2 \in Seq(S), NEW F(_), \A x \in S : F(x) \in Nat
  PROVE  SumSeq(q1 \o q2, F) = SumSeq(q1, F) + SumSeq(q2, F)
  <1> DEFINE P(s2) == SumSeq(q1 \o s2, F) = SumSeq(q1, F) + SumSeq(s2, F)
  <1>1. P(<<>>)
    <2>1. q1 \o <<>> = q1 BY ConcatEmptySeq
    <2>2. SumSeq(<<>>, F) = 0 BY ONLY SumSeqEmpty
    <2>3. SumSeq(q1, F) \in Nat BY ONLY q1 \in Seq(S), \A x \in S : F(x) \in Nat, SumSeqNat
    <2> QED BY <2>1, <2>2, <2>3 DEF P
  <1>2. \A s2 \in Seq(S), e \in S : P(s2) => P(Append(s2, e))
    <2> SUFFICES ASSUME NEW s2 \in Seq(S), NEW e \in S, P(s2) PROVE P(Append(s2, e)) OBVIOUS
    <2>0. q1 \o s2 \in Seq(S) BY ConcatProperties
    <2>1. q1 \o Append(s2, e) = Append(q1 \o s2, e)
      <3>0. Len(q1) \in Nat /\ Len(s2) \in Nat BY LenProperties
      <3>1. Append(s2, e) \in Seq(S) /\ q1 \o Append(s2, e) \in Seq(S)
            /\ Append(q1 \o s2, e) \in Seq(S)
        BY <2>0, ConcatProperties, AppendProperties
      <3>2. Len(q1 \o Append(s2, e)) = Len(q1) + Len(s2) + 1
            /\ Len(Append(q1 \o s2, e)) = Len(q1) + Len(s2) + 1
        BY <2>0, <3>0, ConcatProperties, AppendProperties
      <3>3. \A i \in 1..(Len(q1) + Len(s2) + 1) : (q1 \o Append(s2, e))[i] = Append(q1 \o s2, e)[i]
        <4> SUFFICES ASSUME NEW i \in 1..(Len(q1) + Len(s2) + 1)
                     PROVE  (q1 \o Append(s2, e))[i] = Append(q1 \o s2, e)[i] OBVIOUS
        <4>1. CASE i <= Len(q1)
          BY <4>1, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
        <4>2. CASE i > Len(q1) /\ i <= Len(q1) + Len(s2)
          <5>1. i - Len(q1) \in 1..Len(s2) BY <4>2, <3>0
          <5>2. (q1 \o Append(s2, e))[i] = Append(s2, e)[i - Len(q1)]
            BY <4>2, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
          <5>3. Append(s2, e)[i - Len(q1)] = s2[i - Len(q1)] BY <5>1, AppendProperties
          <5>4. Append(q1 \o s2, e)[i] = (q1 \o s2)[i] BY <4>2, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
          <5>5. (q1 \o s2)[i] = s2[i - Len(q1)] BY <4>2, <3>0, ConcatProperties
          <5> QED BY <5>2, <5>3, <5>4, <5>5
        <4>3. CASE i = Len(q1) + Len(s2) + 1
          <5>1. (q1 \o Append(s2, e))[i] = Append(s2, e)[Len(s2) + 1]
            BY <4>3, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
          <5>2. Append(s2, e)[Len(s2) + 1] = e BY AppendProperties
          <5>3. Append(q1 \o s2, e)[i] = e BY <4>3, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
          <5> QED BY <5>1, <5>2, <5>3
        <4> QED BY <4>1, <4>2, <4>3, <3>0
      <3> QED BY <3>1, <3>2, <3>3, SeqEqual
    <2>2. SumSeq(Append(q1 \o s2, e), F) = SumSeq(q1 \o s2, F) + F(e)
      BY ONLY <2>0, e \in S, SumSeqAppend
    <2>3. SumSeq(q1 \o Append(s2, e), F) = SumSeq(q1 \o s2, F) + F(e)
      BY <2>1, <2>2
    <2>4. SumSeq(Append(s2, e), F) = SumSeq(s2, F) + F(e)
      BY ONLY s2 \in Seq(S), e \in S, SumSeqAppend
    <2>5. SumSeq(q1, F) \in Nat BY ONLY q1 \in Seq(S), \A x \in S : F(x) \in Nat, SumSeqNat
    <2>6. SumSeq(s2, F) \in Nat BY ONLY s2 \in Seq(S), \A x \in S : F(x) \in Nat, SumSeqNat
    <2>7. F(e) \in Nat OBVIOUS
    <2> QED BY <2>3, <2>4, <2>5, <2>6, <2>7 DEF P
  <1>3. HIDE DEF P
  <1>4. \A s2 \in Seq(S) : P(s2) BY ONLY <1>1, <1>2, SequencesInductionAppend
  <1> QED BY <1>4 DEF P

LEMMA SumSeqLe ==
  ASSUME NEW S, NEW q \in Seq(S), NEW F(_), NEW G(_),
         \A x \in S : F(x) \in Nat,
         \A x \in S : G(x) \in Nat,
         \A x \in S : F(x) <= G(x)
  PROVE  SumSeq(q, F) <= SumSeq(q, G)
  <1> DEFINE P(s) == SumSeq(s, F) <= SumSeq(s, G)
  <1>1. P(<<>>)
    <2>1. SumSeq(<<>>, F) = 0 BY ONLY SumSeqEmpty
    <2>2. SumSeq(<<>>, G) = 0 BY ONLY SumSeqEmpty
    <2> QED BY <2>1, <2>2 DEF P
  <1>2. \A s \in Seq(S), e \in S : P(s) => P(Append(s, e))
    <2> SUFFICES ASSUME NEW s \in Seq(S), NEW e \in S, P(s) PROVE P(Append(s, e)) OBVIOUS
    <2>1. SumSeq(s, F) \in Nat BY ONLY s \in Seq(S), \A x \in S : F(x) \in Nat, SumSeqNat
    <2>2. SumSeq(s, G) \in Nat BY ONLY s \in Seq(S), \A x \in S : G(x) \in Nat, SumSeqNat
    <2>3. SumSeq(Append(s, e), F) = SumSeq(s, F) + F(e) BY ONLY s \in Seq(S), e \in S, SumSeqAppend
    <2>4. SumSeq(Append(s, e), G) = SumSeq(s, G) + G(e) BY ONLY s \in Seq(S), e \in S, SumSeqAppend
    <2>5. F(e) \in Nat /\ G(e) \in Nat /\ F(e) <= G(e) OBVIOUS
    <2> QED BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF P
  <1>3. HIDE DEF P
  <1>4. \A s \in Seq(S) : P(s) BY ONLY <1>1, <1>2, SequencesInductionAppend
  <1> QED BY <1>4 DEF P

-----------------------------------------------------------------------------
(* RemoveFirst lemmas.                                                     *)

LEMMA RemoveFirstProp ==
  ASSUME NEW S, NEW q \in Seq(S), NEW x
  PROVE  /\ RemoveFirst(q, x) \in Seq(S)
         /\ Elems(RemoveFirst(q, x)) \subseteq Elems(q)
         /\ (x \in Elems(q) => Len(RemoveFirst(q, x)) = Len(q) - 1)
  <1>1. CASE \E i \in 1..Len(q) : q[i] = x
    <2> DEFINE P(i) == i \in 1..Len(q) /\ q[i] = x
    <2>1. PICK i0 \in 1..Len(q) : q[i0] = x BY <1>1
    <2>2. i0 \in Nat /\ P(i0) BY <2>1, LenProperties DEF P
    <2>3. \E m \in Nat : P(m) /\ \A j \in 0..(m - 1) : ~P(j)
      <3>1. HIDE DEF P
      <3> QED BY ONLY <2>2, SmallestNatural
    <2>4. PICK m \in Nat : m \in 1..Len(q) /\ q[m] = x /\ \A j \in 1..(m - 1) : q[j] # x
      BY <2>3 DEF P
    <2> DEFINE k == CHOOSE i \in 1..Len(q) : q[i] = x /\ \A j \in 1..(i - 1) : q[j] # x
    <2>5. k \in 1..Len(q) /\ q[k] = x /\ \A j \in 1..(k - 1) : q[j] # x BY <2>4
    <2> DEFINE s1 == SubSeq(q, 1, k - 1)
               s2 == SubSeq(q, k + 1, Len(q))
    <2>6. RemoveFirst(q, x) = s1 \o s2 BY <1>1 DEF RemoveFirst
    <2>a. HIDE DEF k
    <2>7. Len(q) \in Nat /\ k \in Int BY <2>5, LenProperties
    <2>8. s1 \in Seq(S) /\ Len(s1) = k - 1 /\ \A i \in 1..(k - 1) : s1[i] = q[i]
      <3>1. 1 \in Int /\ k - 1 \in Int /\ 1 >= 1 /\ k - 1 <= Len(q) BY <2>5, <2>7
      <3>2. CASE k = 1 BY <3>1, <3>2, SubSeqProp, EmptySeq
      <3>3. CASE k > 1
        <4>1. 1 <= k - 1 /\ (k - 1) - 1 + 1 = k - 1 BY <2>5, <2>7, <3>3
        <4>2. \A i \in 1..(k - 1) : 1 + i - 1 = i BY <2>5, <2>7, <3>3
        <4> QED BY <3>1, <4>1, <4>2, SubSeqProp
      <3> QED BY <2>5, <2>7, <3>2, <3>3
    <2>9. s2 \in Seq(S) /\ Len(s2) = Len(q) - k /\ \A i \in 1..(Len(q) - k) : s2[i] = q[k + i]
      <3>1. k + 1 \in Int /\ Len(q) \in Int /\ k + 1 >= 1 /\ Len(q) <= Len(q) BY <2>5, <2>7
      <3>2. CASE k = Len(q) BY <3>1, <3>2, SubSeqProp, EmptySeq
      <3>3. CASE k < Len(q)
        <4>1. k + 1 <= Len(q) /\ Len(q) - (k + 1) + 1 = Len(q) - k BY <2>5, <2>7, <3>3
        <4>2. \A i \in 1..(Len(q) - k) : (k + 1) + i - 1 = k + i BY <2>5, <2>7, <3>3
        <4> QED BY <3>1, <4>1, <4>2, SubSeqProp
      <3> QED BY <2>5, <2>7, <3>2, <3>3
    <2>10. s1 \o s2 \in Seq(S) /\ Len(s1 \o s2) = Len(q) - 1
      <3>1. s1 \o s2 \in Seq(S) /\ Len(s1 \o s2) = Len(s1) + Len(s2)
        BY <2>8, <2>9, ConcatProperties
      <3> QED BY <3>1, <2>5, <2>7, <2>8, <2>9
    <2>11. Elems(s1 \o s2) \subseteq Elems(q)
      <3>1. Elems(s1 \o s2) = Elems(s1) \cup Elems(s2) BY <2>8, <2>9, ElemsConcat
      <3>2. 1 \in Int /\ k - 1 \in Int /\ 1 >= 1 /\ k - 1 <= Len(q) BY <2>5, <2>7
      <3>3. k + 1 \in Int /\ Len(q) \in Int /\ k + 1 >= 1 /\ Len(q) <= Len(q) BY <2>5, <2>7
      <3>4. Elems(s1) \subseteq Elems(q) BY <3>2, SubSeqProp
      <3>5. Elems(s2) \subseteq Elems(q) BY <3>3, SubSeqProp
      <3> QED BY <3>1, <3>4, <3>5
    <2> QED BY <2>6, <2>10, <2>11
  <1>2. CASE ~\E i \in 1..Len(q) : q[i] = x
    BY <1>2 DEF RemoveFirst, Elems
  <1> QED BY <1>1, <1>2

LEMMA RemoveFirstSum ==
  ASSUME NEW S, NEW q \in Seq(S), NEW x \in Elems(q), NEW F(_), \A y \in S : F(y) \in Nat
  PROVE  SumSeq(RemoveFirst(q, x), F) + F(x) = SumSeq(q, F)
  <1>1. \E i \in 1..Len(q) : q[i] = x BY DEF Elems
  <1> DEFINE P(i) == i \in 1..Len(q) /\ q[i] = x
  <1>2. PICK i0 \in 1..Len(q) : q[i0] = x BY <1>1
  <1>3. i0 \in Nat /\ P(i0) BY <1>2, LenProperties DEF P
  <1>4. \E m \in Nat : P(m) /\ \A j \in 0..(m - 1) : ~P(j)
    <2>1. HIDE DEF P
    <2> QED BY ONLY <1>3, SmallestNatural
  <1>5. PICK m \in Nat : m \in 1..Len(q) /\ q[m] = x /\ \A j \in 1..(m - 1) : q[j] # x
    BY <1>4 DEF P
  <1> DEFINE k == CHOOSE i \in 1..Len(q) : q[i] = x /\ \A j \in 1..(i - 1) : q[j] # x
  <1>6. k \in 1..Len(q) /\ q[k] = x /\ x \in S BY <1>5, ElementOfSeq
  <1> DEFINE s1 == SubSeq(q, 1, k - 1)
             s2 == SubSeq(q, k + 1, Len(q))
  <1>7. RemoveFirst(q, x) = s1 \o s2 BY <1>1 DEF RemoveFirst
  <1>a. HIDE DEF k
  <1>8. Len(q) \in Nat /\ k \in Int BY <1>6, LenProperties
  <1>9. s1 \in Seq(S) /\ Len(s1) = k - 1 /\ \A i \in 1..(k - 1) : s1[i] = q[i]
    <2>1. 1 \in Int /\ k - 1 \in Int /\ 1 >= 1 /\ k - 1 <= Len(q) BY <1>6, <1>8
    <2>2. CASE k = 1 BY <2>1, <2>2, SubSeqProp, EmptySeq
    <2>3. CASE k > 1
      <3>1. 1 <= k - 1 /\ (k - 1) - 1 + 1 = k - 1 BY <1>6, <1>8, <2>3
      <3>2. \A i \in 1..(k - 1) : 1 + i - 1 = i BY <1>6, <1>8, <2>3
      <3> QED BY <2>1, <3>1, <3>2, SubSeqProp
    <2> QED BY <1>6, <1>8, <2>2, <2>3
  <1>10. s2 \in Seq(S) /\ Len(s2) = Len(q) - k /\ \A i \in 1..(Len(q) - k) : s2[i] = q[k + i]
    <2>1. k + 1 \in Int /\ Len(q) \in Int /\ k + 1 >= 1 /\ Len(q) <= Len(q) BY <1>6, <1>8
    <2>2. CASE k = Len(q) BY <2>1, <2>2, SubSeqProp, EmptySeq
    <2>3. CASE k < Len(q)
      <3>1. k + 1 <= Len(q) /\ Len(q) - (k + 1) + 1 = Len(q) - k BY <1>6, <1>8, <2>3
      <3>2. \A i \in 1..(Len(q) - k) : (k + 1) + i - 1 = k + i BY <1>6, <1>8, <2>3
      <3> QED BY <2>1, <3>1, <3>2, SubSeqProp
    <2> QED BY <1>6, <1>8, <2>2, <2>3
  <1>11. q = Append(s1, x) \o s2
    <2>1. Append(s1, x) \in Seq(S) /\ Len(Append(s1, x)) = k
      BY <1>6, <1>8, <1>9, AppendProperties
    <2>2. Append(s1, x) \o s2 \in Seq(S) /\ Len(Append(s1, x) \o s2) = Len(q)
      BY <2>1, <1>6, <1>8, <1>10, ConcatProperties
    <2>3. \A i \in 1..Len(q) : (Append(s1, x) \o s2)[i] = q[i]
      <3> SUFFICES ASSUME NEW i \in 1..Len(q) PROVE (Append(s1, x) \o s2)[i] = q[i] OBVIOUS
      <3>1. CASE i < k
        <4>1. i \in 1..(k - 1) /\ i <= k BY <3>1, <1>6, <1>8
        <4>2. (Append(s1, x) \o s2)[i] = Append(s1, x)[i] BY <4>1, <2>1, <1>10, ConcatProperties
        <4>3. Append(s1, x)[i] = s1[i] BY <4>1, <1>6, <1>9, AppendProperties
        <4> QED BY <4>1, <4>2, <4>3, <1>9
      <3>2. CASE i = k
        <4>1. (Append(s1, x) \o s2)[k] = Append(s1, x)[k] BY <2>1, <1>6, <1>10, ConcatProperties
        <4>2. Append(s1, x)[k] = x BY <1>6, <1>9, AppendProperties
        <4> QED BY <3>2, <4>1, <4>2, <1>6
      <3>3. CASE i > k
        <4>1. i - k \in 1..(Len(q) - k) BY <3>3, <1>6, <1>8
        <4>2. (Append(s1, x) \o s2)[i] = s2[i - k] BY <3>3, <2>1, <1>6, <1>8, <1>10, ConcatProperties
        <4>3. s2[i - k] = q[k + (i - k)] BY <4>1, <1>10
        <4> QED BY <4>2, <4>3, <1>6, <1>8
      <3> QED BY <3>1, <3>2, <3>3, <1>6, <1>8
    <2> QED BY <2>2, <2>3, SeqEqual
  <1>12. SumSeq(q, F) = SumSeq(s1, F) + F(x) + SumSeq(s2, F)
    <2>0a. s1 \in Seq(S) BY <1>9
    <2>0b. s2 \in Seq(S) BY <1>10
    <2>0c. x \in S BY <1>6
    <2>1. Append(s1, x) \in Seq(S) BY <2>0a, <2>0c, AppendProperties
    <2>2. SumSeq(Append(s1, x) \o s2, F) = SumSeq(Append(s1, x), F) + SumSeq(s2, F)
      <3>1. HIDE DEF s1, s2
      <3> QED BY ONLY <2>1, <2>0b, \A y \in S : F(y) \in Nat, SumSeqConcat
    <2>3. SumSeq(Append(s1, x), F) = SumSeq(s1, F) + F(x)
      <3>1. HIDE DEF s1
      <3> QED BY ONLY <2>0a, <2>0c, SumSeqAppend
    <2> QED BY <1>11, <2>2, <2>3
  <1>13. SumSeq(RemoveFirst(q, x), F) = SumSeq(s1, F) + SumSeq(s2, F)
    <2>0. s1 \in Seq(S) /\ s2 \in Seq(S) BY <1>9, <1>10
    <2>1. SumSeq(s1 \o s2, F) = SumSeq(s1, F) + SumSeq(s2, F)
      BY ONLY <2>0, \A y \in S : F(y) \in Nat, SumSeqConcat
    <2> QED BY <1>7, <2>1
  <1>14. SumSeq(s1, F) \in Nat /\ SumSeq(s2, F) \in Nat /\ F(x) \in Nat
    <2>0. s1 \in Seq(S) /\ s2 \in Seq(S) /\ x \in S BY <1>6, <1>9, <1>10
    <2>1. SumSeq(s1, F) \in Nat BY ONLY <2>0, \A y \in S : F(y) \in Nat, SumSeqNat
    <2>2. SumSeq(s2, F) \in Nat BY ONLY <2>0, \A y \in S : F(y) \in Nat, SumSeqNat
    <2> QED BY <2>0, <2>1, <2>2
  <1> QED BY ONLY <1>12, <1>13, <1>14

-----------------------------------------------------------------------------
(* FilterSeq and DistinctSeq lemmas.                                       *)

LEMMA FilterSeqProp ==
  ASSUME NEW S, NEW q \in Seq(S), NEW Test(_)
  PROVE  /\ FilterSeq(q, Test) \in Seq(S)
         /\ Elems(FilterSeq(q, Test)) = {x \in Elems(q) : Test(x)}
         /\ (DistinctSeq(q) =>
                /\ DistinctSeq(FilterSeq(q, Test))
                /\ IsFiniteSet({x \in Elems(q) : Test(x)})
                /\ Len(FilterSeq(q, Test)) = Cardinality({x \in Elems(q) : Test(x)}))
  <1>1. Len(q) \in Nat BY LenProperties
  <1> DEFINE StepF(acc, i) == IF Test(q[i]) THEN Append(acc, q[i]) ELSE acc
             PreElems(i) == {q[j] : j \in 1..i}
             Q(k) == k <= Len(q) =>
                LET v == Fold(k, <<>>, StepF) IN
                /\ v \in Seq(S)
                /\ Elems(v) = {x \in PreElems(k) : Test(x)}
                /\ (DistinctSeq(q) =>
                       /\ DistinctSeq(v)
                       /\ IsFiniteSet({x \in PreElems(k) : Test(x)})
                       /\ Len(v) = Cardinality({x \in PreElems(k) : Test(x)}))
  <1>2. Q(0)
    <2>1. Fold(0, <<>>, StepF) = <<>> BY ONLY FoldZero
    <2>2. PreElems(0) = {} /\ {x \in PreElems(0) : Test(x)} = {} OBVIOUS
    <2>3. Elems(<<>>) = {} BY ElemsEmpty
    <2>4. DistinctSeq(<<>>) BY EmptySeq DEF DistinctSeq
    <2> QED BY <2>1, <2>2, <2>3, <2>4, EmptySeq, FS_EmptySet DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(q)
                 PROVE  LET v1 == Fold(k + 1, <<>>, StepF) IN
                        /\ v1 \in Seq(S)
                        /\ Elems(v1) = {x \in PreElems(k + 1) : Test(x)}
                        /\ (DistinctSeq(q) =>
                               /\ DistinctSeq(v1)
                               /\ IsFiniteSet({x \in PreElems(k + 1) : Test(x)})
                               /\ Len(v1) = Cardinality({x \in PreElems(k + 1) : Test(x)}))
      BY DEF Q
    <2> DEFINE v == Fold(k, <<>>, StepF)
               v1 == Fold(k + 1, <<>>, StepF)
    <2>0. k <= Len(q) /\ k + 1 \in 1..Len(q) BY <1>1
    <2>a. v1 = StepF(v, k + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY k \in Nat, FoldStep
    <2>1. q[k + 1] \in S /\ PreElems(k + 1) = PreElems(k) \cup {q[k + 1]}
      BY <2>0, ElementOfSeq
    <2>2. /\ v \in Seq(S) /\ Len(v) \in Nat
          /\ Elems(v) = {x \in PreElems(k) : Test(x)}
          /\ (DistinctSeq(q) =>
                 /\ DistinctSeq(v)
                 /\ IsFiniteSet({x \in PreElems(k) : Test(x)})
                 /\ Len(v) = Cardinality({x \in PreElems(k) : Test(x)}))
      BY <2>0, LenProperties DEF Q
    <2>b. HIDE DEF StepF, v, v1, Q
    <2>3. CASE Test(q[k + 1])
      <3>1. v1 = Append(v, q[k + 1]) BY ONLY <2>a, <2>3 DEF StepF
      <3>2. Append(v, q[k + 1]) \in Seq(S) /\ Len(Append(v, q[k + 1])) = Len(v) + 1
            /\ (\A j \in 1..Len(v) : Append(v, q[k + 1])[j] = v[j])
            /\ Append(v, q[k + 1])[Len(v) + 1] = q[k + 1]
        BY <2>1, <2>2, AppendProperties
      <3>3. Elems(Append(v, q[k + 1])) = Elems(v) \cup {q[k + 1]}
        BY <2>1, <2>2, ElemsAppend
      <3>4. {x \in PreElems(k + 1) : Test(x)} = {x \in PreElems(k) : Test(x)} \cup {q[k + 1]}
        BY <2>1, <2>3
      <3>5. ASSUME DistinctSeq(q)
            PROVE  /\ DistinctSeq(Append(v, q[k + 1]))
                   /\ IsFiniteSet({x \in PreElems(k + 1) : Test(x)})
                   /\ Len(Append(v, q[k + 1])) = Cardinality({x \in PreElems(k + 1) : Test(x)})
        <4>1. q[k + 1] \notin PreElems(k) BY <2>0, <3>5 DEF DistinctSeq
        <4>2. q[k + 1] \notin Elems(v) /\ q[k + 1] \notin {x \in PreElems(k) : Test(x)}
          BY <4>1, <2>2
        <4>3. DistinctSeq(Append(v, q[k + 1]))
          <5> SUFFICES ASSUME NEW a \in 1..Len(Append(v, q[k + 1])),
                              NEW b \in 1..Len(Append(v, q[k + 1])), a # b
                       PROVE  Append(v, q[k + 1])[a] # Append(v, q[k + 1])[b]
            BY DEF DistinctSeq
          <5>1. CASE a <= Len(v) /\ b <= Len(v)
            BY <5>1, <3>2, <3>5, <2>2 DEF DistinctSeq
          <5>2. CASE a <= Len(v) /\ b = Len(v) + 1
            <6>1. Append(v, q[k + 1])[a] = v[a] /\ v[a] \in Elems(v)
              BY <5>2, <3>2, <2>2 DEF Elems
            <6> QED BY <5>2, <3>2, <6>1, <4>2
          <5>3. CASE b <= Len(v) /\ a = Len(v) + 1
            <6>1. Append(v, q[k + 1])[b] = v[b] /\ v[b] \in Elems(v)
              BY <5>3, <3>2, <2>2 DEF Elems
            <6> QED BY <5>3, <3>2, <6>1, <4>2
          <5> QED BY <5>1, <5>2, <5>3, <3>2, <2>2
        <4>4. IsFiniteSet({x \in PreElems(k + 1) : Test(x)})
              /\ Cardinality({x \in PreElems(k + 1) : Test(x)})
                 = Cardinality({x \in PreElems(k) : Test(x)}) + 1
          BY <3>5, <2>2, <3>4, <4>2, FS_AddElement
        <4> QED BY <3>2, <3>5, <2>2, <4>3, <4>4
      <3> QED BY <3>1, <3>2, <3>3, <3>4, <3>5, <2>2 DEF v1
    <2>4. CASE ~Test(q[k + 1])
      <3>1. v1 = v BY ONLY <2>a, <2>4 DEF StepF
      <3>2. {x \in PreElems(k + 1) : Test(x)} = {x \in PreElems(k) : Test(x)} BY <2>1, <2>4
      <3> QED BY <3>1, <3>2, <2>2 DEF v1
    <2> QED BY <2>3, <2>4
  <1>4. HIDE DEF Q
  <1>5. \A k \in Nat : Q(k) BY ONLY <1>2, <1>3, NatInduction
  <1>6. Fold(Len(q), <<>>, StepF) = FilterSeq(q, Test)
    <2>1. \A i \in 1..Len(q) : \A v : StepF(v, i) = IF Test(q[i]) THEN Append(v, q[i]) ELSE v
      BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt DEF FilterSeq
  <1>7. PreElems(Len(q)) = Elems(q) BY DEF Elems
  <1>8. HIDE DEF StepF
  <1> QED BY ONLY <1>1, <1>5, <1>6, <1>7 DEF Q

(* Set arithmetic for stale capacity: |I \cap E| <= |O \cap E| + |(V \cup I) \ O|. *)
LEMMA StaleCapIneq ==
  ASSUME NEW I, NEW V, NEW O, NEW E,
         IsFiniteSet(I), IsFiniteSet(V), IsFiniteSet(O), IsFiniteSet(E)
  PROVE  Cardinality(I \cap E) <= Cardinality(O \cap E) + Cardinality((V \cup I) \ O)
  <1> DEFINE A == O \cap E
             B == (V \cup I) \ O
  <1>1. I \cap E \subseteq A \cup B /\ A \cap B = {} OBVIOUS
  <1>2. A \subseteq O /\ B \subseteq V \cup I OBVIOUS
  <1>3. IsFiniteSet(V \cup I) BY FS_Union
  <1>4. IsFiniteSet(A) /\ IsFiniteSet(B) BY <1>2, <1>3, FS_Subset
  <1>5. IsFiniteSet(A \cup B) BY <1>4, FS_Union
  <1>6. Cardinality(I \cap E) <= Cardinality(A \cup B)
    BY <1>1, <1>5, FS_Subset
  <1>7. Cardinality(A \cup B) = Cardinality(A) + Cardinality(B) - Cardinality(A \cap B)
    BY <1>4, FS_Union
  <1>8. Cardinality(A \cap B) = 0 BY <1>1, FS_EmptySet
  <1>9. IsFiniteSet(I \cap E) BY <1>1, <1>5, FS_Subset
  <1>10. Cardinality(I \cap E) \in Nat /\ Cardinality(A) \in Nat
         /\ Cardinality(B) \in Nat /\ Cardinality(A \cup B) \in Nat
    BY <1>4, <1>5, <1>9, FS_CardinalityType
  <1> QED BY <1>6, <1>7, <1>8, <1>10
=============================================================================
