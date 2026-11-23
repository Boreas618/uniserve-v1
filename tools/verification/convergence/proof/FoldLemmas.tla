----------------------------- MODULE FoldLemmas -----------------------------
(***************************************************************************)
(* Lemmas about the sequences and folds `Updater.tla` is written with:     *)
(* what a sequence is (`IsSeq`), how `Append`, `Tail`, `SubSeq` and `\o`   *)
(* keep one, the recursive functions `Fold` and `FoldRange` stand for, and *)
(* the induction principle every proof over a fold uses: a property of the *)
(* accumulator that the base has and every step keeps holds of the result *)
(* (`FoldInv`, `FoldRangeInv`). `Sorted`, `Filter` and a function on       *)
(* `1..m` are sequences; the image of a sequence is a finite set.          *)
(***************************************************************************)
EXTENDS Updater, NaturalsInduction, SequenceTheorems, FiniteSetTheorems, TLAPS

IsSeq(s) == \E S : s \in Seq(S)

-----------------------------------------------------------------------------
(* Sequences.                                                               *)

LEMMA IsSeqEmpty ==
  /\ IsSeq(<< >>)
  /\ Len(<< >>) = 0
  /\ DOMAIN << >> = {}
  <1>1. << >> \in Seq({}) /\ Len(<< >>) = 0
    BY EmptySeq
  <1>2. DOMAIN << >> = {}
    BY <1>1, LenProperties
  <1> QED
    BY <1>1, <1>2 DEF IsSeq

LEMMA IsSeqLen ==
  ASSUME NEW s, IsSeq(s)
  PROVE  Len(s) \in Nat /\ DOMAIN s = 1..Len(s)
  <1>1. PICK S : s \in Seq(S)
    BY DEF IsSeq
  <1> QED
    BY <1>1, LenProperties

LEMMA IsSeqAppend ==
  ASSUME NEW s, IsSeq(s), NEW e
  PROVE  /\ IsSeq(Append(s, e))
         /\ Len(Append(s, e)) = Len(s) + 1
         /\ DOMAIN Append(s, e) = 1..(Len(s) + 1)
         /\ \A i \in 1..Len(s) : Append(s, e)[i] = s[i]
         /\ Append(s, e)[Len(s) + 1] = e
  <1>1. PICK S : s \in Seq(S)
    BY DEF IsSeq
  <1> DEFINE T == S \cup {e}
  <1>2. s \in Seq(T) /\ e \in T
    BY <1>1, SeqMonotonic
  <1>3. /\ Append(s, e) \in Seq(T)
        /\ Len(Append(s, e)) = Len(s) + 1
        /\ \A i \in 1..Len(s) : Append(s, e)[i] = s[i]
        /\ Append(s, e)[Len(s) + 1] = e
    BY <1>2, AppendProperties
  <1>4. DOMAIN Append(s, e) = 1..(Len(s) + 1)
    BY <1>3, LenProperties
  <1> QED
    BY <1>3, <1>4 DEF IsSeq

LEMMA IsSeqTail ==
  ASSUME NEW s, IsSeq(s), s # << >>
  PROVE  /\ Len(s) \in Nat \ {0}
         /\ Head(s) = s[1]
         /\ IsSeq(Tail(s))
         /\ Len(Tail(s)) = Len(s) - 1
         /\ DOMAIN Tail(s) = 1..(Len(s) - 1)
         /\ \A i \in 1..(Len(s) - 1) : Tail(s)[i] = s[i + 1]
  <1>1. PICK S : s \in Seq(S)
    BY DEF IsSeq
  <1>2. Len(s) \in Nat \ {0} /\ DOMAIN s = 1..Len(s)
    BY <1>1, EmptySeq, LenProperties
  <1>3. Tail(s) \in Seq(S) /\ Len(Tail(s)) = Len(s) - 1
        /\ \A i \in 1..Len(Tail(s)) : Tail(s)[i] = s[i + 1]
    BY <1>1, HeadTailProperties
  <1>4. Head(s) = s[1]
    BY DEF Head
  <1>5. DOMAIN Tail(s) = 1..(Len(s) - 1)
    BY <1>3, LenProperties
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF IsSeq

LEMMA IsSeqSubSeq ==
  ASSUME NEW s, IsSeq(s), NEW m \in 1..(Len(s) + 1), NEW n \in 0..Len(s)
  PROVE  /\ IsSeq(SubSeq(s, m, n))
         /\ Len(SubSeq(s, m, n)) = IF m <= n THEN n - m + 1 ELSE 0
         /\ \A i \in 1..Len(SubSeq(s, m, n)) : SubSeq(s, m, n)[i] = s[m + i - 1]
  <1>1. PICK S : s \in Seq(S)
    BY DEF IsSeq
  <1>2. Len(s) \in Nat /\ m \in Int /\ n \in Int
    BY <1>1, LenProperties
  <1>3. \A i \in m..n : s[i] \in S
    BY <1>1, <1>2, ElementOfSeq
  <1>4. /\ SubSeq(s, m, n) \in Seq(S)
        /\ Len(SubSeq(s, m, n)) = IF m <= n THEN n - m + 1 ELSE 0
        /\ \A i \in 1..(n - m + 1) : SubSeq(s, m, n)[i] = s[m + i - 1]
    BY <1>2, <1>3, SubSeqProperties
  <1> QED
    BY <1>2, <1>4 DEF IsSeq

LEMMA IsSeqConcat ==
  ASSUME NEW s1, NEW s2, IsSeq(s1), IsSeq(s2)
  PROVE  /\ IsSeq(s1 \o s2)
         /\ Len(s1 \o s2) = Len(s1) + Len(s2)
         /\ \A i \in 1..(Len(s1) + Len(s2)) :
              (s1 \o s2)[i] = IF i <= Len(s1) THEN s1[i] ELSE s2[i - Len(s1)]
  <1>1. PICK S1 : s1 \in Seq(S1)
    BY DEF IsSeq
  <1>2. PICK S2 : s2 \in Seq(S2)
    BY DEF IsSeq
  <1> DEFINE T == S1 \cup S2
  <1>3. s1 \in Seq(T) /\ s2 \in Seq(T)
    BY <1>1, <1>2, SeqMonotonic
  <1>4. /\ s1 \o s2 \in Seq(T)
        /\ Len(s1 \o s2) = Len(s1) + Len(s2)
        /\ \A i \in 1..(Len(s1) + Len(s2)) :
             (s1 \o s2)[i] = IF i <= Len(s1) THEN s1[i] ELSE s2[i - Len(s1)]
    BY <1>3, ConcatProperties
  <1> QED
    BY <1>4 DEF IsSeq

(* A function on `1..m` is a sequence, also when `m` is not positive.       *)
LEMMA IsSeqFun ==
  ASSUME NEW m \in Int, NEW F(_)
  PROVE  /\ IsSeq([j \in 1..m |-> F(j)])
         /\ Len([j \in 1..m |-> F(j)]) = IF m < 0 THEN 0 ELSE m
  <1> DEFINE n == IF m < 0 THEN 0 ELSE m
             T == {F(j) : j \in 1..n}
  <1>1. n \in Nat /\ 1..m = 1..n
    OBVIOUS
  <1>2. [j \in 1..m |-> F(j)] = [j \in 1..n |-> F(j)]
    BY <1>1
  <1>3. [j \in 1..n |-> F(j)] \in Seq(T)
    <2>1. \A j \in 1..n : F(j) \in T
      OBVIOUS
    <2> QED
      BY <1>1, <2>1, IsASeq
  <1>4. Len([j \in 1..n |-> F(j)]) = n
    BY <1>1, <1>3, LenProperties
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IsSeq

(* A function whose domain is `1..m` is a sequence; so is one whose domain  *)
(* is a sequence's.                                                         *)
LEMMA IsSeqFn ==
  ASSUME NEW m \in Int, NEW f, f = [j \in 1..m |-> f[j]]
  PROVE  IsSeq(f) /\ Len(f) = IF m < 0 THEN 0 ELSE m
  <1> DEFINE n == IF m < 0 THEN 0 ELSE m
             T == {f[j] : j \in 1..n}
  <1>1. n \in Nat /\ 1..m = 1..n /\ DOMAIN f = 1..n
    OBVIOUS
  <1>2. f \in [1..n -> T]
    BY <1>1
  <1>3. f \in Seq(T)
    BY <1>1, <1>2, SeqDef
  <1>4. Len(f) = n
    BY <1>1, <1>3, LenProperties
  <1> QED
    BY <1>3, <1>4 DEF IsSeq

LEMMA IsSeqDomain ==
  ASSUME NEW s, IsSeq(s), NEW t, t = [j \in DOMAIN s |-> t[j]]
  PROVE  IsSeq(t) /\ Len(t) = Len(s) /\ DOMAIN t = DOMAIN s
  <1>1. Len(s) \in Nat /\ DOMAIN s = 1..Len(s)
    BY IsSeqLen
  <1>2. IsSeq(t) /\ Len(t) = Len(s)
    BY <1>1, IsSeqFn
  <1> QED
    BY <1>1, <1>2

LEMMA IsSeqOne ==
  ASSUME NEW x
  PROVE  IsSeq(<< x >>)
  <1>1. << x >> \in Seq({x})
    OBVIOUS
  <1> QED
    BY <1>1 DEF IsSeq

(* The image of a sequence is a finite set.                                 *)
LEMMA SeqFieldFinite ==
  ASSUME NEW s, IsSeq(s), NEW fld
  PROVE  IsFiniteSet({s[i][fld] : i \in DOMAIN s})
  <1>1. DOMAIN s = 1..Len(s) /\ Len(s) \in Nat
    BY IsSeqLen
  <1>2. IsFiniteSet(DOMAIN s)
    BY <1>1, FS_Interval
  <1> DEFINE F(x) == s[x][fld]
  <1>3. IsFiniteSet({F(i) : i \in DOMAIN s})
    BY <1>2, FS_Image
  <1> QED
    BY <1>3


LEMMA SeqImageFinite ==
  ASSUME NEW s, IsSeq(s), NEW F(_)
  PROVE  IsFiniteSet({F(s[i]) : i \in DOMAIN s})
  <1>1. DOMAIN s = 1..Len(s) /\ Len(s) \in Nat
    BY IsSeqLen
  <1>2. IsFiniteSet(1..Len(s))
    BY <1>1, FS_Interval
  <1> QED
    BY <1>1, <1>2, FS_Image

-----------------------------------------------------------------------------
(* The recursive functions of `Fold` and `FoldRange`.                       *)

THEOREM FoldRangeDef ==
  ASSUME NEW n \in Nat, NEW base, NEW Op(_, _)
  PROVE  \E f : /\ f = [i \in 0..n |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
                /\ FoldRange(n, base, Op) = f[n]
  <1> DEFINE IsF(g, k) == g = [i \in 0..k |-> IF i = 0 THEN base ELSE Op(g[i - 1], i)]
             Q(k) == \E g : IsF(g, k)
  <1>1. Q(0)
    <2> DEFINE g0 == [i \in 0..0 |-> base]
    <2>1. IsF(g0, 0)
      BY DEF IsF, g0
    <2> QED
      BY <2>1 DEF Q
  <1>2. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k) PROVE Q(k + 1)
      OBVIOUS
    <2>1. PICK g : IsF(g, k)
      BY DEF Q
    <2> DEFINE g1 == [i \in 0..(k + 1) |-> IF i <= k THEN g[i] ELSE Op(g[k], k + 1)]
    <2>2. \A i \in 0..(k + 1) : g1[i] = IF i = 0 THEN base ELSE Op(g1[i - 1], i)
      <3> SUFFICES ASSUME NEW i \in 0..(k + 1)
                   PROVE  g1[i] = IF i = 0 THEN base ELSE Op(g1[i - 1], i)
        OBVIOUS
      <3>1. CASE i = 0
        BY <3>1, <2>1 DEF IsF, g1
      <3>2. CASE i \in 1..k
        BY <3>2, <2>1 DEF IsF, g1
      <3>3. CASE i = k + 1
        BY <3>3 DEF g1
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>3. IsF(g1, k + 1)
      BY <2>2 DEF IsF, g1
    <2> QED
      BY <2>3 DEF Q
  <1>3. \A k \in Nat : Q(k)
    <2> HIDE DEF Q
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction, IsaM("blast")
  <1>4. \E g : IsF(g, n)
    BY <1>3 DEF Q
  <1> DEFINE f[i \in 0..n] == IF i = 0 THEN base ELSE Op(f[i - 1], i)
  <1>5. IsF(f, n)
    BY <1>4 DEF f, IsF
  <1> QED
    BY <1>5 DEF FoldRange, f, IsF

THEOREM FoldDef ==
  ASSUME NEW s, IsSeq(s), NEW base, NEW Op(_, _)
  PROVE  \E f : /\ f = [i \in 0..Len(s) |-> IF i = 0 THEN base ELSE Op(f[i - 1], s[i])]
                /\ Fold(s, base, Op) = f[Len(s)]
  <1> DEFINE n == Len(s)
             IsF(g, k) == g = [i \in 0..k |-> IF i = 0 THEN base ELSE Op(g[i - 1], s[i])]
             Q(k) == \E g : IsF(g, k)
  <1>0. n \in Nat
    BY IsSeqLen
  <1>1. Q(0)
    <2> DEFINE g0 == [i \in 0..0 |-> base]
    <2>1. IsF(g0, 0)
      BY DEF IsF, g0
    <2> QED
      BY <2>1 DEF Q
  <1>2. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k) PROVE Q(k + 1)
      OBVIOUS
    <2>1. PICK g : IsF(g, k)
      BY DEF Q
    <2> DEFINE g1 == [i \in 0..(k + 1) |-> IF i <= k THEN g[i] ELSE Op(g[k], s[k + 1])]
    <2>2. \A i \in 0..(k + 1) : g1[i] = IF i = 0 THEN base ELSE Op(g1[i - 1], s[i])
      <3> SUFFICES ASSUME NEW i \in 0..(k + 1)
                   PROVE  g1[i] = IF i = 0 THEN base ELSE Op(g1[i - 1], s[i])
        OBVIOUS
      <3>1. CASE i = 0
        BY <3>1, <2>1 DEF IsF, g1
      <3>2. CASE i \in 1..k
        BY <3>2, <2>1 DEF IsF, g1
      <3>3. CASE i = k + 1
        BY <3>3 DEF g1
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>3. IsF(g1, k + 1)
      BY <2>2 DEF IsF, g1
    <2> QED
      BY <2>3 DEF Q
  <1>3. \A k \in Nat : Q(k)
    <2> HIDE DEF Q
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction, IsaM("blast")
  <1>4. \E g : IsF(g, n)
    BY <1>0, <1>3 DEF Q
  <1> DEFINE f[i \in 0..n] == IF i = 0 THEN base ELSE Op(f[i - 1], s[i])
  <1>5. IsF(f, n)
    BY <1>4 DEF f, IsF
  <1> QED
    BY <1>5 DEF Fold, f, IsF, n

-----------------------------------------------------------------------------
(* Induction over a fold: what the base has and every step keeps holds of   *)
(* the result.                                                              *)

THEOREM FoldRangeInv ==
  ASSUME NEW n \in Nat, NEW base, NEW Op(_, _), NEW P(_),
         P(base),
         \A acc : \A i \in 1..n : P(acc) => P(Op(acc, i))
  PROVE  P(FoldRange(n, base, Op))
  <1>1. \E f : /\ f = [i \in 0..n |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
               /\ FoldRange(n, base, Op) = f[n]
    BY ONLY FoldRangeDef, IsaM("blast")
  <1>2. PICK f : /\ f = [i \in 0..n |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
                 /\ FoldRange(n, base, Op) = f[n]
    BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Q(k) == k <= n => P(f[k])
  <1>3. Q(0)
    BY <1>2 DEF Q
  <1>4. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= n PROVE P(f[k + 1])
      BY DEF Q
    <2>1. f[k + 1] = Op(f[k], k + 1) /\ k + 1 \in 1..n /\ k <= n
      BY <1>2
    <2>2. P(f[k])
      BY <2>1 DEF Q
    <2> QED
      BY <2>1, <2>2
  <1>5. \A k \in Nat : Q(k)
    <2> HIDE DEF Q
    <2> QED
      BY ONLY <1>3, <1>4, NatInduction, IsaM("blast")
  <1> QED
    BY <1>2, <1>5 DEF Q

THEOREM FoldInv ==
  ASSUME NEW s, IsSeq(s), NEW base, NEW Op(_, _), NEW P(_),
         P(base),
         \A acc : \A i \in 1..Len(s) : P(acc) => P(Op(acc, s[i]))
  PROVE  P(Fold(s, base, Op))
  <1>0. Len(s) \in Nat
    BY IsSeqLen
  <1>1. \E f : /\ f = [i \in 0..Len(s) |-> IF i = 0 THEN base ELSE Op(f[i - 1], s[i])]
               /\ Fold(s, base, Op) = f[Len(s)]
    BY ONLY FoldDef, IsSeq(s), IsaM("blast")
  <1>2. PICK f : /\ f = [i \in 0..Len(s) |-> IF i = 0 THEN base ELSE Op(f[i - 1], s[i])]
                 /\ Fold(s, base, Op) = f[Len(s)]
    BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Q(k) == k <= Len(s) => P(f[k])
  <1>3. Q(0)
    BY <1>0, <1>2 DEF Q
  <1>4. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(s) PROVE P(f[k + 1])
      BY DEF Q
    <2>1. f[k + 1] = Op(f[k], s[k + 1]) /\ k + 1 \in 1..Len(s) /\ k <= Len(s)
      BY <1>0, <1>2
    <2>2. P(f[k])
      BY <2>1 DEF Q
    <2> QED
      BY <2>1, <2>2
  <1>5. \A k \in Nat : Q(k)
    <2> HIDE DEF Q
    <2> QED
      BY ONLY <1>3, <1>4, NatInduction, IsaM("blast")
  <1> QED
    BY <1>0, <1>2, <1>5 DEF Q

-----------------------------------------------------------------------------
(* `Filter` and `Sorted` are sequences.                                     *)

LEMMA FilterSeq ==
  ASSUME NEW s, IsSeq(s), NEW T(_)
  PROVE  IsSeq(Filter(s, T))
  <1> DEFINE Op(acc, x) == IF T(x) THEN Append(acc, x) ELSE acc
  <1>1. IsSeq(<< >>)
    BY IsSeqEmpty
  <1>2. \A acc : \A i \in 1..Len(s) : IsSeq(acc) => IsSeq(Op(acc, s[i]))
    BY IsSeqAppend
  <1>3. IsSeq(Fold(s, << >>, Op))
    <2> HIDE DEF Op, IsSeq
    <2> QED
      BY ONLY <1>1, <1>2, IsSeq(s), FoldInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF Filter

LEMMA SortedSeq ==
  ASSUME NEW S, IsFiniteSet(S)
  PROVE  IsSeq(Sorted(S))
  <1> DEFINE Op(st, i) == LET m == CHOOSE x \in st.rem : \A y \in st.rem : x <= y
                          IN [seq |-> Append(st.seq, m), rem |-> st.rem \ {m}]
             P(st) == IsSeq(st.seq)
             base == [seq |-> << >>, rem |-> S]
  <1>0. Cardinality(S) \in Nat
    BY FS_CardinalityType
  <1>1. P(base)
    BY IsSeqEmpty DEF P
  <1>2. \A acc : \A i \in 1..Cardinality(S) : P(acc) => P(Op(acc, i))
    BY IsSeqAppend DEF P
  <1>3. P(FoldRange(Cardinality(S), base, Op))
    <2> HIDE DEF Op, P, base
    <2> QED
      BY ONLY <1>0, <1>1, <1>2, FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF Sorted, P
=============================================================================
