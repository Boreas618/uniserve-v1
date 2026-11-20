--------------------------- MODULE ConvergenceBase ---------------------------
(***************************************************************************)
(* Shared lemmas, initiation (`Init => IndInv`), and safety from the       *)
(* inductive invariant (`IndInv => Safety`) for `Convergence`.             *)
(***************************************************************************)
EXTENDS ConvergenceInductive, NaturalsInduction, SequenceTheorems, FiniteSetTheorems, TLAPS

ASSUME Assumptions == Design /\ Sizes

-----------------------------------------------------------------------------
(* Basic sequence helpers over `IsSeq`.                                    *)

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
    <2>1. SubSeq(s, 1, Len(s)) = s
      BY <1>1, <1>2, SubSeqProperties, SeqEqual
    <2>2. Head(SubSeq(s, 1, Len(s))) = s[1]
      BY <1>1, <1>2, HeadTailOfSubSeq
    <2> QED
      BY <2>1, <2>2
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

LEMMA IsSeqExcept ==
  ASSUME NEW s, IsSeq(s), NEW i \in 1..Len(s), NEW e
  PROVE  /\ IsSeq([s EXCEPT ![i] = e])
         /\ Len([s EXCEPT ![i] = e]) = Len(s)
         /\ \A j \in 1..Len(s) : [s EXCEPT ![i] = e][j] = IF j = i THEN e ELSE s[j]
  <1>1. PICK S : s \in Seq(S)
    BY DEF IsSeq
  <1> DEFINE T == S \cup {e}
  <1>2. s \in Seq(T) /\ e \in T
    BY <1>1, SeqMonotonic
  <1>3. /\ [s EXCEPT ![i] = e] \in Seq(T)
        /\ Len([s EXCEPT ![i] = e]) = Len(s)
        /\ \A j \in 1..Len(s) : [s EXCEPT ![i] = e][j] = IF j = i THEN e ELSE s[j]
    BY <1>2, ExceptSeq
  <1> QED
    BY <1>3 DEF IsSeq

LEMMA IsSeqEmptyEquiv ==
  ASSUME NEW s, IsSeq(s)
  PROVE  s = << >> <=> Len(s) = 0
  <1>1. PICK S : s \in Seq(S)
    BY DEF IsSeq
  <1>2. s = << >> => Len(s) = 0
    BY EmptySeq
  <1>3. Len(s) = 0 => s = << >>
    BY <1>1, EmptySeq
  <1> QED
    BY <1>2, <1>3

-----------------------------------------------------------------------------
(* FoldRange and Fold characterization lemmas.                             *)

IsNat(n) == n \in Nat

THEOREM FoldRangeDef ==
  ASSUME NEW n, IsNat(n), NEW base, NEW Op(_, _)
  PROVE  \E f : /\ f = [i \in 0..n |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
                /\ FoldRange(n, base, Op) = f[n]
  <1>0. n \in Nat
    BY DEF IsNat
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
    BY <1>0, <1>3 DEF Q
  <1> DEFINE f[i \in 0..n] == IF i = 0 THEN base ELSE Op(f[i - 1], i)
  <1>5. IsF(f, n)
    BY <1>4 DEF f, IsF
  <1> QED
    BY <1>5 DEF FoldRange, f, IsF

THEOREM FoldRangeZero ==
  ASSUME NEW base, NEW Op(_, _)
  PROVE  FoldRange(0, base, Op) = base
  <1> DEFINE IsF(g) == g = [i \in 0..0 |-> IF i = 0 THEN base ELSE Op(g[i - 1], i)]
             g0 == [i \in 0..0 |-> base]
             f[i \in 0..0] == IF i = 0 THEN base ELSE Op(f[i - 1], i)
  <1>1. IsF(g0)
    BY DEF IsF, g0
  <1>2. f = [i \in 0..0 |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
    BY <1>1 DEF f, IsF
  <1>3. 0 \in 0..0
    OBVIOUS
  <1>4. f[0] = IF 0 = 0 THEN base ELSE Op(f[0 - 1], 0)
    BY <1>2, <1>3
  <1>5. f[0] = base
    BY <1>4
  <1>6. FoldRange(0, base, Op) = f[0]
    BY DEF FoldRange, f
  <1> QED
    BY <1>5, <1>6

THEOREM FoldRangeSucc ==
  ASSUME NEW k, IsNat(k), NEW base, NEW Op(_, _)
  PROVE  FoldRange(k + 1, base, Op) = Op(FoldRange(k, base, Op), k + 1)
  <1>0. \A m : IsNat(m) =>
           \E f : /\ f = [i \in 0..m |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
                  /\ FoldRange(m, base, Op) = f[m]
    <2> SUFFICES ASSUME NEW m, IsNat(m)
                 PROVE  \E f : /\ f = [i \in 0..m |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
                               /\ FoldRange(m, base, Op) = f[m]
      OBVIOUS
    <2>1. IsNat(m)
      OBVIOUS
    <2> QED
      BY ONLY <2>1, FoldRangeDef, IsaM("blast")
  <1>0a. k \in Nat
    BY DEF IsNat
  <1>0b. IsNat(k + 1)
    BY <1>0a DEF IsNat
  <1>1. PICK f1 : /\ f1 = [i \in 0..k |-> IF i = 0 THEN base ELSE Op(f1[i - 1], i)]
                  /\ FoldRange(k, base, Op) = f1[k]
    BY <1>0
  <1>2. PICK f2 : /\ f2 = [i \in 0..(k + 1) |-> IF i = 0 THEN base ELSE Op(f2[i - 1], i)]
                  /\ FoldRange(k + 1, base, Op) = f2[k + 1]
    BY <1>0, <1>0b
  <1>3. \A m \in Nat : m <= k => f1[m] = f2[m]
    <2> DEFINE P(m) == m <= k => f1[m] = f2[m]
    <2>1. P(0)
      BY <1>0a, <1>1, <1>2 DEF P
    <2>2. \A m \in Nat : P(m) => P(m + 1)
      <3> SUFFICES ASSUME NEW m \in Nat, P(m), m + 1 <= k PROVE f1[m + 1] = f2[m + 1]
        BY DEF P
      <3>1. m <= k /\ m + 1 \in 0..k /\ m + 1 \in 0..(k + 1) /\ m + 1 # 0 /\ (m + 1) - 1 = m
        BY <1>0a
      <3>2. f1[m] = f2[m]
        BY <3>1 DEF P
      <3> QED
        BY <1>1, <1>2, <3>1, <3>2
    <2>3. \A m \in Nat : P(m)
      <3> HIDE DEF P
      <3> QED
        BY ONLY <2>1, <2>2, NatInduction, IsaM("blast")
    <2> QED
      BY <2>3 DEF P
  <1>4. f1[k] = f2[k]
    BY <1>0a, <1>3
  <1>5. f2[k + 1] = Op(f2[k], k + 1)
    BY <1>0a, <1>2
  <1> QED
    BY <1>1, <1>2, <1>4, <1>5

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
(* Properties of GraphAt and ReleasedAt.                                   *)

LEMMA GraphAtZero ==
  \A s : GraphAt(s, 0) = [b \in Buckets |-> 1]
  BY FoldRangeZero DEF GraphAt

LEMMA GraphAtSuccAux ==
  ASSUME NEW s, NEW m, IsNat(m)
  PROVE  GraphAt(s, m + 1) = GraphStep(GraphAt(s, m), s[m + 1])
  <1> DEFINE base == [b \in Buckets |-> 1]
             Op(gm, idx) == GraphStep(gm, s[idx])
  <1>0. IsNat(m)
    OBVIOUS
  <1>1. FoldRange(m + 1, base, Op) = Op(FoldRange(m, base, Op), m + 1)
    <2> HIDE DEF base, Op
    <2> QED
      BY ONLY <1>0, FoldRangeSucc, IsaM("blast")
  <1> QED
    BY <1>1 DEF GraphAt, base, Op

LEMMA GraphAtSucc ==
  ASSUME NEW s, NEW k \in Nat
  PROVE  GraphAt(s, k + 1) = GraphStep(GraphAt(s, k), s[k + 1])
  <1>1. IsNat(k)
    BY DEF IsNat
  <1> QED
    BY <1>1, GraphAtSuccAux

LEMMA GraphAtDomain ==
  ASSUME NEW s, NEW k \in Nat
  PROVE  DOMAIN GraphAt(s, k) = Buckets
  <1> DEFINE P(m) == DOMAIN GraphAt(s, m) = Buckets
  <1>1. P(0)
    BY GraphAtZero DEF P
  <1>2. \A m \in Nat : P(m) => P(m + 1)
    <2> SUFFICES ASSUME NEW m \in Nat, P(m) PROVE DOMAIN GraphAt(s, m + 1) = Buckets
      BY DEF P
    <2>1. GraphAt(s, m + 1) = GraphStep(GraphAt(s, m), s[m + 1])
      BY GraphAtSucc
    <2> QED
      BY <2>1 DEF P, GraphStep
  <1>3. \A m \in Nat : P(m)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction, IsaM("blast")
  <1> QED
    BY <1>3 DEF P

LEMMA GraphAtAgree ==
  ASSUME NEW s1, NEW s2, NEW k \in Nat, \A i \in 1..k : s1[i] = s2[i]
  PROVE  GraphAt(s1, k) = GraphAt(s2, k)
  <1> DEFINE P(m) == m <= k => GraphAt(s1, m) = GraphAt(s2, m)
  <1>1. P(0)
    BY GraphAtZero DEF P
  <1>2. \A m \in Nat : P(m) => P(m + 1)
    <2> SUFFICES ASSUME NEW m \in Nat, P(m), m + 1 <= k PROVE GraphAt(s1, m + 1) = GraphAt(s2, m + 1)
      BY DEF P
    <2>1. GraphAt(s1, m) = GraphAt(s2, m) /\ s1[m + 1] = s2[m + 1]
      BY DEF P
    <2> QED
      BY <2>1, GraphAtSucc
  <1>3. \A m \in Nat : P(m)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction, IsaM("blast")
  <1> QED
    BY <1>3 DEF P

LEMMA GraphAtAppend ==
  ASSUME NEW s, IsSeq(s), NEW j, NEW k \in 0..Len(s)
  PROVE  GraphAt(Append(s, j), k) = GraphAt(s, k)
  <1>1. Len(s) \in Nat /\ k \in Nat /\ \A i \in 1..k : Append(s, j)[i] = s[i]
    BY IsSeqLen, IsSeqAppend
  <1> QED
    BY <1>1, GraphAtAgree

LEMMA ReleasedAtZero ==
  \A s : ReleasedAt(s, 0) = {}
  BY DEF ReleasedAt

LEMMA ReleasedAtSucc ==
  ASSUME NEW s, NEW k \in Nat
  PROVE  ReleasedAt(s, k + 1) =
           IF s[k + 1].k \in {"rollback", "release"}
           THEN ReleasedAt(s, k) \cup {s[k + 1].g}
           ELSE ReleasedAt(s, k)
  <1>1. 1..(k + 1) = (1..k) \cup {k + 1}
    OBVIOUS
  <1>2. {idx \in 1..(k + 1) : s[idx].k \in {"rollback", "release"}} =
          IF s[k + 1].k \in {"rollback", "release"}
          THEN {idx \in 1..k : s[idx].k \in {"rollback", "release"}} \cup {k + 1}
          ELSE {idx \in 1..k : s[idx].k \in {"rollback", "release"}}
    BY <1>1
  <1> QED
    BY <1>2 DEF ReleasedAt

LEMMA ReleasedAtAppend ==
  ASSUME NEW s, IsSeq(s), NEW j, NEW k \in 0..Len(s)
  PROVE  ReleasedAt(Append(s, j), k) = ReleasedAt(s, k)
  <1>1. \A i \in 1..k : Append(s, j)[i] = s[i]
    BY IsSeqLen, IsSeqAppend
  <1> QED
    BY <1>1 DEF ReleasedAt

LEMMA AtMostOne ==
  ASSUME NEW S, \A x, y \in S : x = y
  PROVE  Cardinality(S) <= 1
  <1>1. CASE S = {}
    BY <1>1, FS_EmptySet
  <1>2. CASE S # {}
    <2>1. PICK x \in S : TRUE
      BY <1>2
    <2>2. S = {x}
      BY <2>1
    <2> QED
      BY <2>2, FS_Singleton
  <1> QED
    BY <1>1, <1>2

LEMMA ContentNotNone ==
  \A e : Content(e) # None
  BY DEF Content, P, None

-----------------------------------------------------------------------------
(* Initiation: Init => IndInv.                                             *)

THEOREM InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>1. TypeInv
    <2>1. TypeOK
      <3>1. next = 1 /\ faults = Faults /\ misrun = FALSE /\ misread = FALSE /\ late = FALSE
        BY DEF Init
      <3>2. Len(Plan) \in {0, 1} /\ Faults \in Nat
        BY Assumptions DEF Sizes
      <3> QED
        BY <3>1, <3>2 DEF TypeOK
    <2>2. DaemonShape(d) /\ d.active = FALSE /\ d.trial = FALSE /\ UpdateShape(d.u)
          /\ IsSeq(d.ended) /\ d.u.phase \in Phases /\ d.u.back \in BOOLEAN /\ d.u.form \in {"generation", "epoch"}
      BY IsSeqEmpty DEF Init, InitDaemon, NoUpdate, DaemonShape, UpdateShape, Phases
    <2>3. DOMAIN cmds = Launches /\ (\A l \in Launches : IsSeq(cmds[l]))
          /\ IsSeq(hellos) /\ IsSeq(reports) /\ IsSeq(exits)
      BY IsSeqEmpty DEF Init
    <2>4. DOMAIN eng = Launches /\ \A l \in Launches :
            /\ EngShape(eng[l]) /\ eng[l].life \in Lives /\ eng[l].gst \in GStates
            /\ eng[l].gen \in Nat \ {0} /\ eng[l].next \in Nat /\ eng[l].numbered \in Nat \ {0}
            /\ eng[l].whole \in BOOLEAN /\ eng[l].helloed \in BOOLEAN
      <3>1. DOMAIN eng = Launches
        BY DEF Init
      <3>2. ASSUME NEW l \in Launches
            PROVE  /\ EngShape(eng[l]) /\ eng[l].life \in Lives /\ eng[l].gst \in GStates
                   /\ eng[l].gen \in Nat \ {0} /\ eng[l].next \in Nat /\ eng[l].numbered \in Nat \ {0}
                   /\ eng[l].whole \in BOOLEAN /\ eng[l].helloed \in BOOLEAN
        <4>1. eng[l] = [life |-> IF Info[l].kind \in {"node", "bystander"} THEN "serving" ELSE "absent",
                        gst |-> "steady", gen |-> 1, next |-> 0, numbered |-> 1, whole |-> FALSE,
                        shrink |-> FALSE, helloed |-> FALSE]
          BY DEF Init
        <4> QED
          BY <4>1 DEF EngShape, Lives, GStates
      <3> QED
        BY <3>1, <3>2
    <2>5. DOMAIN stream = Worlds /\ (\A w \in Worlds : IsSeq(stream[w]) /\ Len(stream[w]) = 0)
          /\ DOMAIN pos = Launches /\ (\A l \in Launches : pos[l] \in 1..(Len(stream[Info[l].head]) + 1))
          /\ DOMAIN graph = Launches /\ (\A l \in Launches : DOMAIN graph[l] = Buckets)
          /\ DOMAIN installed = Launches /\ DOMAIN released = Launches
          /\ DOMAIN switching = Worlds /\ (\A w \in Worlds : switching[w] \subseteq Buckets)
          /\ DOMAIN rolledAt = Worlds /\ (\A w \in Worlds : rolledAt[w] \in 0..Len(stream[w]))
      <3>1. DOMAIN stream = Worlds /\ (\A w \in Worlds : stream[w] = << >> /\ IsSeq(stream[w]) /\ Len(stream[w]) = 0)
        BY IsSeqEmpty DEF Init
      <3>2. \A l \in Launches : Info[l].head \in Worlds
        BY Assumptions DEF Sizes
      <3>3. DOMAIN pos = Launches /\ \A l \in Launches : pos[l] = 1
        BY DEF Init
      <3>4. \A l \in Launches : pos[l] \in 1..(Len(stream[Info[l].head]) + 1)
        BY <3>1, <3>2, <3>3
      <3>5. DOMAIN graph = Launches /\ (\A l \in Launches : DOMAIN graph[l] = Buckets)
            /\ DOMAIN installed = Launches /\ DOMAIN released = Launches
            /\ DOMAIN switching = Worlds /\ (\A w \in Worlds : switching[w] \subseteq Buckets)
            /\ DOMAIN rolledAt = Worlds /\ (\A w \in Worlds : rolledAt[w] = 0)
        BY DEF Init
      <3> QED
        BY <3>1, <3>3, <3>4, <3>5
    <2>6. DOMAIN pages = DOMAIN Pages0
          /\ \A h \in DOMAIN Pages0 : DOMAIN pages[h] = DOMAIN Pages0[h]
               /\ \A k \in DOMAIN Pages0[h] : PageShape(pages[h][k]) /\ pages[h][k].holder \in Requests \cup {0}
      <3>1. pages = Pages0
        BY DEF Init
      <3>2. \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] :
              PageShape(Pages0[h][k]) /\ Pages0[h][k].holder = 0
        BY Assumptions DEF Sizes, PageShape
      <3> QED
        BY <3>1, <3>2
    <2>7. /\ DOMAIN req = Requests
          /\ \A q \in Requests :
                ReqShape(req[q]) /\ req[q].st \in {"idle", "running", "migrating", "done"}
                /\ req[q].keep \in BOOLEAN
          /\ DOMAIN route = Replicas /\ (\A r \in Replicas : route[r] \in DOMAIN Seed)
          /\ served \in DOMAIN Seed \cup {0}
          /\ DOMAIN role = Replicas /\ (\A r \in Replicas : role[r] \in Roles)
          /\ rolled \subseteq Launches
      <3>1. DOMAIN req = Requests /\ \A q \in Requests :
              req[q] = [st |-> "idle", replica |-> 0, epoch |-> 0, engine |-> 0,
                        host |-> 0, page |-> 0, keep |-> FALSE, was |-> 0]
        BY DEF Init
      <3>2. \A q \in Requests : ReqShape(req[q]) /\ req[q].st \in {"idle", "running", "migrating", "done"} /\ req[q].keep \in BOOLEAN
        BY <3>1 DEF ReqShape
      <3>3. route = Route0 /\ served = 0 /\ rolled = {}
            /\ DOMAIN role = Replicas /\ (\A r \in Replicas : role[r] = CHOOSE x \in Roles : TRUE)
        BY DEF Init
      <3>4. (\A r \in Replicas : Route0[r] \in DOMAIN Seed) /\ Roles # {}
        BY Assumptions DEF Sizes
      <3>5. DOMAIN route = Replicas /\ (\A r \in Replicas : route[r] \in DOMAIN Seed)
            /\ \A r \in Replicas : role[r] \in Roles
        BY <3>3, <3>4 DEF Replicas
      <3> QED
        BY <3>1, <3>2, <3>3, <3>5
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF TypeInv
  <1>2. StreamInv
    <2>1. \A w \in Worlds : WorldStreamInv(w)
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)
        OBVIOUS
      <3>1. stream[w] = << >> /\ Len(stream[w]) = 0
        BY IsSeqEmpty DEF Init
      <3>2. GraphAt(stream[w], 0) = [b \in Buckets |-> 1] /\ ReleasedAt(stream[w], 0) = {}
        BY GraphAtZero, ReleasedAtZero
      <3>3. eng[w].gst = "steady" /\ eng[w].gen = 1 /\ eng[w].next = 0 /\ eng[w].numbered = 1
        BY DEF Init, Worlds
      <3>4. \A r \in RanksOf(w) : r \in Launches /\ installed[r] = {<<b, 1>> : b \in Buckets}
        BY DEF Init, RanksOf
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4 DEF WorldStreamInv
    <2>2. \A r \in Launches :
            /\ graph[r] = GraphAt(stream[Info[r].head], pos[r] - 1)
            /\ released[r] = ReleasedAt(stream[Info[r].head], pos[r] - 1)
            /\ \A b \in Buckets : <<b, graph[r][b]>> \in installed[r]
      <3> SUFFICES ASSUME NEW r \in Launches
                   PROVE  /\ graph[r] = GraphAt(stream[Info[r].head], pos[r] - 1)
                          /\ released[r] = ReleasedAt(stream[Info[r].head], pos[r] - 1)
                          /\ \A b \in Buckets : <<b, graph[r][b]>> \in installed[r]
        OBVIOUS
      <3>1. pos[r] = 1 /\ pos[r] - 1 = 0 /\ graph[r] = [b \in Buckets |-> 1]
            /\ released[r] = {} /\ installed[r] = {<<b, 1>> : b \in Buckets}
        BY DEF Init
      <3> QED
        BY <3>1, GraphAtZero, ReleasedAtZero
    <2>3. ~misrun /\ ran = {}
      BY DEF Init
    <2> QED
      BY <2>1, <2>2, <2>3 DEF StreamInv
  <1>3. CommitInv
    <2>1. \A l \in Launches : Len(cmds[l]) = 0
      BY IsSeqEmpty DEF Init
    <2>2. \A w \in Worlds : Len(stream[w]) = 0
      BY IsSeqEmpty DEF Init
    <2> QED
      BY <2>1, <2>2 DEF CommitInv
  <1>4. PageInv /\ ReqInv
    <2>1. ~misread /\ pages = Pages0 /\ \A q \in Requests : req[q].st = "idle"
      BY DEF Init
    <2>2. \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] :
            Pages0[h][k].key # None => Pages0[h][k].content = Pages0[h][k].key
      BY Assumptions DEF Sizes
    <2> QED
      BY <2>1, <2>2 DEF PageInv, ReqInv
  <1>5. DaemonInv
    <2>0. /\ ~d.active /\ d.ended = << >> /\ d.retire = {} /\ next = 1
          /\ rolled = {} /\ rolledGens = {} /\ ~late /\ ran = {}
          /\ Len(hellos) = 0 /\ Len(reports) = 0 /\ Len(exits) = 0
          /\ \A l \in Launches :
                /\ cmds[l] = << >> /\ Len(cmds[l]) = 0
                /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
                /\ Info[l].kind \in {"target", "relaunch"} => eng[l].life = "absent"
          /\ \A w \in Worlds : Len(stream[w]) = 0 /\ GraphAt(stream[w], 0) = [b \in Buckets |-> 1]
      BY IsSeqEmpty, GraphAtZero DEF Init, InitDaemon
    <2>1. PreApplyInv
      BY <2>0 DEF PreApplyInv
    <2>2. NoGenInv
      BY <2>0 DEF NoGenInv
    <2>3. GenPlanInv
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]
                 GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>1. \A i \in DOMAIN p.nodes : p.nodes[i].launch \in Launches
        BY Assumptions DEF Sizes, PlanOk
      <3>2. /\ rolled = {} /\ 1 \notin rolledGens
            /\ \A l \in Launches \ GN :
                  /\ cmds[l] = << >>
                  /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
                  /\ (l \in Worlds => \A k \in 0..Len(stream[l]) : \A b \in Buckets : GraphAt(stream[l], k)[b] = 1)
            /\ \A i \in 1..Len(reports) :
                  reports[i].k = "report" /\ reports[i].r.k = "prepared" => reports[i].r.g = 2
            /\ \A l \in GN :
                  /\ eng[l].numbered \in {1, 2}
                  /\ eng[l].numbered = 1 => eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0
                  /\ eng[l].numbered = 2 => \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "prepare"
                  /\ \A j1, j2 \in 1..Len(cmds[l]) : j1 # j2 /\ cmds[l][j1].k = "prepare" => cmds[l][j2].k # "prepare"
                  /\ eng[l].gst \in {"preparing", "prepared", "switching", "trial"} =>
                        eng[l].next = 2 /\ eng[l].numbered = 2
        BY <2>0, <3>1
      <3>3. ~d.active /\ rolledGens = {} /\ ran = {}
        BY <2>0
      <3> QED
        BY ONLY <3>2, <3>3 DEF GenPlanInv
    <2>4. EpochPlanInv
      BY <2>0 DEF EpochPlanInv
    <2>5. ExitInv
      BY <2>0 DEF ExitInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF DaemonInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

-----------------------------------------------------------------------------
(* Safety from the inductive invariant: IndInv => Safety.                  *)

THEOREM InvSafe == IndInv => Safety
  <1> SUFFICES ASSUME IndInv PROVE Safety
    OBVIOUS
  <1>1. OneGeneration
    <2> SUFFICES ASSUME NEW w \in Worlds, NEW i \in 1..Len(stream[w])
                 PROVE  Cardinality({x[4] : x \in {y \in ran : y[1] = w /\ y[2] = i}}) <= 1
      BY DEF OneGeneration
    <2> DEFINE S == {x[4] : x \in {y \in ran : y[1] = w /\ y[2] = i}}
    <2>1. \A a, c \in S : a = c
      <3> SUFFICES ASSUME NEW a \in S, NEW c \in S PROVE a = c
        OBVIOUS
      <3>1. PICK y1 \in ran : y1[1] = w /\ y1[2] = i /\ a = y1[4]
        BY DEF S
      <3>2. PICK y2 \in ran : y2[1] = w /\ y2[2] = i /\ c = y2[4]
        BY DEF S
      <3>3. y1[4] = GraphAt(stream[w], i - 1)[stream[w][i].b]
            /\ y2[4] = GraphAt(stream[w], i - 1)[stream[w][i].b]
        BY <3>1, <3>2 DEF IndInv, StreamInv
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>1, AtMostOne
  <1>2. HeldGraphs
    BY DEF IndInv, StreamInv, HeldGraphs
  <1>3. NoNewAfterRollback
    <2>1. ~late
      BY DEF IndInv, DaemonInv, ExitInv
    <2>2. ASSUME NEW x \in ran
          PROVE  LET w == x[1]  i == x[2]  g == x[4]
                 IN /\ \A j \in 1..(i - 1) : stream[w][j].k = "rollback" => stream[w][j].g # g
                    /\ rolledAt[w] # 0 /\ i > rolledAt[w] => g \notin rolledGens
      <3> DEFINE w == x[1]  i == x[2]  g == x[4]
      <3>1. w \in Worlds /\ i \in 1..Len(stream[w]) /\ stream[w][i].k = "batch"
            /\ g = GraphAt(stream[w], i - 1)[stream[w][i].b]
        BY DEF IndInv, StreamInv
      <3>2. Len(stream[w]) \in Nat /\ i - 1 \in 0..Len(stream[w])
        BY <3>1, IsSeqLen DEF IndInv, TypeInv
      <3>3. stream[w][i].b \in Buckets
        BY <3>1 DEF IndInv, StreamInv, WorldStreamInv
      <3>4. g \notin ReleasedAt(stream[w], i - 1)
        BY <3>1, <3>2, <3>3 DEF IndInv, StreamInv, WorldStreamInv
      <3>5. \A j \in 1..(i - 1) : stream[w][j].k = "rollback" => stream[w][j].g # g
        BY <3>4 DEF ReleasedAt
      <3>6. rolledAt[w] # 0 /\ i > rolledAt[w] => g \notin rolledGens
        <4>1. Len(Plan) = 0 \/ (Len(Plan) = 1 /\ Plan[1].form \in {"generation", "epoch"})
          BY Assumptions DEF Sizes, PlanOk
        <4>2. CASE Len(Plan) = 0 \/ Plan[1].form = "epoch"
          BY <4>2 DEF IndInv, DaemonInv, NoGenInv
        <4>3. CASE Len(Plan) = 1 /\ Plan[1].form = "generation"
          BY <4>3 DEF IndInv, DaemonInv, GenPlanInv
        <4> QED
          BY <4>1, <4>2, <4>3
      <3> QED
        BY <3>5, <3>6
    <2> QED
      BY <2>1, <2>2 DEF NoNewAfterRollback
  <1>4. ReleasedAfterCommit
    <2> SUFFICES ASSUME NEW r \in Launches, NEW g \in released[r]
                 PROVE  \/ \E j \in DOMAIN stream[Info[r].head] :
                              stream[Info[r].head][j].k = "rollback" /\ stream[Info[r].head][j].g = g
                        \/ CommitDecided
      BY DEF ReleasedAfterCommit
    <2> DEFINE w == Info[r].head
    <2>1. w \in Worlds
      BY Assumptions DEF Sizes
    <2>2. pos[r] \in 1..(Len(stream[w]) + 1) /\ Len(stream[w]) \in Nat
          /\ DOMAIN stream[w] = 1..Len(stream[w])
      BY <2>1, IsSeqLen DEF IndInv, TypeInv
    <2>3. g \in ReleasedAt(stream[w], pos[r] - 1)
      BY DEF IndInv, StreamInv
    <2>4. PICK j \in 1..(pos[r] - 1) :
            stream[w][j].k \in {"rollback", "release"} /\ stream[w][j].g = g
      BY <2>3 DEF ReleasedAt
    <2>5. j \in 1..Len(stream[w]) /\ j \in DOMAIN stream[w]
      BY <2>2, <2>4
    <2> QED
      BY <2>1, <2>4, <2>5 DEF IndInv, CommitInv
  <1>5. Faithful
    BY DEF IndInv, PageInv, Faithful
  <1>6. Holding
    BY DEF IndInv, ReqInv, Holding
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Safety

-----------------------------------------------------------------------------
(* Frame helpers: clauses preserved when the variables they read stay put. *)

LEMMA CommitKept ==
  ASSUME CommitInv, UNCHANGED <<d, cmds, stream>>
  PROVE  CommitInv'
  BY DEF CommitInv, CommitDecided

LEMMA PageKept ==
  ASSUME PageInv, UNCHANGED <<misread, pages>>
  PROVE  PageInv'
  BY DEF PageInv

LEMMA ReqKept ==
  ASSUME ReqInv, UNCHANGED <<req, eng, pages>>
  PROVE  ReqInv'
  BY DEF ReqInv, Expected

LEMMA StreamKept ==
  ASSUME StreamInv, UNCHANGED <<stream, eng, installed, switching, pos, graph, released, misrun, ran>>
  PROVE  StreamInv'
  BY DEF StreamInv, WorldStreamInv

LEMMA DaemonKept ==
  ASSUME DaemonInv,
         UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, stream, ran, rolledAt, rolledGens, late, rolled>>
  PROVE  DaemonInv'
  <1>1. PreApplyInv'
    BY DEF DaemonInv, PreApplyInv
  <1>2. NoGenInv'
    BY DEF DaemonInv, NoGenInv
  <1>3. GenPlanInv'
    <2>1. (\A l : Alive(l)' <=> Alive(l)) /\ (\A l : GenDone(l)' <=> GenDone(l))
      BY DEF Alive, GenDone
    <2>2. GenPlanInv
      BY DEF DaemonInv
    <2>3. /\ d' = d /\ next' = next /\ cmds' = cmds /\ reports' = reports
          /\ eng' = eng /\ stream' = stream /\ ran' = ran
          /\ rolledAt' = rolledAt /\ rolledGens' = rolledGens /\ rolled' = rolled
      OBVIOUS
    <2> QED
      BY ONLY <2>1, <2>2, <2>3 DEF GenPlanInv
  <1>4. EpochPlanInv'
    BY DEF DaemonInv, EpochPlanInv, Dead, IdleLife
  <1>5. ExitInv'
    BY DEF DaemonInv, ExitInv, Dead, ExitedLife
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF DaemonInv
=============================================================================
