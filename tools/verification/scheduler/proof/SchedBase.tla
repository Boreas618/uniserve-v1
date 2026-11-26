------------------------------ MODULE SchedBase -----------------------------
(***************************************************************************)
(* Shared constant properties, sequence/fold/counting lemmas, initiation   *)
(* (`Init => SchedIndInv`), and safety implication (`SchedIndInv =>        *)
(* Safety`) for `KvScheduler`.                                             *)
(***************************************************************************)
EXTENDS SchedInductive, SeqOpsProof

ASSUME SchedAssumptions == Design /\ Sizes

-----------------------------------------------------------------------------
(* Constant properties (`Req`, `MaxT`, `Pos`, `KeyAt`, `Lead`, `End`).     *)

LEMMA ReqProp ==
    /\ IsFiniteSet(Req)
    /\ Req # {}
    /\ \A r \in Req : Prompt[r] \in Nat /\ Prompt[r] >= 1 /\ Total[r] \in Nat /\ Total[r] >= Prompt[r]
  <1> USE SchedAssumptions DEF Sizes, Req
  <1>1. Len(Order) \in Nat /\ Len(Order) >= 1 BY LenProperties
  <1>2. Order[1] \in Req BY <1>1
  <1>3. IsFiniteSet(1..Len(Order)) BY <1>1, FS_Interval
  <1>4. IsFiniteSet({Order[i] : i \in 1..Len(Order)})
    <2> DEFINE f == [i \in 1..Len(Order) |-> Order[i]]
    <2>1. f \in Surjection(1..Len(Order), Req) BY DEF Surjection
    <2>2. ExistsSurjection(1..Len(Order), Req) BY <2>1 DEF ExistsSurjection
    <2> QED BY <1>1, <2>2, FS_NatSurjection
  <1> QED BY <1>2, <1>4

LEMMA MaxTProp ==
    /\ MaxT \in Nat
    /\ MaxT >= 1
    /\ \A r \in Req : Total[r] <= MaxT
    /\ \E r \in Req : Total[r] = MaxT
  <1> USE SchedAssumptions, ReqProp DEF Sizes
  <1> DEFINE S == {Total[r] : r \in Req}
  <1>1. S # {} /\ S \subseteq Nat OBVIOUS
  <1>2. IsFiniteSet(S)
    <2>1. \E n \in Nat : ExistsSurjection(1..n, Req) BY FS_NatSurjection
    <2>2. PICK n \in Nat : ExistsSurjection(1..n, Req) BY <2>1
    <2>3. PICK f \in Surjection(1..n, Req) : TRUE BY <2>2 DEF ExistsSurjection
    <2> DEFINE g == [i \in 1..n |-> Total[f[i]]]
    <2>4. g \in Surjection(1..n, S) BY <2>3 DEF Surjection
    <2>5. ExistsSurjection(1..n, S) BY ONLY <2>4 DEF ExistsSurjection
    <2> QED BY <2>5, FS_NatSurjection
  <1>3. \E t \in S : \A y \in S : y <= t
    <2> DEFINE P(T) == T = {} \/ \E m \in T : \A y \in T : y <= m
    <2>1. P({}) OBVIOUS
    <2>2. ASSUME NEW T \in SUBSET S, IsFiniteSet(T), P(T), NEW y \in S \ T PROVE P(T \cup {y})
      <3>1. T \subseteq Nat /\ y \in Nat BY <1>1
      <3>2. CASE T = {}
        <4>1. y \in T \cup {y} /\ \A z \in T \cup {y} : z <= y BY <3>1, <3>2
        <4> QED BY <4>1 DEF P
      <3>3. CASE T # {}
        <4>1. PICK m \in T : \A z \in T : z <= m BY <2>2, <3>3 DEF P
        <4>2. m \in Nat BY <3>1, <4>1
        <4>3. CASE y <= m
          <5>1. m \in T \cup {y} /\ \A z \in T \cup {y} : z <= m BY <3>1, <4>1, <4>2, <4>3
          <5> QED BY <5>1 DEF P
        <4>4. CASE ~(y <= m)
          <5>1. y \in T \cup {y} /\ \A z \in T \cup {y} : z <= y BY <3>1, <4>1, <4>2, <4>4
          <5> QED BY <5>1 DEF P
        <4> QED BY <4>3, <4>4
      <3> QED BY <3>2, <3>3
    <2>3. HIDE DEF S, P
    <2>4. P(S) BY ONLY <1>2, <2>1, <2>2, FS_Induction, Isa
    <2> QED BY <1>1, <2>4 DEF P
  <1>4. \E t \in S : \A r \in Req : Total[r] <= t BY <1>3
  <1>5. MaxT \in S /\ \A r \in Req : Total[r] <= MaxT BY <1>4 DEF MaxT
  <1> QED BY <1>5

LEMMA PosProp ==
    /\ IsFiniteSet(Pos)
    /\ \A r \in Req : 0..(Total[r] - 1) \subseteq Pos
    /\ \A r \in Req : 0..(Prompt[r] - 1) \subseteq Pos
  <1> USE SchedAssumptions, ReqProp, MaxTProp DEF Sizes, Pos
  <1>1. IsFiniteSet(Pos) BY FS_Interval
  <1>2. \A r \in Req : 0..(Total[r] - 1) \subseteq Pos /\ 0..(Prompt[r] - 1) \subseteq Pos OBVIOUS
  <1> QED BY <1>1, <1>2

LEMMA KeyAtProp ==
    \A r \in Req : \A i \in 0..(Prompt[r] - 1) : KeyAt(r, i) \in Keys
  <1> SUFFICES ASSUME NEW r \in Req, NEW i \in 0..(Prompt[r] - 1) PROVE KeyAt(r, i) \in Keys OBVIOUS
  <1>1. Prefix[r] \in Seq(Keys) /\ Len(Prefix[r]) = Prompt[r] BY SchedAssumptions DEF Sizes
  <1>2. i + 1 \in 1..Len(Prefix[r]) BY <1>1, ReqProp
  <1> QED BY <1>1, <1>2, ElementOfSeq DEF KeyAt

LEMMA LeadProp ==
  ASSUME NEW r \in Req, NEW n \in 0..Prompt[r], NEW set
  PROVE  /\ Lead(r, n, set) \in 0..n
         /\ \A i \in 0..(Lead(r, n, set) - 1) : KeyAt(r, i) \in set
         /\ (Lead(r, n, set) < n => KeyAt(r, Lead(r, n, set)) \notin set)
  <1>1. n \in Nat BY ReqProp
  <1>2. \E m \in 0..n : (\A i \in 0..(m - 1) : KeyAt(r, i) \in set) /\ (m < n => KeyAt(r, m) \notin set)
    <2>1. CASE \A i \in 0..(n - 1) : KeyAt(r, i) \in set
      BY <1>1, <2>1
    <2>2. CASE ~\A i \in 0..(n - 1) : KeyAt(r, i) \in set
      <3>1. PICK i0 \in 0..(n - 1) : KeyAt(r, i0) \notin set BY <2>2
      <3> DEFINE P(i) == i \in 0..(n - 1) /\ KeyAt(r, i) \notin set
      <3>2. i0 \in Nat /\ P(i0) BY <1>1, <3>1 DEF P
      <3>3. \E m \in Nat : P(m) /\ \A k \in 0..(m - 1) : ~P(k)
        <4>1. HIDE DEF P
        <4> QED BY ONLY <3>2, SmallestNatural, Isa
      <3>4. PICK m \in Nat : P(m) /\ \A k \in 0..(m - 1) : ~P(k) BY <3>3
      <3>5. m \in 0..n /\ KeyAt(r, m) \notin set /\ \A i \in 0..(m - 1) : KeyAt(r, i) \in set
        BY <1>1, <3>4 DEF P
      <3> QED BY <3>5
    <2> QED BY <2>1, <2>2
  <1> QED BY <1>2 DEF Lead

LEMMA EndProp ==
  ASSUME NEW ss, NEW r \in Req, ss.know[r] \subseteq Pos
  PROVE  /\ End(ss, r) \in 0..MaxT
         /\ \A i \in 0..(End(ss, r) - 1) : i \in ss.know[r]
         /\ End(ss, r) \notin ss.know[r]
  <1>1. MaxT \in Nat /\ MaxT >= 1 BY MaxTProp
  <1>2. MaxT \notin ss.know[r] BY <1>1 DEF Pos
  <1> DEFINE P(i) == i \in 0..MaxT /\ i \notin ss.know[r]
  <1>3. MaxT \in Nat /\ P(MaxT) BY <1>1, <1>2 DEF P
  <1>4. \E m \in Nat : P(m) /\ \A k \in 0..(m - 1) : ~P(k)
    <2>1. HIDE DEF P
    <2> QED BY ONLY <1>3, SmallestNatural, Isa
  <1>5. PICK m \in Nat : m \in 0..MaxT /\ m \notin ss.know[r] /\ \A i \in 0..(m - 1) : i \in ss.know[r]
    BY <1>1, <1>4 DEF P
  <1> QED BY <1>5 DEF End

LEMMA EndPrefix ==
  ASSUME NEW ss, NEW r \in Req, NEW k \in 0..MaxT, ss.know[r] = 0..(k - 1)
  PROVE  End(ss, r) = k
  <1>1. MaxT \in Nat /\ ss.know[r] \subseteq Pos BY MaxTProp DEF Pos
  <1>2. End(ss, r) \in 0..MaxT /\ (\A i \in 0..(End(ss, r) - 1) : i \in ss.know[r])
        /\ End(ss, r) \notin ss.know[r]
    BY <1>1, EndProp
  <1>3. ~(End(ss, r) < k)
    <2> SUFFICES ASSUME End(ss, r) < k PROVE FALSE OBVIOUS
    <2>1. End(ss, r) \in 0..(k - 1) BY <1>1, <1>2
    <2> QED BY <1>2, <2>1
  <1>4. ~(End(ss, r) > k)
    <2> SUFFICES ASSUME End(ss, r) > k PROVE FALSE OBVIOUS
    <2>1. k \in 0..(End(ss, r) - 1) BY <1>1, <1>2
    <2>2. k \in ss.know[r] BY <1>2, <2>1
    <2> QED BY <1>1, <2>2
  <1> QED BY <1>1, <1>2, <1>3, <1>4

LEMMA EndCong ==
  ASSUME NEW s1, NEW s2, NEW r, s1.know[r] = s2.know[r]
  PROVE  End(s1, r) = End(s2, r)
  BY ONLY s1.know[r] = s2.know[r], Isa DEF End

LEMMA PositionsProp ==
  ASSUME NEW at \in Nat, NEW n \in Nat
  PROVE  /\ Positions(at, n) = at..(at + n - 1)
         /\ (n = 0 => Positions(at, n) = {})
         /\ (at + n <= MaxT => Positions(at, n) \subseteq Pos)
  BY MaxTProp DEF Positions, Pos

-----------------------------------------------------------------------------
(* Sequence, SumSeq, Count, and LastVictims helpers.                       *)

LEMMA SumSeqTail ==
  ASSUME NEW S, NEW q \in Seq(S), q # <<>>, NEW F(_), \A xx \in S : F(xx) \in Nat
  PROVE  SumSeq(q, F) = F(Head(q)) + SumSeq(Tail(q), F)
  <1>1. Head(q) \in S /\ Tail(q) \in Seq(S) /\ q = <<Head(q)>> \o Tail(q)
    BY HeadTailProperties
  <1>2. <<Head(q)>> = Append(<<>>, Head(q)) /\ <<>> \in Seq(S) /\ <<Head(q)>> \in Seq(S)
    BY <1>1, EmptySeq, AppendProperties
  <1>3. SumSeq(<<Head(q)>>, F) = F(Head(q))
    <2>1. SumSeq(Append(<<>>, Head(q)), F) = SumSeq(<<>>, F) + F(Head(q))
      BY ONLY <1>1, <1>2, SumSeqAppend, Isa
    <2>2. SumSeq(<<>>, F) = 0 BY ONLY SumSeqEmpty, Isa
    <2>3. F(Head(q)) \in Nat BY <1>1
    <2> QED BY <1>2, <2>1, <2>2, <2>3
  <1>4. SumSeq(<<Head(q)>> \o Tail(q), F) = SumSeq(<<Head(q)>>, F) + SumSeq(Tail(q), F)
    <2> DEFINE hq == <<Head(q)>>
               tq == Tail(q)
    <2>0a. hq \in Seq(S) BY <1>2
    <2>0b. tq \in Seq(S) BY <1>1
    <2>1. HIDE DEF hq, tq
    <2>2. SumSeq(hq \o tq, F) = SumSeq(hq, F) + SumSeq(tq, F)
      BY ONLY <2>0a, <2>0b, \A xx \in S : F(xx) \in Nat, SumSeqConcat, Isa
    <2> QED BY ONLY <2>2, Isa DEF hq, tq
  <1> QED BY <1>1, <1>3, <1>4

LEMMA SumSeqSubSeqSplit ==
  ASSUME NEW S, NEW q \in Seq(S), NEW k \in 0..Len(q), NEW F(_), \A xx \in S : F(xx) \in Nat
  PROVE  SumSeq(q, F) = SumSeq(SubSeq(q, 1, k), F) + SumSeq(SubSeq(q, k + 1, Len(q)), F)
  <1>1. Len(q) \in Nat BY LenProperties
  <1> DEFINE s1 == SubSeq(q, 1, k)
             s2 == SubSeq(q, k + 1, Len(q))
  <1>2. s1 \in Seq(S) /\ Len(s1) = k /\ \A i \in 1..k : s1[i] = q[i]
    <2>1. 1 \in Int /\ k \in Int /\ 1 >= 1 /\ k <= Len(q) BY <1>1
    <2>2. CASE k = 0 BY <2>1, <2>2, SubSeqProp, EmptySeq
    <2>3. CASE k >= 1
      <3>1. 1 <= k /\ k - 1 + 1 = k /\ \A i \in 1..k : 1 + i - 1 = i BY <1>1, <2>3
      <3> QED BY <2>1, <3>1, SubSeqProp
    <2> QED BY <1>1, <2>2, <2>3
  <1>3. s2 \in Seq(S) /\ Len(s2) = Len(q) - k /\ \A i \in 1..(Len(q) - k) : s2[i] = q[k + i]
    <2>1. k + 1 \in Int /\ Len(q) \in Int /\ k + 1 >= 1 /\ Len(q) <= Len(q) BY <1>1
    <2>2. CASE k = Len(q) BY <2>1, <2>2, SubSeqProp, EmptySeq
    <2>3. CASE k < Len(q)
      <3>1. k + 1 <= Len(q) /\ Len(q) - (k + 1) + 1 = Len(q) - k
            /\ \A i \in 1..(Len(q) - k) : (k + 1) + i - 1 = k + i BY <1>1, <2>3
      <3> QED BY <2>1, <3>1, SubSeqProp
    <2> QED BY <1>1, <2>2, <2>3
  <1>4. q = s1 \o s2
    <2>1. s1 \o s2 \in Seq(S) /\ Len(s1 \o s2) = Len(q) BY <1>1, <1>2, <1>3, ConcatProperties
    <2>2. \A i \in 1..Len(q) : (s1 \o s2)[i] = q[i]
      <3> SUFFICES ASSUME NEW i \in 1..Len(q) PROVE (s1 \o s2)[i] = q[i] OBVIOUS
      <3>1. CASE i <= k BY <3>1, <1>1, <1>2, <1>3, ConcatProperties
      <3>2. CASE i > k
        <4>1. i - k \in 1..(Len(q) - k) /\ k + (i - k) = i BY <3>2, <1>1
        <4>2. (s1 \o s2)[i] = s2[i - k] BY <3>2, <1>1, <1>2, <1>3, ConcatProperties
        <4> QED BY <4>1, <4>2, <1>3
      <3> QED BY <3>1, <3>2, <1>1
    <2> QED BY <2>1, <2>2, SeqEqual
  <1>5. SumSeq(s1 \o s2, F) = SumSeq(s1, F) + SumSeq(s2, F)
    <2>0a. s1 \in Seq(S) BY <1>2
    <2>0b. s2 \in Seq(S) BY <1>3
    <2>1. HIDE DEF s1, s2
    <2> QED BY ONLY <2>0a, <2>0b, \A xx \in S : F(xx) \in Nat, SumSeqConcat, Isa
  <1> QED BY <1>4, <1>5

LEMMA CountReqEmpty ==
  ASSUME NEW xx PROVE CountReq(<<>>, xx) = 0
  BY ONLY SumSeqEmpty, Isa DEF CountReq

LEMMA CountAnsEmpty ==
  ASSUME NEW xx PROVE CountAns(<<>>, xx) = 0
  BY ONLY SumSeqEmpty, Isa DEF CountAns

LEMMA CountReqAppend ==
  ASSUME NEW S, NEW q \in Seq(S), NEW e \in S, NEW xx
  PROVE  CountReq(Append(q, e), xx) = CountReq(q, xx) + (IF e = xx THEN 1 ELSE 0)
  <1> DEFINE F(y) == IF y = xx THEN 1 ELSE 0
  <1>1. SumSeq(Append(q, e), F) = SumSeq(q, F) + F(e)
    <2>1. HIDE DEF F
    <2> QED BY ONLY q \in Seq(S), e \in S, SumSeqAppend, Isa
  <1>2. CountReq(Append(q, e), xx) = SumSeq(Append(q, e), F) /\ CountReq(q, xx) = SumSeq(q, F)
    BY ONLY Isa DEF CountReq, F
  <1> QED BY ONLY <1>1, <1>2, Isa DEF F

LEMMA CountReqConcat ==
  ASSUME NEW S, NEW q1 \in Seq(S), NEW q2 \in Seq(S), NEW xx
  PROVE  CountReq(q1 \o q2, xx) = CountReq(q1, xx) + CountReq(q2, xx)
  <1> DEFINE F(y) == IF y = xx THEN 1 ELSE 0
  <1>1. \A y \in S : F(y) \in Nat BY DEF F
  <1>2. SumSeq(q1 \o q2, F) = SumSeq(q1, F) + SumSeq(q2, F)
    <2>1. HIDE DEF F
    <2> QED BY ONLY q1 \in Seq(S), q2 \in Seq(S), <1>1, SumSeqConcat, Isa
  <1>3. CountReq(q1 \o q2, xx) = SumSeq(q1 \o q2, F)
        /\ CountReq(q1, xx) = SumSeq(q1, F)
        /\ CountReq(q2, xx) = SumSeq(q2, F)
    BY ONLY Isa DEF CountReq, F
  <1> QED BY ONLY <1>2, <1>3, Isa

LEMMA CountReqTail ==
  ASSUME NEW S, NEW q \in Seq(S), q # <<>>, NEW xx
  PROVE  CountReq(q, xx) = (IF Head(q) = xx THEN 1 ELSE 0) + CountReq(Tail(q), xx)
  <1> DEFINE F(y) == IF y = xx THEN 1 ELSE 0
  <1>1. \A y \in S : F(y) \in Nat BY DEF F
  <1>2. SumSeq(q, F) = F(Head(q)) + SumSeq(Tail(q), F)
    <2>1. HIDE DEF F
    <2> QED BY ONLY q \in Seq(S), q # <<>>, <1>1, SumSeqTail, Isa
  <1>3. CountReq(q, xx) = SumSeq(q, F) /\ CountReq(Tail(q), xx) = SumSeq(Tail(q), F)
    BY ONLY Isa DEF CountReq, F
  <1> QED BY ONLY <1>2, <1>3, Isa DEF F

LEMMA CountReqRemoveFirst ==
  ASSUME NEW S, NEW q \in Seq(S), NEW e \in Elems(q), NEW xx
  PROVE  CountReq(RemoveFirst(q, e), xx) + (IF e = xx THEN 1 ELSE 0) = CountReq(q, xx)
  <1> DEFINE F(y) == IF y = xx THEN 1 ELSE 0
  <1>1. \A y \in S : F(y) \in Nat BY DEF F
  <1>2. SumSeq(RemoveFirst(q, e), F) + F(e) = SumSeq(q, F)
    <2>1. HIDE DEF F
    <2> QED BY ONLY q \in Seq(S), e \in Elems(q), <1>1, RemoveFirstSum, Isa
  <1>3. CountReq(RemoveFirst(q, e), xx) = SumSeq(RemoveFirst(q, e), F) /\ CountReq(q, xx) = SumSeq(q, F)
    BY ONLY Isa DEF CountReq, F
  <1> QED BY ONLY <1>2, <1>3, Isa DEF F

LEMMA CountReqPos ==
  ASSUME NEW S, NEW q \in Seq(S), NEW xx
  PROVE  CountReq(q, xx) \in Nat /\ (CountReq(q, xx) > 0 <=> xx \in Elems(q))
  <1> DEFINE P(ss) == CountReq(ss, xx) \in Nat /\ (CountReq(ss, xx) > 0 <=> xx \in Elems(ss))
  <1>1. P(<<>>)
    <2>1. CountReq(<<>>, xx) = 0 BY CountReqEmpty
    <2>2. Elems(<<>>) = {} BY ElemsEmpty
    <2> QED BY <2>1, <2>2 DEF P
  <1>2. \A ss \in Seq(S), e \in S : P(ss) => P(Append(ss, e))
    <2> SUFFICES ASSUME NEW ss \in Seq(S), NEW e \in S, P(ss) PROVE P(Append(ss, e)) OBVIOUS
    <2>1. CountReq(Append(ss, e), xx) = CountReq(ss, xx) + (IF e = xx THEN 1 ELSE 0)
      BY CountReqAppend
    <2>2. Elems(Append(ss, e)) = Elems(ss) \cup {e} BY ElemsAppend
    <2> QED BY <2>1, <2>2 DEF P
  <1>3. HIDE DEF P
  <1>4. \A ss \in Seq(S) : P(ss) BY ONLY <1>1, <1>2, SequencesInductionAppend, Isa
  <1> QED BY <1>4 DEF P

LEMMA CountAnsAppend ==
  ASSUME NEW S, NEW cq0 \in Seq(S), NEW c \in S, NEW xx
  PROVE  CountAns(Append(cq0, c), xx) = CountAns(cq0, xx) + (IF c.q = xx THEN 1 ELSE 0)
  <1> DEFINE F(y) == IF y.q = xx THEN 1 ELSE 0
  <1>1. SumSeq(Append(cq0, c), F) = SumSeq(cq0, F) + F(c)
    <2>1. HIDE DEF F
    <2> QED BY ONLY cq0 \in Seq(S), c \in S, SumSeqAppend, Isa
  <1>2. CountAns(Append(cq0, c), xx) = SumSeq(Append(cq0, c), F) /\ CountAns(cq0, xx) = SumSeq(cq0, F)
    BY ONLY Isa DEF CountAns, F
  <1> QED BY ONLY <1>1, <1>2, Isa DEF F

LEMMA CountAnsTail ==
  ASSUME NEW S, NEW cq0 \in Seq(S), cq0 # <<>>, NEW xx
  PROVE  CountAns(cq0, xx) = (IF Head(cq0).q = xx THEN 1 ELSE 0) + CountAns(Tail(cq0), xx)
  <1> DEFINE F(y) == IF y.q = xx THEN 1 ELSE 0
  <1>1. \A y \in S : F(y) \in Nat BY DEF F
  <1>2. SumSeq(cq0, F) = F(Head(cq0)) + SumSeq(Tail(cq0), F)
    <2>1. HIDE DEF F
    <2> QED BY ONLY cq0 \in Seq(S), cq0 # <<>>, <1>1, SumSeqTail, Isa
  <1>3. CountAns(cq0, xx) = SumSeq(cq0, F) /\ CountAns(Tail(cq0), xx) = SumSeq(Tail(cq0), F)
    BY ONLY Isa DEF CountAns, F
  <1> QED BY ONLY <1>2, <1>3, Isa DEF F

LEMMA LastVictimsEmpty ==
  ASSUME NEW init PROVE LastVictims(init, <<>>) = init
  <1>1. Len(<<>>) = 0 BY EmptySeq
  <1>2. Fold(0, init, LAMBDA acc, i : IF <<>>[i].t = "victims" THEN <<>>[i].keys ELSE acc) = init
    BY ONLY FoldZero, Isa
  <1> QED BY ONLY <1>1, <1>2, Isa DEF LastVictims

LEMMA LastDoneVictimsEmpty ==
  ASSUME NEW init PROVE LastDoneVictims(init, <<>>) = init
  <1>1. Len(<<>>) = 0 BY EmptySeq
  <1>2. Fold(0, init, LAMBDA acc, i : IF <<>>[i].t = "done" /\ <<>>[i].q.t = "victims" THEN <<>>[i].q.keys ELSE acc) = init
    BY ONLY FoldZero, Isa
  <1> QED BY ONLY <1>1, <1>2, Isa DEF LastDoneVictims

LEMMA LastVictimsAppend ==
  ASSUME NEW S, NEW q \in Seq(S), NEW e \in S, NEW init
  PROVE  LastVictims(init, Append(q, e)) =
           IF e.t = "victims" THEN e.keys ELSE LastVictims(init, q)
  <1>1. Len(q) \in Nat /\ Len(Append(q, e)) = Len(q) + 1
        /\ (\A i \in 1..Len(q) : Append(q, e)[i] = q[i])
        /\ Append(q, e)[Len(q) + 1] = e
    BY LenProperties, AppendProperties
  <1> DEFINE G1(acc, i) == IF Append(q, e)[i].t = "victims" THEN Append(q, e)[i].keys ELSE acc
             G2(acc, i) == IF q[i].t = "victims" THEN q[i].keys ELSE acc
  <1>2. Fold(Len(q) + 1, init, G1) = G1(Fold(Len(q), init, G1), Len(q) + 1)
    <2>0. Len(q) \in Nat BY <1>1
    <2>1. HIDE DEF G1
    <2> QED BY ONLY <2>0, FoldStep, Isa
  <1>3. Fold(Len(q), init, G1) = Fold(Len(q), init, G2)
    <2>0. Len(q) \in Nat BY <1>1
    <2>1. \A i \in 1..Len(q) : \A v : G1(v, i) = G2(v, i) BY <1>1 DEF G1, G2
    <2>2. HIDE DEF G1, G2
    <2> QED BY ONLY <2>0, <2>1, FoldExt, Isa
  <1>4. LastVictims(init, Append(q, e)) = Fold(Len(q) + 1, init, G1)
    <2>1. Len(q) + 1 \in Nat BY <1>1
    <2>2. \A i \in 1..(Len(q) + 1) : \A v : (IF Append(q, e)[i].t = "victims" THEN Append(q, e)[i].keys ELSE v) = G1(v, i)
      BY DEF G1
    <2>3. HIDE DEF G1
    <2> QED BY ONLY <1>1, <2>1, <2>2, FoldExt, Isa DEF LastVictims
  <1>5. LastVictims(init, q) = Fold(Len(q), init, G2)
    <2>0. Len(q) \in Nat BY <1>1
    <2>1. \A i \in 1..Len(q) : \A v : (IF q[i].t = "victims" THEN q[i].keys ELSE v) = G2(v, i)
      BY DEF G2
    <2>2. HIDE DEF G2
    <2> QED BY ONLY <2>0, <2>1, FoldExt, Isa DEF LastVictims
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, Isa DEF G1

LEMMA LastVictimsConcat ==
  ASSUME NEW S, NEW q1 \in Seq(S), NEW q2 \in Seq(S), NEW init
  PROVE  LastVictims(init, q1 \o q2) = LastVictims(LastVictims(init, q1), q2)
  <1> DEFINE P(s2) == LastVictims(init, q1 \o s2) = LastVictims(LastVictims(init, q1), s2)
  <1>1. P(<<>>)
    <2>1. q1 \o <<>> = q1 BY ConcatEmptySeq
    <2>2. LastVictims(LastVictims(init, q1), <<>>) = LastVictims(init, q1) BY LastVictimsEmpty
    <2> QED BY <2>1, <2>2 DEF P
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
        <4>1. CASE i <= Len(q1) BY <4>1, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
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
    <2>2. LastVictims(init, Append(q1 \o s2, e)) =
            IF e.t = "victims" THEN e.keys ELSE LastVictims(init, q1 \o s2)
      BY <2>0, LastVictimsAppend
    <2>3. LastVictims(LastVictims(init, q1), Append(s2, e)) =
            IF e.t = "victims" THEN e.keys ELSE LastVictims(LastVictims(init, q1), s2)
      BY LastVictimsAppend
    <2> QED BY <2>1, <2>2, <2>3 DEF P
  <1>3. HIDE DEF P
  <1>4. \A s2 \in Seq(S) : P(s2) BY ONLY <1>1, <1>2, SequencesInductionAppend, Isa
  <1> QED BY <1>4 DEF P

LEMMA LastVictimsTail ==
  ASSUME NEW S, NEW q \in Seq(S), q # <<>>, NEW init
  PROVE  LastVictims(init, q) =
           LastVictims(IF Head(q).t = "victims" THEN Head(q).keys ELSE init, Tail(q))
  <1>1. Head(q) \in S /\ Tail(q) \in Seq(S) /\ q = <<Head(q)>> \o Tail(q) BY HeadTailProperties
  <1>2. <<Head(q)>> = Append(<<>>, Head(q)) /\ <<>> \in Seq(S) /\ <<Head(q)>> \in Seq(S)
    BY <1>1, EmptySeq, AppendProperties
  <1>3. LastVictims(init, <<Head(q)>>) = IF Head(q).t = "victims" THEN Head(q).keys ELSE init
    BY <1>1, <1>2, LastVictimsAppend, LastVictimsEmpty
  <1>4. LastVictims(init, <<Head(q)>> \o Tail(q)) = LastVictims(LastVictims(init, <<Head(q)>>), Tail(q))
    BY <1>1, <1>2, LastVictimsConcat
  <1> QED BY <1>1, <1>3, <1>4

LEMMA LastDoneVictimsAppend ==
  ASSUME NEW S, NEW cq0 \in Seq(S), NEW c \in S, NEW init
  PROVE  LastDoneVictims(init, Append(cq0, c)) =
           IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE LastDoneVictims(init, cq0)
  <1>1. Len(cq0) \in Nat /\ Len(Append(cq0, c)) = Len(cq0) + 1
        /\ (\A i \in 1..Len(cq0) : Append(cq0, c)[i] = cq0[i])
        /\ Append(cq0, c)[Len(cq0) + 1] = c
    BY LenProperties, AppendProperties
  <1> DEFINE G1(acc, i) == IF Append(cq0, c)[i].t = "done" /\ Append(cq0, c)[i].q.t = "victims"
                           THEN Append(cq0, c)[i].q.keys ELSE acc
             G2(acc, i) == IF cq0[i].t = "done" /\ cq0[i].q.t = "victims"
                           THEN cq0[i].q.keys ELSE acc
  <1>2. Fold(Len(cq0) + 1, init, G1) = G1(Fold(Len(cq0), init, G1), Len(cq0) + 1)
    <2>0. Len(cq0) \in Nat BY <1>1
    <2>1. HIDE DEF G1
    <2> QED BY ONLY <2>0, FoldStep, Isa
  <1>3. Fold(Len(cq0), init, G1) = Fold(Len(cq0), init, G2)
    <2>0. Len(cq0) \in Nat BY <1>1
    <2>1. \A i \in 1..Len(cq0) : \A v : G1(v, i) = G2(v, i) BY <1>1 DEF G1, G2
    <2>2. HIDE DEF G1, G2
    <2> QED BY ONLY <2>0, <2>1, FoldExt, Isa
  <1>4. LastDoneVictims(init, Append(cq0, c)) = Fold(Len(cq0) + 1, init, G1)
    <2>1. Len(cq0) + 1 \in Nat BY <1>1
    <2>2. \A i \in 1..(Len(cq0) + 1) : \A v :
             (IF Append(cq0, c)[i].t = "done" /\ Append(cq0, c)[i].q.t = "victims"
              THEN Append(cq0, c)[i].q.keys ELSE v) = G1(v, i) BY DEF G1
    <2>3. HIDE DEF G1
    <2> QED BY ONLY <1>1, <2>1, <2>2, FoldExt, Isa DEF LastDoneVictims
  <1>5. LastDoneVictims(init, cq0) = Fold(Len(cq0), init, G2)
    <2>0. Len(cq0) \in Nat BY <1>1
    <2>1. \A i \in 1..Len(cq0) : \A v :
             (IF cq0[i].t = "done" /\ cq0[i].q.t = "victims"
              THEN cq0[i].q.keys ELSE v) = G2(v, i) BY DEF G2
    <2>2. HIDE DEF G2
    <2> QED BY ONLY <2>0, <2>1, FoldExt, Isa DEF LastDoneVictims
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, Isa DEF G1

LEMMA LastDoneVictimsTail ==
  ASSUME NEW S, NEW cq0 \in Seq(S), cq0 # <<>>, NEW init
  PROVE  LastDoneVictims(init, cq0) =
           LastDoneVictims(IF Head(cq0).t = "done" /\ Head(cq0).q.t = "victims"
                           THEN Head(cq0).q.keys ELSE init, Tail(cq0))
  <1> DEFINE P(s2) ==
        \A c0 \in S :
           LastDoneVictims(init, <<c0>> \o s2) =
             LastDoneVictims(IF c0.t = "done" /\ c0.q.t = "victims" THEN c0.q.keys ELSE init, s2)
  <1>1. P(<<>>)
    <2> SUFFICES ASSUME NEW c0 \in S
                 PROVE  LastDoneVictims(init, <<c0>> \o <<>>) =
                        LastDoneVictims(IF c0.t = "done" /\ c0.q.t = "victims" THEN c0.q.keys ELSE init, <<>>)
      BY DEF P
    <2>1. <<c0>> \in Seq(S) /\ <<c0>> = Append(<<>>, c0) /\ <<>> \in Seq(S)
      BY EmptySeq, AppendProperties
    <2>2. <<c0>> \o <<>> = <<c0>> BY <2>1, ConcatEmptySeq
    <2> QED BY <2>1, <2>2, LastDoneVictimsAppend, LastDoneVictimsEmpty
  <1>2. \A s2 \in Seq(S), e \in S : P(s2) => P(Append(s2, e))
    <2> SUFFICES ASSUME NEW s2 \in Seq(S), NEW e \in S, P(s2), NEW c0 \in S
                 PROVE  LastDoneVictims(init, <<c0>> \o Append(s2, e)) =
                        LastDoneVictims(IF c0.t = "done" /\ c0.q.t = "victims" THEN c0.q.keys ELSE init, Append(s2, e))
      BY DEF P
    <2>0. <<c0>> \in Seq(S) /\ <<c0>> \o s2 \in Seq(S) BY EmptySeq, AppendProperties, ConcatProperties
    <2>1. <<c0>> \o Append(s2, e) = Append(<<c0>> \o s2, e)
      <3>0. Len(<<c0>>) = 1 /\ Len(s2) \in Nat BY EmptySeq, AppendProperties, LenProperties
      <3>1. Append(s2, e) \in Seq(S) /\ <<c0>> \o Append(s2, e) \in Seq(S)
            /\ Append(<<c0>> \o s2, e) \in Seq(S)
        BY <2>0, ConcatProperties, AppendProperties
      <3>2. Len(<<c0>> \o Append(s2, e)) = 1 + Len(s2) + 1
            /\ Len(Append(<<c0>> \o s2, e)) = 1 + Len(s2) + 1
        BY <2>0, <3>0, ConcatProperties, AppendProperties
      <3>3. \A i \in 1..(1 + Len(s2) + 1) : (<<c0>> \o Append(s2, e))[i] = Append(<<c0>> \o s2, e)[i]
        <4> SUFFICES ASSUME NEW i \in 1..(1 + Len(s2) + 1)
                     PROVE  (<<c0>> \o Append(s2, e))[i] = Append(<<c0>> \o s2, e)[i] OBVIOUS
        <4>1. CASE i = 1 BY <4>1, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
        <4>2. CASE i > 1 /\ i <= 1 + Len(s2)
          <5>0. Len(Append(s2, e)) = Len(s2) + 1 BY <3>0, AppendProperties
          <5>1. i - 1 \in 1..Len(s2) /\ i - 1 \in 1..Len(Append(s2, e)) BY <4>2, <3>0, <5>0
          <5>2. (<<c0>> \o Append(s2, e))[i] = Append(s2, e)[i - 1]
            BY <4>2, <2>0, <3>0, <3>1, <5>1, ConcatProperties, AppendProperties
          <5>3. Append(s2, e)[i - 1] = s2[i - 1] BY <5>1, AppendProperties
          <5>4. Append(<<c0>> \o s2, e)[i] = (<<c0>> \o s2)[i]
            BY <4>2, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
          <5>5. (<<c0>> \o s2)[i] = s2[i - 1] BY <4>2, <2>0, <3>0, ConcatProperties
          <5> QED BY <5>2, <5>3, <5>4, <5>5
        <4>3. CASE i = 1 + Len(s2) + 1
          <5>1. (<<c0>> \o Append(s2, e))[i] = Append(s2, e)[Len(s2) + 1]
            BY <4>3, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
          <5>2. Append(s2, e)[Len(s2) + 1] = e BY AppendProperties
          <5>3. Append(<<c0>> \o s2, e)[i] = e
            BY <4>3, <2>0, <3>0, <3>1, ConcatProperties, AppendProperties
          <5> QED BY <5>1, <5>2, <5>3
        <4> QED BY <4>1, <4>2, <4>3, <3>0
      <3> QED BY <3>1, <3>2, <3>3, SeqEqual
    <2>2. LastDoneVictims(init, Append(<<c0>> \o s2, e)) =
            IF e.t = "done" /\ e.q.t = "victims" THEN e.q.keys ELSE LastDoneVictims(init, <<c0>> \o s2)
      BY <2>0, LastDoneVictimsAppend
    <2>3. LastDoneVictims(IF c0.t = "done" /\ c0.q.t = "victims" THEN c0.q.keys ELSE init, Append(s2, e)) =
            IF e.t = "done" /\ e.q.t = "victims" THEN e.q.keys
            ELSE LastDoneVictims(IF c0.t = "done" /\ c0.q.t = "victims" THEN c0.q.keys ELSE init, s2)
      BY LastDoneVictimsAppend
    <2> QED BY <2>1, <2>2, <2>3 DEF P
  <1>3. HIDE DEF P
  <1>4. \A s2 \in Seq(S) : P(s2) BY ONLY <1>1, <1>2, SequencesInductionAppend, Isa
  <1>5. Head(cq0) \in S /\ Tail(cq0) \in Seq(S) /\ cq0 = <<Head(cq0)>> \o Tail(cq0) BY HeadTailProperties
  <1> QED BY <1>4, <1>5 DEF P

LEMMA AllReqsTag ==
  \A q \in AllReqs :
    /\ (q.t = "alloc"   => q \in AllocReqs)
    /\ (q.t = "pin"     => q \in PinReqs)
    /\ (q.t = "commit"  => q \in CommitReqs)
    /\ (q.t = "release" => q \in ReleaseReqs)
    /\ (q.t = "detach"  => q \in DetachReqs)
    /\ (q.t = "victims" => q \in VictimsReqs)
    /\ (q.t = "evict"   => q \in EvictReqs)
    /\ (q.t = "list"    => q \in ListReqs)
    /\ (q.t = "store"   => q \in StoreReqs)
  BY ONLY Zenon DEF AllReqs, AllocReqs, PinReqs, CommitReqs, ReleaseReqs, DetachReqs,
                    VictimsReqs, EvictReqs, ListReqs, StoreReqs, StampedReqSet

LEMMA AllAnsTag ==
  \A c \in AllAns :
    /\ (c.t = "allocated" => c \in [t : {"allocated"}, q : AllocReqs, ev : SUBSET Keys])
    /\ (c.t = "full"      => c \in [t : {"full"}, q : AllocReqs])
    /\ (c.t = "refused"   => c \in [t : {"refused"}, q : AllocReqs])
    /\ (c.t = "pinned"    => c \in [t : {"pinned"}, q : PinReqs, m : Nat])
    /\ (c.t \in {"committed", "duplicate"} => c \in [t : {"committed", "duplicate"}, q : CommitReqs])
    /\ (c.t = "evicted"   => c \in [t : {"evicted"}, q : EvictReqs, keys : SUBSET Keys])
    /\ (c.t = "listing"   => c \in [t : {"listing"}, q : ListReqs, keys : SUBSET Keys])
    /\ (c.t = "stored"    => c \in [t : {"stored"}, q : StoreReqs, ok : BOOLEAN, host : HostSnap, full : BOOLEAN])
    /\ (c.t = "done"      => c \in [t : {"done"}, q : ReleaseReqs \cup DetachReqs \cup VictimsReqs])
  BY ONLY Zenon DEF AllAns

LEMMA TakingLowerBound ==
  ASSUME NEW ss, ss.held \in Seq(AllReqs), ss.out \in Seq(AllReqs), ss.vInst \in Seq(Keys)
  PROVE  /\ Taking(ss) \in Nat
         /\ SumSeq(ss.held \o ss.out, AllocN) <= Taking(ss)
  <1> DEFINE q == ss.held \o ss.out
             G(r) == IF r.t = "alloc" THEN r.n
                     ELSE IF r.t = "pin" THEN Cardinality({i \in 0..(r.n - 1) : KeyAt(r.r, i) \in Elems(ss.vInst)})
                     ELSE 0
  <1>1. q \in Seq(AllReqs) BY ConcatProperties
  <1>2. \A r \in AllReqs : AllocN(r) \in Nat /\ G(r) \in Nat /\ AllocN(r) <= G(r)
    <2> SUFFICES ASSUME NEW r \in AllReqs PROVE AllocN(r) \in Nat /\ G(r) \in Nat /\ AllocN(r) <= G(r) OBVIOUS
    <2>1. CASE r.t = "alloc"
      <3>1. r \in AllocReqs BY <2>1, AllReqsTag
      <3> QED BY <2>1, <3>1 DEF AllocN, G, AllocReqs
    <2>2. CASE r.t = "pin"
      <3>1. r \in PinReqs BY <2>2, AllReqsTag
      <3>2. r.n \in Nat BY <3>1 DEF PinReqs
      <3>3. IsFiniteSet(0..(r.n - 1)) BY <3>2, FS_Interval
      <3>4. IsFiniteSet({i \in 0..(r.n - 1) : KeyAt(r.r, i) \in Elems(ss.vInst)}) BY <3>3, FS_Subset
      <3>5. Cardinality({i \in 0..(r.n - 1) : KeyAt(r.r, i) \in Elems(ss.vInst)}) \in Nat
        BY <3>4, FS_CardinalityType
      <3> QED BY <2>2, <3>5 DEF AllocN, G
    <2>3. CASE r.t \notin {"alloc", "pin"}
      BY <2>3 DEF AllocN, G
    <2> QED BY <2>1, <2>2, <2>3
  <1>3. \A r \in AllReqs : AllocN(r) \in Nat BY <1>2
  <1>4. \A r \in AllReqs : G(r) \in Nat BY <1>2
  <1>5. \A r \in AllReqs : AllocN(r) <= G(r) BY <1>2
  <1>6. SumSeq(q, G) \in Nat
    <2>1. HIDE DEF q, G
    <2> QED BY ONLY <1>1, <1>4, SumSeqNat, Isa
  <1>7. SumSeq(q, AllocN) <= SumSeq(q, G)
    <2>1. HIDE DEF q, G, AllocN
    <2> QED BY ONLY <1>1, <1>3, <1>4, <1>5, SumSeqLe, Isa
  <1>8. Taking(ss) = SumSeq(q, G)
    BY ONLY Isa DEF Taking, q, G
  <1> QED BY ONLY <1>6, <1>7, <1>8, Isa DEF q

-----------------------------------------------------------------------------
(* Initiation: `Init => SchedIndInv`.                                      *)

THEOREM SchedInitInv == Init => SchedIndInv
  <1> SUFFICES ASSUME Init PROVE SchedIndInv OBVIOUS
  <1>0t. <<>> \in Seq(Req) /\ <<>> \in Seq(Keys) /\ <<>> \in Seq(AllReqs)
         /\ <<>> \in Seq(AllAns) /\ <<>> \in Seq(StampedReqSet)
    BY ONLY EmptySeq
  <1>0e. Len(<<>>) = 0 /\ DistinctSeq(<<>>) /\ Cardinality({}) = 0
         /\ Elems(<<>>) = {} /\ <<>> \o <<>> = <<>>
    <2>1. Len(<<>>) = 0 /\ DistinctSeq(<<>>) /\ <<>> \o <<>> = <<>>
      BY ONLY EmptySeq, ConcatEmptySeq DEF DistinctSeq
    <2>2. Cardinality({}) = 0 /\ Elems(<<>>) = {}
      BY ONLY FS_EmptySet, ElemsEmpty
    <2> QED BY ONLY <2>1, <2>2
  <1>0b. /\ SumSeq(<<>>, AllocN) = 0
         /\ SumSeq(<<>>, LAMBDA c : AllocN(c.q)) = 0
         /\ SumSeq(<<>>, OkStore) = 0
         /\ (\A q \in AllReqs : CountReq(<<>>, q) = 0 /\ CountAns(<<>>, q) = 0)
         /\ LastDoneVictims(<<>>, <<>>) = <<>>
         /\ LastVictims(<<>>, <<>>) = <<>>
    <2>1. SumSeq(<<>>, AllocN) = 0 /\ SumSeq(<<>>, LAMBDA c : AllocN(c.q)) = 0 /\ SumSeq(<<>>, OkStore) = 0
      BY ONLY SumSeqEmpty, Isa
    <2>2. \A q \in AllReqs : CountReq(<<>>, q) = 0 /\ CountAns(<<>>, q) = 0
      BY ONLY CountReqEmpty, CountAnsEmpty
    <2>3. LastDoneVictims(<<>>, <<>>) = <<>> /\ LastVictims(<<>>, <<>>) = <<>>
      BY ONLY LastDoneVictimsEmpty, LastVictimsEmpty
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1>sz. Units \in Nat /\ HostUnits \in Nat /\ Stall \in Nat /\ MaxT \in Nat /\ None \notin Keys
    BY ONLY SchedAssumptions, MaxTProp DEF Sizes
  <1>s1. /\ SchedPosShape(s)
         /\ s.st = [r \in Req |-> "wait"] /\ s.comp = [r \in Req |-> 0]
         /\ s.asked = [r \in Req |-> 0] /\ s.exp = [r \in Req |-> 0]
         /\ s.hit = [r \in Req |-> 0] /\ s.shr = [r \in Req |-> 0]
         /\ s.know = [r \in Req |-> {}]
    BY ONLY Init, Zenon DEF Init, SchedPosShape
  <1>s2. /\ SchedRunShape(s)
         /\ s.infl = [r \in Req |-> FALSE] /\ s.short = [r \in Req |-> 0]
         /\ s.pend = [r \in Req |-> 0] /\ s.adm = <<>> /\ s.det = [r \in Req |-> FALSE]
    BY ONLY Init, Zenon DEF Init, SchedRunShape
  <1>s3. /\ SchedCacheShape(s)
         /\ s.vC = {} /\ s.vPin = [k \in Keys |-> {}]
         /\ s.vOrd = <<>> /\ s.vInst = <<>> /\ s.vLive = <<>> /\ s.vH = {}
         /\ s.refused = [k \in Keys |-> <<>>] /\ s.stores = 0
    BY ONLY Init, Zenon DEF Init, SchedCacheShape
  <1>s4. /\ SchedCapShape(s)
         /\ s.wA = Units /\ s.wE = 0 /\ s.wH = HostUnits
         /\ s.avail = Units /\ s.seen = Units /\ s.stale = FALSE
    BY ONLY Init, Zenon DEF Init, SchedCapShape
  <1>s5. /\ SchedCtrlShape(s)
         /\ s.held = <<>> /\ s.out = <<>> /\ s.preempts = 0
         /\ s.sched = "custom" /\ s.idle = [r \in Req |-> 0]
    BY ONLY Init, Zenon DEF Init, SchedCtrlShape
  <1>p. /\ PoolShape(p)
        /\ p.free = Units /\ p.pos = [r \in Req |-> [i \in Pos |-> None]]
        /\ p.cached = {} /\ p.pins = [k \in Keys |-> {}] /\ p.inst = <<>>
        /\ p.defer = {} /\ p.hcached = {} /\ p.hfree = HostUnits
        /\ p.hstores = 0 /\ p.otherPriv = 0
    BY ONLY Init, Zenon DEF Init, PoolShape
  <1>x. /\ ExecShape(x)
        /\ x.launched = 0 /\ x.done = 0 /\ x.batch = {} /\ x.finished = FALSE
        /\ x.table = [r \in Req |-> {}] /\ x.stamping = <<>>
        /\ sq = <<>> /\ cq = <<>>
    BY ONLY Init, Zenon DEF Init, ExecShape
  <1>h1. /\ HistFlagShape(h)
         /\ h.ready = FALSE /\ h.formed = FALSE /\ h.answered = TRUE /\ h.defect = FALSE
         /\ h.loop = FALSE /\ h.storeLoop = FALSE /\ h.spin = FALSE /\ h.fault = "none"
    BY ONLY Init, Zenon DEF Init, HistFlagShape
  <1>h2. /\ HistStatShape(h)
         /\ h.env = 0 /\ h.fullAt = [r \in Req |-> 0] /\ h.staleFulls = 0
         /\ h.storeAt = [k \in Keys |-> <<>>] /\ h.shortPins = 0
         /\ h.lists = 0 /\ h.duplicates = 0 /\ h.fulls = 0
    BY ONLY Init, Zenon DEF Init, HistStatShape
  <1>p_q. p.defer = {} /\ p.inst = <<>> /\ p.hstores = 0 /\ p.cached = {}
          /\ p.pins = [k \in Keys |-> {}] /\ p.free = Units /\ p.hfree = HostUnits
          /\ p.hcached = {} /\ p.otherPriv = 0
    BY ONLY <1>p, Zenon
  <1>p_pos. \A r \in Req, i \in Pos : p.pos[r][i] = None
    BY ONLY <1>p
  <1>1. SchedTypeInvAt(s, p, x, sq, cq, h)
    <2>1. SchedPosType(s) BY ONLY <1>sz, <1>s1 DEF SchedPosType
    <2>2. SchedRunType(s) BY ONLY <1>0t, <1>s2 DEF SchedRunType
    <2>3. SchedCacheType(s) BY ONLY <1>0t, <1>0e, <1>s3 DEF SchedCacheType
    <2>4. SchedCapType(s) BY ONLY <1>sz, <1>s4 DEF SchedCapType
    <2>5. SchedCtrlType(s) BY ONLY <1>0t, <1>sz, <1>s5 DEF SchedCtrlType
    <2>6. PoolType(p)
      <3>1. p.pos \in [Req -> [Pos -> {None, Priv} \cup Keys]] /\ PoolShape(p) BY ONLY <1>p
      <3>2. p.pins \in [Keys -> SUBSET (Req \cup {Other})] /\ p.hfree + Cardinality(p.hcached) = HostUnits
        BY ONLY <1>0e, <1>sz, <1>p_q
      <3>3. p.free \in Nat /\ p.cached \subseteq Keys /\ p.inst \in Seq(Keys) /\ DistinctSeq(p.inst)
            /\ p.defer \subseteq StampedReqSet /\ p.hcached \subseteq Keys /\ p.hfree \in 0..HostUnits
            /\ p.hstores \in Nat /\ p.otherPriv \in Nat
        BY ONLY <1>0t, <1>0e, <1>sz, <1>p_q
      <3> QED BY ONLY <3>1, <3>2, <3>3 DEF PoolType
    <2>7. ExecType(x) BY ONLY <1>0t, <1>x DEF ExecType
    <2>8. HistFlagType(h) BY ONLY <1>h1 DEF HistFlagType
    <2>9. HistStatType(h) BY ONLY <1>h2 DEF HistStatType
    <2>10. QueueType(s, p, x, sq, cq)
      <3>1. s.held = <<>> /\ s.out = <<>> /\ p.defer = {} /\ x.stamping = <<>> /\ sq = <<>> /\ cq = <<>>
        BY ONLY <1>s5, <1>p_q, <1>x, Zenon
      <3> QED BY ONLY <1>0t, <1>0e, <3>1 DEF QueueType
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10 DEF SchedTypeInvAt
  <1>2. StampInvAt(s, p, x, sq)
    <2>1. s.held = <<>> /\ s.out = <<>> /\ p.defer = {} /\ x.stamping = <<>> /\ sq = <<>>
      BY ONLY <1>s5, <1>p_q, <1>x, Zenon
    <2> QED BY ONLY <1>0e, <2>1 DEF StampInvAt
  <1>3. ObsInvAt(s, h)
    <2>1. h.fulls = 0 BY ONLY <1>h2, Zenon
    <2> QED BY ONLY <1>sz, <1>s4, <1>s5, <1>h1, <2>1 DEF ObsInvAt
  <1>4. OutInvAt(s, p, sq, cq)
    <2>1. s.out = <<>> /\ p.defer = {} /\ sq = <<>> /\ cq = <<>>
      BY ONLY <1>s5, <1>p_q, <1>x, Zenon
    <2> QED BY ONLY <1>0e, <1>0b, <2>1 DEF OutInvAt
  <1>5. StoreInvAt(s, p, sq, cq, h)
    <2>1. s.stores = 0 /\ s.refused = [k \in Keys |-> <<>>] /\ s.held = <<>>
          /\ p.hstores = 0 /\ sq = <<>> /\ cq = <<>> /\ h.storeAt = [k \in Keys |-> <<>>]
      BY ONLY <1>s3, <1>s5, <1>p_q, <1>x, <1>h2, Zenon
    <2> QED BY ONLY <1>0e, <1>0b, <2>1 DEF StoreInvAt
  <1>6. OwnerInvAt(s, p, x, sq, cq)
    <2>0. s.held = <<>> /\ p.defer = {} /\ x.stamping = <<>> /\ x.batch = {} /\ x.finished = FALSE
          /\ x.table = [r \in Req |-> {}] /\ sq = <<>> /\ cq = <<>>
      BY ONLY <1>s5, <1>p_q, <1>x, Zenon
    <2>1. \A r \in Req : PipeAllocValid(p, <<>>, r)
      BY ONLY <1>0e DEF PipeAllocValid
    <2>2. \A r \in Req : CommitUnique(p, x, <<>>, r)
      <3>1. 1..Len(<<>>) = {} BY ONLY <1>0e
      <3> QED BY ONLY <1>0e, <2>0, <3>1 DEF CommitUnique
    <2>3. \A r \in Req : ReqIdleInv(s, p, x, <<>>, <<>>, r)
      <3>1. \A r \in Req : s.comp[r] = 0 /\ s.asked[r] = 0 /\ s.exp[r] = 0 /\ s.hit[r] = 0
                           /\ s.shr[r] = 0 /\ s.know[r] = {} /\ ~s.infl[r] /\ s.pend[r] = 0 /\ ~s.det[r]
        BY ONLY <1>s1, <1>s2
      <3> QED BY ONLY <1>0e, <1>p_pos, <2>0, <3>1 DEF ReqIdleInv
    <2>4. s.know = [r \in Req |-> {}] /\ (\A r \in Req : s.st[r] = "wait" /\ s.infl[r] = FALSE)
      BY ONLY <1>s1, <1>s2
    <2> QED BY ONLY <1>0e, <2>0, <2>1, <2>2, <2>3, <2>4 DEF OwnerInvAt
  <1>7. StaleInvAt(s, p, sq, cq, h)
    <2>1. s.vLive = <<>> /\ s.vInst = <<>> /\ s.vOrd = <<>> /\ s.vC = {} /\ s.vPin = [k \in Keys |-> {}]
          /\ s.held = <<>> /\ s.stale = FALSE /\ p.inst = <<>> /\ p.cached = {} /\ p.pins = [k \in Keys |-> {}]
          /\ sq = <<>> /\ cq = <<>> /\ h.fullAt = [r \in Req |-> 0] /\ h.env = 0
      BY ONLY <1>s3, <1>s4, <1>s5, <1>p_q, <1>x, <1>h2, Zenon
    <2>2. \A r \in Req : s.st[r] = "wait" /\ s.know[r] = {}
      BY ONLY <1>s1
    <2>3a. /\ LastDoneVictims(s.vLive, cq) = p.inst
           /\ LastVictims(p.inst, sq \o s.held) = s.vInst
           /\ Elems(s.vOrd) \subseteq s.vC
      BY ONLY <1>0e, <1>0b, <2>1, Zenon
    <2>3b. 1..Len(<<>>) = {} /\ 2..Len(<<>>) = {}
      BY ONLY <1>0e
    <2>3c. /\ \A k \in Keys : k \notin p.cached => p.pins[k] = {}
           /\ \A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]]
      BY ONLY <1>sz, <1>p_q, <1>p_pos
    <2>3d. /\ \A r \in Req : h.fullAt[r] <= h.env + 1
           /\ (\E r \in Req : h.fullAt[r] > 0) => s.stale
           /\ \A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k]
           /\ \A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0
      BY ONLY <1>s3, <1>s4, <1>h2, <2>2
    <2> QED BY ONLY <1>0e, <2>1, <2>3a, <2>3b, <2>3c, <2>3d, Zenon DEF StaleInvAt
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF SchedIndInv, SchedIndInvAt

-----------------------------------------------------------------------------
(* Safety from `SchedIndInv`: `SchedIndInv => Safety`.                     *)

THEOREM SchedInvSafe == SchedIndInv => Safety
  <1> SUFFICES ASSUME SchedIndInv PROVE Safety OBVIOUS
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1>1. Reads
    <2> SUFFICES ASSUME NEW r \in Req, s.st[r] \in {"run", "drop"},
                        NEW i \in 0..(s.comp[r] - 1)
                 PROVE  p.pos[r][i] \in {Priv} \cup (IF i < Prompt[r] THEN {KeyAt(r, i)} ELSE {})
      BY DEF Reads
    <2>1. ReqRunInv(s, p, x, sq \o s.held, cq, r)
      BY DEF SchedIndInv, SchedIndInvAt, OwnerInvAt
    <2>1a. s.comp[r] \in 0..MaxT /\ s.shr[r] \in 0..MaxT /\ s.know[r] \subseteq Pos
      BY DEF SchedIndInv, SchedIndInvAt, SchedTypeInvAt, SchedPosType
    <2>1b. End(s, r) \in 0..MaxT
      BY <2>1a, EndProp
    <2>2. i \in Pos /\ i \in s.know[r]
      BY <2>1, <2>1a, <2>1b DEF ReqRunInv
    <2>3. CASE i < s.shr[r]
      BY <2>1, <2>1a, <2>2, <2>3 DEF ReqRunInv
    <2>4. CASE ~(i < s.shr[r])
      BY <2>1, <2>1a, <2>2, <2>4 DEF ReqRunInv
    <2> QED BY <2>3, <2>4
  <1>2. Writes
    <2> SUFFICES ASSUME NEW r \in x.batch, s.st[r] \in {"run", "drop"}
                 PROVE  p.pos[r][s.comp[r] - 1] = Priv /\ (s.comp[r] - 1) \in x.table[r]
      BY DEF Writes
    <2>0. r \in Req
      BY DEF SchedIndInv, SchedIndInvAt, SchedTypeInvAt, ExecType
    <2>1. s.comp[r] >= 1 /\ (s.comp[r] - 1) \in s.know[r] /\ (s.comp[r] - 1) >= s.shr[r]
          /\ x.table = s.know
      BY <2>0 DEF SchedIndInv, SchedIndInvAt, OwnerInvAt
    <2>2. ReqRunInv(s, p, x, sq \o s.held, cq, r)
      BY <2>0 DEF SchedIndInv, SchedIndInvAt, OwnerInvAt
    <2>2a. s.comp[r] \in 0..MaxT /\ s.shr[r] \in 0..MaxT
      BY <2>0 DEF SchedIndInv, SchedIndInvAt, SchedTypeInvAt, SchedPosType
    <2>2b. s.comp[r] <= Total[r]
      BY <2>2 DEF ReqRunInv
    <2>3. s.comp[r] - 1 \in Pos /\ ~(s.comp[r] - 1 < s.shr[r])
      BY ONLY <2>0, <2>1, <2>2a, <2>2b, ReqProp, MaxTProp DEF Pos
    <2>4. p.pos[r][s.comp[r] - 1] = Priv BY <2>1, <2>2, <2>3 DEF ReqRunInv
    <2> QED BY <2>1, <2>4
  <1>3. NoDefect
    BY DEF SchedIndInv, SchedIndInvAt, ObsInvAt, NoDefect
  <1>4. Batched
    <2>1. ObsBatched(Obs)
      BY DEF SchedIndInv, SchedIndInvAt, ObsInvAt, ObsBatched, Obs
    <2>2. s.sched = "custom" => \A r \in Req : s.idle[r] <= Stall
      BY DEF SchedIndInv, SchedIndInvAt, ObsInvAt
    <2> QED BY <2>1, <2>2 DEF Batched
  <1>5. FullStale
    <2> DEFINE reg == [avail |-> s.seen, word |-> s.wA,
                       stale |-> IF s.stale THEN 1 ELSE 0, fulls |-> h.fulls]
    <2>0. Obs.regions = <<reg>> /\ Len(Obs.regions) = 1 /\ Obs.regions[1] = reg
      BY ONLY Isa DEF Obs
    <2>1. ObsFullStale(Obs)
      BY <2>0 DEF SchedIndInv, SchedIndInvAt, SchedTypeInvAt, SchedCapType, HistStatType, ObsInvAt, ObsFullStale
    <2>2. ObsAgrees(Obs)
      BY <2>0 DEF SchedIndInv, SchedIndInvAt, SchedTypeInvAt, SchedCapType, HistStatType, ObsInvAt, ObsAgrees
    <2> QED BY <2>1, <2>2 DEF FullStale
  <1>6. NoFullLoop
    BY DEF SchedIndInv, SchedIndInvAt, ObsInvAt, NoFullLoop
  <1>7. Stamps
    BY DEF SchedIndInv, SchedIndInvAt, StampInvAt, Stamps, StampedReqs
  <1>8. NoStoreLoop
    BY DEF SchedIndInv, SchedIndInvAt, ObsInvAt, NoStoreLoop
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF Safety
=============================================================================
