----------------------------- MODULE ContextProof -----------------------------
(***************************************************************************)
(* Shared lemmas, initiation (Init => IndInv), and safety implication      *)
(* (IndInv => Safety) for Contexts.tla.                                    *)
(***************************************************************************)
EXTENDS ContextInductive, Integers, FiniteSetTheorems, SequenceTheorems, TLAPS

LOCAL NI == INSTANCE NaturalsInduction

ASSUME Assumptions == Design /\ Sizes

-----------------------------------------------------------------------------
(* Basic arithmetic for div, mod, BlockOf, SlotOf, Indices, Slots, Min.    *)

LEMMA MinProps ==
  \A x, y \in Nat :
    /\ Min(x, y) \in Nat
    /\ Min(x, y) <= x /\ Min(x, y) <= y
    /\ (x <= y => Min(x, y) = x)
    /\ (y <= x => Min(x, y) = y)
  BY DEF Min

LEMMA MulNonNeg ==
  ASSUME NEW a \in Nat, NEW b \in Nat
  PROVE  a * b \in Nat /\ a * b >= 0
  OBVIOUS

LEMMA MulStep1 ==
  ASSUME NEW a \in Nat, NEW d \in Nat
  PROVE  /\ a * d \in Nat
         /\ (a + 1) * d \in Nat
         /\ (a + 1) * d = a * d + d
  OBVIOUS

LEMMA MulSub1 ==
  ASSUME NEW a \in Nat, a >= 1, NEW d \in Nat
  PROVE  /\ (a - 1) * d \in Nat
         /\ a * d \in Nat
         /\ a * d = (a - 1) * d + d
         /\ a * d >= d
  <1>1. a - 1 \in Nat /\ (a - 1) + 1 = a
    OBVIOUS
  <1>2. (a - 1) * d \in Nat /\ a * d \in Nat /\ a * d = (a - 1) * d + d
    BY <1>1, MulStep1
  <1> QED
    BY <1>2

LEMMA DivModDef ==
  ASSUME NEW x \in Nat, NEW d \in Nat, d >= 1
  PROVE  /\ x \div d \in Nat
         /\ x % d \in 0 .. (d - 1)
         /\ x % d \in Nat
         /\ (x \div d) * d \in Nat
         /\ (x \div d) * d + (x % d) = x
  <1>1. x \in Int /\ d \in Int /\ d > 0
    OBVIOUS
  <1>2. (x \div d) \in Nat
    BY <1>1, Z3
  <1>3. (x % d) \in 0 .. (d - 1)
    BY <1>1, Z3
  <1>4. (x \div d) * d + (x % d) = x
    BY <1>1, Z3
  <1> DEFINE q0 == x \div d
             r0 == x % d
  <1> HIDE DEF q0, r0
  <1>5. r0 \in Nat /\ q0 * d \in Nat
    BY <1>2, <1>3, MulNonNeg DEF q0, r0
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF q0, r0

LEMMA MulStrictStep ==
  ASSUME NEW a \in Nat, NEW b \in Nat, NEW d \in Nat, d >= 1, a > b
  PROVE  a * d >= b * d + d
  <1>1. a - b - 1 \in Nat
    OBVIOUS
  <1>2. (a - b - 1) * d >= 0
    BY <1>1
  <1>3. a * d = b * d + d + (a - b - 1) * d
    OBVIOUS
  <1> QED
    BY <1>2, <1>3

LEMMA DivModUnique ==
  ASSUME NEW x \in Nat, NEW d \in Nat, d >= 1,
         NEW q \in Nat, NEW r \in 0 .. (d - 1),
         x = q * d + r
  PROVE  x \div d = q /\ x % d = r
  <1> DEFINE q0 == x \div d
             r0 == x % d
  <1>1. q0 \in Nat /\ r0 \in 0 .. (d - 1) /\ r0 \in Nat /\ q0 * d \in Nat /\ x = q0 * d + r0
    BY DivModDef
  <1> HIDE DEF q0, r0
  <1>2. q0 = q
    <2>1. CASE q0 > q
      <3>1. q0 * d >= q * d + d
        BY <1>1, <2>1, MulStrictStep
      <3> QED
        BY <1>1, <3>1
    <2>2. CASE q > q0
      <3>1. q * d >= q0 * d + d
        BY <1>1, <2>2, MulStrictStep
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <1>1, <2>1, <2>2
  <1>3. q * d \in Nat /\ r \in Nat /\ q * d + r0 = q * d + r
    BY <1>1, <1>2, MulNonNeg
  <1>4. r0 = r
    BY ONLY <1>1, <1>3
  <1> QED
    BY <1>2, <1>4 DEF q0, r0

LEMMA DivMono ==
  ASSUME NEW x \in Nat, NEW y \in Nat, NEW d \in Nat, d >= 1, x <= y
  PROVE  x \div d <= y \div d
  <1> DEFINE q1 == x \div d
             r1 == x % d
             q2 == y \div d
             r2 == y % d
  <1>1. q1 \in Nat /\ r1 \in 0 .. (d - 1) /\ q1 * d \in Nat /\ x = q1 * d + r1
    BY DivModDef
  <1>2. q2 \in Nat /\ r2 \in 0 .. (d - 1) /\ q2 * d \in Nat /\ y = q2 * d + r2
    BY DivModDef
  <1> HIDE DEF q1, r1, q2, r2
  <1>3. q1 <= q2
    <2> SUFFICES ASSUME q1 > q2 PROVE FALSE
      BY <1>1, <1>2
    <2>1. q1 * d >= q2 * d + d
      BY <1>1, <1>2, MulStrictStep
    <2> QED
      BY <1>1, <1>2, <2>1
  <1> QED
    BY <1>3 DEF q1, q2

LEMMA MulLe ==
  ASSUME NEW a \in Nat, NEW b \in Nat, a <= b, NEW d \in Nat
  PROVE  a * d <= b * d /\ a * d \in Nat /\ b * d \in Nat
  <1>1. b - a \in Nat /\ (b - a) * d \in Nat /\ b * d = a * d + (b - a) * d
    OBVIOUS
  <1> QED
    BY <1>1

LEMMA FiniteMaxProp ==
  ASSUME NEW S \in SUBSET Nat, IsFiniteSet(S), S # {}
  PROVE  Max(S) \in S /\ \A y \in S : y <= Max(S)
  <1> DEFINE P(T) == (T # {}) => \E m \in T : \A y \in T : y <= m
  <1>1. P({})
    OBVIOUS
  <1>2. ASSUME NEW T \in SUBSET S, IsFiniteSet(T), P(T), NEW x \in S \ T
        PROVE  P(T \cup {x})
    <2>1. x \in Nat
      OBVIOUS
    <2>2. CASE T = {}
      BY <2>1, <2>2
    <2>3. CASE T # {}
      <3>1. PICK m \in T : \A y \in T : y <= m
        BY <1>2, <2>3
      <3>2. m \in Nat
        BY <3>1
      <3>3. CASE x <= m
        BY <2>1, <3>1, <3>2, <3>3
      <3>4. CASE ~(x <= m)
        BY <2>1, <3>1, <3>2, <3>4
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <2>2, <2>3
  <1> HIDE DEF P
  <1>3. P(S)
    BY <1>1, <1>2, FS_Induction, IsaM("blast")
  <1>4. \E m \in S : \A y \in S : y <= m
    BY <1>3 DEF P
  <1> QED
    BY <1>4 DEF Max

LEMMA FiniteMinProp ==
  ASSUME NEW S \in SUBSET Nat, IsFiniteSet(S), S # {}
  PROVE  Least(S) \in S /\ \A y \in S : Least(S) <= y
  <1> DEFINE P(T) == (T # {}) => \E m \in T : \A y \in T : m <= y
  <1>1. P({})
    OBVIOUS
  <1>2. ASSUME NEW T \in SUBSET S, IsFiniteSet(T), P(T), NEW x \in S \ T
        PROVE  P(T \cup {x})
    <2>1. x \in Nat
      OBVIOUS
    <2>2. CASE T = {}
      BY <2>1, <2>2
    <2>3. CASE T # {}
      <3>1. PICK m \in T : \A y \in T : m <= y
        BY <1>2, <2>3
      <3>2. m \in Nat
        BY <3>1
      <3>3. CASE m <= x
        BY <2>1, <3>1, <3>2, <3>3
      <3>4. CASE ~(m <= x)
        BY <2>1, <3>1, <3>2, <3>4
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <2>2, <2>3
  <1> HIDE DEF P
  <1>3. P(S)
    BY <1>1, <1>2, FS_Induction, IsaM("blast")
  <1>4. \E m \in S : \A y \in S : m <= y
    BY <1>3 DEF P
  <1> QED
    BY <1>4 DEF Least

(* The largest `ahead` a context declares bounds the positions past        *)
(* MaxLen a step's drafter chain writes.                                   *)
LEMMA MaxAheadProps ==
  /\ MaxAhead \in Nat
  /\ \A c \in Contexts : Ahead[c] \in Nat /\ Ahead[c] <= MaxAhead
  <1> DEFINE S == {0} \cup {Ahead[c] : c \in Contexts}
  <1>1. S \in SUBSET Nat /\ S # {}
    BY Assumptions DEF Sizes
  <1>2. IsFiniteSet(S)
    <2>1. IsFiniteSet({Ahead[c] : c \in Contexts})
      BY Assumptions, FS_Image DEF Sizes
    <2>2. IsFiniteSet({0})
      BY FS_Singleton
    <2> QED
      BY <2>1, <2>2, FS_Union
  <1>3. Max(S) \in S /\ \A y \in S : y <= Max(S)
    BY <1>1, <1>2, FiniteMaxProp
  <1>4. MaxAhead = Max(S)
    BY DEF MaxAhead
  <1> QED
    BY <1>1, <1>3, <1>4, Assumptions DEF Sizes

LEMMA BlockSlotProps ==
  ASSUME NEW i \in Nat, i >= 1, i <= MaxLen + MaxAhead
  PROVE  /\ BlockOf(i) \in Indices
         /\ SlotOf(i) \in Slots
         /\ (BlockOf(i) - 1) * B + SlotOf(i) = i
         /\ (BlockOf(i) - 1) * B < i
         /\ i <= BlockOf(i) * B
  <1> DEFINE X == MaxLen + MaxAhead
  <1>1. B \in Nat /\ B >= 1 /\ X \in Nat /\ X >= 1
    BY Assumptions, MaxAheadProps DEF Sizes
  <1>2. i - 1 \in Nat /\ X - 1 \in Nat /\ i - 1 <= X - 1
    BY <1>1
  <1>3. (i - 1) \div B \in Nat /\ (i - 1) % B \in 0 .. (B - 1) /\ (i - 1) % B \in Nat
        /\ ((i - 1) \div B) * B \in Nat
        /\ ((i - 1) \div B) * B + ((i - 1) % B) = i - 1
    BY <1>1, <1>2, DivModDef
  <1>4. ((i - 1) \div B) <= (X - 1) \div B
    BY <1>1, <1>2, DivMono
  <1>5. (X + B - 1) \div B = ((X - 1) \div B) + 1
    <2> DEFINE q == (X - 1) \div B
               r == (X - 1) % B
    <2>1. q \in Nat /\ r \in 0 .. (B - 1) /\ r \in Nat /\ q * B \in Nat /\ X - 1 = q * B + r
      BY <1>1, <1>2, DivModDef
    <2> HIDE DEF q, r
    <2>2. (q + 1) * B = q * B + B /\ (q + 1) * B \in Nat
      BY <1>1, <2>1, MulStep1
    <2>3. X + B - 1 \in Nat /\ q + 1 \in Nat /\ X + B - 1 = (q + 1) * B + r
      BY <1>1, <2>1, <2>2
    <2>4. (X + B - 1) \div B = q + 1
      BY <1>1, <2>1, <2>3, DivModUnique
    <2> QED
      BY <2>4 DEF q
  <1>6. BlockOf(i) \in Indices
    <2>1. Indices = 1 .. ((X + B - 1) \div B)
      BY DEF Indices
    <2> QED
      BY <1>1, <1>3, <1>4, <1>5, <2>1 DEF BlockOf
  <1>7. SlotOf(i) \in Slots /\ SlotOf(i) \in Nat /\ 1 <= SlotOf(i) /\ SlotOf(i) <= B
    BY <1>1, <1>3 DEF SlotOf, Slots
  <1>8. (BlockOf(i) - 1) * B + SlotOf(i) = i
    <2> DEFINE q == (i - 1) \div B
               r == (i - 1) % B
    <2>1. q \in Nat /\ r \in Nat /\ q * B \in Nat /\ q * B + r = i - 1
      BY ONLY <1>3
    <2>2. BlockOf(i) = q + 1 /\ SlotOf(i) = r + 1
      BY ONLY DEF BlockOf, SlotOf
    <2> HIDE DEF q, r
    <2> QED
      BY ONLY <1>1, <2>1, <2>2
  <1>9. (BlockOf(i) - 1) * B < i /\ i <= BlockOf(i) * B
    <2>1. BlockOf(i) \in Nat /\ BlockOf(i) >= 1
      BY <1>6 DEF Indices
    <2>2. (BlockOf(i) - 1) * B \in Nat /\ BlockOf(i) * B \in Nat
          /\ BlockOf(i) * B = (BlockOf(i) - 1) * B + B
      BY <1>1, <2>1, MulSub1
    <2> QED
      BY <1>1, <1>7, <1>8, <2>2
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9
LEMMA BlockSlotUnique ==
  ASSUME NEW k \in Indices, NEW j \in Slots
  PROVE  LET i == (k - 1) * B + j IN
         /\ i \in Nat /\ i >= 1
         /\ BlockOf(i) = k
         /\ SlotOf(i) = j
  <1>1. B \in Nat /\ B >= 1 /\ k \in Nat /\ k >= 1 /\ j \in Nat /\ j >= 1 /\ j <= B
    BY Assumptions DEF Sizes, Indices, Slots
  <1> DEFINE i == (k - 1) * B + j
  <1>2. k - 1 \in Nat /\ (k - 1) * B \in Nat /\ j - 1 \in 0 .. (B - 1)
    BY <1>1, MulSub1
  <1>3. i \in Nat /\ i >= 1 /\ i - 1 \in Nat /\ i - 1 = (k - 1) * B + (j - 1)
    BY <1>1, <1>2
  <1>4. (i - 1) \div B = k - 1 /\ (i - 1) % B = j - 1
    BY <1>1, <1>2, <1>3, DivModUnique
  <1> QED
    BY <1>1, <1>3, <1>4 DEF BlockOf, SlotOf

LEMMA StepIndicesMem ==
  ASSUME NEW base \in Nat, NEW top \in Nat, top <= MaxLen + MaxAhead,
         NEW i \in (base + 1) .. top
  PROVE  BlockOf(i) \in StepIndices(base, top)
  <1>1. B \in Nat /\ B >= 1 /\ MaxLen \in Nat /\ MaxLen >= 1 /\ MaxAhead \in Nat
    BY Assumptions, MaxAheadProps DEF Sizes
  <1>2. i \in Nat /\ i >= 1 /\ i <= MaxLen + MaxAhead /\ base < i /\ i <= top
    BY <1>1
  <1>3. BlockOf(i) \in Indices /\ (BlockOf(i) - 1) * B < i /\ i <= BlockOf(i) * B
    BY <1>2, BlockSlotProps
  <1>4. BlockOf(i) \in Nat /\ BlockOf(i) >= 1
    BY <1>3 DEF Indices
  <1>5. (BlockOf(i) - 1) * B \in Nat /\ BlockOf(i) * B \in Nat
    BY <1>1, <1>4, MulSub1
  <1>6. (BlockOf(i) - 1) * B < top /\ BlockOf(i) * B > base
    BY <1>1, <1>2, <1>3, <1>5
  <1> QED
    BY <1>3, <1>6 DEF StepIndices

LEMMA IndexPosInStep ==
  ASSUME NEW base \in Nat, NEW top \in Nat,
         NEW k \in Indices, NEW j \in Slots,
         (k - 1) * B + j > base, (k - 1) * B + j <= top
  PROVE  k \in StepIndices(base, top)
  <1>1. B \in Nat /\ B >= 1 /\ base \in Nat /\ top \in Nat
        /\ k \in Nat /\ k >= 1 /\ j \in Nat /\ 1 <= j /\ j <= B
    BY Assumptions DEF Sizes, Indices, Slots
  <1>2. (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B
    BY <1>1, MulSub1
  <1>3. (k - 1) * B < (k - 1) * B + j /\ (k - 1) * B + j <= k * B
    BY <1>1, <1>2
  <1>4. (k - 1) * B < top /\ k * B > base
    BY <1>1, <1>2, <1>3
  <1> QED
    BY <1>4 DEF StepIndices

LEMMA StepIndicesMono ==
  ASSUME NEW a1 \in Nat, NEW a2 \in Nat, NEW b1 \in Nat, NEW b2 \in Nat,
         a1 <= a2, b2 <= b1
  PROVE  StepIndices(a2, b2) \subseteq StepIndices(a1, b1)
  <1> SUFFICES ASSUME NEW k \in StepIndices(a2, b2) PROVE k \in StepIndices(a1, b1)
    OBVIOUS
  <1>1. k \in Indices /\ (k - 1) * B < b2 /\ k * B > a2
    BY DEF StepIndices
  <1>2. B \in Nat /\ B >= 1 /\ k \in Nat /\ k >= 1
    BY <1>1, Assumptions DEF Sizes, Indices
  <1>3. (k - 1) * B \in Nat /\ k * B \in Nat
    BY <1>2, MulSub1
  <1> QED
    BY <1>1, <1>3 DEF StepIndices

(* A block boundary d: no block straddles it, and every position through   *)
(* it lies in a block that ends by d.                                      *)
LEMMA StepIndicesBoundary ==
  ASSUME NEW d \in Nat, d % B = 0
  PROVE  StepIndices(d, d) = {}
  <1>1. B \in Nat /\ B >= 1
    BY Assumptions DEF Sizes
  <1> DEFINE q == d \div B
  <1>2. q \in Nat /\ q * B \in Nat /\ q * B = d
    BY <1>1, DivModDef
  <1> HIDE DEF q
  <1> SUFFICES ASSUME NEW k \in StepIndices(d, d) PROVE FALSE
    OBVIOUS
  <1>3. k \in Nat /\ k >= 1 /\ k - 1 \in Nat /\ (k - 1) * B < d /\ k * B > d
    BY DEF StepIndices, Indices
  <1>4. CASE k <= q
    <2>1. k * B <= q * B
      BY <1>1, <1>2, <1>3, <1>4, MulLe
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1
  <1>5. CASE k > q
    <2>1. q <= k - 1
      BY <1>2, <1>3, <1>5
    <2>2. q * B <= (k - 1) * B
      BY <1>1, <1>2, <1>3, <2>1, MulLe
    <2> QED
      BY <1>1, <1>2, <1>3, <2>2
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA BlockOfBoundary ==
  ASSUME NEW d \in Nat, d % B = 0, NEW i \in 1 .. d
  PROVE  BlockOf(i) * B <= d
  <1>1. B \in Nat /\ B >= 1 /\ i \in Nat /\ i >= 1
    BY Assumptions DEF Sizes
  <1> DEFINE q == d \div B
             k == BlockOf(i)
  <1>2. q \in Nat /\ q * B \in Nat /\ q * B = d
    BY <1>1, DivModDef
  <1>3. k \in Nat /\ k >= 1 /\ k - 1 \in Nat /\ (k - 1) * B < i
    <2>1. (i - 1) \div B \in Nat /\ ((i - 1) \div B) * B \in Nat
          /\ ((i - 1) \div B) * B + ((i - 1) % B) = i - 1 /\ (i - 1) % B \in Nat
      BY <1>1, DivModDef
    <2>2. k - 1 = (i - 1) \div B
      BY <2>1 DEF BlockOf
    <2> QED
      BY <2>1, <2>2 DEF BlockOf
  <1> HIDE DEF q, k
  <1>4. k <= q
    <2> SUFFICES ASSUME k > q PROVE FALSE
      BY <1>2, <1>3
    <2>1. q <= k - 1
      BY <1>2, <1>3
    <2>2. q * B <= (k - 1) * B
      BY <1>1, <1>2, <1>3, <2>1, MulLe
    <2> QED
      BY <1>1, <1>2, <1>3, <2>2
  <1>5. k * B <= q * B
    BY <1>1, <1>2, <1>3, <1>4, MulLe
  <1> QED
    BY <1>2, <1>5 DEF k
-----------------------------------------------------------------------------
(* Sequence, Prefix, and SubSeq lemmas.                                    *)

LEMMA PrefixProps ==
  ASSUME NEW s \in Seq(Vocab), NEW m \in Nat, m <= Len(s)
  PROVE  /\ Prefix(s, m) \in Seq(Vocab)
         /\ Len(Prefix(s, m)) = m
         /\ \A i \in 1 .. m : Prefix(s, m)[i] = s[i]
  BY SubSeqProperties DEF Prefix

LEMMA PrefixOfPrefix ==
  ASSUME NEW s \in Seq(Vocab), NEW m \in Nat, NEW k \in Nat, k <= m, m <= Len(s)
  PROVE  Prefix(Prefix(s, m), k) = Prefix(s, k)
  <1>1. Prefix(s, m) \in Seq(Vocab) /\ Len(Prefix(s, m)) = m
        /\ \A i \in 1 .. m : Prefix(s, m)[i] = s[i]
    BY PrefixProps
  <1>2. Prefix(Prefix(s, m), k) \in Seq(Vocab) /\ Len(Prefix(Prefix(s, m), k)) = k
        /\ \A i \in 1 .. k : Prefix(Prefix(s, m), k)[i] = Prefix(s, m)[i]
    BY <1>1, PrefixProps
  <1>3. Prefix(s, k) \in Seq(Vocab) /\ Len(Prefix(s, k)) = k
        /\ \A i \in 1 .. k : Prefix(s, k)[i] = s[i]
    BY PrefixProps
  <1>4. \A i \in 1 .. k : Prefix(Prefix(s, m), k)[i] = Prefix(s, k)[i]
    BY <1>1, <1>2, <1>3
  <1> QED
    BY <1>2, <1>3, <1>4, SeqEqual

LEMMA PrefixAgree ==
  ASSUME NEW s1 \in Seq(Vocab), NEW s2 \in Seq(Vocab),
         NEW m \in Nat, m <= Len(s1), m <= Len(s2),
         Prefix(s1, m) = Prefix(s2, m),
         NEW k \in Nat, k <= m
  PROVE  /\ Prefix(s1, k) = Prefix(s2, k)
         /\ \A i \in 1 .. m : s1[i] = s2[i]
  <1>1. \A i \in 1 .. m : s1[i] = s2[i]
    <2>1. \A i \in 1 .. m : Prefix(s1, m)[i] = s1[i] /\ Prefix(s2, m)[i] = s2[i]
      BY PrefixProps
    <2> QED
      BY <2>1
  <1>2. Prefix(s1, k) = Prefix(s2, k)
    BY PrefixOfPrefix
  <1> QED
    BY <1>1, <1>2

LEMMA PrefixConcat ==
  ASSUME NEW s1 \in Seq(Vocab), NEW s2 \in Seq(Vocab)
  PROVE  /\ s1 \o s2 \in Seq(Vocab)
         /\ Len(s1 \o s2) = Len(s1) + Len(s2)
         /\ Prefix(s1 \o s2, Len(s1)) = s1
  <1>1. s1 \o s2 \in Seq(Vocab) /\ Len(s1 \o s2) = Len(s1) + Len(s2)
    BY ConcatProperties
  <1>2. Prefix(s1 \o s2, Len(s1)) \in Seq(Vocab) /\ Len(Prefix(s1 \o s2, Len(s1))) = Len(s1)
        /\ \A i \in 1 .. Len(s1) : Prefix(s1 \o s2, Len(s1))[i] = (s1 \o s2)[i]
    BY <1>1, PrefixProps
  <1>3. \A i \in 1 .. Len(s1) : (s1 \o s2)[i] = s1[i]
    BY ConcatProperties
  <1> QED
    BY <1>1, <1>2, <1>3, SeqEqual

LEMMA PrefixFull ==
  ASSUME NEW s \in Seq(Vocab)
  PROVE  Prefix(s, Len(s)) = s
  <1>1. Len(s) \in Nat
    BY LenProperties
  <1>2. Prefix(s, Len(s)) \in Seq(Vocab) /\ Len(Prefix(s, Len(s))) = Len(s)
        /\ \A i \in 1 .. Len(s) : Prefix(s, Len(s))[i] = s[i]
    BY <1>1, PrefixProps
  <1> QED
    BY <1>2, SeqEqual

LEMMA SubSeqBlockProps ==
  ASSUME NEW s \in Seq(Vocab), NEW k \in Nat, k >= 1, k * B <= Len(s)
  PROVE  /\ SubSeq(s, (k - 1) * B + 1, k * B) \in Seq(Vocab)
         /\ Len(SubSeq(s, (k - 1) * B + 1, k * B)) = B
         /\ \A j \in Slots : SubSeq(s, (k - 1) * B + 1, k * B)[j] = s[(k - 1) * B + j]
  <1>1. B \in Nat /\ B >= 1 /\ k \in Nat /\ k >= 1 /\ k - 1 \in Nat
    BY Assumptions DEF Sizes, Indices
  <1>2. (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B
    BY <1>1, MulSub1
  <1>3. (k - 1) * B + 1 \in 1 .. Len(s) /\ k * B \in 1 .. Len(s)
        /\ (k - 1) * B + 1 <= k * B
    BY <1>1, <1>2
  <1>4. k * B - ((k - 1) * B + 1) + 1 = B
    BY <1>1, <1>2
  <1> QED
    BY <1>1, <1>3, <1>4, SubSeqProperties DEF Slots

LEMMA SubSeqPrefixProps ==
  ASSUME NEW S, NEW s \in Seq(S), NEW k \in 0 .. Len(s)
  PROVE  /\ SubSeq(s, 1, k) \in Seq(S)
         /\ Len(SubSeq(s, 1, k)) = k
         /\ \A i \in 1 .. k : SubSeq(s, 1, k)[i] = s[i]
  <1>1. Len(s) \in Nat /\ k \in Nat
    BY LenProperties
  <1>2. \A i \in 1 .. k : s[i] \in S
    BY <1>1, ElementOfSeq
  <1>3. CASE k = 0
    <2>1. SubSeq(s, 1, 0) = <<>>
      BY SubSeqEmpty
    <2> QED
      BY <1>3, <2>1, EmptySeq
  <1>4. CASE k > 0
    BY <1>1, <1>2, <1>4, SubSeqProperties
  <1> QED
    BY <1>1, <1>3, <1>4

LEMMA SubSeqFull ==
  ASSUME NEW S, NEW s \in Seq(S)
  PROVE  SubSeq(s, 1, Len(s)) = s
  <1>1. Len(s) \in Nat
    BY LenProperties
  <1>2. SubSeq(s, 1, Len(s)) \in Seq(S) /\ Len(SubSeq(s, 1, Len(s))) = Len(s)
        /\ \A i \in 1 .. Len(s) : SubSeq(s, 1, Len(s))[i] = s[i]
    BY <1>1, SubSeqPrefixProps
  <1> QED
    BY <1>2, SeqEqual

LEMMA SubSeqAppendPrefix ==
  ASSUME NEW S, NEW s \in Seq(S), NEW e \in S, NEW k \in 0 .. Len(s)
  PROVE  SubSeq(Append(s, e), 1, k) = SubSeq(s, 1, k)
  <1>1. Len(s) \in Nat /\ Append(s, e) \in Seq(S) /\ Len(Append(s, e)) = Len(s) + 1
        /\ \A i \in 1 .. Len(s) : Append(s, e)[i] = s[i]
    BY LenProperties, AppendProperties
  <1>2. SubSeq(Append(s, e), 1, k) \in Seq(S) /\ Len(SubSeq(Append(s, e), 1, k)) = k
        /\ \A i \in 1 .. k : SubSeq(Append(s, e), 1, k)[i] = Append(s, e)[i]
    BY <1>1, SubSeqPrefixProps
  <1>3. SubSeq(s, 1, k) \in Seq(S) /\ Len(SubSeq(s, 1, k)) = k
        /\ \A i \in 1 .. k : SubSeq(s, 1, k)[i] = s[i]
    BY <1>1, SubSeqPrefixProps
  <1>4. \A i \in 1 .. k : SubSeq(Append(s, e), 1, k)[i] = SubSeq(s, 1, k)[i]
    BY <1>1, <1>2, <1>3
  <1> QED
    BY <1>2, <1>3, <1>4, SeqEqual

LEMMA SubSeqStep ==
  ASSUME NEW S, NEW s \in Seq(S), NEW k \in 1 .. Len(s)
  PROVE  SubSeq(s, 1, k) = Append(SubSeq(s, 1, k - 1), s[k])
  <1>1. Len(s) \in Nat /\ k \in Nat /\ k - 1 \in 0 .. Len(s) /\ s[k] \in S
    BY LenProperties, ElementOfSeq
  <1>2. SubSeq(s, 1, k) \in Seq(S) /\ Len(SubSeq(s, 1, k)) = k
        /\ \A i \in 1 .. k : SubSeq(s, 1, k)[i] = s[i]
    BY <1>1, SubSeqPrefixProps
  <1>3. SubSeq(s, 1, k - 1) \in Seq(S) /\ Len(SubSeq(s, 1, k - 1)) = k - 1
        /\ \A i \in 1 .. (k - 1) : SubSeq(s, 1, k - 1)[i] = s[i]
    BY <1>1, SubSeqPrefixProps
  <1>4. Append(SubSeq(s, 1, k - 1), s[k]) \in Seq(S)
        /\ Len(Append(SubSeq(s, 1, k - 1), s[k])) = k
        /\ (\A i \in 1 .. (k - 1) : Append(SubSeq(s, 1, k - 1), s[k])[i] = SubSeq(s, 1, k - 1)[i])
        /\ Append(SubSeq(s, 1, k - 1), s[k])[k] = s[k]
    BY <1>1, <1>3, AppendProperties
  <1>5. \A i \in 1 .. k : SubSeq(s, 1, k)[i] = Append(SubSeq(s, 1, k - 1), s[k])[i]
    BY <1>1, <1>2, <1>3, <1>4
  <1> QED
    BY <1>2, <1>4, <1>5, SeqEqual

LEMMA SubSeqTail ==
  ASSUME NEW S, NEW s \in Seq(S), s # <<>>, NEW k \in 0 .. Len(Tail(s))
  PROVE  SubSeq(s, 1, k + 1) = <<Head(s)>> \o SubSeq(Tail(s), 1, k)
  <1>1. Len(s) \in Nat /\ Len(s) >= 1 /\ Head(s) \in S /\ Head(s) = s[1]
        /\ Tail(s) \in Seq(S) /\ Len(Tail(s)) = Len(s) - 1
        /\ \A i \in 1 .. Len(Tail(s)) : Tail(s)[i] = s[i + 1]
    BY LenProperties, HeadTailProperties, EmptySeq
  <1>2. <<Head(s)>> \in Seq(S) /\ Len(<<Head(s)>>) = 1 /\ <<Head(s)>>[1] = s[1]
    <2>1. <<Head(s)>> = Append(<<>>, Head(s))
      BY EmptySeq, AppendProperties
    <2> QED
      BY <1>1, <2>1, EmptySeq, AppendProperties
  <1>3. SubSeq(Tail(s), 1, k) \in Seq(S) /\ Len(SubSeq(Tail(s), 1, k)) = k
        /\ \A i \in 1 .. k : SubSeq(Tail(s), 1, k)[i] = s[i + 1]
    BY <1>1, SubSeqPrefixProps
  <1>4. SubSeq(s, 1, k + 1) \in Seq(S) /\ Len(SubSeq(s, 1, k + 1)) = k + 1
        /\ \A i \in 1 .. (k + 1) : SubSeq(s, 1, k + 1)[i] = s[i]
    BY <1>1, SubSeqPrefixProps
  <1>5. (<<Head(s)>> \o SubSeq(Tail(s), 1, k)) \in Seq(S)
        /\ Len(<<Head(s)>> \o SubSeq(Tail(s), 1, k)) = k + 1
        /\ \A i \in 1 .. (k + 1) :
             (<<Head(s)>> \o SubSeq(Tail(s), 1, k))[i] =
               IF i <= 1 THEN <<Head(s)>>[i] ELSE SubSeq(Tail(s), 1, k)[i - 1]
    BY <1>1, <1>2, <1>3, ConcatProperties
  <1>6. \A i \in 1 .. (k + 1) : SubSeq(s, 1, k + 1)[i] = (<<Head(s)>> \o SubSeq(Tail(s), 1, k))[i]
    <2> SUFFICES ASSUME NEW i \in 1 .. (k + 1)
                 PROVE  SubSeq(s, 1, k + 1)[i] = (<<Head(s)>> \o SubSeq(Tail(s), 1, k))[i]
      OBVIOUS
    <2>1. CASE i = 1
      BY <1>1, <1>2, <1>4, <1>5, <2>1
    <2>2. CASE i > 1
      <3>1. i - 1 \in 1 .. k /\ (i - 1) + 1 = i
        BY <1>1, <2>2
      <3> QED
        BY <1>3, <1>4, <1>5, <2>2, <3>1
    <2> QED
      BY <1>1, <2>1, <2>2
  <1> QED
    BY <1>4, <1>5, <1>6, SeqEqual

-----------------------------------------------------------------------------
(* SumBounds and Upper lemmas.                                             *)

LEMMA SumBoundsEmpty == SumBounds(<<>>) = 0
  <1> DEFINE Def(v, i) == v + <<>>[i].bound
             f == CHOOSE g : g = [i \in 0 .. 0 |-> IF i = 0 THEN 0 ELSE Def(g[i - 1], i)]
  <1>1. Len(<<>>) = 0
    BY EmptySeq
  <1>2. NI!FiniteNatInductiveDefHypothesis(f, 0, Def, 0, 0)
    BY DEF NI!FiniteNatInductiveDefHypothesis
  <1>3. NI!FiniteNatInductiveDefConclusion(f, 0, Def, 0, 0)
    <2>1. HIDE DEF Def, f
    <2> QED BY ONLY <1>2, NI!FiniteNatInductiveDef
  <1>4. SumBounds(<<>>) = f[0]
    BY <1>1 DEF SumBounds, Def
  <1> HIDE DEF Def, f
  <1>5. f[0] = 0
    <2>1. f = [i \in 0 .. 0 |-> IF i = 0 THEN 0 ELSE Def(f[i - 1], i)]
      BY ONLY <1>3 DEF NI!FiniteNatInductiveDefConclusion
    <2>2. 0 \in 0 .. 0
      OBVIOUS
    <2> QED
      BY ONLY <2>1, <2>2
  <1> QED
    BY ONLY <1>4, <1>5

LEMMA SumBoundsNat ==
  ASSUME NEW s \in Seq(StepRec)
  PROVE  SumBounds(s) \in Nat
  <1>1. Len(s) \in Nat
    BY LenProperties
  <1> DEFINE Def(v, i) == v + s[i].bound
             f == CHOOSE g : g = [i \in 0 .. Len(s) |-> IF i = 0 THEN 0 ELSE Def(g[i - 1], i)]
  <1>2. NI!FiniteNatInductiveDefHypothesis(f, 0, Def, 0, Len(s))
    BY DEF NI!FiniteNatInductiveDefHypothesis
  <1>3. NI!FiniteNatInductiveDefConclusion(f, 0, Def, 0, Len(s))
    <2>1. HIDE DEF Def, f
    <2> QED BY ONLY <1>1, <1>2, NI!FiniteNatInductiveDef
  <1>4. \A v \in Nat, i \in 1 .. Len(s) : Def(v, i) \in Nat
    <2> SUFFICES ASSUME NEW v \in Nat, NEW i \in 1 .. Len(s) PROVE v + s[i].bound \in Nat
      OBVIOUS
    <2>1. s[i] \in StepRec
      BY ElementOfSeq
    <2>2. s[i].bound \in Nat
      BY <2>1, Assumptions DEF StepRec, Sizes
    <2> QED
      BY <2>2
  <1>5. SumBounds(s) = f[Len(s)]
    BY DEF SumBounds, Def
  <1> HIDE DEF Def, f
  <1>6. f = [i \in 0 .. Len(s) |-> IF i = 0 THEN 0 ELSE Def(f[i - 1], i)]
    BY ONLY <1>3 DEF NI!FiniteNatInductiveDefConclusion
  <1> DEFINE P(k) == k <= Len(s) => f[k] \in Nat
  <1>7. P(0)
    <2>1. 0 \in 0 .. Len(s)
      BY <1>1
    <2>2. f[0] = 0
      BY ONLY <1>6, <2>1
    <2> QED
      BY <2>2
  <1>8. \A k \in Nat : P(k) => P(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, P(k), k + 1 <= Len(s)
                 PROVE  f[k + 1] \in Nat
      OBVIOUS
    <2>1. k <= Len(s) /\ k + 1 \in 0 .. Len(s) /\ k + 1 # 0 /\ k + 1 \in 1 .. Len(s) /\ (k + 1) - 1 = k
      BY <1>1
    <2>2. f[k] \in Nat
      BY <2>1
    <2>3. f[k + 1] = Def(f[k], k + 1)
      BY ONLY <1>6, <2>1
    <2> QED
      BY ONLY <1>4, <2>1, <2>2, <2>3
  <1>9. HIDE DEF P
  <1>10. \A k \in Nat : P(k)
    BY ONLY <1>7, <1>8, NI!NatInduction
  <1> QED
    BY <1>1, <1>5, <1>10 DEF P

LEMMA SumBoundsExt ==
  ASSUME NEW s1 \in Seq(StepRec), NEW s2 \in Seq(StepRec),
         Len(s1) = Len(s2),
         \A i \in 1 .. Len(s1) : s1[i].bound = s2[i].bound
  PROVE  SumBounds(s1) = SumBounds(s2)
  <1> DEFINE n0 == Len(s1)
             Def1(v, i) == v + s1[i].bound
             Def2(v, i) == v + s2[i].bound
             f1 == CHOOSE g : g = [i \in 0 .. n0 |-> IF i = 0 THEN 0 ELSE Def1(g[i - 1], i)]
             f2 == CHOOSE g : g = [i \in 0 .. n0 |-> IF i = 0 THEN 0 ELSE Def2(g[i - 1], i)]
  <1>1. n0 \in Nat
    BY LenProperties
  <1>2. NI!FiniteNatInductiveDefConclusion(f1, 0, Def1, 0, n0)
    <2>1. NI!FiniteNatInductiveDefHypothesis(f1, 0, Def1, 0, n0)
      BY DEF NI!FiniteNatInductiveDefHypothesis
    <2>2. HIDE DEF Def1, f1
    <2> QED BY ONLY <1>1, <2>1, NI!FiniteNatInductiveDef
  <1>3. NI!FiniteNatInductiveDefConclusion(f2, 0, Def2, 0, n0)
    <2>1. NI!FiniteNatInductiveDefHypothesis(f2, 0, Def2, 0, n0)
      BY DEF NI!FiniteNatInductiveDefHypothesis
    <2>2. HIDE DEF Def2, f2
    <2> QED BY ONLY <1>1, <2>1, NI!FiniteNatInductiveDef
  <1>4. NI!FiniteNatInductiveDefConclusion(f2, 0, Def1, 0, n0)
    <2>1. f2 = [i \in 0 .. n0 |-> IF i = 0 THEN 0 ELSE f2[i - 1] + s2[i].bound]
      BY ONLY <1>3 DEF NI!FiniteNatInductiveDefConclusion, Def2
    <2>2. \A i \in 0 .. n0 :
            (IF i = 0 THEN 0 ELSE f2[i - 1] + s2[i].bound)
            = (IF i = 0 THEN 0 ELSE f2[i - 1] + s1[i].bound)
      <3> HIDE DEF f1, f2
      <3> TAKE i \in 0 .. n0
      <3>1. CASE i = 0
        BY <3>1
      <3>2. CASE i # 0
        <4>1. i \in 1 .. Len(s1)
          BY <1>1, <3>2
        <4>2. s2[i].bound = s1[i].bound
          BY <4>1
        <4> QED
          BY <3>2, <4>2
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2 DEF NI!FiniteNatInductiveDefConclusion, Def1
  <1>5. SumBounds(s1) = f1[n0] /\ SumBounds(s2) = f2[n0]
    BY DEF SumBounds, Def1, Def2
  <1> HIDE DEF Def1, Def2, f1, f2
  <1>6. f1 = f2
    BY ONLY <1>1, <1>2, <1>4, NI!FiniteNatInductiveUnique
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA SumBoundsAppend ==
  ASSUME NEW s \in Seq(StepRec), NEW e \in StepRec
  PROVE  SumBounds(Append(s, e)) = SumBounds(s) + e.bound
  <1> DEFINE s2 == Append(s, e)
             n0 == Len(s)
             Def1(v, i) == v + s[i].bound
             Def2(v, i) == v + s2[i].bound
             f1 == CHOOSE g : g = [i \in 0 .. n0 |-> IF i = 0 THEN 0 ELSE Def1(g[i - 1], i)]
             f2 == CHOOSE g : g = [i \in 0 .. (n0 + 1) |-> IF i = 0 THEN 0 ELSE Def2(g[i - 1], i)]
  <1>1. n0 \in Nat /\ s2 \in Seq(StepRec) /\ Len(s2) = n0 + 1
        /\ (\A i \in 1 .. n0 : s2[i] = s[i]) /\ s2[n0 + 1] = e
    BY LenProperties, AppendProperties
  <1>2. NI!FiniteNatInductiveDefConclusion(f1, 0, Def1, 0, n0)
    <2>1. NI!FiniteNatInductiveDefHypothesis(f1, 0, Def1, 0, n0)
      BY DEF NI!FiniteNatInductiveDefHypothesis
    <2>2. HIDE DEF Def1, f1
    <2> QED BY ONLY <1>1, <2>1, NI!FiniteNatInductiveDef
  <1>3. NI!FiniteNatInductiveDefConclusion(f2, 0, Def2, 0, n0 + 1)
    <2>1. NI!FiniteNatInductiveDefHypothesis(f2, 0, Def2, 0, n0 + 1)
      BY DEF NI!FiniteNatInductiveDefHypothesis
    <2>2. HIDE DEF Def2, f2
    <2> QED BY ONLY <1>1, <2>1, NI!FiniteNatInductiveDef
  <1> DEFINE g2 == [i \in 0 .. n0 |-> f2[i]]
  <1>4. NI!FiniteNatInductiveDefConclusion(g2, 0, Def1, 0, n0)
    <2>1. f2 = [i \in 0 .. (n0 + 1) |-> IF i = 0 THEN 0 ELSE f2[i - 1] + s2[i].bound]
      BY ONLY <1>3 DEF NI!FiniteNatInductiveDefConclusion, Def2
    <2>2. \A i \in 0 .. n0 : g2[i] = IF i = 0 THEN 0 ELSE Def1(g2[i - 1], i)
      <3> SUFFICES ASSUME NEW i \in 0 .. n0 PROVE g2[i] = IF i = 0 THEN 0 ELSE Def1(g2[i - 1], i)
        OBVIOUS
      <3>1. i \in 0 .. (n0 + 1) /\ g2[i] = f2[i]
        BY <1>1
      <3>2. f2[i] = IF i = 0 THEN 0 ELSE f2[i - 1] + s2[i].bound
        BY ONLY <2>1, <3>1
      <3>3. CASE i = 0
        BY <3>1, <3>2, <3>3
      <3>4. CASE i # 0
        <4>1. i \in 1 .. n0 /\ i - 1 \in 0 .. n0 /\ g2[i - 1] = f2[i - 1]
          BY <1>1, <3>4
        <4>2. s2[i] = s[i]
          BY <1>1, <4>1
        <4> QED
          BY <3>1, <3>2, <3>4, <4>1, <4>2 DEF Def1
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <2>2 DEF NI!FiniteNatInductiveDefConclusion
  <1>5. SumBounds(s) = f1[n0] /\ SumBounds(s2) = f2[n0 + 1]
    BY <1>1 DEF SumBounds, Def1, Def2
  <1>6. g2[n0] = f2[n0]
    BY <1>1
  <1> HIDE DEF Def1, Def2, f1, f2, g2
  <1>7. g2 = f1
    BY ONLY <1>1, <1>2, <1>4, NI!FiniteNatInductiveUnique
  <1>8. f2[n0] = f1[n0]
    BY ONLY <1>6, <1>7
  <1>9. f2[n0 + 1] = f2[n0] + e.bound
    <2>1. f2 = [i \in 0 .. (n0 + 1) |-> IF i = 0 THEN 0 ELSE f2[i - 1] + s2[i].bound]
      BY ONLY <1>3 DEF NI!FiniteNatInductiveDefConclusion, Def2
    <2>2. n0 + 1 \in 0 .. (n0 + 1) /\ n0 + 1 # 0 /\ (n0 + 1) - 1 = n0
      BY <1>1
    <2>3. f2[n0 + 1] = f2[n0] + s2[n0 + 1].bound
      BY ONLY <2>1, <2>2
    <2> QED
      BY ONLY <1>1, <2>3
  <1> QED
    BY ONLY <1>5, <1>8, <1>9

LEMMA SumBoundsSingleton ==
  ASSUME NEW e \in StepRec
  PROVE  SumBounds(<<e>>) = e.bound
  <1>1. <<e>> = Append(<<>>, e) /\ <<>> \in Seq(StepRec)
    BY EmptySeq, AppendProperties
  <1>2. e.bound \in Nat
    BY Assumptions DEF StepRec, Sizes
  <1>3. SumBounds(Append(<<>>, e)) = SumBounds(<<>>) + e.bound
    BY ONLY <1>1, e \in StepRec, SumBoundsAppend
  <1> QED
    BY <1>1, <1>2, <1>3, SumBoundsEmpty

LEMMA SumBoundsConcat ==
  ASSUME NEW s1 \in Seq(StepRec), NEW s2 \in Seq(StepRec)
  PROVE  SumBounds(s1 \o s2) = SumBounds(s1) + SumBounds(s2)
  <1> DEFINE P(q) == SumBounds(s1 \o q) = SumBounds(s1) + SumBounds(q)
  <1>1. P(<<>>)
    <2>1. s1 \o <<>> = s1
      BY ConcatEmptySeq
    <2>2. SumBounds(s1) \in Nat
      BY SumBoundsNat
    <2> QED
      BY <2>1, <2>2, SumBoundsEmpty DEF P
  <1>2. \A q \in Seq(StepRec), e \in StepRec : P(q) => P(Append(q, e))
    <2> SUFFICES ASSUME NEW q \in Seq(StepRec), NEW e \in StepRec, P(q) PROVE P(Append(q, e))
      OBVIOUS
    <2>1. s1 \o q \in Seq(StepRec) /\ s1 \o Append(q, e) = Append(s1 \o q, e)
      <3>1. Len(s1) \in Nat /\ Len(q) \in Nat /\ Append(q, e) \in Seq(StepRec)
            /\ s1 \o q \in Seq(StepRec) /\ s1 \o Append(q, e) \in Seq(StepRec)
            /\ Append(s1 \o q, e) \in Seq(StepRec)
        BY LenProperties, ConcatProperties, AppendProperties
      <3>2. Len(s1 \o Append(q, e)) = Len(s1) + Len(q) + 1
            /\ Len(Append(s1 \o q, e)) = Len(s1) + Len(q) + 1
        BY <3>1, ConcatProperties, AppendProperties
      <3>3. \A i \in 1 .. (Len(s1) + Len(q) + 1) : (s1 \o Append(q, e))[i] = Append(s1 \o q, e)[i]
        <4> SUFFICES ASSUME NEW i \in 1 .. (Len(s1) + Len(q) + 1)
                     PROVE  (s1 \o Append(q, e))[i] = Append(s1 \o q, e)[i]
          OBVIOUS
        <4>1. CASE i <= Len(s1)
          BY <4>1, <3>1, ConcatProperties, AppendProperties
        <4>2. CASE i > Len(s1) /\ i <= Len(s1) + Len(q)
          <5>1. i - Len(s1) \in 1 .. Len(q)
            BY <4>2, <3>1
          <5> QED
            BY <4>2, <5>1, <3>1, ConcatProperties, AppendProperties
        <4>3. CASE i = Len(s1) + Len(q) + 1
          BY <4>3, <3>1, ConcatProperties, AppendProperties
        <4> QED
          BY <4>1, <4>2, <4>3, <3>1
      <3> QED
        BY <3>1, <3>2, <3>3, SeqEqual
    <2>2. SumBounds(Append(s1 \o q, e)) = SumBounds(s1 \o q) + e.bound
      BY ONLY <2>1, e \in StepRec, SumBoundsAppend
    <2>3. SumBounds(Append(q, e)) = SumBounds(q) + e.bound
      BY ONLY q \in Seq(StepRec), e \in StepRec, SumBoundsAppend
    <2>4. SumBounds(s1) \in Nat /\ SumBounds(q) \in Nat /\ e.bound \in Nat
      BY SumBoundsNat, Assumptions DEF StepRec, Sizes
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF P
  <1>3. HIDE DEF P
  <1>4. \A q \in Seq(StepRec) : P(q)
    BY ONLY <1>1, <1>2, SequencesInductionAppend
  <1> QED
    BY <1>4 DEF P

LEMMA SumBoundsTail ==
  ASSUME NEW s \in Seq(StepRec), s # <<>>
  PROVE  SumBounds(s) = Head(s).bound + SumBounds(Tail(s))
  <1>1. Head(s) \in StepRec /\ Tail(s) \in Seq(StepRec) /\ <<Head(s)>> \in Seq(StepRec)
        /\ s = <<Head(s)>> \o Tail(s)
    <2>1. Len(s) \in Nat /\ Len(s) >= 1 /\ Head(s) \in StepRec /\ Head(s) = s[1]
          /\ Tail(s) \in Seq(StepRec) /\ Len(Tail(s)) = Len(s) - 1
          /\ \A i \in 1 .. Len(Tail(s)) : Tail(s)[i] = s[i + 1]
      BY LenProperties, HeadTailProperties, EmptySeq
    <2>2. <<Head(s)>> = Append(<<>>, Head(s)) /\ <<Head(s)>> \in Seq(StepRec)
          /\ Len(<<Head(s)>>) = 1 /\ <<Head(s)>>[1] = s[1]
      BY <2>1, EmptySeq, AppendProperties
    <2>3. (<<Head(s)>> \o Tail(s)) \in Seq(StepRec) /\ Len(<<Head(s)>> \o Tail(s)) = Len(s)
          /\ \A i \in 1 .. Len(s) : (<<Head(s)>> \o Tail(s))[i] = s[i]
      <3>1. (<<Head(s)>> \o Tail(s)) \in Seq(StepRec) /\ Len(<<Head(s)>> \o Tail(s)) = Len(s)
            /\ \A i \in 1 .. Len(s) :
                 (<<Head(s)>> \o Tail(s))[i] = IF i <= 1 THEN <<Head(s)>>[i] ELSE Tail(s)[i - 1]
        BY <2>1, <2>2, ConcatProperties
      <3> QED
        BY <2>1, <2>2, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, SeqEqual
  <1>2. SumBounds(<<Head(s)>> \o Tail(s)) = SumBounds(<<Head(s)>>) + SumBounds(Tail(s))
    BY ONLY <1>1, SumBoundsConcat
  <1>3. SumBounds(<<Head(s)>>) = Head(s).bound
    BY ONLY <1>1, SumBoundsSingleton
  <1> QED
    BY <1>1, <1>2, <1>3

LEMMA SumBoundsSubSeqStep ==
  ASSUME NEW s \in Seq(StepRec), NEW k \in 1 .. Len(s)
  PROVE  SumBounds(SubSeq(s, 1, k)) = SumBounds(SubSeq(s, 1, k - 1)) + s[k].bound
  <1>1. Len(s) \in Nat /\ k - 1 \in 0 .. Len(s) /\ s[k] \in StepRec
    BY LenProperties, ElementOfSeq
  <1>2. SubSeq(s, 1, k - 1) \in Seq(StepRec)
    BY <1>1, SubSeqPrefixProps
  <1>3. SubSeq(s, 1, k) = Append(SubSeq(s, 1, k - 1), s[k])
    BY SubSeqStep
  <1> QED
    BY <1>1, <1>2, <1>3, SumBoundsAppend

LEMMA SumBoundsPrefixLe ==
  ASSUME NEW s \in Seq(StepRec), NEW k \in 0 .. Len(s)
  PROVE  SumBounds(SubSeq(s, 1, k)) \in Nat /\ SumBounds(SubSeq(s, 1, k)) <= SumBounds(s)
  <1>1. Len(s) \in Nat /\ k \in Nat
    BY LenProperties
  <1> DEFINE Q(m) == m \in k .. Len(s) => SumBounds(SubSeq(s, 1, k)) <= SumBounds(SubSeq(s, 1, m))
  <1>2. SumBounds(SubSeq(s, 1, k)) \in Nat
    <2>1. SubSeq(s, 1, k) \in Seq(StepRec)
      BY SubSeqPrefixProps
    <2> QED
      BY <2>1, SumBoundsNat
  <1>3. Q(0)
    BY <1>1, <1>2 DEF Q
  <1>4. \A m \in Nat : Q(m) => Q(m + 1)
    <2> SUFFICES ASSUME NEW m \in Nat, Q(m), m + 1 \in k .. Len(s)
                 PROVE  SumBounds(SubSeq(s, 1, k)) <= SumBounds(SubSeq(s, 1, m + 1))
      BY DEF Q
    <2>1. CASE m + 1 = k
      BY <1>2, <2>1
    <2>2. CASE m + 1 > k
      <3>1. m \in k .. Len(s) /\ m + 1 \in 1 .. Len(s) /\ (m + 1) - 1 = m
        BY <1>1, <2>2
      <3>2. SumBounds(SubSeq(s, 1, k)) <= SumBounds(SubSeq(s, 1, m))
        BY <3>1 DEF Q
      <3>3. SumBounds(SubSeq(s, 1, m + 1)) = SumBounds(SubSeq(s, 1, m)) + s[m + 1].bound
        BY <3>1, SumBoundsSubSeqStep
      <3>4. SubSeq(s, 1, m) \in Seq(StepRec) /\ s[m + 1] \in StepRec
        BY <1>1, <3>1, SubSeqPrefixProps, ElementOfSeq
      <3>5. SumBounds(SubSeq(s, 1, m)) \in Nat /\ s[m + 1].bound \in Nat
        BY <3>4, SumBoundsNat, Assumptions DEF StepRec, Sizes
      <3> QED
        BY <1>2, <3>2, <3>3, <3>5
    <2> QED
      BY <1>1, <2>1, <2>2
  <1>5. HIDE DEF Q
  <1>6. \A m \in Nat : Q(m)
    BY ONLY <1>3, <1>4, NI!NatInduction
  <1>7. SumBounds(SubSeq(s, 1, k)) <= SumBounds(SubSeq(s, 1, Len(s)))
    BY <1>1, <1>6 DEF Q
  <1>8. SubSeq(s, 1, Len(s)) = s
    BY SubSeqFull
  <1> QED
    BY <1>2, <1>7, <1>8

LEMMA SumBoundsTailPrefix ==
  ASSUME NEW s \in Seq(StepRec), s # <<>>, NEW k \in 0 .. Len(Tail(s))
  PROVE  SumBounds(SubSeq(s, 1, k + 1)) = Head(s).bound + SumBounds(SubSeq(Tail(s), 1, k))
  <1>1. Head(s) \in StepRec /\ Tail(s) \in Seq(StepRec)
        /\ <<Head(s)>> \in Seq(StepRec)
        /\ SubSeq(Tail(s), 1, k) \in Seq(StepRec)
        /\ SubSeq(s, 1, k + 1) = <<Head(s)>> \o SubSeq(Tail(s), 1, k)
    <2>1. Head(s) \in StepRec /\ Tail(s) \in Seq(StepRec)
      BY HeadTailProperties
    <2>2. <<Head(s)>> = Append(<<>>, Head(s)) /\ <<Head(s)>> \in Seq(StepRec)
      BY <2>1, EmptySeq, AppendProperties
    <2>3. SubSeq(Tail(s), 1, k) \in Seq(StepRec)
      BY <2>1, SubSeqPrefixProps
    <2>4. SubSeq(s, 1, k + 1) = <<Head(s)>> \o SubSeq(Tail(s), 1, k)
      BY SubSeqTail
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>2. SumBounds(<<Head(s)>> \o SubSeq(Tail(s), 1, k))
          = SumBounds(<<Head(s)>>) + SumBounds(SubSeq(Tail(s), 1, k))
    BY ONLY <1>1, SumBoundsConcat
  <1>3. SumBounds(<<Head(s)>>) = Head(s).bound
    BY ONLY <1>1, SumBoundsSingleton
  <1> QED
    BY <1>1, <1>2, <1>3

(* The types of one request's variables.                                   *)
LEMMA ReqTypes ==
  ASSUME TypeInv, NEW r \in Requests
  PROVE  /\ phase[r] \in {"waiting", "running", "done", "free"}
         /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ Len(rec[r]) >= 1
         /\ n[r] \in 0 .. MaxLen /\ n[r] \in Nat
         /\ grp[r] \in Groups
         /\ tab[r] \in [Contexts -> [Indices -> Cell]]
         /\ live[r] \in [Contexts -> BOOLEAN]
         /\ pval[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
         /\ lval[r] \in [Contexts -> Val]
         /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ Len(steps[r]) <= MaxInFlight
  <1>1. /\ phase[r] \in {"waiting", "running", "done", "free"}
        /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) >= 1
        /\ n[r] \in 0 .. MaxLen
        /\ grp[r] \in Groups
    BY DEF TypeInv
  <1>2. /\ tab[r] \in [Contexts -> [Indices -> Cell]]
        /\ live[r] \in [Contexts -> BOOLEAN]
        /\ pval[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
        /\ lval[r] \in [Contexts -> Val]
    BY DEF TypeInv
  <1>3. steps[r] \in Seq(StepRec) /\ Len(steps[r]) <= MaxInFlight
    BY DEF TypeInv
  <1>4. Len(rec[r]) \in Nat /\ Len(steps[r]) \in Nat /\ n[r] \in Nat
    BY <1>1, <1>3, LenProperties
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4

LEMMA UpperProps ==
  ASSUME TypeInv, NEW r \in Requests
  PROVE  /\ SumBounds(steps[r]) \in Nat
         /\ Upper(r) \in Nat
         /\ n[r] <= Upper(r)
         /\ (steps[r] = <<>> => Upper(r) = n[r])
  <1>1. steps[r] \in Seq(StepRec) /\ n[r] \in Nat
    BY Assumptions DEF TypeInv, Sizes
  <1>2. SumBounds(steps[r]) \in Nat
    BY <1>1, SumBoundsNat
  <1>3. steps[r] = <<>> => SumBounds(steps[r]) = 0
    BY SumBoundsEmpty
  <1> QED
    BY <1>1, <1>2, <1>3 DEF Upper

-----------------------------------------------------------------------------
(* Ran, LastRan, DevN, and DevRec lemmas.                                 *)

LEMMA MaxInterval ==
  ASSUME NEW k \in Nat, k >= 1
  PROVE  Max(1 .. k) = k
  <1>1. 1 .. k \in SUBSET Nat /\ IsFiniteSet(1 .. k) /\ (1 .. k) # {}
    BY FS_Interval
  <1>2. Max(1 .. k) \in 1 .. k /\ \A y \in 1 .. k : y <= Max(1 .. k)
    BY <1>1, FiniteMaxProp
  <1>3. k \in 1 .. k
    OBVIOUS
  <1> QED
    BY <1>2, <1>3

LEMMA RanPrefix ==
  ASSUME TypeInv, StepInv, NEW r \in Running
  PROVE  /\ IsFiniteSet(Ran(r))
         /\ LastRan(r) \in 0 .. Len(steps[r])
         /\ Ran(r) = 1 .. LastRan(r)
         /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
         /\ (Ran(r) = {} <=> LastRan(r) = 0)
         /\ (steps[r] = <<>> => LastRan(r) = 0 /\ DevN(r) = n[r] /\ DevRec(r) = rec[r])
  <1>1. r \in Requests /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
    BY LenProperties DEF Running, TypeInv
  <1>2. IsFiniteSet(Ran(r)) /\ Ran(r) \in SUBSET Nat
    <2>1. IsFiniteSet(1 .. Len(steps[r]))
      BY <1>1, FS_Interval
    <2> QED
      BY <1>1, <2>1, FS_Subset DEF Ran
  <1>3. CASE Ran(r) = {}
    <2>1. LastRan(r) = 0
      BY <1>3 DEF LastRan
    <2>2. 1 .. 0 = {}
      OBVIOUS
    <2>3. \A i \in 1 .. Len(steps[r]) : ~steps[r][i].fwd
      BY <1>3 DEF Ran
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1, <2>2, <2>3 DEF DevN, DevRec
  <1>4. CASE Ran(r) # {}
    <2>1. LastRan(r) = Max(Ran(r)) /\ LastRan(r) \in Ran(r) /\ \A y \in Ran(r) : y <= LastRan(r)
      BY <1>2, <1>4, FiniteMaxProp DEF LastRan
    <2>2. LastRan(r) \in 1 .. Len(steps[r]) /\ steps[r][LastRan(r)].fwd
      BY <2>1 DEF Ran
    <2>3. \A i \in 1 .. LastRan(r) : steps[r][i].fwd
      <3> SUFFICES ASSUME NEW i \in 1 .. LastRan(r) PROVE steps[r][i].fwd
        OBVIOUS
      <3>1. CASE i = LastRan(r)
        BY <2>2, <3>1
      <3>2. CASE i < LastRan(r)
        <4>1. i \in 1 .. Len(steps[r])
          BY <1>1, <2>2, <3>2
        <4> QED
          BY <2>2, <3>2, <4>1 DEF StepInv
      <3> QED
        BY <1>1, <2>2, <3>1, <3>2
    <2>4. Ran(r) = 1 .. LastRan(r)
      BY <1>1, <2>1, <2>2, <2>3 DEF Ran
    <2>5. \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
      BY <1>1, <2>1, <2>2, <2>3 DEF Ran
    <2>6. steps[r] # <<>>
      BY <1>1, <2>2, EmptySeq
    <2> QED
      BY <1>1, <1>2, <1>4, <2>2, <2>4, <2>5, <2>6
  <1> QED
    BY <1>3, <1>4

LEMMA RanStepBounds ==
  ASSUME TypeInv, ReqInv, StepInv, NEW r \in Running
  PROVE  /\ \A j \in 1 .. LastRan(r) :
              /\ n[r] <= steps[r][j].base
              /\ steps[r][j].base < steps[r][j].m
              /\ steps[r][j].m <= steps[r][j].top
              /\ steps[r][j].top <= n[r] + SumBounds(SubSeq(steps[r], 1, j))
              /\ steps[r][j].top <= Upper(r)
              /\ steps[r][j].top <= MaxLen
              /\ Len(rec[r]) <= Len(steps[r][j].out)
              /\ Prefix(steps[r][j].out, Len(rec[r])) = rec[r]
         /\ DevN(r) \in 0 .. MaxLen
         /\ DevRec(r) \in Seq(Vocab)
         /\ n[r] <= DevN(r) /\ DevN(r) <= Upper(r) /\ DevN(r) < Len(DevRec(r))
         /\ (LastRan(r) > 0 => DevN(r) <= n[r] + SumBounds(SubSeq(steps[r], 1, LastRan(r))))
         /\ Len(rec[r]) <= Len(DevRec(r))
         /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
  <1>1a. r \in Requests /\ phase[r] = "running"
    BY DEF Running
  <1>1b. n[r] \in 0 .. MaxLen /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat
         /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
    BY <1>1a, ReqTypes
  <1>1c. n[r] < Len(rec[r]) /\ Upper(r) <= MaxLen
    BY <1>1a DEF ReqInv
  <1>1d. SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat
    BY <1>1a, UpperProps
  <1>1e. MaxLen \in Nat
    BY Assumptions DEF Sizes
  <1>1f. LastRan(r) \in 0 .. Len(steps[r])
         /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    BY RanPrefix
  <1>1. r \in Requests /\ phase[r] = "running" /\ n[r] \in 0 .. MaxLen /\ n[r] \in Nat
        /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ n[r] < Len(rec[r])
        /\ SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat /\ Upper(r) <= MaxLen /\ MaxLen \in Nat
        /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
        /\ LastRan(r) \in 0 .. Len(steps[r])
        /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    BY ONLY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f
  <1> DEFINE P(j) ==
        j \in 1 .. LastRan(r) =>
          /\ n[r] <= steps[r][j].base
          /\ steps[r][j].base < steps[r][j].m
          /\ steps[r][j].m <= steps[r][j].top
          /\ steps[r][j].top <= n[r] + SumBounds(SubSeq(steps[r], 1, j))
          /\ steps[r][j].top <= Upper(r)
          /\ steps[r][j].top <= MaxLen
          /\ Len(rec[r]) <= Len(steps[r][j].out)
          /\ Prefix(steps[r][j].out, Len(rec[r])) = rec[r]
  <1>2. P(0)
    OBVIOUS
  <1>3. \A j \in Nat : P(j) => P(j + 1)
    <2> SUFFICES ASSUME NEW j \in Nat, P(j), j + 1 \in 1 .. LastRan(r)
                 PROVE  /\ n[r] <= steps[r][j + 1].base
                        /\ steps[r][j + 1].base < steps[r][j + 1].m
                        /\ steps[r][j + 1].m <= steps[r][j + 1].top
                        /\ steps[r][j + 1].top <= n[r] + SumBounds(SubSeq(steps[r], 1, j + 1))
                        /\ steps[r][j + 1].top <= Upper(r)
                        /\ steps[r][j + 1].top <= MaxLen
                        /\ Len(rec[r]) <= Len(steps[r][j + 1].out)
                        /\ Prefix(steps[r][j + 1].out, Len(rec[r])) = rec[r]
      BY DEF P
    <2> DEFINE s == steps[r][j + 1]
    <2>1. j + 1 \in 1 .. Len(steps[r]) /\ s \in StepRec /\ s.fwd
          /\ s.bound \in Nat /\ s.base \in Nat /\ s.m \in Nat /\ s.top \in Nat
          /\ s.out \in Seq(Vocab) /\ Len(s.out) \in Nat
      BY <1>1, ElementOfSeq, LenProperties, Assumptions DEF StepRec, Sizes
    <2>2. SumBounds(SubSeq(steps[r], 1, j + 1)) = SumBounds(SubSeq(steps[r], 1, j)) + s.bound
          /\ SumBounds(SubSeq(steps[r], 1, j + 1)) \in Nat
          /\ SumBounds(SubSeq(steps[r], 1, j + 1)) <= SumBounds(steps[r])
      <3>1. (j + 1) - 1 = j /\ j + 1 \in 0 .. Len(steps[r])
        BY <1>1
      <3> QED
        BY <1>1, <2>1, <3>1, SumBoundsSubSeqStep, SumBoundsPrefixLe
    <2>3. CASE j = 0
      <3>1. s.base = n[r] /\ s.top = s.base + s.bound /\ s.base < s.m /\ s.m <= s.top
            /\ Len(s.out) >= Len(rec[r]) /\ Prefix(s.out, Len(rec[r])) = rec[r]
        BY <2>1, <2>3 DEF StepInv
      <3>2. SubSeq(steps[r], 1, 0) = <<>> /\ SumBounds(SubSeq(steps[r], 1, 0)) = 0
        BY SubSeqEmpty, SumBoundsEmpty
      <3> QED
        BY <1>1, <2>1, <2>2, <2>3, <3>1, <3>2 DEF Upper
    <2>4. CASE j > 0
      <3>1. j \in 1 .. LastRan(r) /\ j \in 1 .. Len(steps[r]) /\ (j + 1) - 1 = j
        BY <1>1, <2>4
      <3>2. /\ n[r] <= steps[r][j].base
            /\ steps[r][j].base < steps[r][j].m
            /\ steps[r][j].m <= steps[r][j].top
            /\ steps[r][j].top <= n[r] + SumBounds(SubSeq(steps[r], 1, j))
            /\ Len(rec[r]) <= Len(steps[r][j].out)
            /\ Prefix(steps[r][j].out, Len(rec[r])) = rec[r]
        BY <3>1 DEF P
      <3>3. steps[r][j] \in StepRec /\ steps[r][j].out \in Seq(Vocab) /\ Len(steps[r][j].out) \in Nat
            /\ steps[r][j].base \in Nat /\ steps[r][j].m \in Nat /\ steps[r][j].top \in Nat
            /\ SumBounds(SubSeq(steps[r], 1, j)) \in Nat
        BY <1>1, <3>1, ElementOfSeq, LenProperties, SumBoundsPrefixLe, Assumptions DEF StepRec, Sizes
      <3>4. s.base = steps[r][j].m /\ s.top = s.base + s.bound /\ s.base < s.m /\ s.m <= s.top
            /\ Len(s.out) >= Len(steps[r][j].out)
            /\ Prefix(s.out, Len(steps[r][j].out)) = steps[r][j].out
        BY <2>1, <2>4, <3>1 DEF StepInv
      <3>5. Prefix(s.out, Len(rec[r])) = rec[r]
        <4>1. Prefix(Prefix(s.out, Len(steps[r][j].out)), Len(rec[r])) = Prefix(s.out, Len(rec[r]))
          BY <1>1, <2>1, <3>2, <3>3, <3>4, PrefixOfPrefix
        <4> QED
          BY <3>2, <3>4, <4>1
      <3> QED
        BY <1>1, <2>1, <2>2, <3>2, <3>3, <3>4, <3>5 DEF Upper
    <2> QED
      BY <2>3, <2>4
  <1>4. HIDE DEF P
  <1>5. \A j \in Nat : P(j)
    BY ONLY <1>2, <1>3, NI!NatInduction
  <1>6. \A j \in 1 .. LastRan(r) :
          /\ n[r] <= steps[r][j].base
          /\ steps[r][j].base < steps[r][j].m
          /\ steps[r][j].m <= steps[r][j].top
          /\ steps[r][j].top <= n[r] + SumBounds(SubSeq(steps[r], 1, j))
          /\ steps[r][j].top <= Upper(r)
          /\ steps[r][j].top <= MaxLen
          /\ Len(rec[r]) <= Len(steps[r][j].out)
          /\ Prefix(steps[r][j].out, Len(rec[r])) = rec[r]
    BY <1>1, <1>5 DEF P
  <1>7. CASE LastRan(r) = 0
    <2>1. DevN(r) = n[r] /\ DevRec(r) = rec[r]
      BY <1>7 DEF DevN, DevRec
    <2>2. Prefix(rec[r], Len(rec[r])) = rec[r]
      BY <1>1, PrefixFull
    <2> QED
      BY <1>1, <1>6, <1>7, <2>1, <2>2, UpperProps
  <1>8. CASE LastRan(r) > 0
    <2> DEFINE lr == LastRan(r)
    <2>1. lr \in 1 .. LastRan(r) /\ lr \in 1 .. Len(steps[r]) /\ steps[r][lr] \in StepRec
          /\ steps[r][lr].fwd /\ DevN(r) = steps[r][lr].m /\ DevRec(r) = steps[r][lr].out
      BY <1>1, <1>8, ElementOfSeq DEF DevN, DevRec
    <2>2. DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab) /\ DevN(r) < Len(DevRec(r))
      BY <2>1 DEF StepRec, StepInv
    <2>3. n[r] <= DevN(r) /\ DevN(r) <= Upper(r)
          /\ DevN(r) <= n[r] + SumBounds(SubSeq(steps[r], 1, lr))
          /\ Len(rec[r]) <= Len(DevRec(r))
          /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
      <3>1. SumBounds(SubSeq(steps[r], 1, lr)) \in Nat
        BY <1>1, <2>1, SumBoundsPrefixLe
      <3> QED
        BY <1>1, <1>6, <2>1, <2>2, <3>1 DEF StepRec
    <2> QED
      BY <1>6, <2>2, <2>3
  <1> QED
    BY <1>1, <1>7, <1>8

LEMMA RanPrefixAgree ==
  ASSUME TypeInv, ReqInv, StepInv, NEW r \in Running,
         NEW j1 \in 1 .. LastRan(r), NEW j2 \in j1 .. LastRan(r)
  PROVE  /\ Len(steps[r][j1].out) <= Len(steps[r][j2].out)
         /\ Prefix(steps[r][j2].out, Len(steps[r][j1].out)) = steps[r][j1].out
  <1>1. r \in Requests /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
        /\ LastRan(r) \in 0 .. Len(steps[r])
        /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    BY RanPrefix, LenProperties DEF Running, TypeInv
  <1>2. j1 \in 1 .. Len(steps[r]) /\ steps[r][j1] \in StepRec
        /\ steps[r][j1].out \in Seq(Vocab) /\ Len(steps[r][j1].out) \in Nat
    BY <1>1, ElementOfSeq, LenProperties DEF StepRec
  <1> DEFINE P(k) ==
        k \in j1 .. LastRan(r) =>
          /\ Len(steps[r][j1].out) <= Len(steps[r][k].out)
          /\ Prefix(steps[r][k].out, Len(steps[r][j1].out)) = steps[r][j1].out
  <1>3. P(0)
    OBVIOUS
  <1>4. \A k \in Nat : P(k) => P(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, P(k), k + 1 \in j1 .. LastRan(r)
                 PROVE  /\ Len(steps[r][j1].out) <= Len(steps[r][k + 1].out)
                        /\ Prefix(steps[r][k + 1].out, Len(steps[r][j1].out)) = steps[r][j1].out
      BY DEF P
    <2>1. CASE k + 1 = j1
      BY <1>2, <2>1, PrefixFull
    <2>2. CASE k + 1 > j1
      <3>1. k \in j1 .. LastRan(r) /\ k \in 1 .. Len(steps[r]) /\ k + 1 \in 1 .. Len(steps[r])
            /\ k + 1 # 1 /\ (k + 1) - 1 = k /\ steps[r][k + 1].fwd
        BY <1>1, <2>2
      <3>2. steps[r][k] \in StepRec /\ steps[r][k].out \in Seq(Vocab) /\ Len(steps[r][k].out) \in Nat
            /\ steps[r][k + 1] \in StepRec /\ steps[r][k + 1].out \in Seq(Vocab) /\ Len(steps[r][k + 1].out) \in Nat
        BY <1>1, <3>1, ElementOfSeq, LenProperties DEF StepRec
      <3>3. Len(steps[r][j1].out) <= Len(steps[r][k].out)
            /\ Prefix(steps[r][k].out, Len(steps[r][j1].out)) = steps[r][j1].out
        BY <3>1 DEF P
      <3>4. Len(steps[r][k + 1].out) >= Len(steps[r][k].out)
            /\ Prefix(steps[r][k + 1].out, Len(steps[r][k].out)) = steps[r][k].out
        BY <3>1 DEF StepInv
      <3>5. Prefix(Prefix(steps[r][k + 1].out, Len(steps[r][k].out)), Len(steps[r][j1].out))
              = Prefix(steps[r][k + 1].out, Len(steps[r][j1].out))
        BY <1>2, <3>2, <3>3, <3>4, PrefixOfPrefix
      <3> QED
        BY <1>2, <3>2, <3>3, <3>4, <3>5
    <2> QED
      BY <1>1, <2>1, <2>2
  <1>5. HIDE DEF P
  <1>6. \A k \in Nat : P(k)
    BY ONLY <1>3, <1>4, NI!NatInduction
  <1> QED
    BY <1>1, <1>6 DEF P
LEMMA RanMono ==
  ASSUME TypeInv, ReqInv, StepInv, NEW r \in Running,
         NEW j1 \in 1 .. LastRan(r), NEW j2 \in j1 .. LastRan(r)
  PROVE  steps[r][j1].m <= steps[r][j2].m
  <1>1. r \in Requests /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
        /\ LastRan(r) \in 0 .. Len(steps[r])
        /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    BY RanPrefix, LenProperties DEF Running, TypeInv
  <1>2. j1 \in 1 .. Len(steps[r]) /\ steps[r][j1] \in StepRec /\ steps[r][j1].m \in Nat
    BY <1>1, ElementOfSeq DEF StepRec
  <1> DEFINE P(k) == k \in j1 .. LastRan(r) => steps[r][j1].m <= steps[r][k].m
  <1>3. P(0)
    OBVIOUS
  <1>4. \A k \in Nat : P(k) => P(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, P(k), k + 1 \in j1 .. LastRan(r)
                 PROVE  steps[r][j1].m <= steps[r][k + 1].m
      BY DEF P
    <2>1. CASE k + 1 = j1
      BY <1>2, <2>1
    <2>2. CASE k + 1 > j1
      <3>1. k \in j1 .. LastRan(r) /\ k \in 1 .. Len(steps[r]) /\ k + 1 \in 1 .. Len(steps[r])
            /\ k + 1 # 1 /\ (k + 1) - 1 = k /\ steps[r][k + 1].fwd
        BY <1>1, <2>2
      <3>2. steps[r][k] \in StepRec /\ steps[r][k].m \in Nat
            /\ steps[r][k + 1] \in StepRec /\ steps[r][k + 1].m \in Nat
        BY <1>1, <3>1, ElementOfSeq DEF StepRec
      <3>3. steps[r][j1].m <= steps[r][k].m
        BY <3>1 DEF P
      <3>4. steps[r][k + 1].base = steps[r][k].m /\ steps[r][k + 1].base < steps[r][k + 1].m
        BY <3>1 DEF StepInv
      <3> QED
        BY <1>2, <3>2, <3>3, <3>4
    <2> QED
      BY <1>1, <2>1, <2>2
  <1>5. HIDE DEF P
  <1>6. \A k \in Nat : P(k)
    BY ONLY <1>3, <1>4, NI!NatInduction
  <1> QED
    BY <1>1, <1>6 DEF P

(* Every step that ran left a prefix of the device's progress.             *)
LEMMA RanDev ==
  ASSUME TypeInv, ReqInv, StepInv, NEW r \in Running, NEW j \in 1 .. LastRan(r)
  PROVE  /\ steps[r][j].m <= DevN(r)
         /\ Len(steps[r][j].out) <= Len(DevRec(r))
         /\ Prefix(DevRec(r), Len(steps[r][j].out)) = steps[r][j].out
  <1>1. LastRan(r) \in 0 .. Len(steps[r]) /\ LastRan(r) # 0
    BY RanPrefix
  <1>2. DevN(r) = steps[r][LastRan(r)].m /\ DevRec(r) = steps[r][LastRan(r)].out
    BY <1>1 DEF DevN, DevRec
  <1>3. LastRan(r) \in j .. LastRan(r)
    BY <1>1
  <1> QED
    BY <1>2, <1>3, RanMono, RanPrefixAgree

-----------------------------------------------------------------------------
(* Keys, contents, cells, and values.                                      *)

LEMMA KeyVersionDesign == \A v : KeyVersion(v) = v
  BY Assumptions DEF KeyVersion, Design

LEMMA KeyAfterDesign == \A c : KeyAfter(c) = After[c]
  BY Assumptions DEF KeyAfter, Design

LEMMA KeySaltDesign == \A z : KeySalt(z) = z
  BY Assumptions DEF KeySalt, Design

(* The isolation key a block's or a snapshot's key carries.                *)
LEMMA SaltOfKey ==
  /\ \A v, c, z, s, k : SaltOf(BlockKey(v, c, z, s, k)) = z
  /\ \A v, c, z, s, d : SaltOf(SnapKey(v, c, z, s, d)) = z
  BY KeySaltDesign DEF SaltOf, BlockKey, SnapKey

LEMMA AfterProps == \A c \in Contexts : After[c] \in Nat /\ After[c] <= 1
  BY Assumptions DEF Sizes

LEMMA ContentNotNothing ==
  /\ \A v, c, s, i : PosContent(v, c, s, i) # Nothing
  /\ \A v, c, s, d : StateAt(v, c, s, d) # Nothing
  <1>1. Len(Nothing) = 0
    BY DEF Nothing
  <1>2. \A v, c, s, i : Len(PosContent(v, c, s, i)) = 3
    BY DEF PosContent
  <1>3. \A v, c, s, d : Len(StateAt(v, c, s, d)) = 3
    BY DEF StateAt
  <1> QED
    BY <1>1, <1>2, <1>3

(* A position's content over a record is its content over every record     *)
(* extending it, once the record holds the tokens it depends on.           *)
LEMMA PosContentExtend ==
  ASSUME NEW v, NEW c \in Contexts, NEW s1 \in Seq(Vocab), NEW s2 \in Seq(Vocab),
         NEW i \in Nat, i >= 1, i + After[c] <= Len(s1),
         Len(s1) <= Len(s2), Prefix(s2, Len(s1)) = s1
  PROVE  PosContent(v, c, s1, i) = PosContent(v, c, s2, i)
  <1>1. After[c] \in Nat /\ Len(s1) \in Nat
    BY AfterProps, LenProperties
  <1>2. i + After[c] \in Nat /\ i <= Len(s1)
    BY <1>1
  <1>3. Prefix(Prefix(s2, Len(s1)), i + After[c]) = Prefix(s2, i + After[c])
    BY <1>1, <1>2, PrefixOfPrefix
  <1>4. \A p \in 1 .. Len(s1) : Prefix(s2, Len(s1))[p] = s2[p]
    BY <1>1, PrefixProps
  <1>5. Prefix(s1, i + After[c]) = Prefix(s2, i + After[c]) /\ s1[i] = s2[i]
    BY <1>2, <1>3, <1>4
  <1> QED
    BY <1>5 DEF PosContent

LEMMA BlockKeyContent ==
  ASSUME NEW v, NEW c \in Contexts, NEW z, NEW s \in Seq(Vocab),
         NEW k \in Nat, k >= 1, k * B + After[c] <= Len(s)
  PROVE  \A j \in Slots :
           KeyContent(BlockKey(v, c, z, s, k))[j] = PosContent(v, c, s, (k - 1) * B + j)
  <1>1. B \in Nat /\ B >= 1 /\ k - 1 \in Nat /\ ByContent[c] \in BOOLEAN /\ After[c] \in Nat
        /\ (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B /\ k * B <= Len(s)
    BY Assumptions, MulSub1, AfterProps DEF Sizes
  <1>2. CASE ByContent[c]
    <2> DEFINE x == SubSeq(s, (k - 1) * B + 1, k * B)
               key == BlockKey(v, c, z, s, k)
    <2>1. key = <<v, c, "content", x, z>>
      BY <1>2, KeyVersionDesign, KeySaltDesign DEF BlockKey
    <2>2. x \in Seq(Vocab) /\ Len(x) = B /\ \A j \in Slots : x[j] = s[(k - 1) * B + j]
      BY <1>1, SubSeqBlockProps
    <2>3. SUFFICES ASSUME NEW j \in Slots
                   PROVE  KeyContent(key)[j] = PosContent(v, c, s, (k - 1) * B + j)
      OBVIOUS
    <2>4. KeyContent(key)[j] = <<v, c, <<x[j]>>>>
      BY <2>1 DEF KeyContent
    <2>5. PosContent(v, c, s, (k - 1) * B + j) = <<v, c, <<s[(k - 1) * B + j]>>>>
      BY <1>2 DEF PosContent
    <2> QED
      BY <2>2, <2>4, <2>5
  <1>3. CASE ~ByContent[c]
    <2> DEFINE a == After[c]
               x == Prefix(s, k * B + a)
               key == BlockKey(v, c, z, s, k)
    <2>1. key = <<v, c, "prefix", x, z>>
      BY <1>3, KeyVersionDesign, KeyAfterDesign, KeySaltDesign DEF BlockKey
    <2>2. x \in Seq(Vocab) /\ Len(x) = k * B + a
      BY <1>1, PrefixProps
    <2>3. SUFFICES ASSUME NEW j \in Slots
                   PROVE  KeyContent(key)[j] = PosContent(v, c, s, (k - 1) * B + j)
      OBVIOUS
    <2>4. j \in Nat /\ j >= 1 /\ j <= B
      BY <1>1 DEF Slots
    <2>5. Len(x) - B + j = (k - 1) * B + j + a
      BY <1>1, <2>2, <2>4
    <2>6. Prefix(x, (k - 1) * B + j + a) = Prefix(s, (k - 1) * B + j + a)
      BY <1>1, <2>4, PrefixOfPrefix
    <2>7. KeyContent(key)[j] = <<v, c, Prefix(x, Len(x) - B + j)>>
      BY <2>1 DEF KeyContent
    <2>8. PosContent(v, c, s, (k - 1) * B + j) = <<v, c, Prefix(s, (k - 1) * B + j + a)>>
      BY <1>3 DEF PosContent
    <2> QED
      BY <2>5, <2>6, <2>7, <2>8
  <1> QED
    BY <1>2, <1>3

(* A block's key over a record is its key over every record extending it, *)
(* once the record holds the tokens the key covers.                        *)
LEMMA BlockKeyExtend ==
  ASSUME NEW v, NEW c \in Contexts, NEW z, NEW s1 \in Seq(Vocab), NEW s2 \in Seq(Vocab),
         NEW k \in Nat, k >= 1, k * B + After[c] <= Len(s1),
         Len(s1) <= Len(s2), Prefix(s2, Len(s1)) = s1
  PROVE  BlockKey(v, c, z, s1, k) = BlockKey(v, c, z, s2, k)
  <1>1. B \in Nat /\ B >= 1 /\ (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B
        /\ After[c] \in Nat /\ Len(s1) \in Nat /\ Len(s2) \in Nat /\ k * B <= Len(s1)
        /\ k * B <= Len(s2) /\ k * B + After[c] <= Len(s2)
    BY Assumptions, MulSub1, AfterProps, LenProperties DEF Sizes
  <1>2. \A p \in 1 .. Len(s1) : s1[p] = s2[p]
    <2>1. \A p \in 1 .. Len(s1) : Prefix(s2, Len(s1))[p] = s2[p]
      BY <1>1, PrefixProps
    <2> QED
      BY <2>1
  <1>3. SubSeq(s1, (k - 1) * B + 1, k * B) = SubSeq(s2, (k - 1) * B + 1, k * B)
    <2> DEFINE x1 == SubSeq(s1, (k - 1) * B + 1, k * B)
               x2 == SubSeq(s2, (k - 1) * B + 1, k * B)
    <2>1. x1 \in Seq(Vocab) /\ Len(x1) = B /\ \A j \in Slots : x1[j] = s1[(k - 1) * B + j]
      BY <1>1, SubSeqBlockProps
    <2>2. x2 \in Seq(Vocab) /\ Len(x2) = B /\ \A j \in Slots : x2[j] = s2[(k - 1) * B + j]
      BY <1>1, SubSeqBlockProps
    <2>3. \A j \in Slots : (k - 1) * B + j \in 1 .. Len(s1)
      BY <1>1 DEF Slots
    <2>4. \A j \in 1 .. Len(x1) : x1[j] = x2[j]
      BY <1>2, <2>1, <2>2, <2>3 DEF Slots
    <2> QED
      BY <2>1, <2>2, <2>4, SeqEqual
  <1>4. Prefix(s1, k * B + After[c]) = Prefix(s2, k * B + After[c])
    <2>1. Prefix(Prefix(s2, Len(s1)), k * B + After[c]) = Prefix(s2, k * B + After[c])
      BY <1>1, PrefixOfPrefix
    <2> QED
      BY <2>1
  <1> QED
    BY <1>3, <1>4, KeyVersionDesign, KeyAfterDesign, KeySaltDesign DEF BlockKey

(* What a tail's key names: the R positions of its partial block, R its    *)
(* prefix's positions past the last block boundary, each the content of    *)
(* its prefix; nothing in its other slots.                                 *)
LEMMA TailKeyContent ==
  ASSUME NEW v, NEW c \in Contexts, NEW z, NEW s \in Seq(Vocab),
         NEW e \in Nat, e <= Len(s), e % B # 0, ~ByContent[c], After[c] = 0
  PROVE  /\ TailKey(v, c, z, s, e) = <<v, c, "tail", Prefix(s, e), z>>
         /\ KeyContent(TailKey(v, c, z, s, e))
              = [j \in Slots |-> IF j <= e % B THEN PosContent(v, c, s, (e \div B) * B + j) ELSE Nothing]
  <1>1. B \in Nat /\ B >= 1
    BY Assumptions DEF Sizes
  <1>2. TailKey(v, c, z, s, e) = <<v, c, "tail", Prefix(s, e), z>>
    BY KeyVersionDesign, KeySaltDesign DEF TailKey
  <1> DEFINE x == Prefix(s, e)
             R == ((Len(x) - 1) % B) + 1
             q == e \div B
             m == e % B
  <1>3. x \in Seq(Vocab) /\ Len(x) = e
    BY PrefixProps
  <1>4. /\ q \in Nat /\ q * B \in Nat
        /\ e = q * B + m /\ m \in 1 .. (B - 1)
    BY <1>1, DivModDef
  <1> HIDE DEF q, m
  <1>5. R = m
    <2>1. e - 1 \in Nat /\ e - 1 = q * B + (m - 1) /\ m - 1 \in 0 .. (B - 1)
      BY <1>1, <1>4
    <2>2. (e - 1) % B = m - 1
      BY <1>1, <1>4, <2>1, DivModUnique
    <2> QED
      BY <1>3, <1>4, <2>2
  <1>6. KeyContent(TailKey(v, c, z, s, e))
          = [j \in Slots |-> IF j <= R THEN <<v, c, Prefix(x, Len(x) - R + j)>> ELSE Nothing]
    BY <1>2 DEF KeyContent
  <1>7. ASSUME NEW j \in Slots, j <= m
        PROVE  <<v, c, Prefix(x, Len(x) - R + j)>> = PosContent(v, c, s, q * B + j)
    <2>1. j \in Nat /\ j >= 1
      BY DEF Slots
    <2>2. Len(x) - R + j = q * B + j /\ q * B + j <= e /\ q * B + j \in Nat
      BY <1>3, <1>4, <1>5, <2>1, <1>7
    <2>3. Prefix(x, q * B + j) = Prefix(s, q * B + j)
      BY <1>4, <2>1, <2>2, PrefixOfPrefix
    <2>4. PosContent(v, c, s, q * B + j) = <<v, c, Prefix(s, q * B + j)>>
      BY <2>2 DEF PosContent
    <2> QED
      BY <2>2, <2>3, <2>4
  <1> QED
    BY <1>2, <1>5, <1>6, <1>7 DEF q, m

LEMMA SnapKeyContent ==
  ASSUME NEW v, NEW c, NEW z, NEW s, NEW d
  PROVE  /\ SnapKey(v, c, z, s, d) = <<v, c, "snapshot", Prefix(s, d), z>>
         /\ KeyContent(SnapKey(v, c, z, s, d))
              = [j \in Slots |-> IF j = 1 THEN StateAt(v, c, s, d) ELSE Nothing]
  <1>1. SnapKey(v, c, z, s, d) = <<v, c, "snapshot", Prefix(s, d), z>>
    BY KeyVersionDesign, KeySaltDesign DEF SnapKey
  <1> QED
    BY <1>1 DEF KeyContent, StateAt

(* The value a group's catalogue gives a key it knows is what the key      *)
(* names.                                                                  *)
LEMMA ValOfKeyed ==
  ASSUME Keyed, NEW g, NEW key, Found(g, key)
  PROVE  ValOf(g, key) = KeyContent(key)
  <1>1. (CHOOSE s \in Lookup(g, key) : TRUE) \in Lookup(g, key)
    BY DEF Found
  <1> QED
    BY <1>1 DEF ValOf, Lookup, Keyed

LEMMA CellProps ==
  /\ None \in Cell /\ Own \in Cell /\ None # Own
  /\ ~IsRef(None) /\ ~IsRef(Own)
  /\ \A x \in Cell : x = None \/ x = Own \/ IsRef(x)
  /\ \A key : IsRef(Ref(key)) /\ KeyOf(Ref(key)) = key /\ Ref(key) # None /\ Ref(key) # Own
  /\ \A v \in Nat, c \in Contexts, r \in Requests, s \in Seq(Vocab), k \in Nat :
        Ref(BlockKey(v, c, Salt[r], s, k)) \in Cell
  /\ \A v \in Nat, c \in Contexts, r \in Requests, s \in Seq(Vocab), d \in Nat :
        Ref(SnapKey(v, c, Salt[r], s, d)) \in Cell
  <1>1. None \in Cell /\ Own \in Cell /\ None # Own /\ ~IsRef(None) /\ ~IsRef(Own)
    BY DEF Cell, None, Own, IsRef
  <1>2. \A x \in Cell : x = None \/ x = Own \/ IsRef(x)
    BY DEF Cell, IsRef, Ref
  <1>3. \A key : IsRef(Ref(key)) /\ KeyOf(Ref(key)) = key /\ Ref(key) # None /\ Ref(key) # Own
    BY DEF IsRef, Ref, KeyOf, None, Own
  <1>4. \A v \in Nat, c \in Contexts, r \in Requests, s \in Seq(Vocab), k \in Nat :
          Ref(BlockKey(v, c, Salt[r], s, k)) \in Cell
    <2> SUFFICES ASSUME NEW v \in Nat, NEW c \in Contexts, NEW r \in Requests, NEW s \in Seq(Vocab),
                        NEW k \in Nat
                 PROVE  Ref(BlockKey(v, c, Salt[r], s, k)) \in Cell
      OBVIOUS
    <2>1. <<v, c, r, s, k>> \in Nat \X Contexts \X Requests \X Seq(Vocab) \X Nat
      OBVIOUS
    <2>2. BlockKey(v, c, Salt[r], s, k) \in Keys
      BY <2>1 DEF Keys
    <2> QED
      BY <2>2 DEF Cell
  <1>5. \A v \in Nat, c \in Contexts, r \in Requests, s \in Seq(Vocab), d \in Nat :
          Ref(SnapKey(v, c, Salt[r], s, d)) \in Cell
    <2> SUFFICES ASSUME NEW v \in Nat, NEW c \in Contexts, NEW r \in Requests, NEW s \in Seq(Vocab),
                        NEW d \in Nat
                 PROVE  Ref(SnapKey(v, c, Salt[r], s, d)) \in Cell
      OBVIOUS
    <2>1. <<v, c, r, s, d>> \in Nat \X Contexts \X Requests \X Seq(Vocab) \X Nat
      OBVIOUS
    <2>2. SnapKey(v, c, Salt[r], s, d) \in Keys
      BY <2>1 DEF Keys
    <2> QED
      BY <2>2 DEF Cell
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5

(* The keys a cell names are block and snapshot keys: none is a tail's.    *)
LEMMA CellNoTail ==
  \A x \in Cell : IsRef(x) => KeyOf(x)[3] # "tail"
  <1> SUFFICES ASSUME NEW x \in Cell, IsRef(x) PROVE KeyOf(x)[3] # "tail"
    OBVIOUS
  <1>1. PICK key \in Keys : x = Ref(key)
    BY CellProps DEF Cell
  <1>2. KeyOf(x) = key
    BY <1>1, CellProps
  <1>3. key[3] \in {"content", "prefix", "snapshot"}
    <2>1. CASE \E y \in Nat \X Contexts \X Requests \X Seq(Vocab) \X Nat :
                 key = BlockKey(y[1], y[2], Salt[y[3]], y[4], y[5])
      BY <2>1 DEF BlockKey
    <2>2. CASE \E y \in Nat \X Contexts \X Requests \X Seq(Vocab) \X Nat :
                 key = SnapKey(y[1], y[2], Salt[y[3]], y[4], y[5])
      BY <2>2 DEF SnapKey
    <2> QED
      BY <1>1, <2>1, <2>2 DEF Keys
  <1> QED
    BY <1>2, <1>3

LEMMA ValProps ==
  /\ Nothing \in Val
  /\ \A v \in Nat, c \in Contexts, s \in Seq(Vocab), i \in Nat : PosContent(v, c, s, i) \in Val
  /\ \A v \in Nat, c \in Contexts : Draft(v, c) \in Val
  /\ \A v \in Nat, c \in Contexts, s \in Seq(Vocab), d \in Nat : StateAt(v, c, s, d) \in Val
  /\ Blank \in [Slots -> Val]
  /\ BlankTab \in [Contexts -> [Indices -> [Slots -> Val]]]
  /\ NoVal \in [Contexts -> Val]
  <1>1. Nothing \in Val
    BY DEF Val
  <1>2. \A v \in Nat, c \in Contexts, s \in Seq(Vocab), i \in Nat : PosContent(v, c, s, i) \in Val
    <2> SUFFICES ASSUME NEW v \in Nat, NEW c \in Contexts, NEW s \in Seq(Vocab), NEW i \in Nat
                 PROVE  PosContent(v, c, s, i) \in Val
      OBVIOUS
    <2>1. <<v, c, s, i>> \in Nat \X Contexts \X Seq(Vocab) \X Nat
      OBVIOUS
    <2> QED
      BY <2>1 DEF Val
  <1>3. \A v \in Nat, c \in Contexts : Draft(v, c) \in Val
    <2> SUFFICES ASSUME NEW v \in Nat, NEW c \in Contexts
                 PROVE  Draft(v, c) \in Val
      OBVIOUS
    <2>1. <<v, c>> \in Nat \X Contexts
      OBVIOUS
    <2> QED
      BY <2>1 DEF Val
  <1>4. \A v \in Nat, c \in Contexts, s \in Seq(Vocab), d \in Nat : StateAt(v, c, s, d) \in Val
    <2> SUFFICES ASSUME NEW v \in Nat, NEW c \in Contexts, NEW s \in Seq(Vocab), NEW d \in Nat
                 PROVE  StateAt(v, c, s, d) \in Val
      OBVIOUS
    <2>1. <<v, c, s, d>> \in Nat \X Contexts \X Seq(Vocab) \X Nat
      OBVIOUS
    <2> QED
      BY <2>1 DEF Val
  <1>5. Blank \in [Slots -> Val] /\ BlankTab \in [Contexts -> [Indices -> [Slots -> Val]]]
        /\ NoVal \in [Contexts -> Val]
    BY <1>1 DEF Blank, BlankTab, NoVal
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA EmptyProps ==
  /\ Empty \in [Contexts -> [Indices -> Cell]]
  /\ NoLive \in [Contexts -> BOOLEAN]
  /\ \A c \in Contexts, k \in Indices : Empty[c][k] = None
  /\ \A c \in Contexts, k \in Indices : BlankTab[c][k] = Blank
  /\ \A c \in Contexts : NoLive[c] = FALSE /\ NoVal[c] = Nothing
  BY CellProps DEF Empty, NoLive, BlankTab, NoVal

LEMMA AppendedDisjointOverwritten ==
  /\ Appended \cap Overwritten = {}
  /\ Appended \cup Overwritten = Contexts
  /\ \A c \in Contexts : c \in Appended <=> c \notin Overwritten
  BY Assumptions DEF Sizes, Appended, Overwritten

-----------------------------------------------------------------------------
(* The content a running request's position holds through the device's    *)
(* progress: what its record names.                                        *)

LEMMA ContentHolds ==
  ASSUME TypeInv, CatalogInv, ReqInv, IsoInv, StepInv, RefInv, OwnInv,
         NEW r \in Running, NEW c \in Appended, NEW i \in 1 .. DevN(r),
         tab[r][c][BlockOf(i)] # None
  PROVE  Content(r, c, i) = PosContent(ver, c, DevRec(r), i)
  <1>1a. r \in Requests /\ phase[r] = "running" /\ c \in Contexts
    BY DEF Running, Appended
  <1>1b. n[r] \in Nat /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat
    BY <1>1a, ReqTypes
  <1>1c. n[r] < Len(rec[r])
    BY <1>1a DEF ReqInv
  <1>1d. DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab)
         /\ Len(rec[r]) <= Len(DevRec(r)) /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
    BY RanStepBounds
  <1>1e. ver \in Nat
    BY DEF TypeInv
  <1>1f. MaxLen \in Nat /\ B \in Nat /\ B >= 1
    BY Assumptions DEF Sizes
  <1>1g. After[c] \in Nat /\ After[c] <= 1
    BY <1>1a, AfterProps
  <1>1. /\ r \in Requests /\ phase[r] = "running" /\ c \in Contexts
        /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ n[r] < Len(rec[r])
        /\ DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab)
        /\ Len(rec[r]) <= Len(DevRec(r)) /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
        /\ ver \in Nat /\ MaxLen \in Nat /\ B \in Nat /\ B >= 1
        /\ After[c] \in Nat /\ After[c] <= 1
    BY ONLY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f, <1>1g
  <1>2. i \in Nat /\ i >= 1 /\ i <= MaxLen
    BY <1>1
  <1> DEFINE k == BlockOf(i)
             j == SlotOf(i)
             x == tab[r][c][k]
  <1>3. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = i /\ i <= k * B
    <2>1. MaxAhead \in Nat
      BY MaxAheadProps
    <2>2. i <= MaxLen + MaxAhead
      BY <1>1, <1>2, <2>1
    <2> QED
      BY <1>2, <2>2, BlockSlotProps
  <1>4. x \in Cell
    BY <1>1, <1>3 DEF TypeInv
  <1>5. CASE x = Own
    <2>1. Content(r, c, i) = pval[r][c][k][j]
      BY <1>5 DEF Content
    <2> QED
      BY <1>5, <2>1 DEF OwnInv
  <1>6. CASE IsRef(x)
    <2>1. x # Own
      BY <1>6, CellProps
    <2>2. Content(r, c, i) = ValOf(grp[r], KeyOf(x))[j]
      BY <1>6, <2>1 DEF Content
    <2>3. Found(grp[r], KeyOf(x))
      BY <1>1, <1>3, <1>6 DEF IsoInv
    <2>4. k * B <= n[r] /\ KeyOf(x) = BlockKey(ver, c, Salt[r], rec[r], k)
      BY <1>3, <1>6 DEF RefInv
    <2>5. ValOf(grp[r], KeyOf(x)) = KeyContent(KeyOf(x))
      BY <2>3, ValOfKeyed DEF CatalogInv
    <2>6. k \in Nat /\ k >= 1 /\ k * B + After[c] <= Len(rec[r])
      BY <1>1, <1>3, <2>4 DEF Indices
    <2>7. KeyContent(BlockKey(ver, c, Salt[r], rec[r], k))[j] = PosContent(ver, c, rec[r], (k - 1) * B + j)
      BY <1>1, <1>3, <2>6, BlockKeyContent
    <2>8. PosContent(ver, c, rec[r], i) = PosContent(ver, c, DevRec(r), i)
      <3>1. i + After[c] <= Len(rec[r])
        BY <1>1, <1>3, <2>6
      <3> QED
        BY <1>1, <1>2, <3>1, PosContentExtend
    <2> QED
      BY <1>3, <2>2, <2>4, <2>5, <2>7, <2>8
  <1> QED
    BY <1>4, <1>5, <1>6, CellProps

-----------------------------------------------------------------------------
(* Initiation: Init => IndInv.                                             *)

THEOREM InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>0. Running = {}
    BY DEF Init, Running
  <1>1. TypeInv
    <2>1. MaxLen \in Nat /\ MaxVersions \in Nat /\ MaxVersions >= 1
          /\ MaxReplaces \in Nat
          /\ MaxFaults \in Nat /\ MaxMoves \in Nat /\ MaxPreempts \in Nat /\ MaxForgets \in Nat
          /\ MaxInFlight \in Nat
      BY Assumptions DEF Sizes
    <2>2. /\ phase \in [Requests -> {"waiting", "running", "done", "free"}]
          /\ rec \in [Requests -> Seq(Vocab)]
          /\ \A r \in Requests : Len(rec[r]) >= 1
          /\ \A r \in Requests : phase[r] \in {"waiting", "running"} => Len(rec[r]) <= MaxLen
          /\ n \in [Requests -> 0 .. MaxLen]
          /\ grp \in [Requests -> Groups]
      BY <2>1, Assumptions DEF Init, Sizes
    <2>3. /\ tab \in [Requests -> [Contexts -> [Indices -> Cell]]]
          /\ live \in [Requests -> [Contexts -> BOOLEAN]]
          /\ pval \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
          /\ lval \in [Requests -> [Contexts -> Val]]
      BY EmptyProps, ValProps DEF Init
    <2>4. /\ steps \in [Requests -> Seq(StepRec)]
          /\ \A r \in Requests : Len(steps[r]) <= MaxInFlight
      BY <2>1, EmptySeq DEF Init
    <2>5. /\ ver \in 1 .. MaxVersions
          /\ publishing \in BOOLEAN
          /\ replaces \in 0 .. MaxReplaces
          /\ faults \in 0 .. MaxFaults
          /\ moves \in 0 .. MaxMoves
          /\ preempts \in 0 .. MaxPreempts
          /\ forgets \in 0 .. MaxForgets
      BY <2>1 DEF Init
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5 DEF TypeInv
  <1>2. CatalogInv
    BY DEF Init, CatalogInv, Keyed, Published
  <1>3. ReqInv
    <2>1. \A r \in Requests : phase[r] # "running" /\ n[r] = 0 /\ steps[r] = <<>>
          /\ tab[r] = Empty /\ live[r] = NoLive /\ pval[r] = BlankTab /\ lval[r] = NoVal
      BY DEF Init
    <2> QED
      BY <2>1 DEF ReqInv
  <1>4. IsoInv
    <2>1. \A r \in Requests, c \in Contexts, k \in Indices :
            tab[r][c][k] = None /\ pval[r][c][k] = Blank
      BY EmptyProps DEF Init
    <2> QED
      BY <2>1, CellProps DEF IsoInv, SaltIsolated
  <1>5. /\ StepInv /\ Reserved /\ OwnBound /\ RefInv /\ OwnInv /\ LiveInv /\ RetainedInv
        /\ Filled /\ Windowed
    BY <1>0 DEF StepInv, Reserved, OwnBound, RefInv, OwnInv, LiveInv, RetainedInv,
                Filled, Windowed
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

-----------------------------------------------------------------------------
(* Safety follows from IndInv.                                             *)

THEOREM InvSafe == IndInv => Safety /\ TypeOK
  <1> SUFFICES ASSUME IndInv PROVE Safety /\ TypeOK
    OBVIOUS
  <1>0. /\ TypeInv /\ CatalogInv /\ ReqInv /\ IsoInv /\ StepInv /\ Reserved /\ OwnBound
        /\ RefInv /\ OwnInv /\ LiveInv /\ RetainedInv /\ Filled /\ Windowed
    BY DEF IndInv
  <1>1. TypeOK
    BY <1>0 DEF TypeInv, TypeOK
  <1>2. Coherent
    <2> SUFFICES ASSUME NEW r \in Running
                 PROVE  /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
                        /\ n[r] <= DevN(r)
                        /\ \A c \in Appended, i \in 1 .. DevN(r) :
                              (Reads(r, c, i) /\ tab[r][c][BlockOf(i)] # None)
                                  => /\ i + After[c] <= Len(DevRec(r))
                                     /\ Content(r, c, i) = PosContent(ver, c, DevRec(r), i)
                        /\ \A c \in Overwritten :
                              /\ live[r][c]
                              /\ DevN(r) <= Len(DevRec(r))
                              /\ lval[r][c] = StateAt(ver, c, DevRec(r), DevN(r))
      BY DEF Coherent
    <2>1. /\ r \in Requests /\ phase[r] = "running"
          /\ DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab) /\ Len(DevRec(r)) \in Nat
          /\ n[r] <= DevN(r) /\ DevN(r) < Len(DevRec(r))
          /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
      BY <1>0, RanStepBounds, LenProperties DEF Running
    <2>2. \A c \in Appended, i \in 1 .. DevN(r) :
            (Reads(r, c, i) /\ tab[r][c][BlockOf(i)] # None)
                => /\ i + After[c] <= Len(DevRec(r))
                   /\ Content(r, c, i) = PosContent(ver, c, DevRec(r), i)
      <3> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(r),
                          tab[r][c][BlockOf(i)] # None
                   PROVE  /\ i + After[c] <= Len(DevRec(r))
                          /\ Content(r, c, i) = PosContent(ver, c, DevRec(r), i)
        OBVIOUS
      <3>1. After[c] \in Nat /\ After[c] <= 1
        BY AfterProps DEF Appended
      <3>2. i + After[c] <= Len(DevRec(r))
        BY <2>1, <3>1
      <3> QED
        BY <1>0, <3>2, ContentHolds
    <2>3. \A c \in Overwritten :
            /\ live[r][c]
            /\ DevN(r) <= Len(DevRec(r))
            /\ lval[r][c] = StateAt(ver, c, DevRec(r), DevN(r))
      <3> SUFFICES ASSUME NEW c \in Overwritten
                   PROVE  /\ live[r][c]
                          /\ DevN(r) <= Len(DevRec(r))
                          /\ lval[r][c] = StateAt(ver, c, DevRec(r), DevN(r))
        OBVIOUS
      <3>1. c \in Contexts /\ live[r] = [x \in Contexts |-> x \in Overwritten]
        BY <1>0, <2>1 DEF ReqInv, Overwritten
      <3> QED
        BY <1>0, <2>1, <3>1 DEF LiveInv
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>3. Retained
    <2> SUFFICES ASSUME NEW r \in Running, NEW c \in Appended, NEW i \in 1 .. n[r],
                        Reads(r, c, i)
                 PROVE  /\ tab[r][c][BlockOf(i)] # None
                        /\ Content(r, c, i) # Nothing
      BY DEF Retained
    <2>1. tab[r][c][BlockOf(i)] # None
      BY <1>0 DEF RetainedInv
    <2>2. n[r] <= DevN(r) /\ n[r] \in Nat /\ DevN(r) \in Nat
      BY <1>0, RanStepBounds DEF Running, TypeInv
    <2>3. i \in 1 .. DevN(r)
      BY <2>2
    <2>4. Content(r, c, i) = PosContent(ver, c, DevRec(r), i)
      BY <1>0, <2>1, <2>3, ContentHolds
    <2> QED
      BY <2>1, <2>4, ContentNotNothing
  <1>4. Keyed /\ Published /\ Snapshotted
    BY <1>0 DEF CatalogInv, Published, Snapshotted
  <1>5. Isolated
    <2>1. \A r \in Requests, c \in Contexts : ~live[r][c] => lval[r][c] = Nothing
      <3> SUFFICES ASSUME NEW r \in Requests, NEW c \in Contexts, ~live[r][c]
                   PROVE  lval[r][c] = Nothing
        OBVIOUS
      <3>1. CASE phase[r] = "running"
        <4>1. live[r] = [x \in Contexts |-> x \in Overwritten] /\ \A x \in Appended : lval[r][x] = Nothing
          BY <1>0, <3>1 DEF ReqInv
        <4>2. c \in Appended
          BY <4>1, AppendedDisjointOverwritten
        <4> QED
          BY <4>1, <4>2
      <3>2. CASE phase[r] # "running"
        BY <1>0, <3>2, EmptyProps DEF ReqInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>0, <2>1 DEF Isolated, IsoInv
  <1>6. Placement
    <2> SUFFICES ASSUME NEW r \in Requests, NEW j \in 1 .. Len(steps[r]), steps[r][j].fwd
                 PROVE  steps[r][j].placed
      BY DEF Placement
    <2>1. CASE phase[r] = "running"
      BY <1>0, <2>1 DEF StepInv, Running
    <2>2. CASE phase[r] # "running"
      <3>1. steps[r] = <<>>
        BY <1>0, <2>2 DEF ReqInv
      <3> QED
        BY <3>1, EmptySeq
    <2> QED
      BY <2>1, <2>2
  <1>7. Released
    <2> SUFFICES ASSUME NEW r \in Requests
                 PROVE  /\ phase[r] # "running" =>
                              /\ steps[r] = <<>> \/ "PreemptStep" \in Hazards
                              /\ \A c \in Contexts, k \in Indices : tab[r][c][k] # Own
                        /\ phase[r] = "running" =>
                              \A c \in Appended, k \in Indices :
                                  tab[r][c][k] = Own => (k - 1) * B < UpperC(r, c)
      BY DEF Released
    <2>1. phase[r] # "running" => steps[r] = <<>> /\ \A c \in Contexts, k \in Indices : tab[r][c][k] # Own
      BY <1>0, EmptyProps, CellProps DEF ReqInv
    <2>2. phase[r] = "running" =>
            \A c \in Appended, k \in Indices : tab[r][c][k] = Own => (k - 1) * B < UpperC(r, c)
      BY <1>0 DEF OwnBound, Running
    <2> QED
      BY <2>1, <2>2
  <1>8. SaltIsolated
    BY <1>0 DEF IsoInv
  (* A cell holds a block or snapshot key, never a tail's. *)
  <1>9. TailPrivate
    <2> SUFFICES ASSUME NEW r \in Requests, NEW c \in Contexts, NEW k \in Indices,
                        IsRef(tab[r][c][k])
                 PROVE  KeyOf(tab[r][c][k])[3] # "tail"
      BY DEF TailPrivate
    <2>1. tab[r][c][k] \in Cell
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1, CellNoTail
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF Safety

-----------------------------------------------------------------------------
(* The invariant per request. IndInv is TypeInv, CatalogInv, and RInv of   *)
(* every request; RInv(r) reads only r's variables, ver, and whether the   *)
(* catalogue knows the keys r holds. A step that changes one request keeps *)
(* every other request's RInv by RInvFrame. A private block of r within   *)
(* its committed positions names a key some commit published, so RInv(r)   *)
(* reads the history pubs too, which only grows.                          *)

(* Every shared block r holds is named under r's isolation key (C15).      *)
SaltI(r) ==
    \A c \in Contexts, k \in Indices :
        IsRef(tab[r][c][k]) => SaltOf(KeyOf(tab[r][c][k])) = Salt[r]

ReqI(r) ==
    /\ phase[r] # "running" =>
          /\ n[r] = 0
          /\ steps[r] = <<>>
          /\ tab[r] = Empty
          /\ live[r] = NoLive
          /\ pval[r] = BlankTab
          /\ lval[r] = NoVal
    /\ phase[r] = "running" =>
          /\ n[r] < Len(rec[r])
          /\ Upper(r) <= MaxLen
          /\ live[r] = [c \in Contexts |-> c \in Overwritten]
          /\ \A c \in Appended : lval[r][c] = Nothing
          /\ \A c \in Overwritten, k \in Indices : tab[r][c][k] # Own

IsoI(r) ==
    /\ \A c \in Contexts, k \in Indices :
          tab[r][c][k] # Own => pval[r][c][k] = Blank
    /\ \A c \in Contexts, k \in Indices :
          IsRef(tab[r][c][k]) => Found(grp[r], KeyOf(tab[r][c][k]))
    /\ SaltI(r)

StepI(r) ==
    /\ \A i, j \in 1 .. Len(steps[r]) :
          (j < i /\ steps[r][i].fwd) => steps[r][j].fwd
    /\ \A j \in 1 .. Len(steps[r]) : steps[r][j].fwd => steps[r][j].placed
    /\ \A j \in 1 .. Len(steps[r]) :
          steps[r][j].fwd =>
              LET s == steps[r][j]
                  prevN == IF j = 1 THEN n[r] ELSE steps[r][j - 1].m
                  prevRec == IF j = 1 THEN rec[r] ELSE steps[r][j - 1].out
              IN
              /\ s.base = prevN
              /\ s.top = s.base + s.bound
              /\ s.base < s.m /\ s.m <= s.top
              /\ Len(s.inputs) = s.top
              /\ Len(s.out) >= Len(prevRec)
              /\ s.m < Len(s.out)
              /\ Prefix(s.out, Len(prevRec)) = prevRec
              /\ Prefix(s.out, s.m) = Prefix(s.inputs, s.m)
              /\ \A p \in (Len(prevRec) + 1) .. Len(s.out) :
                     s.out[p] = NextToken(Prefix(s.out, p - 1))

ResI(r) ==
    \A c \in Appended : \A k \in StepIndices(n[r], UpperC(r, c)) : tab[r][c][k] = Own

OwnBI(r) ==
    \A c \in Appended, k \in Indices :
        tab[r][c][k] = Own => (k - 1) * B < UpperC(r, c)

RefI(r) ==
    \A c \in Appended, k \in Indices :
        IsRef(tab[r][c][k]) =>
            /\ k * B <= n[r]
            /\ KeyOf(tab[r][c][k]) = BlockKey(ver, c, Salt[r], rec[r], k)

OwnI(r) ==
    \A c \in Appended, i \in 1 .. DevN(r) :
        tab[r][c][BlockOf(i)] = Own =>
            pval[r][c][BlockOf(i)][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)

LiveI(r) ==
    \A c \in Overwritten : lval[r][c] = StateAt(ver, c, DevRec(r), DevN(r))

RetI(r) ==
    \A c \in Appended, i \in 1 .. n[r] :
        Reads(r, c, i) => tab[r][c][BlockOf(i)] # None

FillI(r) ==
    r \notin NoWrite =>
        \A c \in Appended, k \in Indices :
            tab[r][c][k] = Own =>
                \/ k * B > n[r]
                \/ BlockKey(ver, c, Salt[r], rec[r], k) \in pubs \cup skipped

WinI(r) ==
    \A c \in Appended, k \in Indices :
        tab[r][c][k] # None => (Window[c] = 0 \/ k * B > n[r] - Window[c])

RunI(r) ==
    /\ StepI(r) /\ ResI(r) /\ OwnBI(r) /\ RefI(r)
    /\ OwnI(r) /\ LiveI(r) /\ RetI(r)
    /\ FillI(r) /\ WinI(r)

RInv(r) == ReqI(r) /\ IsoI(r) /\ (phase[r] = "running" => RunI(r))

LEMMA IndInvRInv ==
  ASSUME IndInv, NEW r \in Requests
  PROVE  RInv(r)
  <1>1. ReqI(r)
    BY DEF IndInv, ReqInv, ReqI
  <1>2. IsoI(r)
    BY DEF IndInv, IsoInv, IsoI, SaltIsolated, SaltI
  <1>3. ASSUME phase[r] = "running" PROVE RunI(r)
    <2>0. r \in Running
      BY <1>3 DEF Running
    <2>1. StepI(r)
      BY <2>0 DEF IndInv, StepInv, StepI
    <2>2. ResI(r)
      BY <2>0 DEF IndInv, Reserved, ResI
    <2>3. OwnBI(r)
      BY <2>0 DEF IndInv, OwnBound, OwnBI
    <2>4. RefI(r)
      BY <2>0 DEF IndInv, RefInv, RefI
    <2>5. OwnI(r)
      BY <2>0 DEF IndInv, OwnInv, OwnI
    <2>6. LiveI(r)
      BY <2>0 DEF IndInv, LiveInv, LiveI
    <2>7. RetI(r)
      BY <2>0 DEF IndInv, RetainedInv, RetI
    <2>8. FillI(r)
      BY <2>0 DEF IndInv, Filled, FillI
    <2>9. WinI(r)
      BY <2>0 DEF IndInv, Windowed, WinI
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9 DEF RunI
  <1> QED
    BY <1>1, <1>2, <1>3 DEF RInv

LEMMA RInvIndInvPrime ==
  ASSUME TypeInv', CatalogInv', \A r \in Requests : RInv(r)'
  PROVE  IndInv'
  <1>1. ReqInv'
    BY DEF ReqInv, RInv, ReqI
  <1>2. IsoInv'
    BY DEF IsoInv, RInv, IsoI, SaltIsolated, SaltI
  <1>3. \A r \in Running' : RunI(r)'
    BY DEF Running, RInv
  <1>4. StepInv'
    BY <1>3 DEF StepInv, RunI, StepI
  <1>5. Reserved'
    BY <1>3 DEF Reserved, RunI, ResI
  <1>6. OwnBound'
    BY <1>3 DEF OwnBound, RunI, OwnBI
  <1>7. RefInv'
    BY <1>3 DEF RefInv, RunI, RefI
  <1>8. OwnInv'
    BY <1>3 DEF OwnInv, RunI, OwnI
  <1>9. LiveInv'
    BY <1>3 DEF LiveInv, RunI, LiveI
  <1>10. RetainedInv'
    BY <1>3 DEF RetainedInv, RunI, RetI
  <1>11. Filled'
    BY <1>3 DEF Filled, RunI, FillI
  <1>12. Windowed'
    BY <1>3 DEF Windowed, RunI, WinI
  <1> QED
    BY <1>1, <1>2, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF IndInv


(* Whether a catalogue S knows key in group g; a constant operator, so     *)
(* that what the next state's catalogue knows is Known(shared', g, key).   *)
Known(S, g, key) == \E s \in S : s[1] = g /\ s[2] = key

LEMMA FoundKnown == \A g, key : Found(g, key) <=> Known(shared, g, key)
  BY DEF Found, Lookup, Known

(* A request whose variables a step leaves alone, under the same version   *)
(* and published keys that only grow, and with the next catalogue knowing  *)
(* the keys it holds, keeps RInv.                                          *)
LEMMA RInvFrame ==
  ASSUME NEW x \in Requests, RInv(x),
         phase'[x] = phase[x], rec'[x] = rec[x], n'[x] = n[x], grp'[x] = grp[x],
         tab'[x] = tab[x], live'[x] = live[x], pval'[x] = pval[x], lval'[x] = lval[x],
         steps'[x] = steps[x], ver' = ver, pubs \subseteq pubs', skipped \subseteq skipped',
         \A c \in Contexts, k \in Indices :
             IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
  PROVE  RInv(x)'
  <1>1. Upper(x)' = Upper(x) /\ \A c \in Contexts : UpperC(x, c)' = UpperC(x, c)
    BY DEF Upper, UpperC
  <1>2. Ran(x)' = Ran(x) /\ LastRan(x)' = LastRan(x)
    BY DEF Ran, LastRan
  <1>3. DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
    BY <1>2 DEF DevN, DevRec
  <1>4. \A c \in Contexts, i \in Nat : Reads(x, c, i)' = Reads(x, c, i)
    BY DEF Reads
  <1>5. ReqI(x)'
    BY <1>1 DEF RInv, ReqI
  <1>6. IsoI(x)'
    <2>1. \A c \in Contexts, k \in Indices : tab'[x][c][k] # Own => pval'[x][c][k] = Blank
      BY DEF RInv, IsoI
    <2>2. \A c \in Contexts, k \in Indices :
            IsRef(tab'[x][c][k]) => Known(shared', grp'[x], KeyOf(tab'[x][c][k]))
      OBVIOUS
    <2>3. SaltI(x)'
      BY DEF RInv, IsoI, SaltI
    <2> QED
      BY <2>1, <2>2, <2>3 DEF IsoI, Found, Lookup, Known
  <1>7. ASSUME phase'[x] = "running" PROVE RunI(x)'
    <2>0. RunI(x)
      BY <1>7 DEF RInv
    <2>1. StepI(x)'
      BY <2>0 DEF RunI, StepI
    <2>2. ResI(x)'
      BY <1>1, <2>0 DEF RunI, ResI, Appended
    <2>3. OwnBI(x)'
      BY <1>1, <2>0 DEF RunI, OwnBI, Appended
    <2>4. RefI(x)'
      BY <2>0 DEF RunI, RefI
    <2>5. OwnI(x)'
      BY <1>3, <2>0 DEF RunI, OwnI
    <2>6. LiveI(x)'
      BY <1>3, <2>0 DEF RunI, LiveI
    <2>7. RetI(x)'
      <3>1. \A c \in Appended, i \in 1 .. n[x] : Reads(x, c, i)' = Reads(x, c, i)
        BY <1>4 DEF Appended
      <3> QED
        BY <2>0, <3>1 DEF RunI, RetI
    <2>8. FillI(x)' /\ WinI(x)'
      BY <2>0 DEF RunI, FillI, WinI, Appended
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8 DEF RunI
  <1> QED
    BY <1>5, <1>6, <1>7 DEF RInv

(* A step that changes the variables of request r alone, under the same    *)
(* version and a catalogue and published keys that only grow, keeps every  *)
(* other request's RInv.                                                   *)
LEMMA OthersFrame ==
  ASSUME IndInv, NEW r \in Requests,
         \A x \in Requests \ {r} :
             /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
             /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ pval'[x] = pval[x]
             /\ lval'[x] = lval[x] /\ steps'[x] = steps[x],
         ver' = ver, shared \subseteq shared', pubs \subseteq pubs', skipped \subseteq skipped'
  PROVE  \A x \in Requests \ {r} : RInv(x)'
  <1> SUFFICES ASSUME NEW x \in Requests \ {r} PROVE RInv(x)'
    OBVIOUS
  <1>1. RInv(x)
    BY IndInvRInv
  <1>2. \A c \in Contexts, k \in Indices :
          IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
    BY <1>1 DEF RInv, IsoI, Found, Lookup, Known
  <1> QED
    BY <1>1, <1>2, RInvFrame

=============================================================================
