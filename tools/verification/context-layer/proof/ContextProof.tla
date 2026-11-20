----------------------------- MODULE ContextProof -----------------------------
(***************************************************************************)
(* Shared lemmas, initiation (Init => IndInv), and safety implication      *)
(* (IndInv => Safety) for Contexts.tla.                                    *)
(***************************************************************************)
EXTENDS ContextInductive, Integers, FiniteSetTheorems, SequenceTheorems, TLAPS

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

LEMMA BlockSlotProps ==
  ASSUME NEW i \in Nat, i >= 1, i <= MaxLen
  PROVE  /\ BlockOf(i) \in Indices
         /\ SlotOf(i) \in Slots
         /\ (BlockOf(i) - 1) * B + SlotOf(i) = i
         /\ (BlockOf(i) - 1) * B < i
         /\ i <= BlockOf(i) * B
  <1>1. B \in Nat /\ B >= 1 /\ MaxLen \in Nat /\ MaxLen >= 1
    BY Assumptions DEF Sizes
  <1>2. i - 1 \in Nat /\ MaxLen - 1 \in Nat /\ i - 1 <= MaxLen - 1
    BY <1>1
  <1>3. (i - 1) \div B \in Nat /\ (i - 1) % B \in 0 .. (B - 1) /\ (i - 1) % B \in Nat
        /\ ((i - 1) \div B) * B \in Nat
        /\ ((i - 1) \div B) * B + ((i - 1) % B) = i - 1
    BY <1>1, <1>2, DivModDef
  <1>4. ((i - 1) \div B) <= (MaxLen - 1) \div B
    BY <1>1, <1>2, DivMono
  <1>5. (MaxLen + B - 1) \div B = ((MaxLen - 1) \div B) + 1
    <2> DEFINE q == (MaxLen - 1) \div B
               r == (MaxLen - 1) % B
    <2>1. q \in Nat /\ r \in 0 .. (B - 1) /\ r \in Nat /\ q * B \in Nat /\ MaxLen - 1 = q * B + r
      BY <1>1, <1>2, DivModDef
    <2> HIDE DEF q, r
    <2>2. (q + 1) * B = q * B + B /\ (q + 1) * B \in Nat
      BY <1>1, <2>1, MulStep1
    <2>3. MaxLen + B - 1 \in Nat /\ q + 1 \in Nat /\ MaxLen + B - 1 = (q + 1) * B + r
      BY <1>1, <2>1, <2>2
    <2>4. (MaxLen + B - 1) \div B = q + 1
      BY <1>1, <2>1, <2>3, DivModUnique
    <2> QED
      BY <2>4 DEF q
  <1>6. BlockOf(i) \in Indices
    BY <1>1, <1>3, <1>4, <1>5 DEF BlockOf, Indices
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
  ASSUME NEW base \in 0 .. MaxLen, NEW top \in 0 .. MaxLen,
         NEW i \in (base + 1) .. top
  PROVE  BlockOf(i) \in StepIndices(base, top)
  <1>1. B \in Nat /\ B >= 1 /\ MaxLen \in Nat /\ MaxLen >= 1 /\ base \in Nat /\ top \in Nat
    BY Assumptions DEF Sizes
  <1>2. i \in Nat /\ i >= 1 /\ i <= MaxLen /\ base < i /\ i <= top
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
  ASSUME NEW base \in 0 .. MaxLen, NEW top \in 0 .. MaxLen,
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

-----------------------------------------------------------------------------
(* Sequence and Prefix lemmas.                                             *)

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

LEMMA SubSeqBlockProps ==
  ASSUME NEW s \in Seq(Vocab), NEW k \in Indices, k * B <= Len(s)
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

-----------------------------------------------------------------------------
(* Keys, contents, and non-Nothing lemmas.                                 *)

LEMMA KeyVersionDesign == \A v : KeyVersion(v) = v
  BY Assumptions DEF KeyVersion, Design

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

LEMMA BlockKeyContent ==
  ASSUME NEW v \in 1 .. ver, NEW c \in Appended, NEW s \in Seq(Vocab),
         NEW k \in Indices, k * B <= Len(s)
  PROVE  /\ ValidKey(BlockKey(v, c, s, k))
         /\ \A j \in Slots :
               KeyContent(BlockKey(v, c, s, k))[j] = PosContent(v, c, s, (k - 1) * B + j)
  <1>1. B \in Nat /\ B >= 1 /\ k \in Nat /\ k >= 1 /\ k - 1 \in Nat /\ ByContent[c] \in BOOLEAN
    BY Assumptions DEF Sizes, Indices, Appended
  <1>2. CASE ByContent[c]
    <2> DEFINE x == SubSeq(s, (k - 1) * B + 1, k * B)
               key == BlockKey(v, c, s, k)
    <2>1. key = <<v, c, "content", x>>
      BY <1>2, KeyVersionDesign DEF BlockKey
    <2>2. x \in Seq(Vocab) /\ Len(x) = B /\ \A j \in Slots : x[j] = s[(k - 1) * B + j]
      BY SubSeqBlockProps
    <2>3. ValidKey(key)
      BY <1>2, <2>1, <2>2 DEF ValidKey, Appended
    <2>4. \A j \in Slots : KeyContent(key)[j] = PosContent(v, c, s, (k - 1) * B + j)
      <3> SUFFICES ASSUME NEW j \in Slots
                   PROVE  KeyContent(key)[j] = PosContent(v, c, s, (k - 1) * B + j)
        OBVIOUS
      <3>1. KeyContent(key)[j] = <<v, c, <<x[j]>>>>
        BY <2>1 DEF KeyContent
      <3>2. PosContent(v, c, s, (k - 1) * B + j) = <<v, c, <<s[(k - 1) * B + j]>>>>
        BY <1>2 DEF PosContent
      <3> QED
        BY <2>2, <3>1, <3>2
    <2> QED
      BY <2>3, <2>4
  <1>3. CASE ~ByContent[c]
    <2> DEFINE x == Prefix(s, k * B)
               key == BlockKey(v, c, s, k)
    <2>1. key = <<v, c, "prefix", x>>
      BY <1>3, KeyVersionDesign DEF BlockKey
    <2>2. x \in Seq(Vocab) /\ Len(x) = k * B
      BY <1>1, PrefixProps
    <2>3. (k * B) >= B /\ (k * B) % B = 0
      <3>1. (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B /\ k * B >= B
        BY <1>1, MulSub1
      <3>2. 0 \in 0 .. (B - 1) /\ k * B = k * B + 0
        BY <1>1, <3>1
      <3>3. (k * B) % B = 0
        BY <1>1, <3>1, <3>2, DivModUnique
      <3> QED
        BY <3>1, <3>3
    <2>4. ValidKey(key)
      BY <1>3, <2>1, <2>2, <2>3 DEF ValidKey, Appended
    <2>5. \A j \in Slots : KeyContent(key)[j] = PosContent(v, c, s, (k - 1) * B + j)
      <3> SUFFICES ASSUME NEW j \in Slots
                   PROVE  KeyContent(key)[j] = PosContent(v, c, s, (k - 1) * B + j)
        OBVIOUS
      <3>1. j \in Nat /\ j >= 1 /\ j <= B
        BY <1>1 DEF Slots
      <3>2. Len(x) - B + j = (k - 1) * B + j
        BY <1>1, <2>2, <3>1
      <3>3. Prefix(x, (k - 1) * B + j) = Prefix(s, (k - 1) * B + j)
        BY <1>1, <3>1, PrefixOfPrefix
      <3>4. KeyContent(key)[j] = <<v, c, Prefix(x, Len(x) - B + j)>>
        BY <2>1 DEF KeyContent
      <3>5. PosContent(v, c, s, (k - 1) * B + j) = <<v, c, Prefix(s, (k - 1) * B + j)>>
        BY <1>3 DEF PosContent
      <3> QED
        BY <3>2, <3>3, <3>4, <3>5
    <2> QED
      BY <2>4, <2>5
  <1> QED
    BY <1>1, <1>2, <1>3

LEMMA SnapKeyContent ==
  ASSUME NEW v \in 1 .. ver, NEW c \in Overwritten, NEW s \in Seq(Vocab),
         NEW d \in Nat, d >= B, d % B = 0, d <= Len(s), Prefix(s, d) \in ever
  PROVE  /\ ValidKey(SnapKey(v, c, s, d))
         /\ KeyContent(SnapKey(v, c, s, d)) = [j \in Slots |-> IF j = 1 THEN StateAt(v, c, s, d) ELSE Nothing]
  <1>1. SnapKey(v, c, s, d) = <<v, c, "snapshot", Prefix(s, d)>>
    BY KeyVersionDesign DEF SnapKey
  <1>2. Prefix(s, d) \in Seq(Vocab) /\ Len(Prefix(s, d)) = d
    BY PrefixProps
  <1>3. ValidKey(SnapKey(v, c, s, d))
    BY <1>1, <1>2 DEF ValidKey, Overwritten
  <1>4. KeyContent(SnapKey(v, c, s, d)) = [j \in Slots |-> IF j = 1 THEN StateAt(v, c, s, d) ELSE Nothing]
    BY <1>1 DEF KeyContent, StateAt
  <1> QED
    BY <1>3, <1>4

-----------------------------------------------------------------------------
(* Finite set and cardinality helpers.                                     *)

LEMMA AtMostOne ==
  ASSUME NEW S, IsFiniteSet(S), \A x, y \in S : x = y
  PROVE  Cardinality(S) <= 1
  <1>1. CASE S = {}
    BY <1>1, FS_EmptySet
  <1>2. CASE S # {}
    <2>1. PICK a \in S : TRUE
      BY <1>2
    <2>2. S = {a}
      BY <2>1
    <2>3. Cardinality({a}) = 1
      BY FS_Singleton
    <2> QED
      BY <2>2, <2>3
  <1> QED
    BY <1>1, <1>2

LEMMA CardImageBound ==
  ASSUME NEW A, NEW Bset, IsFiniteSet(A), NEW f \in [A -> Bset]
  PROVE  LET Im == {f[x] : x \in A} IN
         /\ IsFiniteSet(Im)
         /\ Cardinality(Im) <= Cardinality(A)
  <1> DEFINE Op(x) == f[x]
  <1>1. IsFiniteSet({Op(x) : x \in A}) /\ Cardinality({Op(x) : x \in A}) <= Cardinality(A)
    BY FS_Image
  <1> QED
    BY <1>1

LEMMA CardSubsetBound ==
  ASSUME NEW S, NEW T, IsFiniteSet(T), S \subseteq T
  PROVE  IsFiniteSet(S) /\ Cardinality(S) <= Cardinality(T)
  BY FS_Subset

LEMMA CardUnionBound ==
  ASSUME NEW S, NEW T, IsFiniteSet(S), IsFiniteSet(T)
  PROVE  IsFiniteSet(S \cup T) /\ Cardinality(S \cup T) <= Cardinality(S) + Cardinality(T)
  <1>1. IsFiniteSet(S \cup T)
        /\ Cardinality(S \cup T) = Cardinality(S) + Cardinality(T) - Cardinality(S \cap T)
    BY FS_Union
  <1>2. IsFiniteSet(S \cap T)
    BY FS_Subset
  <1>3. Cardinality(S \cap T) \in Nat /\ Cardinality(S \cup T) \in Nat
        /\ Cardinality(S) \in Nat /\ Cardinality(T) \in Nat
    BY <1>1, <1>2, FS_CardinalityType
  <1> QED
    BY <1>1, <1>3

LEMMA UsedMonotone ==
  ASSUME NEW bs1 \in [Blocks -> {"free", "private", "shared"}],
         NEW bg1 \in [Blocks -> Groups \cup {None}],
         NEW bs2 \in [Blocks -> {"free", "private", "shared"}],
         NEW bg2 \in [Blocks -> Groups \cup {None}],
         NEW g \in Groups,
         {b \in Blocks : bs2[b] # "free" /\ bg2[b] = g}
           \subseteq {b \in Blocks : bs1[b] # "free" /\ bg1[b] = g}
  PROVE  Cardinality({b \in Blocks : bs2[b] # "free" /\ bg2[b] = g})
           <= Cardinality({b \in Blocks : bs1[b] # "free" /\ bg1[b] = g})
  <1>1. IsFiniteSet({b \in Blocks : bs1[b] # "free" /\ bg1[b] = g})
    BY Assumptions, FS_Subset DEF Sizes
  <1> QED
    BY <1>1, FS_Subset

LEMMA UsedGrowBound ==
  ASSUME NEW bs1 \in [Blocks -> {"free", "private", "shared"}],
         NEW bg1 \in [Blocks -> Groups \cup {None}],
         NEW bs2 \in [Blocks -> {"free", "private", "shared"}],
         NEW bg2 \in [Blocks -> Groups \cup {None}],
         NEW g \in Groups, NEW A, IsFiniteSet(A), NEW f \in [A -> Blocks],
         {b \in Blocks : bs2[b] # "free" /\ bg2[b] = g}
           \subseteq {b \in Blocks : bs1[b] # "free" /\ bg1[b] = g} \cup {f[x] : x \in A}
  PROVE  Cardinality({b \in Blocks : bs2[b] # "free" /\ bg2[b] = g})
           <= Cardinality({b \in Blocks : bs1[b] # "free" /\ bg1[b] = g}) + Cardinality(A)
  <1> DEFINE U1 == {b \in Blocks : bs1[b] # "free" /\ bg1[b] = g}
             U2 == {b \in Blocks : bs2[b] # "free" /\ bg2[b] = g}
             Im == {f[x] : x \in A}
  <1>1. IsFiniteSet(U1) /\ IsFiniteSet(Im) /\ Cardinality(Im) <= Cardinality(A)
    BY Assumptions, FS_Subset, CardImageBound DEF Sizes
  <1>2. IsFiniteSet(U1 \cup Im) /\ Cardinality(U1 \cup Im) <= Cardinality(U1) + Cardinality(Im)
    BY <1>1, CardUnionBound
  <1>3. Cardinality(U2) <= Cardinality(U1 \cup Im)
    BY <1>2, FS_Subset
  <1>4. Cardinality(U1) \in Nat /\ Cardinality(U2) \in Nat /\ Cardinality(Im) \in Nat
        /\ Cardinality(A) \in Nat /\ Cardinality(U1 \cup Im) \in Nat
    BY <1>1, <1>2, Assumptions, FS_Subset, FS_CardinalityType DEF Sizes
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4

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

-----------------------------------------------------------------------------
(* Helper: Holds / Held / Lookup / TheBlock consequences of IndInv.        *)

LEMMA HeldDef ==
  ASSUME NEW r \in Requests, NEW b
  PROVE  b \in Held(r) <=> (b # None /\ Holds(r, b))
  <1>1. b \in {tab[r][x[1]][x[2]] : x \in Contexts \X Indices}
        <=> \E c \in Contexts, k \in Indices : tab[r][c][k] = b
    <2>1. (b \in {tab[r][x[1]][x[2]] : x \in Contexts \X Indices})
          => \E c \in Contexts, k \in Indices : tab[r][c][k] = b
      <3> SUFFICES ASSUME b \in {tab[r][x[1]][x[2]] : x \in Contexts \X Indices}
                   PROVE  \E c \in Contexts, k \in Indices : tab[r][c][k] = b
        OBVIOUS
      <3>1. PICK x \in Contexts \X Indices : tab[r][x[1]][x[2]] = b
        OBVIOUS
      <3>2. x[1] \in Contexts /\ x[2] \in Indices
        BY <3>1
      <3> QED
        BY <3>1, <3>2
    <2>2. (\E c \in Contexts, k \in Indices : tab[r][c][k] = b)
          => b \in {tab[r][x[1]][x[2]] : x \in Contexts \X Indices}
      <3> SUFFICES ASSUME \E c \in Contexts, k \in Indices : tab[r][c][k] = b
                   PROVE  b \in {tab[r][x[1]][x[2]] : x \in Contexts \X Indices}
        OBVIOUS
      <3>1. PICK c \in Contexts, k \in Indices : tab[r][c][k] = b
        OBVIOUS
      <3>2. <<c, k>> \in Contexts \X Indices /\ tab[r][<<c, k>>[1]][<<c, k>>[2]] = b
        BY <3>1
      <3> QED
        BY <3>2
    <2> QED
      BY <2>1, <2>2
  <1>2. b \in {live[r][c] : c \in Contexts}
        <=> \E c \in Contexts : live[r][c] = b
    OBVIOUS
  <1> QED
    BY <1>1, <1>2 DEF Held, Holds

LEMMA HoldsInHeld ==
  ASSUME TypeInv, NEW r \in Requests, NEW b \in Blocks
  PROVE  Holds(r, b) <=> b \in Held(r)
  <1>1. b # None
    BY Assumptions DEF Sizes
  <1> QED
    BY <1>1, HeldDef

LEMMA TheBlockProps ==
  ASSUME BlockInv, NEW g \in Groups, NEW key, Found(g, key)
  PROVE  LET b == TheBlock(g, key) IN
         /\ b \in Blocks
         /\ bstate[b] = "shared"
         /\ bgrp[b] = g
         /\ bkey[b] = key
         /\ ValidKey(key)
         /\ bval[b] = KeyContent(key)
  <1>1. \E b \in Lookup(g, key) : TRUE
    BY DEF Found
  <1>2. TheBlock(g, key) \in Lookup(g, key)
    BY <1>1 DEF TheBlock
  <1> QED
    BY <1>2 DEF Lookup, BlockInv

LEMMA AppendedDisjointOverwritten ==
  /\ Appended \cap Overwritten = {}
  /\ Appended \cup Overwritten = Contexts
  /\ IsFiniteSet(Appended)
  /\ IsFiniteSet(Overwritten)
  BY Assumptions, FS_Subset DEF Sizes, Appended, Overwritten

LEMMA IndicesFinite == IsFiniteSet(Indices)
  <1>1. B \in Nat /\ B >= 1 /\ MaxLen \in Nat /\ MaxLen >= 1
    BY Assumptions DEF Sizes
  <1>2. (MaxLen + B - 1) \div B \in Nat
    BY <1>1
  <1> QED
    BY <1>2, FS_Interval DEF Indices

-----------------------------------------------------------------------------
(* Initiation: Init => IndInv.                                             *)

THEOREM InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>1. TypeInv
    <2>1. B \in Nat /\ B >= 1 /\ MaxLen \in Nat /\ MaxLen >= 1
          /\ MaxVersions \in Nat /\ MaxVersions >= 1
          /\ MaxFaults \in Nat /\ MaxMoves \in Nat /\ MaxPreempts \in Nat
      BY Assumptions DEF Sizes
    <2>2. /\ phase \in [Requests -> {"waiting", "running", "done"}]
          /\ rec \in [Requests -> Seq(Vocab)]
          /\ \A r \in Requests : Len(rec[r]) >= 1
          /\ \A r \in Requests : phase[r] # "done" => Len(rec[r]) <= MaxLen
          /\ n \in [Requests -> 0 .. MaxLen]
          /\ grp \in [Requests -> Groups]
      BY <2>1, Assumptions DEF Init, Sizes
    <2>3. /\ tab \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
          /\ live \in [Requests -> [Contexts -> Blocks \cup {None}]]
      BY DEF Init, NoTab, Empty, NoLive
    <2>4. /\ DOMAIN step = Requests
          /\ \A r \in Requests :
                /\ step[r].on \in BOOLEAN
                /\ step[r].base \in 0 .. MaxLen
                /\ step[r].top \in 0 .. MaxLen
                /\ step[r].inputs \in Seq(Vocab)
                /\ step[r].fwd \in BOOLEAN
                /\ step[r].blk \in [Appended -> [Indices -> Blocks \cup {None}]]
      BY <2>1 DEF Init, NoStep
    <2>5. /\ bstate \in [Blocks -> {"free", "private", "shared"}]
          /\ DOMAIN bkey = Blocks
          /\ DOMAIN bval = Blocks
          /\ \A b \in Blocks : DOMAIN bval[b] = Slots
          /\ bgrp \in [Blocks -> Groups \cup {None}]
          /\ ver \in 1 .. MaxVersions
          /\ faults \in 0 .. MaxFaults
          /\ moves \in 0 .. MaxMoves
          /\ preempts \in 0 .. MaxPreempts
          /\ ever \subseteq Seq(Vocab)
      BY <2>1 DEF Init, Blank
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5 DEF TypeInv
  <1>2. BlockInv
    BY DEF Init, BlockInv
  <1>3. ReqInv
    BY DEF Init, ReqInv, NoTab, NoStep
  <1>4. StepInv
    BY DEF Init, StepInv, NoStep
  <1>5. ContentInv
    BY DEF Init, ContentInv, Running
  <1>6. RetainedInv
    BY DEF Init, RetainedInv, Running
  <1>7. PrivUnique
    <2>1. \A b \in Blocks : bstate[b] = "free"
      BY DEF Init
    <2>2. \A r \in Requests, c \in Contexts : live[r][c] = None
      BY DEF Init, NoLive
    <2>3. \A r \in Requests, c \in Contexts, k \in Indices : tab[r][c][k] = None
      BY DEF Init, NoTab, Empty
    <2> QED
      BY <2>1, <2>2, <2>3 DEF PrivUnique, Appended, Overwritten
  <1>8. Bounded
    <2> SUFFICES ASSUME NEW g \in Groups PROVE Used(g) <= Cap[g]
      BY DEF Bounded
    <2>1. {b \in Blocks : bstate[b] # "free" /\ bgrp[b] = g} = {}
      BY DEF Init
    <2>2. Used(g) = 0
      BY <2>1, FS_EmptySet DEF Used
    <2>3. Cap[g] \in Nat
      BY Assumptions DEF Sizes
    <2> QED
      BY <2>2, <2>3
  <1>9. FcnInv
    <2>1. NoStep \in [on : BOOLEAN, base : 0 .. MaxLen, top : 0 .. MaxLen,
                      inputs : Seq(Vocab), fwd : BOOLEAN,
                      blk : [Appended -> [Indices -> Blocks \cup {None}]]]
      BY Assumptions, EmptySeq DEF Sizes, NoStep
    <2> QED
      BY <2>1 DEF Init, Blank, FcnInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF IndInv

-----------------------------------------------------------------------------
(* Safety follows from IndInv.                                             *)

THEOREM InvSafe == IndInv => Safety /\ TypeOK
  <1> SUFFICES ASSUME IndInv PROVE Safety /\ TypeOK
    OBVIOUS
  <1>1. TypeOK
    BY DEF IndInv, TypeInv, TypeOK
  <1>2. Coherent
    <2> SUFFICES ASSUME NEW r \in Running
                 PROVE  /\ \A c \in Appended, i \in 1 .. n[r] :
                              (Reads(r, c, i) /\ tab[r][c][BlockOf(i)] # None)
                                  => /\ i <= Len(rec[r])
                                     /\ bval[tab[r][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, rec[r], i)
                        /\ \A c \in Overwritten :
                              /\ live[r][c] # None
                              /\ IF step[r].on /\ step[r].fwd
                                 THEN bval[live[r][c]][1] = StateAt(ver, c, step[r].inputs, step[r].top)
                                 ELSE /\ n[r] <= Len(rec[r])
                                      /\ bval[live[r][c]][1] = StateAt(ver, c, rec[r], n[r])
      BY DEF Coherent
    <2>1. r \in Requests /\ phase[r] = "running"
      BY DEF Running
    <2>2. n[r] < Len(rec[r]) /\ Len(rec[r]) \in Nat /\ n[r] \in 0 .. MaxLen
      BY <2>1 DEF IndInv, TypeInv, ReqInv
    <2>3. \A c \in Overwritten : live[r][c] # None
      BY <2>1, Assumptions DEF IndInv, ReqInv, Sizes
    <2> QED
      BY <2>1, <2>2, <2>3 DEF IndInv, ContentInv
  <1>3. Retained
    <2> SUFFICES ASSUME NEW r \in Running, NEW c \in Appended, NEW i \in 1 .. n[r],
                        Reads(r, c, i)
                 PROVE  LET b == tab[r][c][BlockOf(i)] IN
                        b # None /\ bstate[b] # "free" /\ bval[b][SlotOf(i)] # Nothing
      BY DEF Retained
    <2>1. r \in Requests /\ phase[r] = "running" /\ n[r] \in 0 .. MaxLen /\ MaxLen \in Nat
      BY Assumptions DEF Running, IndInv, TypeInv, Sizes
    <2>2. i \in Nat /\ i >= 1 /\ i <= MaxLen
      BY <2>1
    <2>3. BlockOf(i) \in Indices /\ SlotOf(i) \in Slots
      BY <2>2, BlockSlotProps
    <2> DEFINE b == tab[r][c][BlockOf(i)]
    <2>4. b # None
      BY DEF IndInv, RetainedInv
    <2>5. bstate[b] # "free"
      BY <2>1, <2>3, <2>4 DEF IndInv, ReqInv
    <2>6. bval[b][SlotOf(i)] = PosContent(ver, c, rec[r], i)
      BY <2>4 DEF IndInv, ContentInv
    <2>7. bval[b][SlotOf(i)] # Nothing
      BY <2>6, ContentNotNothing
    <2> QED
      BY <2>4, <2>5, <2>7
  <1>4. Keyed
    BY DEF IndInv, BlockInv, Keyed
  <1>5. Snapshotted
    BY DEF IndInv, BlockInv, ValidKey, Snapshotted
  <1>6. Isolated
    <2>1. \A b \in Blocks : bstate[b] = "private" => Cardinality(HoldersOf(b)) <= 1
      <3> SUFFICES ASSUME NEW b \in Blocks, bstate[b] = "private"
                   PROVE  Cardinality(HoldersOf(b)) <= 1
        OBVIOUS
      <3>1. IsFiniteSet(HoldersOf(b))
        BY Assumptions, FS_Subset DEF Sizes, HoldersOf
      <3>2. \A r1, r2 \in HoldersOf(b) : r1 = r2
        BY DEF IndInv, PrivUnique, HoldersOf
      <3> QED
        BY <3>1, <3>2, AtMostOne
    <2>2. \A r \in Requests : \A b \in Held(r) : bstate[b] # "free" /\ bgrp[b] = grp[r]
      <3> SUFFICES ASSUME NEW r \in Requests, NEW b \in Held(r)
                   PROVE  bstate[b] # "free" /\ bgrp[b] = grp[r]
        OBVIOUS
      <3>1. b # None /\ Holds(r, b)
        BY HeldDef
      <3>2. CASE \E c \in Contexts, k \in Indices : tab[r][c][k] = b
        <4>1. PICK c \in Contexts, k \in Indices : tab[r][c][k] = b
          BY <3>2
        <4>2. phase[r] = "running"
          BY <3>1, <4>1 DEF IndInv, ReqInv, Empty
        <4>3. c \in Appended \/ c \in Overwritten
          BY AppendedDisjointOverwritten
        <4> QED
          BY <3>1, <4>1, <4>2, <4>3 DEF IndInv, ReqInv
      <3>3. CASE \E c \in Contexts : live[r][c] = b
        <4>1. PICK c \in Contexts : live[r][c] = b
          BY <3>3
        <4>2. phase[r] = "running"
          BY <3>1, <4>1 DEF IndInv, ReqInv, NoLive
        <4>3. c \in Appended \/ c \in Overwritten
          BY AppendedDisjointOverwritten
        <4> QED
          BY <3>1, <4>1, <4>2, <4>3 DEF IndInv, ReqInv
      <3> QED
        BY <3>1, <3>2, <3>3 DEF Holds
    <2>3. \A r \in Requests :
            step[r].on =>
                \A c \in Appended, k \in StepIndices(step[r].base, step[r].top) :
                    LET b == step[r].blk[c][k] IN
                    b # None /\ bstate[b] = "private" /\ HoldersOf(b) = {r}
      <3> SUFFICES ASSUME NEW r \in Requests, step[r].on,
                          NEW c \in Appended, NEW k \in StepIndices(step[r].base, step[r].top)
                   PROVE  LET b == step[r].blk[c][k] IN
                          b # None /\ bstate[b] = "private" /\ HoldersOf(b) = {r}
        OBVIOUS
      <3> DEFINE b == step[r].blk[c][k]
      <3>1. k \in Indices /\ c \in Contexts
        BY DEF StepIndices, Appended
      <3>2. b = tab[r][c][k] /\ b # None /\ bstate[b] = "private"
        BY <3>1 DEF IndInv, StepInv
      <3>3. b \in Blocks
        BY <3>1, <3>2 DEF IndInv, TypeInv
      <3>4. Holds(r, b)
        BY <3>1, <3>2 DEF Holds
      <3>5. HoldersOf(b) = {r}
        BY <3>2, <3>3, <3>4 DEF HoldersOf, IndInv, PrivUnique
      <3> QED
        BY <3>2, <3>5
    <2> QED
      BY <2>1, <2>2, <2>3 DEF Isolated
  <1>7. Bounded
    BY DEF IndInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Safety

=============================================================================
