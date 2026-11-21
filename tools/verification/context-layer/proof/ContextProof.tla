----------------------------- MODULE ContextProof -----------------------------
(***************************************************************************)
(* Shared lemmas, initiation (Init => IndInv), and safety implication      *)
(* (IndInv => Safety) for Contexts.tla (multi-step in-flight queue model). *)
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
(* Ran, LastRan, DevN, DevRec, and PartialBlockReserved lemmas.            *)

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
  <1>1. r \in Requests /\ phase[r] = "running" /\ n[r] \in 0 .. MaxLen /\ n[r] \in Nat
        /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ n[r] < Len(rec[r])
        /\ SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat /\ Upper(r) <= MaxLen /\ MaxLen \in Nat
        /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
        /\ LastRan(r) \in 0 .. Len(steps[r])
        /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    BY RanPrefix, UpperProps, LenProperties, Assumptions DEF Running, TypeInv, ReqInv, Sizes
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

LEMMA PartialBlockReserved ==
  ASSUME TypeInv, ReqInv, RetainedInv, NEW r \in Running,
         NEW c \in Appended, NEW k \in StepIndices(n[r], n[r])
  PROVE  tab[r][c][k] # None /\ bstate[tab[r][c][k]] = "private"
  <1>1. r \in Requests /\ phase[r] = "running" /\ n[r] \in Nat
        /\ B \in Nat /\ B >= 1 /\ k \in Indices /\ k \in Nat /\ k >= 1
        /\ (k - 1) * B < n[r] /\ k * B > n[r]
        /\ Window[c] \in Nat
    BY Assumptions DEF Running, TypeInv, Sizes, StepIndices, Indices, Appended
  <1>2. (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B
    BY <1>1, MulSub1
  <1>3. n[r] >= 1 /\ n[r] \in 1 .. n[r]
    BY <1>1, <1>2
  <1>4. BlockOf(n[r]) = k
    <2>1. n[r] - (k - 1) * B \in Slots
      BY <1>1, <1>2 DEF Slots
    <2>2. (k - 1) * B + (n[r] - (k - 1) * B) = n[r]
      BY <1>1, <1>2
    <2> QED
      BY <1>1, <2>1, <2>2, BlockSlotUnique
  <1>5. Reads(r, c, n[r])
    BY <1>1 DEF Reads
  <1>6. tab[r][c][k] # None
    BY <1>3, <1>4, <1>5 DEF RetainedInv
  <1> QED
    BY <1>1, <1>6 DEF ReqInv

LEMMA PartialBlockReservedPrime ==
  ASSUME TypeInv', ReqInv', RetainedInv', NEW r \in Running',
         NEW c \in Appended, NEW k \in StepIndices(n'[r], n'[r])
  PROVE  tab'[r][c][k] # None /\ bstate'[tab'[r][c][k]] = "private"
  <1>1. r \in Requests /\ phase'[r] = "running" /\ n'[r] \in Nat
        /\ B \in Nat /\ B >= 1 /\ k \in Indices /\ k \in Nat /\ k >= 1
        /\ (k - 1) * B < n'[r] /\ k * B > n'[r]
        /\ Window[c] \in Nat
    BY Assumptions DEF Running, TypeInv, Sizes, StepIndices, Indices, Appended
  <1>2. (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B
    BY <1>1, MulSub1
  <1>3. n'[r] >= 1 /\ n'[r] \in 1 .. n'[r]
    BY <1>1, <1>2
  <1>4. BlockOf(n'[r]) = k
    <2>1. n'[r] - (k - 1) * B \in Slots
      BY <1>1, <1>2 DEF Slots
    <2>2. (k - 1) * B + (n'[r] - (k - 1) * B) = n'[r]
      BY <1>1, <1>2
    <2> QED
      BY <1>1, <2>1, <2>2, BlockSlotUnique
  <1>5. Reads(r, c, n[r])'
    BY <1>1 DEF Reads
  <1>6. tab'[r][c][k] # None
    BY <1>3, <1>4, <1>5 DEF RetainedInv, Reads
  <1> QED
    BY <1>1, <1>6 DEF ReqInv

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
  ASSUME NEW v, NEW c \in Appended, NEW s \in Seq(Vocab),
         NEW k \in Indices, k * B <= Len(s)
  PROVE  \A j \in Slots :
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
    <2> DEFINE x == Prefix(s, k * B)
               key == BlockKey(v, c, s, k)
    <2>1. key = <<v, c, "prefix", x>>
      BY <1>3, KeyVersionDesign DEF BlockKey
    <2>2. x \in Seq(Vocab) /\ Len(x) = k * B
      BY <1>1, PrefixProps
    <2>3. SUFFICES ASSUME NEW j \in Slots
                   PROVE  KeyContent(key)[j] = PosContent(v, c, s, (k - 1) * B + j)
      OBVIOUS
    <2>4. j \in Nat /\ j >= 1 /\ j <= B
      BY <1>1 DEF Slots
    <2>5. Len(x) - B + j = (k - 1) * B + j
      BY <1>1, <2>2, <2>4
    <2>6. Prefix(x, (k - 1) * B + j) = Prefix(s, (k - 1) * B + j)
      BY <1>1, <2>4, PrefixOfPrefix
    <2>7. KeyContent(key)[j] = <<v, c, Prefix(x, Len(x) - B + j)>>
      BY <2>1 DEF KeyContent
    <2>8. PosContent(v, c, s, (k - 1) * B + j) = <<v, c, Prefix(s, (k - 1) * B + j)>>
      BY <1>3 DEF PosContent
    <2> QED
      BY <2>5, <2>6, <2>7, <2>8
  <1> QED
    BY <1>1, <1>2, <1>3

LEMMA BlockKeyValid ==
  ASSUME NEW v_max \in Nat, NEW v \in 1 .. v_max, NEW ev,
         NEW c \in Appended, NEW s \in Seq(Vocab),
         NEW k \in Indices, k * B <= Len(s),
         ~ByContent[c] => Prefix(s, k * B) \in ev
  PROVE  ValidKeyAt(BlockKey(v, c, s, k), v_max, ev)
  <1>1. B \in Nat /\ B >= 1 /\ k \in Nat /\ k >= 1 /\ k - 1 \in Nat /\ ByContent[c] \in BOOLEAN
    BY Assumptions DEF Sizes, Indices, Appended
  <1>2. CASE ByContent[c]
    <2> DEFINE x == SubSeq(s, (k - 1) * B + 1, k * B)
               key == BlockKey(v, c, s, k)
    <2>1. key = <<v, c, "content", x>>
      BY <1>2, KeyVersionDesign DEF BlockKey
    <2>2. x \in Seq(Vocab) /\ Len(x) = B
      BY SubSeqBlockProps
    <2> QED
      BY <1>2, <2>1, <2>2 DEF ValidKeyAt, Appended
  <1>3. CASE ~ByContent[c]
    <2> DEFINE x == Prefix(s, k * B)
               key == BlockKey(v, c, s, k)
    <2>1. key = <<v, c, "prefix", x>>
      BY <1>3, KeyVersionDesign DEF BlockKey
    <2>2. x \in Seq(Vocab) /\ Len(x) = k * B /\ x \in ev
      BY <1>1, <1>3, PrefixProps
    <2>3. (k * B) >= B /\ (k * B) % B = 0
      <3>1. (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B /\ k * B >= B
        BY <1>1, MulSub1
      <3>2. 0 \in 0 .. (B - 1) /\ k * B = k * B + 0
        BY <1>1, <3>1
      <3>3. (k * B) % B = 0
        BY <1>1, <3>1, <3>2, DivModUnique
      <3> QED
        BY <3>1, <3>3
    <2> QED
      BY <1>3, <2>1, <2>2, <2>3 DEF ValidKeyAt, Appended
  <1> QED
    BY <1>1, <1>2, <1>3

LEMMA SnapKeyContent ==
  ASSUME NEW v_max \in Nat, NEW v \in 1 .. v_max, NEW ev,
         NEW c \in Overwritten, NEW s \in Seq(Vocab),
         NEW d \in Nat, d >= B, d % B = 0, d <= Len(s), Prefix(s, d) \in ev
  PROVE  /\ ValidKeyAt(SnapKey(v, c, s, d), v_max, ev)
         /\ KeyContent(SnapKey(v, c, s, d)) = [j \in Slots |-> IF j = 1 THEN StateAt(v, c, s, d) ELSE Nothing]
  <1>1. SnapKey(v, c, s, d) = <<v, c, "snapshot", Prefix(s, d)>>
    BY KeyVersionDesign DEF SnapKey
  <1>2. Prefix(s, d) \in Seq(Vocab) /\ Len(Prefix(s, d)) = d
    BY PrefixProps
  <1>3. ValidKeyAt(SnapKey(v, c, s, d), v_max, ev)
    BY <1>1, <1>2 DEF ValidKeyAt, Overwritten
  <1>4. KeyContent(SnapKey(v, c, s, d)) = [j \in Slots |-> IF j = 1 THEN StateAt(v, c, s, d) ELSE Nothing]
    BY <1>1 DEF KeyContent, StateAt
  <1> QED
    BY <1>3, <1>4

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
          /\ MaxBound \in Nat /\ MaxInFlight \in Nat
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
    <2>4. /\ steps \in [Requests -> Seq(StepRec)]
          /\ \A r \in Requests : Len(steps[r]) <= MaxInFlight
      BY <2>1, EmptySeq DEF Init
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
    BY DEF Init, ReqInv, NoTab
  <1>4. StepInv
    BY DEF Init, StepInv, Running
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
    BY DEF Init, Blank, FcnInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF IndInv

-----------------------------------------------------------------------------
(* Safety follows from IndInv (C1-C6, C9 Reserved, C10 Published, C12      *)
(* Released, and TypeOK).                                                  *)

THEOREM InvSafe == IndInv => Safety /\ TypeOK
  <1> SUFFICES ASSUME IndInv PROVE Safety /\ TypeOK
    OBVIOUS
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>1. TypeOK
    BY <1>0 DEF TypeInv, TypeOK
  <1>2. Coherent
    <2> SUFFICES ASSUME NEW r \in Running
                 PROVE  /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
                        /\ n[r] <= DevN(r)
                        /\ \A c \in Appended, i \in 1 .. DevN(r) :
                              (Reads(r, c, i) /\ tab[r][c][BlockOf(i)] # None)
                                  => /\ i <= Len(DevRec(r))
                                     /\ bval[tab[r][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)
                        /\ \A c \in Overwritten :
                              /\ live[r][c] # None
                              /\ DevN(r) <= Len(DevRec(r))
                              /\ bval[live[r][c]][1] = StateAt(ver, c, DevRec(r), DevN(r))
      BY DEF Coherent
    <2>1. r \in Requests /\ phase[r] = "running"
      BY DEF Running
    <2>2. /\ DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab) /\ Len(DevRec(r)) \in Nat
          /\ n[r] <= DevN(r) /\ DevN(r) < Len(DevRec(r))
          /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
      BY <1>0, RanStepBounds, LenProperties
    <2>3. \A c \in Overwritten : live[r][c] # None
      BY <1>0, <2>1, Assumptions DEF ReqInv, Sizes
    <2>4. \A i \in 1 .. DevN(r) : i <= Len(DevRec(r))
      BY <2>2, Assumptions DEF Sizes
    <2> QED
      BY <1>0, <2>1, <2>2, <2>3, <2>4 DEF ContentInv
  <1>3. Retained
    <2> SUFFICES ASSUME NEW r \in Running, NEW c \in Appended, NEW i \in 1 .. n[r],
                        Reads(r, c, i)
                 PROVE  LET b == tab[r][c][BlockOf(i)] IN
                        b # None /\ bstate[b] # "free" /\ bval[b][SlotOf(i)] # Nothing
      BY DEF Retained
    <2>1. r \in Requests /\ phase[r] = "running" /\ n[r] \in 0 .. MaxLen /\ MaxLen \in Nat
      BY <1>0, Assumptions DEF Running, TypeInv, Sizes
    <2>2. i \in Nat /\ i >= 1 /\ i <= MaxLen /\ i \in 1 .. DevN(r)
      <3>1. n[r] <= DevN(r) /\ DevN(r) \in 0 .. MaxLen
        BY <1>0, RanStepBounds
      <3> QED
        BY <2>1, <3>1
    <2>3. BlockOf(i) \in Indices /\ SlotOf(i) \in Slots
      BY <2>2, BlockSlotProps
    <2> DEFINE b == tab[r][c][BlockOf(i)]
    <2>4. b # None
      BY <1>0 DEF RetainedInv
    <2>5. bstate[b] # "free"
      BY <1>0, <2>1, <2>3, <2>4 DEF ReqInv
    <2>6. bval[b][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)
      BY <1>0, <2>2, <2>4 DEF ContentInv
    <2>7. bval[b][SlotOf(i)] # Nothing
      BY <2>6, ContentNotNothing
    <2> QED
      BY <2>4, <2>5, <2>7
  <1>4. Keyed
    BY <1>0 DEF BlockInv, Keyed
  <1>5. Snapshotted
    BY <1>0 DEF BlockInv, ValidKey, ValidKeyAt, Snapshotted
  <1>6. Reserved
    <2> SUFFICES ASSUME NEW r \in Running, NEW c \in Appended,
                        NEW k \in StepIndices(n[r], Upper(r))
                 PROVE  LET b == tab[r][c][k] IN
                        b # None /\ bstate[b] = "private" /\ HoldersOf(b) = {r}
      BY DEF Reserved
    <2> DEFINE b == tab[r][c][k]
    <2>1. r \in Requests /\ c \in Contexts /\ k \in Indices
      BY DEF Running, Appended, StepIndices
    <2>2. b # None /\ bstate[b] = "private"
      BY <1>0 DEF StepInv
    <2>3. b \in Blocks /\ Holds(r, b)
      BY <1>0, <2>1, <2>2 DEF TypeInv, Holds
    <2>4. HoldersOf(b) = {r}
      BY <1>0, <2>1, <2>2, <2>3 DEF HoldersOf, PrivUnique
    <2> QED
      BY <2>2, <2>4
  <1>7. Isolated
    <2>1. \A b \in Blocks : bstate[b] = "private" => Cardinality(HoldersOf(b)) <= 1
      <3> SUFFICES ASSUME NEW b \in Blocks, bstate[b] = "private"
                   PROVE  Cardinality(HoldersOf(b)) <= 1
        OBVIOUS
      <3>1. IsFiniteSet(HoldersOf(b))
        BY Assumptions, FS_Subset DEF Sizes, HoldersOf
      <3>2. \A r1, r2 \in HoldersOf(b) : r1 = r2
        BY <1>0 DEF PrivUnique, HoldersOf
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
          BY <1>0, <3>1, <4>1 DEF ReqInv, Empty
        <4>3. c \in Appended \/ c \in Overwritten
          BY AppendedDisjointOverwritten
        <4> QED
          BY <1>0, <3>1, <4>1, <4>2, <4>3 DEF ReqInv
      <3>3. CASE \E c \in Contexts : live[r][c] = b
        <4>1. PICK c \in Contexts : live[r][c] = b
          BY <3>3
        <4>2. phase[r] = "running"
          BY <1>0, <3>1, <4>1 DEF ReqInv, NoLive
        <4>3. c \in Appended \/ c \in Overwritten
          BY AppendedDisjointOverwritten
        <4> QED
          BY <1>0, <3>1, <4>1, <4>2, <4>3 DEF ReqInv
      <3> QED
        BY <3>1, <3>2, <3>3 DEF Holds
    <2>3. \A r \in Requests : \A j \in 1 .. Len(steps[r]) :
            \A c \in Appended, k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, j))) :
                LET b == steps[r][j].blk[c][k] IN
                b # None => (bstate[b] = "private" /\ HoldersOf(b) = {r})
      <3> SUFFICES ASSUME NEW r \in Requests, NEW j \in 1 .. Len(steps[r]),
                          NEW c \in Appended,
                          NEW k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, j)))
                   PROVE  LET b == steps[r][j].blk[c][k] IN
                          b # None => (bstate[b] = "private" /\ HoldersOf(b) = {r})
        OBVIOUS
      <3>1. phase[r] = "running" /\ r \in Running
        <4>1. steps[r] # <<>>
          BY <1>0, EmptySeq DEF TypeInv
        <4> QED
          BY <1>0, <4>1 DEF ReqInv, Running
      <3>2. steps[r][j].blk[c][k] = tab[r][c][k]
        BY <1>0, <3>1 DEF StepInv
      <3>3. k \in StepIndices(n[r], Upper(r))
        <4>1. n[r] \in Nat /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
              /\ SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat
          BY <1>0, LenProperties, UpperProps, Assumptions DEF TypeInv, Sizes
        <4>2. j \in 0 .. Len(steps[r])
          BY <4>1
        <4>3. SumBounds(SubSeq(steps[r], 1, j)) \in Nat
              /\ SumBounds(SubSeq(steps[r], 1, j)) <= SumBounds(steps[r])
          BY <4>1, <4>2, SumBoundsPrefixLe
        <4>4. n[r] + SumBounds(SubSeq(steps[r], 1, j)) \in Nat
              /\ n[r] + SumBounds(SubSeq(steps[r], 1, j)) <= Upper(r)
          BY <4>1, <4>3 DEF Upper
        <4> QED
          BY <4>1, <4>4, StepIndicesMono
      <3> QED
        BY <1>6, <3>1, <3>2, <3>3 DEF Reserved
    <2> QED
      BY <1>6, <2>1, <2>2, <2>3 DEF Isolated
  <1>8. Bounded
    BY <1>0
  <1>9. Published
    BY <1>0 DEF BlockInv, ValidKey, ValidKeyAt, Published
  <1>10. Released
    <2> SUFFICES ASSUME NEW r \in Requests, phase[r] # "running"
                 PROVE  /\ steps[r] = <<>> \/ "PreemptStep" \in Hazards
                        /\ \A c \in Contexts, k \in Indices :
                               tab[r][c][k] # None => bstate[tab[r][c][k]] = "shared"
      BY DEF Released
    <2>1. steps[r] = <<>> /\ tab[r] = Empty
      BY <1>0 DEF ReqInv
    <2> QED
      BY <2>1 DEF Empty
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF Safety

=============================================================================
