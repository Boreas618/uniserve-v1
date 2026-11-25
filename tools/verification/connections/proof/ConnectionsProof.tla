-------------------------- MODULE ConnectionsProof --------------------------
(***************************************************************************)
(* Shared sequence lemmas, initiation (Init => IndInv), and safety         *)
(* implication (IndInv => Safety) for Connections.                         *)
(***************************************************************************)
EXTENDS ConnectionsInductive, SequenceTheorems, TLAPS

ASSUME Assumptions == Design /\ Sizes

LEMMA PrefixSelf ==
  ASSUME NEW S, NEW s \in Seq(S)
  PROVE  IsPrefix(s, s)
  BY DEF IsPrefix

LEMMA PrefixAppend ==
  ASSUME NEW S, NEW s \in Seq(S), NEW b \in S
  PROVE  /\ Append(s, b) \in Seq(S)
         /\ Len(Append(s, b)) = Len(s) + 1
         /\ IsPrefix(s, Append(s, b))
  BY AppendProperties DEF IsPrefix

LEMMA ConcatSubSeq ==
  ASSUME NEW S, NEW buf \in Seq(S), NEW out \in Seq(S),
         NEW off \in Nat, NEW n \in Nat,
         off + n <= Len(buf),
         Len(out) = off,
         \A i \in 1..off : out[i] = buf[i]
  PROVE  /\ out \o SubSeq(buf, off + 1, off + n) \in Seq(S)
         /\ Len(out \o SubSeq(buf, off + 1, off + n)) = off + n
         /\ \A i \in 1..(off + n) : (out \o SubSeq(buf, off + 1, off + n))[i] = buf[i]
  <1> DEFINE chunk == SubSeq(buf, off + 1, off + n)
             res == out \o chunk
  <1>1. chunk \in Seq(S) /\ Len(chunk) = n
    <2>1. CASE n = 0
      BY <2>1, SubSeqProperties
    <2>2. CASE n > 0
      BY <2>2, SubSeqProperties
    <2> QED
      BY <2>1, <2>2
  <1>2. \A j \in 1..n : chunk[j] = buf[off + j]
    <2> SUFFICES ASSUME NEW j \in 1..n PROVE chunk[j] = buf[off + j]
      OBVIOUS
    <2>1. n > 0
      OBVIOUS
    <2> QED
      BY <2>1, SubSeqProperties
  <1>3. res \in Seq(S) /\ Len(res) = off + n
    BY <1>1, ConcatProperties
  <1>4. \A i \in 1..(off + n) : res[i] = buf[i]
    <2> SUFFICES ASSUME NEW i \in 1..(off + n) PROVE res[i] = buf[i]
      OBVIOUS
    <2>1. CASE i \in 1..off
      BY <1>1, <2>1, ConcatProperties
    <2>2. CASE i \notin 1..off
      <3>1. i - off \in 1..n /\ off + (i - off) = i
        BY <2>2
      <3>2. res[i] = chunk[i - off]
        BY <1>1, <2>2, <3>1, ConcatProperties
      <3>3. chunk[i - off] = buf[off + (i - off)]
        BY <1>2, <3>1
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>3, <1>4

\* C5: a handler that keeps the first p bytes it holds of a frame starting after buf[off], all
\* of them buf's bytes from there, and appends the segment buf[off + p + 1 .. off + n], holds
\* buf's n bytes from there.
LEMMA PeekSegment ==
  ASSUME NEW S, NEW buf \in Seq(S), NEW held \in Seq(S),
         NEW off \in Nat, NEW p \in Nat, NEW n \in Nat,
         p <= Len(held), p < n, off + n <= Len(buf),
         \A i \in 1..Len(held) : held[i] = buf[off + i]
  PROVE  /\ SubSeq(held, 1, p) \o SubSeq(buf, off + p + 1, off + n) \in Seq(S)
         /\ Len(SubSeq(held, 1, p) \o SubSeq(buf, off + p + 1, off + n)) = n
         /\ \A i \in 1..n : (SubSeq(held, 1, p) \o SubSeq(buf, off + p + 1, off + n))[i] = buf[off + i]
  <1> DEFINE kept == SubSeq(held, 1, p)
             seg == SubSeq(buf, off + p + 1, off + n)
             res == kept \o seg
  <1>1. kept \in Seq(S) /\ Len(kept) = p /\ \A j \in 1..p : kept[j] = held[j]
    <2>1. \A i \in 1..p : held[i] \in S
      OBVIOUS
    <2> QED
      BY <2>1, SubSeqProperties
  <1>2. seg \in Seq(S) /\ Len(seg) = n - p /\ \A j \in 1..(n - p) : seg[j] = buf[off + p + j]
    <2>1. \A i \in (off + p + 1)..(off + n) : buf[i] \in S
      OBVIOUS
    <2> QED
      BY <2>1, SubSeqProperties
  <1>3. res \in Seq(S) /\ Len(res) = n
    BY <1>1, <1>2, ConcatProperties
  <1>4. \A i \in 1..n : res[i] = buf[off + i]
    <2> SUFFICES ASSUME NEW i \in 1..n PROVE res[i] = buf[off + i]
      OBVIOUS
    <2>0. res[i] = IF i <= p THEN kept[i] ELSE seg[i - p]
      BY <1>1, <1>2, ConcatProperties
    <2>1. CASE i <= p
      BY <1>1, <2>0, <2>1
    <2>2. CASE ~(i <= p)
      <3>1. i - p \in 1..(n - p) /\ off + p + (i - p) = off + i
        BY <2>2
      <3> QED
        BY <1>2, <2>0, <2>2, <3>1
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>3, <1>4

LEMMA InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>1. TypeOK
    BY Assumptions DEF Init, TypeOK, Sizes, ConnStates, FlightRecs, NoFlight
  <1>2. C1_InboundOrder /\ C2_OutboundOrder /\ C3_ListenersKept /\ C4_HandoverHoldsTaken
    BY DEF Init, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken
  <1>3. FlightInv
    BY DEF Init, FlightInv, NoFlight
  <1>4. C5_PeekedPrefix /\ C5_NewBytes /\ PeekInv
    BY DEF Init, C5_PeekedPrefix, C5_NewBytes, PeekInv, NoFlight
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA InvSafe == IndInv => Safety
  BY DEF IndInv, Safety
=============================================================================
