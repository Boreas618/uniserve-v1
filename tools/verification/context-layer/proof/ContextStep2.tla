----------------------------- MODULE ContextStep2 -----------------------------
(***************************************************************************)
(* Inductive step of IndInv for Commit(r)                                  *)
(* (multi-step in-flight queue model).                                     *)
(***************************************************************************)
EXTENDS ContextProof

USE Assumptions DEF Design, Sizes

THEOREM StepCommit ==
  ASSUME IndInv, NEW r \in Requests, Commit(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>0f. FcnInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE s == Head(steps[r])
             rest == Tail(steps[r])
             g == grp[r]
             m == s.m
             r2 == s.out
             reserved == m + SumBounds(rest)
             written == Max({m} \cup {rest[j].top : j \in {j \in 1 .. Len(rest) : rest[j].fwd}})
             dropped(c, k) ==
               /\ c \in Appended
               /\ tab[r][c][k] # None
               /\ bstate[tab[r][c][k]] = "private"
               /\ \/ (k - 1) * B >= reserved
                  \/ /\ Window[c] > 0
                     /\ k * B <= m - Window[c]
             unheld(c, k) ==
               /\ c \in Appended
               /\ tab[r][c][k] # None
               /\ Window[c] > 0
               /\ k * B <= m - Window[c]
             full(c, k) ==
               /\ c \in Appended
               /\ tab[r][c][k] # None
               /\ bstate[tab[r][c][k]] = "private"
               /\ k * B <= m
               /\ ~unheld(c, k)
             pubKey(c, k) == BlockKey(ver, c, r2, k)
             dup(c, k) == full(c, k) /\ Found(g, pubKey(c, k))
             freed == {tab[r][x[1]][x[2]] : x \in Appended \X Indices}
                        \cap {b \in Blocks : \E c \in Appended, k \in Indices :
                                  tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))}
             published == {tab[r][x[1]][x[2]] : x \in Appended \X Indices}
                        \cap {b \in Blocks : \E c \in Appended, k \in Indices :
                                  tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)}
             keyOf(b) == LET x == CHOOSE x \in Appended \X Indices : tab[r][x[1]][x[2]] = b
                         IN pubKey(x[1], x[2])
             clear(b, j) == \E c \in Appended, k \in Indices :
                                tab[r][c][k] = b /\ (k - 1) * B + j > written /\ (k - 1) * B + j <= s.top
             boundary == IF (m \div B) * B > s.base THEN (m \div B) * B ELSE 0
             newTab(c, k) ==
               IF dropped(c, k) \/ unheld(c, k) THEN None
               ELSE IF dup(c, k) THEN TheBlock(g, pubKey(c, k))
               ELSE tab[r][c][k]
             done == Len(r2) >= MaxLen
  <1> HIDE DEF boundary, done, freed, published, reserved, written
  <1>1. /\ phase[r] = "running" /\ r \in Running /\ steps[r] # <<>> /\ s.fwd
        /\ phase' = [phase EXCEPT ![r] = IF done THEN "done" ELSE "running"]
        /\ rec' = [rec EXCEPT ![r] = r2]
        /\ n' = [n EXCEPT ![r] = IF done THEN 0 ELSE m]
        /\ steps' = [steps EXCEPT ![r] = IF done THEN <<>> ELSE rest]
        /\ ever' = ever \cup {Prefix(r2, i) : i \in 1 .. m}
        /\ UNCHANGED <<grp, ver, faults, moves, preempts>>
    <2>1. "CommitAll" \notin Hazards /\ "WindowEarly" \notin Hazards /\ "SnapshotDraft" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>2. /\ phase[r] = "running" /\ steps[r] # <<>> /\ s.fwd
          /\ phase' = [phase EXCEPT ![r] = IF done THEN "done" ELSE "running"]
          /\ rec' = [rec EXCEPT ![r] = r2]
          /\ n' = [n EXCEPT ![r] = IF done THEN 0 ELSE (IF "CommitAll" \in Hazards THEN s.top ELSE m)]
          /\ steps' = [steps EXCEPT ![r] = IF done THEN <<>> ELSE rest]
          /\ ever' = ever \cup {Prefix(r2, i) : i \in 1 .. m}
          /\ UNCHANGED <<grp, ver, faults, moves, preempts>>
      BY ONLY Commit(r), Zenon DEF Commit, done
    <2> QED
      BY ONLY <2>1, <2>2 DEF Running
  <1>1a. /\ \A b : b \in freed <=>
               b \in Blocks /\ \E c \in Appended, k \in Indices :
                 tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))
         /\ \A b : b \in published <=>
               b \in Blocks /\ \E c \in Appended, k \in Indices :
                 tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
    <2>1. \A b : b \in freed <=>
            b \in Blocks /\ \E c \in Appended, k \in Indices :
              tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))
      <3> SUFFICES ASSUME NEW b
                   PROVE  b \in freed <=>
                          b \in Blocks /\ \E c \in Appended, k \in Indices :
                            tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))
        OBVIOUS
      <3>1. b \in freed =>
              b \in Blocks /\ \E c \in Appended, k \in Indices :
                tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))
        BY DEF freed
      <3>2. (b \in Blocks /\ \E c \in Appended, k \in Indices :
              tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))) => b \in freed
        <4> SUFFICES ASSUME b \in Blocks,
                            \E c \in Appended, k \in Indices :
                              tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))
                     PROVE  b \in freed
          OBVIOUS
        <4>1. PICK c \in Appended, k \in Indices : tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))
          OBVIOUS
        <4>2. <<c, k>> \in Appended \X Indices /\ tab[r][<<c, k>>[1]][<<c, k>>[2]] = b
          BY <4>1
        <4> QED
          BY <4>1, <4>2 DEF freed
      <3> QED
        BY <3>1, <3>2
    <2>2. \A b : b \in published <=>
            b \in Blocks /\ \E c \in Appended, k \in Indices :
              tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
      <3> SUFFICES ASSUME NEW b
                   PROVE  b \in published <=>
                          b \in Blocks /\ \E c \in Appended, k \in Indices :
                            tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
        OBVIOUS
      <3>1. b \in published =>
              b \in Blocks /\ \E c \in Appended, k \in Indices :
                tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
        BY DEF published
      <3>2. (b \in Blocks /\ \E c \in Appended, k \in Indices :
              tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)) => b \in published
        <4> SUFFICES ASSUME b \in Blocks,
                            \E c \in Appended, k \in Indices :
                              tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
                     PROVE  b \in published
          OBVIOUS
        <4>1. PICK c \in Appended, k \in Indices : tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
          OBVIOUS
        <4>2. <<c, k>> \in Appended \X Indices /\ tab[r][<<c, k>>[1]][<<c, k>>[2]] = b
          BY <4>1
        <4> QED
          BY <4>1, <4>2 DEF published
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2
  (* Arithmetic, sequence, queue-tail, written, and boundary facts. *)
  <1>4. /\ s = steps[r][1] /\ s \in StepRec /\ rest \in Seq(StepRec)
        /\ Len(steps[r]) \in Nat /\ Len(steps[r]) >= 1 /\ Len(rest) = Len(steps[r]) - 1
        /\ Len(rest) <= MaxInFlight
        /\ (\A j \in 1 .. Len(rest) : rest[j] = steps[r][j + 1])
        /\ SumBounds(steps[r]) = s.bound + SumBounds(rest) /\ SumBounds(rest) \in Nat
        /\ s.base = n[r] /\ n[r] \in Nat /\ s.bound \in Nat /\ s.bound >= 1
        /\ s.top = n[r] + s.bound /\ s.base < s.top /\ s.top <= Upper(r) /\ s.top <= MaxLen
        /\ s.inputs \in Seq(Vocab) /\ Len(s.inputs) = s.top
        /\ s.base < m /\ n[r] < m /\ m <= s.top /\ m <= MaxLen /\ m \in 0 .. MaxLen /\ m \in Nat
        /\ Upper(r) \in Nat /\ Upper(r) <= MaxLen
        /\ reserved \in Nat /\ m <= reserved /\ reserved <= Upper(r) /\ reserved <= MaxLen
        /\ LastRan(r) \in 1 .. Len(steps[r])
        /\ DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab) /\ m <= DevN(r)
        /\ written \in Nat /\ m <= written /\ DevN(r) <= written
        /\ boundary \in 0 .. MaxLen /\ done \in BOOLEAN
        /\ r2 \in Seq(Vocab) /\ Len(r2) >= 1 /\ m < Len(r2)
        /\ (~done => /\ Len(r2) <= MaxLen /\ m < MaxLen
                     /\ Upper(r)' = reserved
                     /\ LastRan(r)' = LastRan(r) - 1
                     /\ DevN(r)' = DevN(r)
                     /\ DevRec(r)' = DevRec(r))
        /\ Prefix(r2, m) = Prefix(s.inputs, m)
        /\ Len(r2) <= Len(DevRec(r)) /\ Prefix(DevRec(r), Len(r2)) = r2
        /\ \A i \in 1 .. m :
              /\ r2[i] = s.inputs[i] /\ Prefix(r2, i) = Prefix(s.inputs, i)
              /\ DevRec(r)[i] = r2[i] /\ Prefix(DevRec(r), i) = Prefix(r2, i)
        /\ boundary > 0 =>
              /\ boundary = (m \div B) * B
              /\ boundary >= B /\ boundary <= m /\ boundary % B = 0
              /\ Prefix(s.inputs, boundary) = Prefix(r2, boundary)
              /\ Prefix(s.inputs, boundary) \in ever'
    <2>1. /\ s = steps[r][1] /\ s \in StepRec /\ rest \in Seq(StepRec)
          /\ Len(steps[r]) \in Nat /\ Len(steps[r]) >= 1 /\ Len(rest) = Len(steps[r]) - 1
          /\ Len(rest) <= MaxInFlight
          /\ (\A j \in 1 .. Len(rest) : rest[j] = steps[r][j + 1])
          /\ SumBounds(steps[r]) = s.bound + SumBounds(rest) /\ SumBounds(rest) \in Nat
          /\ SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat /\ Upper(r) <= MaxLen
      BY <1>1, LenProperties, HeadTailProperties, EmptySeq, SumBoundsTail, SumBoundsNat, UpperProps DEF ReqInv
    <2>2. /\ s.base = n[r] /\ n[r] \in Nat /\ s.bound \in Nat /\ s.bound >= 1
          /\ s.top = n[r] + s.bound /\ s.base < s.top /\ s.top <= Upper(r) /\ s.top <= MaxLen
          /\ s.inputs \in Seq(Vocab) /\ Len(s.inputs) = s.top
          /\ s.base < m /\ m <= s.top /\ m <= MaxLen /\ m \in 0 .. MaxLen /\ m \in Nat
          /\ r2 \in Seq(Vocab) /\ Len(r2) >= 1 /\ m < Len(r2)
          /\ Prefix(r2, m) = Prefix(s.inputs, m)
          /\ LastRan(r) \in 1 .. Len(steps[r])
          /\ DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab)
      <3>1. 1 \in Ran(r) /\ LastRan(r) \in 1 .. Len(steps[r])
        BY <1>1, <2>1, RanPrefix DEF Ran
      <3>2. s.base = n[r] /\ s.top = s.base + s.bound /\ s.base < m /\ m <= s.top
            /\ Len(s.inputs) = s.top /\ Len(r2) >= Len(rec[r]) /\ m < Len(r2)
            /\ Prefix(r2, m) = Prefix(s.inputs, m)
        BY <1>1, <2>1 DEF StepInv
      <3>3. s.top <= Upper(r) /\ s.top <= MaxLen /\ DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab)
        BY <1>1, <3>1, RanStepBounds
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3, LenProperties DEF StepRec
    <2>3. reserved \in Nat /\ m <= reserved /\ reserved <= Upper(r) /\ reserved <= MaxLen
      BY <2>1, <2>2 DEF reserved, Upper
    <2>4. Len(r2) <= Len(DevRec(r)) /\ Prefix(DevRec(r), Len(r2)) = r2 /\ m <= DevN(r)
      <3>1. 1 \in 1 .. LastRan(r) /\ LastRan(r) \in 1 .. LastRan(r)
        BY <2>2
      <3>2. Len(r2) <= Len(steps[r][LastRan(r)].out)
            /\ Prefix(steps[r][LastRan(r)].out, Len(r2)) = r2
        BY <1>1, <2>1, <3>1, RanPrefixAgree
      <3>3. DevRec(r) = steps[r][LastRan(r)].out /\ DevN(r) = steps[r][LastRan(r)].m
        BY <2>2 DEF DevRec, DevN
      <3>4. m <= DevN(r)
        <4>1. CASE LastRan(r) = 1
          BY <2>1, <2>2, <3>3, <4>1
        <4>2. CASE LastRan(r) > 1
          <5> DEFINE Q(q) == q \in 1 .. LastRan(r) => m <= steps[r][q].m
          <5>1. Q(0)
            OBVIOUS
          <5>2. \A q \in Nat : Q(q) => Q(q + 1)
            <6> SUFFICES ASSUME NEW q \in Nat, Q(q), q + 1 \in 1 .. LastRan(r)
                         PROVE  m <= steps[r][q + 1].m
              BY DEF Q
            <6>1. CASE q = 0
              BY <2>1, <2>2, <6>1
            <6>2. CASE q > 0
              <7>1. q \in 1 .. LastRan(r) /\ q + 1 \in 1 .. Len(steps[r]) /\ (q + 1) - 1 = q
                    /\ steps[r][q + 1].fwd /\ steps[r][q] \in StepRec /\ steps[r][q + 1] \in StepRec
                BY <1>1, <2>1, <2>2, <6>2, RanPrefix, ElementOfSeq
              <7>2. m <= steps[r][q].m /\ steps[r][q + 1].base = steps[r][q].m
                    /\ steps[r][q + 1].base < steps[r][q + 1].m
                BY <1>1, <7>1 DEF Q, StepInv
              <7> QED
                BY <2>2, <7>1, <7>2 DEF StepRec
            <6> QED
              BY <6>1, <6>2
          <5>3. HIDE DEF Q
          <5>4. \A q \in Nat : Q(q)
            BY ONLY <5>1, <5>2, NI!NatInduction
          <5> QED
            BY <2>2, <3>3, <5>4 DEF Q
        <4> QED
          BY <2>2, <4>1, <4>2
      <3> QED
        BY <3>2, <3>3, <3>4
    <2>5. written \in Nat /\ m <= written /\ DevN(r) <= written
      <3> DEFINE Rset == {j \in 1 .. Len(rest) : rest[j].fwd}
                 Tset == {rest[j].top : j \in Rset}
                 W == {m} \cup Tset
      <3>1. IsFiniteSet(Rset) /\ IsFiniteSet(Tset) /\ Tset \subseteq Nat
        <4>1. IsFiniteSet(1 .. Len(rest))
          BY <2>1, FS_Interval
        <4>2. IsFiniteSet(Rset)
          BY <4>1, FS_Subset
        <4>3. IsFiniteSet(Tset)
          BY <4>2, FS_Image
        <4>4. \A j \in Rset : rest[j] \in StepRec /\ rest[j].top \in Nat
          BY <2>1, ElementOfSeq DEF StepRec
        <4> QED
          BY <4>2, <4>3, <4>4
      <3>2. IsFiniteSet(W) /\ W \in SUBSET Nat /\ W # {}
        BY <2>2, <3>1, FS_Singleton, FS_Union
      <3>3. written = Max(W) /\ written \in W /\ \A y \in W : y <= written
        BY <3>2, FiniteMaxProp DEF written
      <3>4. written \in Nat /\ m <= written
        BY <2>2, <3>2, <3>3
      <3>5. DevN(r) <= written
        <4>1. CASE LastRan(r) = 1
          BY <2>1, <3>4, <4>1 DEF DevN
        <4>2. CASE LastRan(r) > 1
          <5> DEFINE j0 == LastRan(r) - 1
          <5>1. j0 \in 1 .. Len(rest) /\ j0 + 1 = LastRan(r) /\ rest[j0] = steps[r][LastRan(r)]
            BY <2>1, <2>2, <4>2
          <5>2. rest[j0].fwd /\ j0 \in Rset /\ rest[j0].top \in W
            BY <1>1, <2>2, <5>1, RanPrefix
          <5>3. DevN(r) = rest[j0].m /\ rest[j0].m <= rest[j0].top /\ rest[j0].top <= written
            BY <1>1, <2>2, <3>3, <4>2, <5>1, <5>2, RanStepBounds DEF DevN
          <5>4. rest[j0].top \in Nat /\ DevN(r) \in Nat
            BY <2>2, <3>1, <5>2
          <5> QED
            BY ONLY <3>4, <5>3, <5>4
        <4> QED
          BY <2>2, <4>1, <4>2
      <3> QED
        BY <3>4, <3>5
    <2>6. \A i \in 1 .. m :
            /\ r2[i] = s.inputs[i] /\ Prefix(r2, i) = Prefix(s.inputs, i)
            /\ DevRec(r)[i] = r2[i] /\ Prefix(DevRec(r), i) = Prefix(r2, i)
      <3> SUFFICES ASSUME NEW i \in 1 .. m
                   PROVE  /\ r2[i] = s.inputs[i] /\ Prefix(r2, i) = Prefix(s.inputs, i)
                          /\ DevRec(r)[i] = r2[i] /\ Prefix(DevRec(r), i) = Prefix(r2, i)
        OBVIOUS
      <3>1. i \in Nat /\ i <= m /\ i <= Len(r2) /\ Len(r2) \in Nat /\ Len(DevRec(r)) \in Nat
        BY <2>2, <2>4, LenProperties
      <3>2. r2[i] = s.inputs[i] /\ Prefix(r2, i) = Prefix(s.inputs, i)
        BY <2>2, <3>1, PrefixAgree
      <3>3. DevRec(r)[i] = r2[i] /\ Prefix(DevRec(r), i) = Prefix(r2, i)
        <4>1. Prefix(r2, Len(r2)) = r2
          BY <2>2, PrefixFull
        <4>2. Prefix(DevRec(r), Len(r2)) = Prefix(r2, Len(r2))
          BY <2>4, <4>1
        <4>3. i \in 1 .. Len(r2)
          BY <3>1
        <4> QED
          BY <2>2, <2>4, <3>1, <4>2, <4>3, PrefixAgree
      <3> QED
        BY <3>2, <3>3
    <2>7. ~done => /\ Len(r2) <= MaxLen /\ m < MaxLen
                   /\ Upper(r)' = reserved
                   /\ LastRan(r)' = LastRan(r) - 1
                   /\ DevN(r)' = DevN(r)
                   /\ DevRec(r)' = DevRec(r)
      <3> SUFFICES ASSUME ~done
                   PROVE  /\ Len(r2) <= MaxLen /\ m < MaxLen
                          /\ Upper(r)' = reserved
                          /\ LastRan(r)' = LastRan(r) - 1
                          /\ DevN(r)' = DevN(r)
                          /\ DevRec(r)' = DevRec(r)
        OBVIOUS
      <3>1. Len(r2) <= MaxLen /\ m < MaxLen /\ n'[r] = m /\ rec'[r] = r2 /\ steps'[r] = rest
            /\ Upper(r)' = reserved
        BY <1>1, <2>2 DEF done, Upper, reserved
      <3>2. Ran(r)' = 1 .. (LastRan(r) - 1)
        <4>1. \A q \in 1 .. Len(steps[r]) : steps[r][q].fwd <=> q <= LastRan(r)
          BY <1>1, RanPrefix
        <4> QED
          BY <2>1, <2>2, <3>1, <4>1 DEF Ran
      <3>3. CASE LastRan(r) = 1
        <4>1. Ran(r)' = {} /\ LastRan(r)' = 0
          BY <3>2, <3>3 DEF LastRan
        <4>2. DevN(r)' = m /\ DevRec(r)' = r2 /\ DevN(r) = m /\ DevRec(r) = r2
          BY <2>1, <3>1, <3>3, <4>1 DEF DevN, DevRec
        <4> QED
          BY <3>1, <3>3, <4>1, <4>2
      <3>4. CASE LastRan(r) > 1
        <4>1. LastRan(r) - 1 \in Nat /\ LastRan(r) - 1 >= 1 /\ 1 \in Ran(r)' /\ Ran(r)' # {}
          BY <2>2, <3>2, <3>4
        <4>2. LastRan(r)' = LastRan(r) - 1
          BY <3>2, <4>1, MaxInterval DEF LastRan
        <4>3. LastRan(r) - 1 \in 1 .. Len(rest) /\ rest[LastRan(r) - 1] = steps[r][LastRan(r)]
          BY <2>1, <2>2, <3>4
        <4> QED
          BY <2>2, <3>1, <3>4, <4>1, <4>2, <4>3 DEF DevN, DevRec
      <3> QED
        BY <2>2, <3>3, <3>4
    <2>8. /\ boundary \in 0 .. MaxLen
          /\ boundary > 0 =>
              /\ boundary = (m \div B) * B
              /\ boundary >= B /\ boundary <= m /\ boundary % B = 0
              /\ Prefix(s.inputs, boundary) = Prefix(r2, boundary)
              /\ Prefix(s.inputs, boundary) \in ever'
      <3>0. m \in Nat /\ B \in Nat /\ B >= 1
        BY <2>2, Assumptions DEF Sizes
      <3>1. (m \div B) \in Nat /\ (m % B) \in 0 .. (B - 1) /\ (m \div B) * B \in Nat
            /\ (m \div B) * B + (m % B) = m
        BY ONLY <3>0, DivModDef
      <3>2. boundary \in 0 .. MaxLen
        BY <2>2, <3>1 DEF boundary
      <3>3. ASSUME boundary > 0
            PROVE  /\ boundary = (m \div B) * B
                   /\ boundary >= B /\ boundary <= m /\ boundary % B = 0
                   /\ Prefix(s.inputs, boundary) = Prefix(r2, boundary)
                   /\ Prefix(s.inputs, boundary) \in ever'
        <4>1. boundary = (m \div B) * B /\ (m \div B) * B > s.base
          BY <3>3 DEF boundary
        <4>2. m \div B >= 1
          <5> SUFFICES ASSUME m \div B = 0 PROVE FALSE
            BY <3>1
          <5> QED
            BY <2>2, <3>1, <4>1
        <4>3. boundary >= B /\ boundary <= m
          BY <2>2, <3>1, <4>1, <4>2, MulSub1
        <4>4. boundary % B = 0
          <5>1. 0 \in 0 .. (B - 1) /\ boundary = (m \div B) * B + 0
            BY <3>1, <4>1
          <5> QED
            BY <3>1, <4>1, <5>1, DivModUnique
        <4>5a. boundary \in 1 .. m
          BY ONLY <3>0, <3>1, <4>1, <4>3
        <4>5. Prefix(s.inputs, boundary) = Prefix(r2, boundary) /\ boundary \in 1 .. m
          BY ONLY <2>6, <4>5a
        <4> QED
          BY <1>1, <4>1, <4>3, <4>4, <4>5
      <3> QED
        BY <3>2, <3>3
    <2>9. done \in BOOLEAN
      BY DEF done
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9
  <1>2. PICK snaps \in SUBSET Overwritten :
          LET newSnaps == {c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary))} IN
          /\ boundary > 0 \/ snaps = {}
          /\ Room(g, Cardinality(newSnaps))
          /\ \E f \in [newSnaps -> FreeBlocks \ freed] :
              /\ Injective(f)
              /\ LET snapBlock(c) == IF c \in newSnaps THEN f[c]
                                     ELSE TheBlock(g, SnapKey(ver, c, s.inputs, boundary))
                     isSnap(b) == \E c \in newSnaps : f[c] = b
                     snapOf(b) == CHOOSE c \in newSnaps : f[c] = b
                     t == [c \in Contexts |-> [k \in Indices |->
                             IF c \in snaps /\ k * B = boundary THEN snapBlock(c)
                             ELSE IF c \in Appended THEN newTab(c, k)
                             ELSE tab[r][c][k]]]
                     ownFreed == IF done THEN (freed \cup PrivateOf(r)) \ published ELSE freed
                 IN
                 /\ bstate' = [b \in Blocks |->
                       IF isSnap(b) THEN "shared"
                       ELSE IF b \in ownFreed THEN "free"
                       ELSE IF b \in published THEN "shared"
                       ELSE bstate[b]]
                 /\ bkey' = [b \in Blocks |->
                       IF isSnap(b) THEN SnapKey(ver, snapOf(b), s.inputs, boundary)
                       ELSE IF b \in ownFreed THEN Nothing
                       ELSE IF b \in published THEN keyOf(b)
                       ELSE bkey[b]]
                 /\ bval' = [b \in Blocks |->
                       IF isSnap(b)
                       THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, snapOf(b), s.inputs, boundary) ELSE Nothing]
                       ELSE IF b \in ownFreed THEN Blank
                       ELSE [j \in Slots |-> IF clear(b, j) THEN Nothing ELSE bval[b][j]]]
                 /\ bgrp' = [b \in Blocks |->
                       IF isSnap(b) THEN g ELSE IF b \in ownFreed THEN None ELSE bgrp[b]]
                 /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t]
                 /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
    <2>1. "CommitAll" \notin Hazards /\ "WindowEarly" \notin Hazards /\ "SnapshotDraft" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>2a. LET kept_c == IF "CommitAll" \in Hazards THEN s.top ELSE m
               reserved_c == kept_c + SumBounds(rest)
               written_c == Max({kept_c} \cup {rest[j].top : j \in {j \in 1 .. Len(rest) : rest[j].fwd}})
               dropped_c(c, k) ==
                 /\ c \in Appended
                 /\ tab[r][c][k] # None
                 /\ bstate[tab[r][c][k]] = "private"
                 /\ \/ (k - 1) * B >= reserved_c
                    \/ /\ Window[c] > 0
                       /\ k * B <= kept_c - Window[c] + (IF "WindowEarly" \in Hazards THEN 1 ELSE 0)
               unheld_c(c, k) ==
                 /\ c \in Appended
                 /\ tab[r][c][k] # None
                 /\ Window[c] > 0
                 /\ k * B <= kept_c - Window[c] + (IF "WindowEarly" \in Hazards THEN 1 ELSE 0)
               full_c(c, k) ==
                 /\ c \in Appended
                 /\ tab[r][c][k] # None
                 /\ bstate[tab[r][c][k]] = "private"
                 /\ k * B <= kept_c
                 /\ ~unheld_c(c, k)
               dup_c(c, k) == full_c(c, k) /\ Found(g, pubKey(c, k))
               freed_c == {tab[r][x[1]][x[2]] : x \in Appended \X Indices}
                            \cap {b \in Blocks : \E c \in Appended, k \in Indices :
                                      tab[r][c][k] = b /\ (dropped_c(c, k) \/ dup_c(c, k))}
               published_c == {tab[r][x[1]][x[2]] : x \in Appended \X Indices}
                            \cap {b \in Blocks : \E c \in Appended, k \in Indices :
                                      tab[r][c][k] = b /\ full_c(c, k) /\ ~dup_c(c, k)}
               clear_c(b, j) == \E c \in Appended, k \in Indices :
                                  tab[r][c][k] = b /\ (k - 1) * B + j > written_c /\ (k - 1) * B + j <= s.top
               reach_c == IF "SnapshotDraft" \in Hazards THEN s.top ELSE m
               boundary_c == IF (reach_c \div B) * B > s.base THEN (reach_c \div B) * B ELSE 0
               newTab_c(c, k) ==
                 IF dropped_c(c, k) \/ unheld_c(c, k) THEN None
                 ELSE IF dup_c(c, k) THEN TheBlock(g, pubKey(c, k))
                 ELSE tab[r][c][k]
           IN
           \E snaps \in SUBSET Overwritten :
             LET newSnaps == {c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary_c))} IN
             /\ boundary_c > 0 \/ snaps = {}
             /\ Room(g, Cardinality(newSnaps))
             /\ \E f \in [newSnaps -> FreeBlocks \ freed_c] :
                 /\ Injective(f)
                 /\ LET snapBlock(c) == IF c \in newSnaps THEN f[c]
                                        ELSE TheBlock(g, SnapKey(ver, c, s.inputs, boundary_c))
                        isSnap(b) == \E c \in newSnaps : f[c] = b
                        snapOf(b) == CHOOSE c \in newSnaps : f[c] = b
                        t == [c \in Contexts |-> [k \in Indices |->
                                IF c \in snaps /\ k * B = boundary_c THEN snapBlock(c)
                                ELSE IF c \in Appended THEN newTab_c(c, k)
                                ELSE tab[r][c][k]]]
                        ownFreed == IF done THEN (freed_c \cup PrivateOf(r)) \ published_c ELSE freed_c
                    IN
                    /\ bstate' = [b \in Blocks |->
                          IF isSnap(b) THEN "shared"
                          ELSE IF b \in ownFreed THEN "free"
                          ELSE IF b \in published_c THEN "shared"
                          ELSE bstate[b]]
                    /\ bkey' = [b \in Blocks |->
                          IF isSnap(b) THEN SnapKey(ver, snapOf(b), s.inputs, boundary_c)
                          ELSE IF b \in ownFreed THEN Nothing
                          ELSE IF b \in published_c THEN keyOf(b)
                          ELSE bkey[b]]
                    /\ bval' = [b \in Blocks |->
                          IF isSnap(b)
                          THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, snapOf(b), s.inputs, boundary_c) ELSE Nothing]
                          ELSE IF b \in ownFreed THEN Blank
                          ELSE [j \in Slots |-> IF clear_c(b, j) THEN Nothing ELSE bval[b][j]]]
                    /\ bgrp' = [b \in Blocks |->
                          IF isSnap(b) THEN g ELSE IF b \in ownFreed THEN None ELSE bgrp[b]]
                    /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t]
                    /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
      BY ONLY Commit(r), Zenon DEF Commit, done
    <2> DEFINE kept_c == IF "CommitAll" \in Hazards THEN s.top ELSE m
               reserved_c == kept_c + SumBounds(rest)
               written_c == Max({kept_c} \cup {rest[j].top : j \in {j \in 1 .. Len(rest) : rest[j].fwd}})
               reach_c == IF "SnapshotDraft" \in Hazards THEN s.top ELSE m
               boundary_c == IF (reach_c \div B) * B > s.base THEN (reach_c \div B) * B ELSE 0
               dropped_c(c, k) ==
                 /\ c \in Appended
                 /\ tab[r][c][k] # None
                 /\ bstate[tab[r][c][k]] = "private"
                 /\ \/ (k - 1) * B >= reserved_c
                    \/ /\ Window[c] > 0
                       /\ k * B <= kept_c - Window[c] + (IF "WindowEarly" \in Hazards THEN 1 ELSE 0)
               unheld_c(c, k) ==
                 /\ c \in Appended
                 /\ tab[r][c][k] # None
                 /\ Window[c] > 0
                 /\ k * B <= kept_c - Window[c] + (IF "WindowEarly" \in Hazards THEN 1 ELSE 0)
               full_c(c, k) ==
                 /\ c \in Appended
                 /\ tab[r][c][k] # None
                 /\ bstate[tab[r][c][k]] = "private"
                 /\ k * B <= kept_c
                 /\ ~unheld_c(c, k)
               dup_c(c, k) == full_c(c, k) /\ Found(g, pubKey(c, k))
               freed_c == {tab[r][x[1]][x[2]] : x \in Appended \X Indices}
                            \cap {b \in Blocks : \E c \in Appended, k \in Indices :
                                      tab[r][c][k] = b /\ (dropped_c(c, k) \/ dup_c(c, k))}
               published_c == {tab[r][x[1]][x[2]] : x \in Appended \X Indices}
                            \cap {b \in Blocks : \E c \in Appended, k \in Indices :
                                      tab[r][c][k] = b /\ full_c(c, k) /\ ~dup_c(c, k)}
               clear_c(b, j) == \E c \in Appended, k \in Indices :
                                  tab[r][c][k] = b /\ (k - 1) * B + j > written_c /\ (k - 1) * B + j <= s.top
               newTab_c(c, k) ==
                 IF dropped_c(c, k) \/ unheld_c(c, k) THEN None
                 ELSE IF dup_c(c, k) THEN TheBlock(g, pubKey(c, k))
                 ELSE tab[r][c][k]
    <2>2. PICK snaps \in SUBSET Overwritten :
            LET newSnaps == {c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary_c))} IN
            /\ boundary_c > 0 \/ snaps = {}
            /\ Room(g, Cardinality(newSnaps))
            /\ \E f \in [newSnaps -> FreeBlocks \ freed_c] :
                /\ Injective(f)
                /\ LET snapBlock(c) == IF c \in newSnaps THEN f[c]
                                       ELSE TheBlock(g, SnapKey(ver, c, s.inputs, boundary_c))
                       isSnap(b) == \E c \in newSnaps : f[c] = b
                       snapOf(b) == CHOOSE c \in newSnaps : f[c] = b
                       t == [c \in Contexts |-> [k \in Indices |->
                               IF c \in snaps /\ k * B = boundary_c THEN snapBlock(c)
                               ELSE IF c \in Appended THEN newTab_c(c, k)
                               ELSE tab[r][c][k]]]
                       ownFreed == IF done THEN (freed_c \cup PrivateOf(r)) \ published_c ELSE freed_c
                   IN
                   /\ bstate' = [b \in Blocks |->
                         IF isSnap(b) THEN "shared"
                         ELSE IF b \in ownFreed THEN "free"
                         ELSE IF b \in published_c THEN "shared"
                         ELSE bstate[b]]
                   /\ bkey' = [b \in Blocks |->
                         IF isSnap(b) THEN SnapKey(ver, snapOf(b), s.inputs, boundary_c)
                         ELSE IF b \in ownFreed THEN Nothing
                         ELSE IF b \in published_c THEN keyOf(b)
                         ELSE bkey[b]]
                   /\ bval' = [b \in Blocks |->
                         IF isSnap(b)
                         THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, snapOf(b), s.inputs, boundary_c) ELSE Nothing]
                         ELSE IF b \in ownFreed THEN Blank
                         ELSE [j \in Slots |-> IF clear_c(b, j) THEN Nothing ELSE bval[b][j]]]
                   /\ bgrp' = [b \in Blocks |->
                         IF isSnap(b) THEN g ELSE IF b \in ownFreed THEN None ELSE bgrp[b]]
                   /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t]
                   /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
      BY ONLY <2>2a, Zenon
    <2>3. /\ kept_c = m /\ reserved_c = reserved /\ written_c = written
          /\ reach_c = m /\ boundary_c = boundary
          /\ \A c \in Appended, k \in Indices :
                /\ (dropped_c(c, k) <=> dropped(c, k))
                /\ (unheld_c(c, k) <=> unheld(c, k))
                /\ (full_c(c, k) <=> full(c, k))
                /\ (dup_c(c, k) <=> dup(c, k))
                /\ newTab_c(c, k) = newTab(c, k)
          /\ freed_c = freed /\ published_c = published
          /\ \A b \in Blocks, j \in Slots : clear_c(b, j) <=> clear(b, j)
      <3>1. kept_c = m /\ reserved_c = reserved /\ written_c = written
            /\ reach_c = m /\ boundary_c = boundary
        BY ONLY <2>1 DEF reserved, written, boundary
      <3>2. \A c \in Appended, k \in Indices :
              /\ (dropped_c(c, k) <=> dropped(c, k))
              /\ (unheld_c(c, k) <=> unheld(c, k))
              /\ (full_c(c, k) <=> full(c, k))
              /\ (dup_c(c, k) <=> dup(c, k))
              /\ newTab_c(c, k) = newTab(c, k)
        <4>1. m \in Nat /\ \A c \in Appended : Window[c] \in Nat
          BY ONLY <1>4, Assumptions DEF Sizes, Appended
        <4> QED
          BY ONLY <2>1, <3>1, <4>1
      <3>3. freed_c = freed /\ published_c = published
        BY ONLY <3>2 DEF freed, published
      <3>4. \A b \in Blocks, j \in Slots : clear_c(b, j) <=> clear(b, j)
        BY ONLY <3>1
      <3> QED
        BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>4. PICK f \in [{c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary_c))} -> FreeBlocks \ freed_c] :
            /\ Injective(f)
            /\ LET newSnaps == {c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary_c))}
                   snapBlock(c) == IF c \in newSnaps THEN f[c]
                                   ELSE TheBlock(g, SnapKey(ver, c, s.inputs, boundary_c))
                   isSnap(b) == \E c \in newSnaps : f[c] = b
                   snapOf(b) == CHOOSE c \in newSnaps : f[c] = b
                   t == [c \in Contexts |-> [k \in Indices |->
                           IF c \in snaps /\ k * B = boundary_c THEN snapBlock(c)
                           ELSE IF c \in Appended THEN newTab_c(c, k)
                           ELSE tab[r][c][k]]]
                   ownFreed == IF done THEN (freed_c \cup PrivateOf(r)) \ published_c ELSE freed_c
               IN
               /\ bstate' = [b \in Blocks |->
                     IF isSnap(b) THEN "shared"
                     ELSE IF b \in ownFreed THEN "free"
                     ELSE IF b \in published_c THEN "shared"
                     ELSE bstate[b]]
               /\ bkey' = [b \in Blocks |->
                     IF isSnap(b) THEN SnapKey(ver, snapOf(b), s.inputs, boundary_c)
                     ELSE IF b \in ownFreed THEN Nothing
                     ELSE IF b \in published_c THEN keyOf(b)
                     ELSE bkey[b]]
               /\ bval' = [b \in Blocks |->
                     IF isSnap(b)
                     THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, snapOf(b), s.inputs, boundary_c) ELSE Nothing]
                     ELSE IF b \in ownFreed THEN Blank
                     ELSE [j \in Slots |-> IF clear_c(b, j) THEN Nothing ELSE bval[b][j]]]
               /\ bgrp' = [b \in Blocks |->
                     IF isSnap(b) THEN g ELSE IF b \in ownFreed THEN None ELSE bgrp[b]]
               /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t]
               /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
      BY ONLY <2>2, Zenon
    <2> DEFINE ns_c == {c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary))}
               newSnaps_c == {c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary_c))}
               sb_c(c) == IF c \in ns_c THEN f[c] ELSE TheBlock(g, SnapKey(ver, c, s.inputs, boundary))
               is_c(b) == \E c \in ns_c : f[c] = b
               so_c(b) == CHOOSE c \in ns_c : f[c] = b
               t_c == [c \in Contexts |-> [k \in Indices |->
                         IF c \in snaps /\ k * B = boundary THEN sb_c(c)
                         ELSE IF c \in Appended THEN newTab(c, k)
                         ELSE tab[r][c][k]]]
               of_c == IF done THEN (freed \cup PrivateOf(r)) \ published ELSE freed
               of_orig == IF done THEN (freed_c \cup PrivateOf(r)) \ published_c ELSE freed_c
    <2>4a. ns_c = newSnaps_c /\ of_c = of_orig
      BY ONLY <2>3
    <2>4b. \A b : is_c(b) <=> (\E c \in newSnaps_c : f[c] = b)
      BY ONLY <2>4a
    <2>4c. \A b : so_c(b) = (CHOOSE c \in newSnaps_c : f[c] = b)
      BY ONLY <2>4a, Zenon
    <2>5a. /\ boundary > 0 \/ snaps = {}
           /\ Room(g, Cardinality(ns_c))
           /\ f \in [ns_c -> FreeBlocks \ freed]
           /\ Injective(f)
      BY ONLY <2>2, <2>3, <2>4, <2>4a
    <2>5b. /\ bstate' = [b \in Blocks |->
                 IF is_c(b) THEN "shared"
                 ELSE IF b \in of_c THEN "free"
                 ELSE IF b \in published THEN "shared"
                 ELSE bstate[b]]
           /\ bgrp' = [b \in Blocks |->
                 IF is_c(b) THEN g ELSE IF b \in of_c THEN None ELSE bgrp[b]]
      BY ONLY <2>3, <2>4, <2>4a, <2>4b
    <2>5c. bkey' = [b \in Blocks |->
                 IF is_c(b) THEN SnapKey(ver, so_c(b), s.inputs, boundary)
                 ELSE IF b \in of_c THEN Nothing
                 ELSE IF b \in published THEN keyOf(b)
                 ELSE bkey[b]]
      <3> DEFINE Fk(b) ==
                   IF (\E c \in newSnaps_c : f[c] = b) THEN SnapKey(ver, CHOOSE c \in newSnaps_c : f[c] = b, s.inputs, boundary_c)
                   ELSE IF b \in of_orig THEN Nothing
                   ELSE IF b \in published_c THEN keyOf(b)
                   ELSE bkey[b]
                 Gk(b) ==
                   IF is_c(b) THEN SnapKey(ver, so_c(b), s.inputs, boundary)
                   ELSE IF b \in of_c THEN Nothing
                   ELSE IF b \in published THEN keyOf(b)
                   ELSE bkey[b]
      <3>1. bkey' = [b \in Blocks |-> Fk(b)]
        BY ONLY <2>4, Zenon
      <3>2. \A b \in Blocks : Fk(b) = Gk(b)
        <4> SUFFICES ASSUME NEW b \in Blocks PROVE Fk(b) = Gk(b)
          OBVIOUS
        <4>1. CASE is_c(b)
          BY ONLY <4>1, <2>3, <2>4b, <2>4c
        <4>2. CASE ~is_c(b) /\ b \in of_c
          BY ONLY <4>2, <2>4a, <2>4b
        <4>3. CASE ~is_c(b) /\ b \notin of_c
          BY ONLY <4>3, <2>3, <2>4a, <2>4b
        <4> QED
          BY ONLY <4>1, <4>2, <4>3
      <3> HIDE DEF Fk, Gk
      <3>3. bkey' = [b \in Blocks |-> Gk(b)]
        BY ONLY <3>1, <3>2
      <3> QED
        BY ONLY <3>3 DEF Gk
    <2>5d. bval' = [b \in Blocks |->
                 IF is_c(b)
                 THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, so_c(b), s.inputs, boundary) ELSE Nothing]
                 ELSE IF b \in of_c THEN Blank
                 ELSE [j \in Slots |-> IF clear(b, j) THEN Nothing ELSE bval[b][j]]]
      <3> DEFINE Fv(b) ==
                   IF (\E c \in newSnaps_c : f[c] = b)
                   THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, CHOOSE c \in newSnaps_c : f[c] = b, s.inputs, boundary_c) ELSE Nothing]
                   ELSE IF b \in of_orig THEN Blank
                   ELSE [j \in Slots |-> IF clear_c(b, j) THEN Nothing ELSE bval[b][j]]
                 Gv(b) ==
                   IF is_c(b)
                   THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, so_c(b), s.inputs, boundary) ELSE Nothing]
                   ELSE IF b \in of_c THEN Blank
                   ELSE [j \in Slots |-> IF clear(b, j) THEN Nothing ELSE bval[b][j]]
      <3>1. bval' = [b \in Blocks |-> Fv(b)]
        BY ONLY <2>4, Zenon
      <3>2. \A b \in Blocks : Fv(b) = Gv(b)
        <4> SUFFICES ASSUME NEW b \in Blocks PROVE Fv(b) = Gv(b)
          OBVIOUS
        <4>1. CASE is_c(b)
          BY ONLY <4>1, <2>3, <2>4b, <2>4c
        <4>2. CASE ~is_c(b) /\ b \in of_c
          BY ONLY <4>2, <2>4a, <2>4b
        <4>3. CASE ~is_c(b) /\ b \notin of_c
          <5>1. \A j \in Slots : clear_c(b, j) <=> clear(b, j)
            BY <2>3
          <5> QED
            BY ONLY <4>3, <2>4a, <2>4b, <5>1
        <4> QED
          BY ONLY <4>1, <4>2, <4>3
      <3> HIDE DEF Fv, Gv
      <3>3. bval' = [b \in Blocks |-> Gv(b)]
        BY ONLY <3>1, <3>2
      <3> QED
        BY ONLY <3>3 DEF Gv
    <2>5e. /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t_c]
           /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
      BY ONLY <2>3, <2>4, <2>4a
    <2> QED
      BY <2>2, <2>4, <2>5a, <2>5b, <2>5c, <2>5d, <2>5e
  <1> DEFINE newSnaps == {c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary))}
  <1>3. PICK f \in [newSnaps -> FreeBlocks \ freed] :
          /\ Injective(f)
          /\ LET snapBlock(c) == IF c \in newSnaps THEN f[c]
                                 ELSE TheBlock(g, SnapKey(ver, c, s.inputs, boundary))
                 isSnap(b) == \E c \in newSnaps : f[c] = b
                 snapOf(b) == CHOOSE c \in newSnaps : f[c] = b
                 t == [c \in Contexts |-> [k \in Indices |->
                         IF c \in snaps /\ k * B = boundary THEN snapBlock(c)
                         ELSE IF c \in Appended THEN newTab(c, k)
                         ELSE tab[r][c][k]]]
                 ownFreed == IF done THEN (freed \cup PrivateOf(r)) \ published ELSE freed
             IN
             /\ bstate' = [b \in Blocks |->
                   IF isSnap(b) THEN "shared"
                   ELSE IF b \in ownFreed THEN "free"
                   ELSE IF b \in published THEN "shared"
                   ELSE bstate[b]]
             /\ bkey' = [b \in Blocks |->
                   IF isSnap(b) THEN SnapKey(ver, snapOf(b), s.inputs, boundary)
                   ELSE IF b \in ownFreed THEN Nothing
                   ELSE IF b \in published THEN keyOf(b)
                   ELSE bkey[b]]
             /\ bval' = [b \in Blocks |->
                   IF isSnap(b)
                   THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, snapOf(b), s.inputs, boundary) ELSE Nothing]
                   ELSE IF b \in ownFreed THEN Blank
                   ELSE [j \in Slots |-> IF clear(b, j) THEN Nothing ELSE bval[b][j]]]
             /\ bgrp' = [b \in Blocks |->
                   IF isSnap(b) THEN g ELSE IF b \in ownFreed THEN None ELSE bgrp[b]]
             /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t]
             /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
    BY ONLY <1>2
  <1> DEFINE snapBlock(c) == IF c \in newSnaps THEN f[c]
                             ELSE TheBlock(g, SnapKey(ver, c, s.inputs, boundary))
             isSnap(b) == \E c \in newSnaps : f[c] = b
             snapOf(b) == CHOOSE c \in newSnaps : f[c] = b
             t == [c \in Contexts |-> [k \in Indices |->
                     IF c \in snaps /\ k * B = boundary THEN snapBlock(c)
                     ELSE IF c \in Appended THEN newTab(c, k)
                     ELSE tab[r][c][k]]]
             ownFreed == IF done THEN (freed \cup PrivateOf(r)) \ published ELSE freed
  <1> HIDE DEF t
  <1>3b. /\ boundary > 0 \/ snaps = {}
         /\ Room(g, Cardinality(newSnaps))
    BY ONLY <1>2
  <1>3a. /\ f \in [newSnaps -> FreeBlocks \ freed]
         /\ Injective(f)
         /\ bstate' = [b \in Blocks |->
               IF isSnap(b) THEN "shared"
               ELSE IF b \in ownFreed THEN "free"
               ELSE IF b \in published THEN "shared"
               ELSE bstate[b]]
         /\ bkey' = [b \in Blocks |->
               IF isSnap(b) THEN SnapKey(ver, snapOf(b), s.inputs, boundary)
               ELSE IF b \in ownFreed THEN Nothing
               ELSE IF b \in published THEN keyOf(b)
               ELSE bkey[b]]
         /\ bval' = [b \in Blocks |->
               IF isSnap(b)
               THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, snapOf(b), s.inputs, boundary) ELSE Nothing]
               ELSE IF b \in ownFreed THEN Blank
               ELSE [j \in Slots |-> IF clear(b, j) THEN Nothing ELSE bval[b][j]]]
         /\ bgrp' = [b \in Blocks |->
               IF isSnap(b) THEN g ELSE IF b \in ownFreed THEN None ELSE bgrp[b]]
         /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t]
         /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
    BY ONLY <1>3 DEF t
  (* Disjointness of block categories in Commit. *)
  <1>5. /\ \A b \in Blocks : isSnap(b) => bstate[b] = "free"
        /\ \A b \in Blocks : b \in ownFreed => bstate[b] = "private" /\ Holds(r, b)
        /\ \A b \in Blocks : b \in published => bstate[b] = "private" /\ Holds(r, b)
        /\ \A b \in Blocks, j \in Slots : clear(b, j) => bstate[b] = "private" /\ Holds(r, b)
        /\ \A b \in Blocks : ~(b \in ownFreed /\ b \in published)
        /\ \A b \in Blocks, j \in Slots : ~(b \in published /\ clear(b, j))
    <2>1. \A b \in Blocks : isSnap(b) => bstate[b] = "free"
      BY <1>3a DEF FreeBlocks
    <2>2. \A b \in Blocks : b \in freed => bstate[b] = "private" /\ Holds(r, b)
      BY <1>1a DEF Holds, Appended
    <2>3. \A b \in Blocks : b \in PrivateOf(r) => bstate[b] = "private" /\ Holds(r, b)
      BY HoldsInHeld DEF PrivateOf
    <2>4. \A b \in Blocks : b \in ownFreed => bstate[b] = "private" /\ Holds(r, b)
      BY <2>2, <2>3
    <2>5. \A b \in Blocks : b \in published => bstate[b] = "private" /\ Holds(r, b)
      BY <1>1a DEF Holds, Appended
    <2>6. \A b \in Blocks, j \in Slots : clear(b, j) => bstate[b] = "private" /\ Holds(r, b)
      <3> SUFFICES ASSUME NEW b \in Blocks, NEW j \in Slots, clear(b, j)
                   PROVE  bstate[b] = "private" /\ Holds(r, b)
        OBVIOUS
      <3>1. PICK c \in Appended, k \in Indices : tab[r][c][k] = b /\ (k - 1) * B + j > written
        OBVIOUS
      <3>1a. B \in Nat /\ (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B /\ j \in Nat /\ j <= B
        BY <3>1, Assumptions, MulSub1 DEF Sizes, Slots, Indices
      <3>1b. written \in Nat /\ m \in Nat /\ n[r] \in Nat /\ s.base = n[r] /\ s.base < m /\ m <= written
        BY <1>4
      <3>2. k * B > n[r]
        BY ONLY <3>1, <3>1a, <3>1b
      <3>3. bstate[b] = "private"
        BY <1>1, <3>1, <3>2 DEF ReqInv
      <3>4. Holds(r, b)
        BY <3>1 DEF Holds, Appended
      <3> QED
        BY <3>3, <3>4
    <2>7. \A b \in Blocks : ~(b \in ownFreed /\ b \in published)
      <3> SUFFICES ASSUME NEW b \in Blocks, b \in ownFreed, b \in published PROVE FALSE
        OBVIOUS
      <3>1. ~done /\ b \in freed
        OBVIOUS
      <3>2. PICK c1 \in Appended, k1 \in Indices : tab[r][c1][k1] = b /\ full(c1, k1) /\ ~dup(c1, k1)
        BY <1>1a
      <3>3. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b /\ (dropped(c2, k2) \/ dup(c2, k2))
        BY <1>1a, <3>1
      <3>4. c1 = c2 /\ k1 = k2
        BY <3>2, <3>3 DEF PrivUnique
      <3>5. (k1 - 1) * B \in Nat /\ reserved \in Nat /\ (k1 - 1) * B < reserved
        BY <1>4, <3>2, Assumptions, MulSub1 DEF Sizes, Indices
      <3>6. ~dropped(c1, k1)
        BY <3>2, <3>5
      <3> QED
        BY <3>2, <3>3, <3>4, <3>6
    <2>8. \A b \in Blocks, j \in Slots : ~(b \in published /\ clear(b, j))
      <3> SUFFICES ASSUME NEW b \in Blocks, NEW j \in Slots, b \in published, clear(b, j) PROVE FALSE
        OBVIOUS
      <3>1. PICK c1 \in Appended, k1 \in Indices : tab[r][c1][k1] = b /\ full(c1, k1)
        BY <1>1a
      <3>2. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b /\ (k2 - 1) * B + j > written
        OBVIOUS
      <3>3. c1 = c2 /\ k1 = k2
        BY <3>1, <3>2 DEF PrivUnique
      <3>4. (k1 - 1) * B \in Nat /\ k1 * B \in Nat /\ j \in Nat /\ (k1 - 1) * B + j <= k1 * B
            /\ m \in Nat /\ written \in Nat /\ m <= written
        BY <1>4, <3>1, Assumptions, MulSub1 DEF Sizes, Slots, Indices
      <3> QED
        BY ONLY <3>1, <3>2, <3>3, <3>4
    <2> QED
      BY <2>1, <2>4, <2>5, <2>6, <2>7, <2>8
  (* Blocks not free and not private-of-r are completely untouched. *)
  <1>6. \A b \in Blocks : (bstate[b] # "free" /\ ~(bstate[b] = "private" /\ Holds(r, b))) =>
          bstate'[b] = bstate[b] /\ bkey'[b] = bkey[b] /\ bval'[b] = bval[b] /\ bgrp'[b] = bgrp[b]
    <2> SUFFICES ASSUME NEW b \in Blocks, bstate[b] # "free", ~(bstate[b] = "private" /\ Holds(r, b))
                 PROVE  bstate'[b] = bstate[b] /\ bkey'[b] = bkey[b] /\ bval'[b] = bval[b] /\ bgrp'[b] = bgrp[b]
      OBVIOUS
    <2>1. ~isSnap(b) /\ b \notin ownFreed /\ b \notin published /\ \A j \in Slots : ~clear(b, j)
      BY <1>5
    <2> QED
      BY <1>0f, <1>3a, <2>1 DEF FcnInv
  (* Published blocks have valid key (including Prefix \in ever') and matching content. *)
  <1>7. \A b \in Blocks : b \in published =>
          \E c \in Appended, k \in Indices :
            /\ tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
            /\ keyOf(b) = pubKey(c, k)
            /\ ValidKeyAt(pubKey(c, k), ver', ever')
            /\ bval'[b] = KeyContent(pubKey(c, k))
            /\ bgrp'[b] = g
    <2> SUFFICES ASSUME NEW b \in Blocks, b \in published
                 PROVE  \E c \in Appended, k \in Indices :
                          /\ tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
                          /\ keyOf(b) = pubKey(c, k)
                          /\ ValidKeyAt(pubKey(c, k), ver', ever')
                          /\ bval'[b] = KeyContent(pubKey(c, k))
                          /\ bgrp'[b] = g
      OBVIOUS
    <2>1. PICK c \in Appended, k \in Indices : tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
      BY <1>1a
    <2>2. \A x \in Appended \X Indices : tab[r][x[1]][x[2]] = b => x = <<c, k>>
      <3> SUFFICES ASSUME NEW x \in Appended \X Indices, tab[r][x[1]][x[2]] = b PROVE x = <<c, k>>
        OBVIOUS
      <3>1. x[1] = c /\ x[2] = k
        BY <2>1 DEF PrivUnique
      <3> QED
        BY <3>1
    <2>3. keyOf(b) = pubKey(c, k)
      <3>1. (CHOOSE x \in Appended \X Indices : tab[r][x[1]][x[2]] = b) = <<c, k>>
        BY <2>1, <2>2
      <3> QED
        BY <3>1
    <2>4. k * B \in 1 .. m /\ k * B <= Len(r2) /\ Prefix(r2, k * B) \in ever'
      <3>1. k \in Nat /\ k >= 1 /\ k * B \in Nat /\ k * B >= B
        BY <2>1, MulSub1 DEF Indices
      <3>2. k * B \in 1 .. m /\ k * B <= Len(r2)
        BY <1>4, <2>1, <3>1
      <3> QED
        BY <1>1, <3>2
    <2>5. ValidKeyAt(pubKey(c, k), ver', ever')
          /\ \A j \in Slots : KeyContent(pubKey(c, k))[j] = PosContent(ver, c, r2, (k - 1) * B + j)
      <3>1. ver' = ver /\ ver \in Nat /\ ver \in 1 .. ver' /\ r2 \in Seq(Vocab)
        BY <1>1, <1>4
      <3>2. ValidKeyAt(pubKey(c, k), ver', ever')
        BY <2>1, <2>4, <3>1, BlockKeyValid
      <3>3. \A j \in Slots : KeyContent(pubKey(c, k))[j] = PosContent(ver, c, r2, (k - 1) * B + j)
        BY <2>1, <2>4, <3>1, BlockKeyContent
      <3> QED
        BY <3>2, <3>3
    <2>6. bval'[b] = bval[b] /\ bgrp'[b] = g
      <3>1. ~isSnap(b) /\ b \notin ownFreed /\ \A j \in Slots : ~clear(b, j)
        BY <1>5
      <3>2. bgrp[b] = g
        BY <1>1, <2>1 DEF ReqInv
      <3> QED
        BY <1>0f, <1>3a, <3>1, <3>2 DEF FcnInv
    <2>7. \A j \in Slots : bval'[b][j] = KeyContent(pubKey(c, k))[j]
      <3> SUFFICES ASSUME NEW j \in Slots PROVE bval'[b][j] = KeyContent(pubKey(c, k))[j]
        OBVIOUS
      <3> DEFINE i == (k - 1) * B + j
      <3>1. i \in Nat /\ i >= 1 /\ i <= m /\ i \in 1 .. m /\ i \in 1 .. DevN(r)
            /\ BlockOf(i) = k /\ SlotOf(i) = j
        BY <1>4, <2>1, BlockSlotUnique, MulSub1 DEF Slots, Indices
      <3>2. bval[b][j] = PosContent(ver, c, DevRec(r), i)
        BY <1>1, <2>1, <3>1 DEF ContentInv
      <3>3. PosContent(ver, c, DevRec(r), i) = PosContent(ver, c, r2, i)
        BY <1>4, <3>1 DEF PosContent
      <3> QED
        BY <2>5, <2>6, <3>2, <3>3
    <2>8. KeyContent(pubKey(c, k)) = [j \in Slots |-> KeyContent(pubKey(c, k))[j]]
      <3>1. pubKey(c, k)[3] \in {"content", "prefix"}
        BY KeyVersionDesign DEF BlockKey
      <3> QED
        BY <3>1 DEF KeyContent
    <2>9. bval'[b] = KeyContent(pubKey(c, k))
      BY <1>0f, <2>6, <2>7, <2>8 DEF FcnInv
    <2> QED
      BY <2>1, <2>3, <2>5, <2>6, <2>9
  (* Snapshot blocks have valid key and matching content. *)
  <1>8. \A c \in newSnaps :
          /\ f[c] \in Blocks /\ f[c] # None
          /\ bstate[f[c]] = "free"
          /\ snapOf(f[c]) = c
          /\ bstate'[f[c]] = "shared"
          /\ bgrp'[f[c]] = g
          /\ bkey'[f[c]] = SnapKey(ver, c, s.inputs, boundary)
          /\ ValidKeyAt(bkey'[f[c]], ver', ever')
          /\ bval'[f[c]] = KeyContent(bkey'[f[c]])
    <2> SUFFICES ASSUME NEW c \in newSnaps
                 PROVE  /\ f[c] \in Blocks /\ f[c] # None
                        /\ bstate[f[c]] = "free"
                        /\ snapOf(f[c]) = c
                        /\ bstate'[f[c]] = "shared"
                        /\ bgrp'[f[c]] = g
                        /\ bkey'[f[c]] = SnapKey(ver, c, s.inputs, boundary)
                        /\ ValidKeyAt(bkey'[f[c]], ver', ever')
                        /\ bval'[f[c]] = KeyContent(bkey'[f[c]])
      OBVIOUS
    <2>1. f[c] \in FreeBlocks /\ f[c] \in Blocks /\ bstate[f[c]] = "free"
      BY <1>3a DEF FreeBlocks
    <2>2. \A c2 \in newSnaps : f[c2] = f[c] => c2 = c
      BY <1>3a DEF Injective
    <2>3. snapOf(f[c]) = c
      BY <2>2
    <2>4. boundary > 0 /\ boundary >= B /\ boundary % B = 0 /\ boundary <= Len(s.inputs)
          /\ Prefix(s.inputs, boundary) \in ever'
      BY <1>3b, <1>4
    <2>5. ValidKeyAt(SnapKey(ver, c, s.inputs, boundary), ver', ever')
          /\ KeyContent(SnapKey(ver, c, s.inputs, boundary))
               = [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, s.inputs, boundary) ELSE Nothing]
      <3>1. ver' = ver /\ ver \in Nat /\ ver \in 1 .. ver' /\ c \in Overwritten
        BY <1>1
      <3> QED
        BY <1>4, <2>4, <3>1, SnapKeyContent
    <2>6. /\ isSnap(f[c])
          /\ bstate'[f[c]] = "shared"
          /\ bgrp'[f[c]] = g
          /\ bkey'[f[c]] = SnapKey(ver, c, s.inputs, boundary)
          /\ bval'[f[c]] = [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, s.inputs, boundary) ELSE Nothing]
      BY <1>3a, <2>1, <2>3
    <2> QED
      BY <2>1, <2>3, <2>5, <2>6
  <1>9. TypeInv'
    <2>1. \A c \in Contexts, k \in Indices : t[c][k] \in Blocks \cup {None}
      <3> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices PROVE t[c][k] \in Blocks \cup {None}
        OBVIOUS
      <3>1. CASE c \in snaps /\ k * B = boundary
        <4>1. CASE c \in newSnaps
          BY <3>1, <4>1, <1>8 DEF t
        <4>2. CASE c \notin newSnaps
          <5>1. Found(g, SnapKey(ver, c, s.inputs, boundary))
            BY <3>1, <4>2
          <5> QED
            BY <3>1, <4>2, <5>1, TheBlockProps DEF t
        <4> QED
          BY <4>1, <4>2
      <3>2. CASE ~(c \in snaps /\ k * B = boundary) /\ c \in Appended
        <4>1. CASE dropped(c, k) \/ unheld(c, k)
          BY <3>2, <4>1 DEF t
        <4>2. CASE ~(dropped(c, k) \/ unheld(c, k)) /\ dup(c, k)
          BY <3>2, <4>2, TheBlockProps DEF t
        <4>3. CASE ~(dropped(c, k) \/ unheld(c, k)) /\ ~dup(c, k)
          BY <3>2, <4>3 DEF t
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>3. CASE ~(c \in snaps /\ k * B = boundary) /\ c \notin Appended
        BY <3>3 DEF t
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>2. ever' \subseteq Seq(Vocab)
      <3>1. \A i \in 1 .. m : Prefix(r2, i) \in Seq(Vocab)
        <4> SUFFICES ASSUME NEW i \in 1 .. m PROVE Prefix(r2, i) \in Seq(Vocab)
          OBVIOUS
        <4>1. i \in Nat /\ i <= Len(r2)
          BY <1>4
        <4> QED
          BY <1>4, <4>1, PrefixProps
      <3> QED
        BY <1>1, <3>1
    <2>3. /\ phase' \in [Requests -> {"waiting", "running", "done"}]
          /\ rec' \in [Requests -> Seq(Vocab)]
          /\ \A x \in Requests : Len(rec'[x]) >= 1
          /\ \A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen
          /\ n' \in [Requests -> 0 .. MaxLen]
          /\ tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
          /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
          /\ steps' \in [Requests -> Seq(StepRec)]
          /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
          /\ bstate' \in [Blocks -> {"free", "private", "shared"}]
          /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
          /\ \A b \in Blocks : DOMAIN bval'[b] = Slots
          /\ bgrp' \in [Blocks -> Groups \cup {None}]
      <3>1. /\ phase' \in [Requests -> {"waiting", "running", "done"}]
            /\ rec' \in [Requests -> Seq(Vocab)]
            /\ \A x \in Requests : Len(rec'[x]) >= 1
            /\ \A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen
            /\ n' \in [Requests -> 0 .. MaxLen]
        <4>0. 0 \in 0 .. MaxLen
          BY ONLY Assumptions DEF Sizes
        <4>1. phase' \in [Requests -> {"waiting", "running", "done"}]
              /\ (\A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen)
              /\ n' \in [Requests -> 0 .. MaxLen]
          BY <1>1, <1>4, <4>0 DEF TypeInv
        <4>2. rec' \in [Requests -> Seq(Vocab)] /\ (\A x \in Requests : Len(rec'[x]) >= 1)
          BY <1>1, <1>4 DEF TypeInv
        <4> QED
          BY ONLY <4>1, <4>2
      <3>2. /\ t \in [Contexts -> [Indices -> Blocks \cup {None}]]
            /\ Empty \in [Contexts -> [Indices -> Blocks \cup {None}]]
            /\ NoLive \in [Contexts -> Blocks \cup {None}]
        BY <2>1 DEF t, Empty, NoLive
      <3>3. /\ tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
            /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
            /\ steps' \in [Requests -> Seq(StepRec)]
            /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
        <4>1. <<>> \in Seq(StepRec) /\ Len(<<>>) = 0 /\ 0 <= MaxInFlight
          BY EmptySeq, Assumptions DEF Sizes
        <4>2. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
              /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
          BY <1>1, <1>3a, <3>2 DEF TypeInv
        <4>3. steps' \in [Requests -> Seq(StepRec)]
              /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
          BY <1>1, <1>3a, <1>4, <4>1 DEF TypeInv
        <4> QED
          BY ONLY <4>2, <4>3
      <3>4. /\ bstate' \in [Blocks -> {"free", "private", "shared"}]
            /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
            /\ \A b \in Blocks : DOMAIN bval'[b] = Slots
            /\ bgrp' \in [Blocks -> Groups \cup {None}]
        BY <1>3a DEF Blank
      <3> QED
        BY ONLY <3>1, <3>3, <3>4
    <2> QED
      BY <1>1, <2>2, <2>3 DEF TypeInv
  <1>10. BlockInv'
    <2> SUFFICES ASSUME NEW b \in Blocks
                 PROVE  /\ bstate'[b] = "free" => bgrp'[b] = None /\ bkey'[b] = Nothing /\ bval'[b] = Blank
                        /\ bstate'[b] # "free" => bgrp'[b] \in Groups
                        /\ bstate'[b] = "private" => bkey'[b] = Nothing
                        /\ bstate'[b] = "shared" => ValidKeyAt(bkey'[b], ver', ever') /\ bval'[b] = KeyContent(bkey'[b])
      BY DEF BlockInv, ValidKey, ValidKeyAt
    <2>1. CASE isSnap(b)
      <3>1. PICK c \in newSnaps : f[c] = b
        BY <2>1
      <3> QED
        BY <3>1, <1>8
    <2>2. CASE ~isSnap(b) /\ b \in ownFreed
      BY <2>2, <1>3a
    <2>3. CASE ~isSnap(b) /\ b \notin ownFreed /\ b \in published
      <3>1. PICK c \in Appended, k \in Indices :
              /\ tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)
              /\ keyOf(b) = pubKey(c, k)
              /\ ValidKeyAt(pubKey(c, k), ver', ever')
              /\ bval'[b] = KeyContent(pubKey(c, k))
              /\ bgrp'[b] = g
        BY <2>3, <1>7
      <3>2. bstate'[b] = "shared" /\ bkey'[b] = keyOf(b)
        BY <2>3, <1>3a
      <3> QED
        BY <3>1, <3>2
    <2>4. CASE ~isSnap(b) /\ b \notin ownFreed /\ b \notin published
      <3>1. bstate'[b] = bstate[b] /\ bkey'[b] = bkey[b] /\ bgrp'[b] = bgrp[b]
        BY <2>4, <1>3a
      <3>2. bstate[b] # "private" => bval'[b] = bval[b]
        BY <2>4, <1>0f, <1>3a, <1>5 DEF FcnInv
      <3>3. bstate[b] = "shared" => ValidKeyAt(bkey[b], ver', ever')
        BY <1>1 DEF BlockInv, ValidKey, ValidKeyAt
      <3> QED
        BY <2>4, <3>1, <3>2, <3>3 DEF BlockInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>11. ReqInv'
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ phase'[x] # "running" =>
                              n'[x] = 0 /\ steps'[x] = <<>> /\ tab'[x] = Empty /\ live'[x] = NoLive
                        /\ phase'[x] = "running" =>
                              /\ n'[x] < Len(rec'[x])
                              /\ n'[x] < MaxLen
                              /\ Upper(x)' <= MaxLen
                              /\ \A c \in Appended : live'[x][c] = None
                              /\ \A c \in Overwritten :
                                    /\ live'[x][c] \in Blocks
                                    /\ bstate'[live'[x][c]] = "private"
                                    /\ bgrp'[live'[x][c]] = grp'[x]
                                    /\ \A k \in Indices :
                                          tab'[x][c][k] # None =>
                                              bstate'[tab'[x][c][k]] = "shared" /\ bgrp'[tab'[x][c][k]] = grp'[x]
                              /\ \A c \in Appended, k \in Indices :
                                    tab'[x][c][k] # None =>
                                        /\ bstate'[tab'[x][c][k]] # "free"
                                        /\ bgrp'[tab'[x][c][k]] = grp'[x]
                                        /\ (k - 1) * B < Upper(x)'
                                        /\ k * B > n'[x] => bstate'[tab'[x][c][k]] = "private"
      BY DEF ReqInv
    <2>1. CASE x = r /\ done
      BY <2>1, <1>1, <1>3a
    <2>2. CASE x = r /\ ~done
      <3>1. phase'[r] = "running" /\ n'[r] = m /\ steps'[r] = rest /\ grp'[r] = g
            /\ n'[r] < Len(rec'[r]) /\ n'[r] < MaxLen /\ Upper(r)' = reserved /\ Upper(r)' <= MaxLen
            /\ tab'[r] = t /\ live'[r] = live[r]
        BY <2>2, <1>1, <1>3a, <1>4
      <3>2. \A c \in Overwritten :
              /\ live'[r][c] \in Blocks /\ bstate'[live'[r][c]] = "private" /\ bgrp'[live'[r][c]] = g
              /\ \A k \in Indices : tab'[r][c][k] # None =>
                    bstate'[tab'[r][c][k]] = "shared" /\ bgrp'[tab'[r][c][k]] = g
        <4> SUFFICES ASSUME NEW c \in Overwritten
                     PROVE  /\ live[r][c] \in Blocks /\ bstate'[live[r][c]] = "private" /\ bgrp'[live[r][c]] = g
                            /\ \A k \in Indices : t[c][k] # None =>
                                  bstate'[t[c][k]] = "shared" /\ bgrp'[t[c][k]] = g
          BY <3>1
        <4>1. live[r][c] \in Blocks /\ bstate[live[r][c]] = "private" /\ bgrp[live[r][c]] = g
          BY <1>1 DEF ReqInv
        <4>2. ~isSnap(live[r][c]) /\ live[r][c] \notin ownFreed /\ live[r][c] \notin published
          <5>1. ~isSnap(live[r][c])
            BY <4>1, <1>5
          <5>2. live[r][c] \notin freed
            <6> SUFFICES ASSUME live[r][c] \in freed PROVE FALSE
              OBVIOUS
            <6>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = live[r][c]
              BY <1>1a
            <6> QED
              BY <4>1, <6>1 DEF PrivUnique, Appended
          <5>3. live[r][c] \notin ownFreed
            BY <2>2, <5>2
          <5>4. live[r][c] \notin published
            <6> SUFFICES ASSUME live[r][c] \in published PROVE FALSE
              OBVIOUS
            <6>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = live[r][c]
              BY <1>1a
            <6> QED
              BY <4>1, <6>1 DEF PrivUnique, Appended
          <5> QED
            BY <5>1, <5>3, <5>4
        <4>3. bstate'[live[r][c]] = "private" /\ bgrp'[live[r][c]] = g
          BY <1>3a, <4>1, <4>2
        <4>4. \A k \in Indices : t[c][k] # None => bstate'[t[c][k]] = "shared" /\ bgrp'[t[c][k]] = g
          <5> SUFFICES ASSUME NEW k \in Indices, t[c][k] # None
                       PROVE  bstate'[t[c][k]] = "shared" /\ bgrp'[t[c][k]] = g
            OBVIOUS
          <5>1. CASE c \in snaps /\ k * B = boundary
            <6>1. CASE c \in newSnaps
              BY <5>1, <6>1, <1>8 DEF t, Overwritten
            <6>2. CASE c \notin newSnaps
              <7>1. Found(g, SnapKey(ver, c, s.inputs, boundary))
                BY <5>1, <6>2
              <7>2. t[c][k] = TheBlock(g, SnapKey(ver, c, s.inputs, boundary))
                BY <5>1, <6>2 DEF t, Overwritten
              <7>3. t[c][k] \in Blocks /\ bstate[t[c][k]] = "shared" /\ bgrp[t[c][k]] = g
                BY <7>1, <7>2, TheBlockProps
              <7> QED
                BY <7>3, <1>6
            <6> QED
              BY <6>1, <6>2
          <5>2. CASE ~(c \in snaps /\ k * B = boundary)
            <6>1. t[c][k] = tab[r][c][k]
              BY <5>2, AppendedDisjointOverwritten DEF t, Overwritten
            <6>2. tab[r][c][k] \in Blocks /\ bstate[tab[r][c][k]] = "shared" /\ bgrp[tab[r][c][k]] = g
              BY <1>1, <6>1 DEF ReqInv, Overwritten
            <6> QED
              BY <6>1, <6>2, <1>6
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, <4>3, <4>4
      <3>3. \A c \in Appended, k \in Indices :
              t[c][k] # None =>
                /\ bstate'[t[c][k]] # "free"
                /\ bgrp'[t[c][k]] = g
                /\ (k - 1) * B < reserved
                /\ (k * B > m => bstate'[t[c][k]] = "private")
        <4> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, t[c][k] # None
                     PROVE  /\ bstate'[t[c][k]] # "free"
                            /\ bgrp'[t[c][k]] = g
                            /\ (k - 1) * B < reserved
                            /\ (k * B > m => bstate'[t[c][k]] = "private")
          OBVIOUS
        <4>1. c \notin snaps /\ t[c][k] = newTab(c, k)
          BY AppendedDisjointOverwritten DEF t, Appended
        <4>2. ~dropped(c, k) /\ ~unheld(c, k) /\ tab[r][c][k] # None
          BY <4>1
        <4>3. tab[r][c][k] \in Blocks /\ bstate[tab[r][c][k]] # "free" /\ bgrp[tab[r][c][k]] = g
          BY <1>1, <4>2 DEF ReqInv, Appended
        <4>4. (k - 1) * B < reserved
          <5> SUFFICES ASSUME (k - 1) * B >= reserved PROVE FALSE
            BY <1>4, Assumptions, MulSub1 DEF Sizes, Indices
          <5>1. k * B > n[r]
            BY <1>4, MulSub1 DEF Indices
          <5>2. bstate[tab[r][c][k]] = "private"
            BY <1>1, <4>2, <5>1 DEF ReqInv
          <5>3. dropped(c, k)
            BY <4>2, <5>2
          <5> QED
            BY <4>2, <5>3
        <4>5. CASE dup(c, k)
          <5>1. k * B <= m /\ Found(g, pubKey(c, k)) /\ t[c][k] = TheBlock(g, pubKey(c, k))
            BY <4>1, <4>2, <4>5
          <5>2. t[c][k] \in Blocks /\ bstate[t[c][k]] = "shared" /\ bgrp[t[c][k]] = g
            BY <5>1, TheBlockProps
          <5>3. ~(k * B > m)
            BY <1>4, <5>1, Assumptions, MulNonNeg DEF Sizes, Indices
          <5> QED
            BY <4>4, <5>2, <5>3, <1>6
        <4>6. CASE ~dup(c, k)
          <5> DEFINE b == tab[r][c][k]
          <5>1. t[c][k] = b
            BY <4>1, <4>2, <4>6
          <5>2. ~isSnap(b) /\ b \notin ownFreed
            <6>1. ~isSnap(b)
              BY <4>3, <1>5
            <6>2. b \notin freed
              <7> SUFFICES ASSUME b \in freed PROVE FALSE
                OBVIOUS
              <7>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b /\ (dropped(c2, k2) \/ dup(c2, k2))
                BY <1>1a
              <7>2. bstate[b] = "private"
                BY <7>1
              <7>3. c2 = c /\ k2 = k
                BY <4>2, <7>1, <7>2 DEF PrivUnique
              <7> QED
                BY <4>2, <4>6, <7>1, <7>3
            <6> QED
              BY <2>2, <6>1, <6>2
          <5>3. CASE b \in published
            <6>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b /\ full(c2, k2)
              BY <1>1a, <5>3
            <6>2. c2 = c /\ k2 = k /\ k * B <= m
              BY <4>2, <6>1 DEF PrivUnique
            <6>3. ~(k * B > m)
              BY <1>4, <6>2, Assumptions, MulNonNeg DEF Sizes, Indices
            <6> QED
              BY <1>3a, <4>3, <4>4, <5>1, <5>2, <5>3, <6>3
          <5>4. CASE b \notin published
            <6>1. bstate'[b] = bstate[b] /\ bgrp'[b] = g
              BY <1>3a, <4>3, <5>2, <5>4
            <6>2. k * B > m => bstate[b] = "private"
              <7> SUFFICES ASSUME k * B > m PROVE bstate[b] = "private"
                OBVIOUS
              <7>1. k * B \in Nat /\ m \in Nat /\ n[r] \in Nat /\ k * B > n[r]
                <8>1. k \in Nat /\ B \in Nat
                  BY ONLY <4>1, Assumptions DEF Sizes, Indices
                <8>2. k * B \in Nat
                  BY ONLY <8>1, MulNonNeg
                <8> QED
                  BY <1>4, <8>2
              <7> QED
                BY <1>1, <4>2, <7>1 DEF ReqInv
            <6> QED
              BY <4>3, <4>4, <5>1, <6>1, <6>2
          <5> QED
            BY <5>3, <5>4
        <4> QED
          BY <4>5, <4>6
      <3> QED
        BY <2>2, <1>1, <3>1, <3>2, <3>3 DEF ReqInv
    <2>3. CASE x # r
      <3>1. phase'[x] = phase[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x] /\ rec'[x] = rec[x]
            /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
        BY <2>3, <1>1, <1>3a DEF Upper
      <3>2. \A b \in Blocks : Holds(x, b) =>
              bstate'[b] = bstate[b] /\ bgrp'[b] = bgrp[b]
        <4> SUFFICES ASSUME NEW b \in Blocks, Holds(x, b)
                     PROVE  bstate'[b] = bstate[b] /\ bgrp'[b] = bgrp[b]
          OBVIOUS
        <4>1. phase[x] = "running"
          BY DEF Holds, ReqInv, Empty, NoLive
        <4>2. bstate[b] # "free"
          <5>1. \A c \in Contexts : c \in Appended \/ c \in Overwritten
            BY AppendedDisjointOverwritten
          <5> QED
            BY <4>1, <5>1 DEF Holds, ReqInv
        <4>3. ~(bstate[b] = "private" /\ Holds(r, b))
          BY <2>3 DEF PrivUnique
        <4> QED
          BY <4>2, <4>3, <1>6
      <3>3. /\ \A c \in Contexts, k \in Indices : tab[x][c][k] # None =>
                  tab[x][c][k] \in Blocks /\ Holds(x, tab[x][c][k])
            /\ \A c \in Overwritten : live[x][c] # None =>
                  live[x][c] \in Blocks /\ Holds(x, live[x][c])
        <4>1. \A c \in Contexts, k \in Indices : tab[x][c][k] # None =>
                tab[x][c][k] \in Blocks /\ Holds(x, tab[x][c][k])
          BY DEF Holds, TypeInv
        <4>2. \A c \in Overwritten : live[x][c] # None =>
                live[x][c] \in Blocks /\ Holds(x, live[x][c])
          BY DEF Holds, TypeInv, Overwritten
        <4> QED
          BY ONLY <4>1, <4>2
      <3> QED
        BY <2>3, <3>1, <3>2, <3>3 DEF ReqInv, Appended, Overwritten
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>12. StepInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, k \in StepIndices(n'[x], Upper(x)') :
                              tab'[x][c][k] # None /\ bstate'[tab'[x][c][k]] = "private"
                        /\ \A i0, j \in 1 .. Len(steps'[x]) :
                              (j < i0 /\ steps'[x][i0].fwd) => steps'[x][j].fwd
                        /\ \A j \in 1 .. Len(steps'[x]) :
                              /\ \A c \in Appended, k \in StepIndices(n'[x], n'[x] + SumBounds(SubSeq(steps'[x], 1, j))) :
                                    steps'[x][j].blk[c][k] = tab'[x][c][k]
                              /\ steps'[x][j].fwd =>
                                    LET st == steps'[x][j]
                                        prevN == IF j = 1 THEN n'[x] ELSE steps'[x][j - 1].m
                                        prevRec == IF j = 1 THEN rec'[x] ELSE steps'[x][j - 1].out
                                    IN
                                    /\ st.base = prevN
                                    /\ st.top = st.base + st.bound
                                    /\ st.base < st.m /\ st.m <= st.top
                                    /\ Len(st.inputs) = st.top
                                    /\ Len(st.out) >= Len(prevRec)
                                    /\ st.m < Len(st.out)
                                    /\ Prefix(st.out, Len(prevRec)) = prevRec
                                    /\ Prefix(st.out, st.m) = Prefix(st.inputs, st.m)
                                    /\ \A p \in (Len(prevRec) + 1) .. Len(st.out) :
                                           st.out[p] = NextToken(Prefix(st.out, p - 1))
      BY DEF StepInv
    <2>1. CASE x = r
      <3>1. ~done /\ n'[r] = m /\ rec'[r] = r2 /\ steps'[r] = rest /\ tab'[r] = t /\ Upper(r)' = reserved
        BY <1>1, <1>3a, <1>4, <2>1 DEF Running
      <3>2. \A c \in Appended, k \in StepIndices(m, reserved) :
              t[c][k] = tab[r][c][k] /\ t[c][k] # None /\ bstate'[t[c][k]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(m, reserved)
                     PROVE  t[c][k] = tab[r][c][k] /\ t[c][k] # None /\ bstate'[t[c][k]] = "private"
          OBVIOUS
        <4>1. k \in Indices /\ (k - 1) * B < reserved /\ k * B > m
              /\ k \in StepIndices(n[r], Upper(r))
          <5>1. k \in Indices /\ (k - 1) * B < reserved /\ k * B > m
            BY DEF StepIndices
          <5>2. k \in StepIndices(n[r], Upper(r))
            BY <1>4, StepIndicesMono
          <5> QED
            BY <5>1, <5>2
        <4> DEFINE b == tab[r][c][k]
        <4>2. b # None /\ b \in Blocks /\ bstate[b] = "private"
          BY <1>1, <4>1 DEF StepInv, Appended
        <4>3. ~unheld(c, k) /\ ~dropped(c, k) /\ ~full(c, k) /\ ~dup(c, k)
          <5>1. (k - 1) * B \in Nat /\ k * B \in Nat /\ Window[c] \in Nat
            BY <4>1, Assumptions, MulSub1 DEF Sizes, Indices, Appended
          <5> QED
            BY <1>4, <4>1, <5>1
        <4>4. t[c][k] = b
          BY <4>1, <4>3, AppendedDisjointOverwritten DEF t, Appended
        <4>5. ~isSnap(b) /\ b \notin ownFreed /\ b \notin published
          <5>1. ~isSnap(b)
            BY <4>2, <1>5
          <5>2. b \notin freed
            <6> SUFFICES ASSUME b \in freed PROVE FALSE
              OBVIOUS
            <6>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b /\ (dropped(c2, k2) \/ dup(c2, k2))
              BY <1>1a
            <6>2. c2 = c /\ k2 = k
              BY <4>1, <4>2, <6>1 DEF PrivUnique
            <6> QED
              BY <4>3, <6>1, <6>2
          <5>3. b \notin published
            <6> SUFFICES ASSUME b \in published PROVE FALSE
              OBVIOUS
            <6>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b /\ full(c2, k2)
              BY <1>1a
            <6>2. c2 = c /\ k2 = k
              BY <4>1, <4>2, <6>1 DEF PrivUnique
            <6> QED
              BY <4>3, <6>1, <6>2
          <5> QED
            BY <3>1, <5>1, <5>2, <5>3
        <4> QED
          BY <1>3a, <4>2, <4>4, <4>5
      <3>3. \A i0, j \in 1 .. Len(rest) : (j < i0 /\ rest[i0].fwd) => rest[j].fwd
        <4> SUFFICES ASSUME NEW i0 \in 1 .. Len(rest), NEW j \in 1 .. Len(rest), j < i0, rest[i0].fwd
                     PROVE  rest[j].fwd
          OBVIOUS
        <4>1. j + 1 \in 1 .. Len(steps[r]) /\ i0 + 1 \in 1 .. Len(steps[r]) /\ j + 1 < i0 + 1
              /\ rest[i0] = steps[r][i0 + 1] /\ rest[j] = steps[r][j + 1]
          BY <1>4
        <4> QED
          BY <1>1, <4>1 DEF StepInv
      <3>4. \A j \in 1 .. Len(rest) :
              /\ \A c \in Appended, k \in StepIndices(m, m + SumBounds(SubSeq(rest, 1, j))) :
                    rest[j].blk[c][k] = t[c][k]
              /\ rest[j].fwd =>
                    LET st == rest[j]
                        prevN == IF j = 1 THEN m ELSE rest[j - 1].m
                        prevRec == IF j = 1 THEN r2 ELSE rest[j - 1].out
                    IN
                    /\ st.base = prevN
                    /\ st.top = st.base + st.bound
                    /\ st.base < st.m /\ st.m <= st.top
                    /\ Len(st.inputs) = st.top
                    /\ Len(st.out) >= Len(prevRec)
                    /\ st.m < Len(st.out)
                    /\ Prefix(st.out, Len(prevRec)) = prevRec
                    /\ Prefix(st.out, st.m) = Prefix(st.inputs, st.m)
                    /\ \A p \in (Len(prevRec) + 1) .. Len(st.out) :
                           st.out[p] = NextToken(Prefix(st.out, p - 1))
        <4> SUFFICES ASSUME NEW j \in 1 .. Len(rest)
                     PROVE  /\ \A c \in Appended, k \in StepIndices(m, m + SumBounds(SubSeq(rest, 1, j))) :
                                  rest[j].blk[c][k] = t[c][k]
                            /\ rest[j].fwd =>
                                  LET st == rest[j]
                                      prevN == IF j = 1 THEN m ELSE rest[j - 1].m
                                      prevRec == IF j = 1 THEN r2 ELSE rest[j - 1].out
                                  IN
                                  /\ st.base = prevN
                                  /\ st.top = st.base + st.bound
                                  /\ st.base < st.m /\ st.m <= st.top
                                  /\ Len(st.inputs) = st.top
                                  /\ Len(st.out) >= Len(prevRec)
                                  /\ st.m < Len(st.out)
                                  /\ Prefix(st.out, Len(prevRec)) = prevRec
                                  /\ Prefix(st.out, st.m) = Prefix(st.inputs, st.m)
                                  /\ \A p \in (Len(prevRec) + 1) .. Len(st.out) :
                                         st.out[p] = NextToken(Prefix(st.out, p - 1))
          OBVIOUS
        <4>1. j + 1 \in 1 .. Len(steps[r]) /\ j + 1 # 1 /\ (j + 1) - 1 = j
              /\ rest[j] = steps[r][j + 1]
          BY <1>4
        <4>2. \A c \in Appended, k \in StepIndices(m, m + SumBounds(SubSeq(rest, 1, j))) :
                rest[j].blk[c][k] = t[c][k]
          <5> SUFFICES ASSUME NEW c \in Appended,
                              NEW k \in StepIndices(m, m + SumBounds(SubSeq(rest, 1, j)))
                       PROVE  rest[j].blk[c][k] = t[c][k]
            OBVIOUS
          <5>1. j \in 0 .. Len(rest)
            BY <1>4
          <5>2. SumBounds(SubSeq(rest, 1, j)) \in Nat
                /\ SumBounds(SubSeq(rest, 1, j)) <= SumBounds(rest)
            BY <1>4, <5>1, SumBoundsPrefixLe
          <5>3. SumBounds(SubSeq(steps[r], 1, j + 1)) = s.bound + SumBounds(SubSeq(rest, 1, j))
            BY <1>1, <1>4, <5>1, SumBoundsTailPrefix
          <5>4. k \in StepIndices(m, reserved)
                /\ k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, j + 1)))
            <6>1. n[r] \in Nat /\ m \in Nat /\ reserved \in Nat /\ n[r] <= m /\ m <= m
                  /\ m + SumBounds(SubSeq(rest, 1, j)) \in Nat
                  /\ m + SumBounds(SubSeq(rest, 1, j)) <= reserved
                  /\ n[r] + SumBounds(SubSeq(steps[r], 1, j + 1)) \in Nat
                  /\ m + SumBounds(SubSeq(rest, 1, j)) <= n[r] + SumBounds(SubSeq(steps[r], 1, j + 1))
              BY <1>4, <5>2, <5>3 DEF reserved
            <6>2. k \in StepIndices(m, reserved)
              BY <6>1, StepIndicesMono
            <6>3. k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, j + 1)))
              BY <6>1, StepIndicesMono
            <6> QED
              BY ONLY <6>2, <6>3
          <5>5. steps[r][j + 1].blk[c][k] = tab[r][c][k]
            BY <1>1, <4>1, <5>4 DEF StepInv
          <5> QED
            BY <3>2, <4>1, <5>4, <5>5
        <4>3. (IF j = 1 THEN m ELSE rest[j - 1].m) = steps[r][j].m
              /\ (IF j = 1 THEN r2 ELSE rest[j - 1].out) = steps[r][j].out
          <5>1. CASE j = 1
            BY <1>4, <5>1
          <5>2. CASE j # 1
            <6>1. j - 1 \in 1 .. Len(rest) /\ (j - 1) + 1 = j /\ rest[j - 1] = steps[r][j]
              BY <1>4, <5>2
            <6> QED
              BY <5>2, <6>1
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <1>1, <4>1, <4>2, <4>3 DEF StepInv
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3, <3>4
    <2>2. CASE x # r
      <3>1. x \in Running /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x]
            /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
        BY <1>1, <1>3a, <2>2 DEF Running, Upper
      <3>2. \A c \in Appended, k \in StepIndices(n[x], Upper(x)) :
              tab[x][c][k] # None /\ bstate'[tab[x][c][k]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(n[x], Upper(x))
                     PROVE  tab[x][c][k] # None /\ bstate'[tab[x][c][k]] = "private"
          OBVIOUS
        <4>1a. tab[x][c][k] # None /\ bstate[tab[x][c][k]] = "private"
          BY <3>1 DEF StepInv
        <4>1. tab[x][c][k] # None /\ tab[x][c][k] \in Blocks /\ bstate[tab[x][c][k]] = "private"
              /\ Holds(x, tab[x][c][k])
          BY <3>1, <4>1a DEF StepIndices, Holds, Appended, Running, TypeInv
        <4>2. ~Holds(r, tab[x][c][k])
          BY <2>2, <3>1, <4>1 DEF PrivUnique, Running
        <4> QED
          BY <1>6, <4>1, <4>2
      <3> QED
        BY <3>1, <3>2 DEF StepInv
    <2> QED
      BY <2>1, <2>2
  <1>13. ContentInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, i \in 1 .. DevN(x)' :
                              tab'[x][c][BlockOf(i)] # None =>
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, DevRec(x)', i)
                        /\ \A c \in Overwritten :
                              bval'[live'[x][c]][1] = StateAt(ver', c, DevRec(x)', DevN(x)')
      BY DEF ContentInv
    <2>1. CASE x = r
      <3>1. ~done /\ n'[r] = m /\ rec'[r] = r2 /\ steps'[r] = rest /\ ver' = ver
            /\ tab'[r] = t /\ live'[r] = live[r]
            /\ DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
        BY <2>1, <1>1, <1>3a, <1>4 DEF Running
      <3>2. \A c \in Appended, i \in 1 .. DevN(r) :
              t[c][BlockOf(i)] # None =>
                bval'[t[c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(r), t[c][BlockOf(i)] # None
                     PROVE  bval'[t[c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)
          OBVIOUS
        <4> DEFINE k == BlockOf(i)
                   j == SlotOf(i)
        <4>1. i \in Nat /\ i >= 1 /\ i <= MaxLen
          BY <1>4
        <4>2. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = i
          BY <4>1, BlockSlotProps
        <4>3. c \notin snaps /\ t[c][k] = newTab(c, k) /\ ~dropped(c, k) /\ ~unheld(c, k)
          BY <4>2, AppendedDisjointOverwritten DEF t, Appended
        <4>4. CASE dup(c, k)
          <5> DEFINE b == TheBlock(g, pubKey(c, k))
          <5>1. t[c][k] = b /\ Found(g, pubKey(c, k)) /\ k * B <= m
            BY <4>3, <4>4
          <5>2. b \in Blocks /\ bstate[b] = "shared" /\ bval[b] = KeyContent(pubKey(c, k))
            BY <5>1, TheBlockProps
          <5>3. bval'[b] = bval[b]
            BY <5>2, <1>6
          <5>4. k * B \in Nat /\ k * B <= Len(r2) /\ i \in 1 .. m
            <6>1. k \in Nat /\ B \in Nat /\ m \in Nat /\ Len(r2) \in Nat /\ m < Len(r2)
                  /\ (k - 1) * B + j <= k * B
              BY ONLY <1>4, <4>2, Assumptions, LenProperties, MulSub1 DEF Sizes, Indices, Slots
            <6>2. k * B \in Nat
              BY ONLY <6>1, MulNonNeg
            <6> QED
              BY ONLY <4>1, <4>2, <5>1, <6>1, <6>2
          <5>5. KeyContent(pubKey(c, k))[j] = PosContent(ver, c, r2, i)
            BY <1>4, <4>2, <5>4, BlockKeyContent
          <5>6. PosContent(ver, c, r2, i) = PosContent(ver, c, DevRec(r), i)
            BY <1>4, <5>4 DEF PosContent
          <5> QED
            BY <5>1, <5>2, <5>3, <5>5, <5>6
        <4>5. CASE ~dup(c, k)
          <5> DEFINE b == tab[r][c][k]
          <5>1. t[c][k] = b /\ b # None /\ b \in Blocks /\ bstate[b] # "free"
            BY <4>3, <4>5, <4>2, <1>1 DEF ReqInv, Appended
          <5>2. ~isSnap(b) /\ b \notin ownFreed
            <6>1. ~isSnap(b)
              BY <5>1, <1>5
            <6>2. b \notin freed
              <7> SUFFICES ASSUME b \in freed PROVE FALSE
                OBVIOUS
              <7>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b /\ (dropped(c2, k2) \/ dup(c2, k2))
                BY <1>1a
              <7>2. bstate[b] = "private" /\ c2 = c /\ k2 = k
                BY <4>2, <5>1, <7>1 DEF PrivUnique
              <7> QED
                BY <4>3, <4>5, <7>1, <7>2
            <6> QED
              BY <3>1, <6>1, <6>2
          <5>3. ~clear(b, j)
            <6> SUFFICES ASSUME clear(b, j) PROVE FALSE
              OBVIOUS
            <6>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b /\ (k2 - 1) * B + j > written
              OBVIOUS
            <6>2. bstate[b] = "private"
              BY <4>2, <5>1, <1>5
            <6>3. c2 = c /\ k2 = k
              BY <4>2, <5>1, <6>1, <6>2 DEF PrivUnique
            <6>4. i > written /\ DevN(r) \in Nat /\ i <= DevN(r) /\ DevN(r) <= written /\ written \in Nat
              BY <1>4, <4>1, <4>2, <6>1, <6>3
            <6> QED
              BY ONLY <4>1, <6>4
          <5>4. bval'[b][j] = bval[b][j]
            BY <1>3a, <4>2, <5>1, <5>2, <5>3
          <5> QED
            BY <1>1, <5>1, <5>4 DEF ContentInv
        <4> QED
          BY <4>4, <4>5
      <3>3. \A c \in Overwritten : bval'[live[r][c]][1] = StateAt(ver, c, DevRec(r), DevN(r))
        <4> SUFFICES ASSUME NEW c \in Overwritten
                     PROVE  bval'[live[r][c]][1] = StateAt(ver, c, DevRec(r), DevN(r))
          OBVIOUS
        <4> DEFINE b == live[r][c]
        <4>1. b \in Blocks /\ bstate[b] = "private" /\ 1 \in Slots
          BY <1>1 DEF ReqInv, Slots
        <4>2. ~isSnap(b) /\ b \notin ownFreed /\ ~clear(b, 1)
          <5>1. ~isSnap(b)
            BY <4>1, <1>5
          <5>2. b \notin freed
            <6> SUFFICES ASSUME b \in freed PROVE FALSE
              OBVIOUS
            <6>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b
              BY <1>1a
            <6> QED
              BY <4>1, <6>1 DEF PrivUnique, Appended
          <5>3. ~clear(b, 1)
            <6> SUFFICES ASSUME clear(b, 1) PROVE FALSE
              OBVIOUS
            <6>1. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b
              OBVIOUS
            <6> QED
              BY <4>1, <6>1 DEF PrivUnique, Appended
          <5> QED
            BY <3>1, <5>1, <5>2, <5>3
        <4>3. bval'[b][1] = bval[b][1]
          BY <1>3a, <4>1, <4>2
        <4> QED
          BY <1>1, <4>3 DEF ContentInv
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3
    <2>2. CASE x # r
      <3>1. x \in Running /\ x \in Requests /\ ver' = ver
            /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x] /\ live'[x] = live[x]
            /\ steps'[x] = steps[x] /\ DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
            /\ DevN(x) \in 0 .. MaxLen
        BY <2>2, <1>1, <1>3a, RanStepBounds DEF Running, DevN, DevRec, LastRan, Ran
      <3>2. \A b \in Blocks : Holds(x, b) => bval'[b] = bval[b]
        <4> SUFFICES ASSUME NEW b \in Blocks, Holds(x, b) PROVE bval'[b] = bval[b]
          OBVIOUS
        <4>1. bstate[b] # "free"
          <5>1. \A c \in Contexts : c \in Appended \/ c \in Overwritten
            BY AppendedDisjointOverwritten
          <5> QED
            BY <3>1, <5>1 DEF Running, Holds, ReqInv
        <4>2. ~(bstate[b] = "private" /\ Holds(r, b))
          BY <2>2, <3>1 DEF PrivUnique
        <4> QED
          BY <4>1, <4>2, <1>6
      <3>3. \A c \in Appended, i \in 1 .. DevN(x) :
              tab[x][c][BlockOf(i)] # None => bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(x), tab[x][c][BlockOf(i)] # None
                     PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
          OBVIOUS
        <4>0. i \in Nat /\ i >= 1 /\ i <= MaxLen
          BY ONLY <3>1, Assumptions DEF Sizes
        <4>1. BlockOf(i) \in Indices
          BY ONLY <4>0, BlockSlotProps
        <4>2. tab[x][c][BlockOf(i)] \in Blocks /\ Holds(x, tab[x][c][BlockOf(i)])
          BY <3>1, <4>1 DEF Holds, Appended
        <4> QED
          BY <3>2, <4>2
      <3>4. \A c \in Overwritten : bval'[live[x][c]] = bval[live[x][c]]
        <4> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live[x][c]] = bval[live[x][c]]
          OBVIOUS
        <4>1. live[x][c] \in Blocks /\ Holds(x, live[x][c])
          BY <3>1 DEF ReqInv, Running, Holds, Overwritten
        <4> QED
          BY <3>2, <4>1
      <3> QED
        BY <2>2, <3>1, <3>3, <3>4 DEF ContentInv
    <2> QED
      BY <2>1, <2>2
  <1>14. RetainedInv'
    <2> SUFFICES ASSUME NEW x \in Running', NEW c \in Appended, NEW i \in 1 .. n'[x], Reads(x, c, i)'
                 PROVE  tab'[x][c][BlockOf(i)] # None
      BY DEF RetainedInv
    <2>1. CASE x = r
      <3> DEFINE k == BlockOf(i)
      <3>1. ~done /\ n'[r] = m /\ i \in 1 .. m /\ i <= MaxLen /\ i >= 1 /\ i \in Nat /\ tab'[r] = t
        BY <2>1, <1>1, <1>3a, <1>4 DEF Running
      <3>2. k \in Indices /\ (k - 1) * B < i /\ i <= k * B
        BY <3>1, BlockSlotProps
      <3>3. tab[r][c][k] # None
        <4>1. CASE i <= n[r]
          <5>1. Reads(r, c, i)
            <6>0. \A c0 \in Appended : Window[c0] \in Nat
              BY ONLY Assumptions DEF Sizes, Appended
            <6>1. m \in Nat /\ n[r] \in Nat /\ Window[c] \in Nat /\ i \in Nat
              BY <1>4, <3>1, <6>0
            <6> QED
              BY <2>1, <1>4, <3>1, <4>1, <6>1 DEF Reads
          <5> QED
            BY <1>1, <1>4, <4>1, <5>1 DEF RetainedInv
        <4>2. CASE ~(i <= n[r])
          <5>1. i \in (n[r] + 1) .. Upper(r) /\ Upper(r) \in 0 .. MaxLen
            BY <1>4, <3>1, <4>2
          <5>2. k \in StepIndices(n[r], Upper(r))
            BY <5>1, StepIndicesMem
          <5> QED
            BY <1>1, <5>2 DEF StepInv
        <4> QED
          BY <4>1, <4>2
      <3>4. ~unheld(c, k) /\ ~dropped(c, k)
        <4>0. \A c0 \in Appended : Window[c0] \in Nat
          BY ONLY Assumptions DEF Sizes, Appended
        <4>0a. k \in Nat /\ k >= 1 /\ B \in Nat
          BY ONLY <3>2, Assumptions DEF Sizes, Indices
        <4>0b. (k - 1) * B \in Nat /\ k * B \in Nat
          BY ONLY <4>0a, MulSub1
        <4>1. Window[c] > 0 => k * B > m - Window[c]
          BY <2>1, <1>4, <3>1, <3>2, <4>0, <4>0b DEF Reads
        <4>2. (k - 1) * B < reserved
          BY ONLY <1>4, <3>1, <3>2, <4>0b
        <4> QED
          BY <1>1, <1>4, <4>0, <4>0b, <4>1, <4>2, Assumptions DEF Design
      <3>5. t[c][k] = IF dup(c, k) THEN TheBlock(g, pubKey(c, k)) ELSE tab[r][c][k]
        BY <3>2, <3>4, AppendedDisjointOverwritten DEF t, Appended
      <3>6. CASE dup(c, k)
        <4>1. TheBlock(g, pubKey(c, k)) \in Blocks
          BY <3>6, TheBlockProps
        <4> QED
          BY <2>1, <3>1, <3>5, <3>6, <4>1
      <3>7. CASE ~dup(c, k)
        BY <2>1, <3>1, <3>3, <3>5, <3>7
      <3> QED
        BY <3>6, <3>7
    <2>2. CASE x # r
      <3>1. x \in Running /\ n'[x] = n[x] /\ tab'[x] = tab[x]
        BY <2>2, <1>1, <1>3a DEF Running
      <3> QED
        BY <2>2, <3>1 DEF RetainedInv, Reads
    <2> QED
      BY <2>1, <2>2
  <1>15. PrivUnique'
    <2>1. \A b \in Blocks : bstate'[b] = "private" =>
            /\ bstate[b] = "private"
            /\ ~isSnap(b) /\ b \notin ownFreed /\ b \notin published
      BY <1>3a, <1>5
    <2>2. \A x \in Requests : x # r => \A b \in Blocks : Holds(x, b)' <=> Holds(x, b)
      BY <1>3a DEF Holds
    <2>3. \A b \in Blocks : (bstate'[b] = "private" /\ Holds(r, b)') => Holds(r, b)
      <3> SUFFICES ASSUME NEW b \in Blocks, bstate'[b] = "private", Holds(r, b)'
                   PROVE  Holds(r, b)
        OBVIOUS
      <3>1. ~done
        BY <1>3a DEF Holds, Empty, NoLive
      <3>2. CASE \E c \in Contexts, k \in Indices : t[c][k] = b
        <4>1. PICK c \in Contexts, k \in Indices : t[c][k] = b
          BY <3>2
        <4>2. ~(c \in snaps /\ k * B = boundary)
          <5> SUFFICES ASSUME c \in snaps /\ k * B = boundary PROVE FALSE
            OBVIOUS
          <5>1. CASE c \in newSnaps
            BY <4>1, <5>1, <1>8 DEF t
          <5>2. CASE c \notin newSnaps
            <6>1. Found(g, SnapKey(ver, c, s.inputs, boundary))
              BY <5>2
            <6>2. b = TheBlock(g, SnapKey(ver, c, s.inputs, boundary))
              BY <4>1, <5>2 DEF t
            <6>3. bstate[b] = "shared"
              BY <6>1, <6>2, TheBlockProps
            <6> QED
              BY <6>3, <2>1
          <5> QED
            BY <5>1, <5>2
        <4>3. CASE c \in Appended
          <5>1. t[c][k] = newTab(c, k)
            BY <4>2, <4>3 DEF t
          <5>2. ~dropped(c, k) /\ ~unheld(c, k)
            BY <4>1, <5>1
          <5>3. ~dup(c, k)
            <6> SUFFICES ASSUME dup(c, k) PROVE FALSE
              OBVIOUS
            <6>1. b = TheBlock(g, pubKey(c, k)) /\ Found(g, pubKey(c, k))
              BY <4>1, <5>1, <5>2
            <6>2. bstate[b] = "shared"
              BY <6>1, TheBlockProps
            <6> QED
              BY <6>2, <2>1
          <5>4. tab[r][c][k] = b
            BY <4>1, <5>1, <5>2, <5>3
          <5> QED
            BY <5>4 DEF Holds
        <4>4. CASE c \notin Appended
          <5>1. tab[r][c][k] = b
            BY <4>1, <4>2, <4>4 DEF t
          <5> QED
            BY <5>1 DEF Holds
        <4> QED
          BY <4>3, <4>4
      <3>3. CASE \E c \in Contexts : live'[r][c] = b
        BY <3>1, <3>3, <1>3a DEF Holds
      <3> QED
        BY <3>1, <3>2, <3>3, <1>3a DEF Holds
    <2>4. \A b \in Blocks : bstate'[b] = "private" =>
            \A r1, r2 \in Requests : Holds(r1, b)' /\ Holds(r2, b)' => r1 = r2
      BY <2>1, <2>2, <2>3 DEF PrivUnique
    <2>5. \A x \in Requests :
            /\ \A c1, c2 \in Appended, k1, k2 \in Indices :
                  tab'[x][c1][k1] # None /\ tab'[x][c1][k1] = tab'[x][c2][k2]
                      /\ bstate'[tab'[x][c1][k1]] = "private"
                      => c1 = c2 /\ k1 = k2
            /\ \A c1, c2 \in Overwritten :
                  live'[x][c1] # None /\ live'[x][c1] = live'[x][c2] => c1 = c2
            /\ \A c1 \in Overwritten, c2 \in Contexts, k0 \in Indices :
                  live'[x][c1] # None => live'[x][c1] # tab'[x][c2][k0]
      <3> SUFFICES ASSUME NEW x \in Requests
                   PROVE  /\ \A c1, c2 \in Appended, k1, k2 \in Indices :
                                tab'[x][c1][k1] # None /\ tab'[x][c1][k1] = tab'[x][c2][k2]
                                    /\ bstate'[tab'[x][c1][k1]] = "private"
                                    => c1 = c2 /\ k1 = k2
                          /\ \A c1, c2 \in Overwritten :
                                live'[x][c1] # None /\ live'[x][c1] = live'[x][c2] => c1 = c2
                          /\ \A c1 \in Overwritten, c2 \in Contexts, k0 \in Indices :
                                live'[x][c1] # None => live'[x][c1] # tab'[x][c2][k0]
        OBVIOUS
      <3>1. CASE x = r /\ done
        <4>1. tab'[r] = Empty /\ live'[r] = NoLive
          BY <3>1, <1>3a DEF TypeInv
        <4>2. (\A c \in Contexts, k \in Indices : Empty[c][k] = None)
              /\ (\A c \in Contexts : NoLive[c] = None)
          BY ONLY DEF Empty, NoLive
        <4> QED
          BY ONLY <3>1, <4>1, <4>2 DEF Appended, Overwritten
      <3>2. CASE x = r /\ ~done
        <4>1. \A c \in Contexts, k \in Indices :
                t[c][k] # None /\ bstate'[t[c][k]] = "private" => t[c][k] = tab[r][c][k] /\ bstate[tab[r][c][k]] = "private"
          <5> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices,
                              t[c][k] # None, bstate'[t[c][k]] = "private"
                       PROVE  t[c][k] = tab[r][c][k] /\ bstate[tab[r][c][k]] = "private"
            OBVIOUS
          <5>1. t[c][k] \in Blocks
            BY <1>9, <3>2, <1>3a DEF TypeInv
          <5>2. bstate[t[c][k]] = "private"
            BY <5>1, <2>1
          <5>3. ~(c \in snaps /\ k * B = boundary)
            <6> SUFFICES ASSUME c \in snaps /\ k * B = boundary PROVE FALSE
              OBVIOUS
            <6>1. CASE c \in newSnaps
              BY <6>1, <1>8 DEF t
            <6>2. CASE c \notin newSnaps
              <7>1. Found(g, SnapKey(ver, c, s.inputs, boundary))
                BY <6>2
              <7>2. t[c][k] = TheBlock(g, SnapKey(ver, c, s.inputs, boundary))
                BY <6>2 DEF t
              <7> QED
                BY <7>1, <7>2, <5>2, TheBlockProps
            <6> QED
              BY <6>1, <6>2
          <5>4. CASE c \in Appended
            <6>1. t[c][k] = newTab(c, k) /\ ~dropped(c, k) /\ ~unheld(c, k)
              BY <5>3, <5>4 DEF t
            <6>2. ~dup(c, k)
              <7> SUFFICES ASSUME dup(c, k) PROVE FALSE
                OBVIOUS
              <7>1. Found(g, pubKey(c, k)) /\ t[c][k] = TheBlock(g, pubKey(c, k))
                BY <6>1
              <7> QED
                BY <7>1, <5>2, TheBlockProps
            <6> QED
              BY <5>2, <6>1, <6>2
          <5>5. CASE c \notin Appended
            BY <5>2, <5>3, <5>5 DEF t
          <5> QED
            BY <5>4, <5>5
        <4>2. \A c1, c2 \in Appended, k1, k2 \in Indices :
                t[c1][k1] # None /\ t[c1][k1] = t[c2][k2] /\ bstate'[t[c1][k1]] = "private"
                  => c1 = c2 /\ k1 = k2
          BY <4>1 DEF PrivUnique, Appended
        <4>3. \A c1 \in Overwritten, c2 \in Contexts, k0 \in Indices :
                live[r][c1] # None => live[r][c1] # t[c2][k0]
          <5> SUFFICES ASSUME NEW c1 \in Overwritten, NEW c2 \in Contexts, NEW k0 \in Indices,
                              live[r][c1] # None, live[r][c1] = t[c2][k0]
                       PROVE  FALSE
            OBVIOUS
          <5>1. bstate'[live[r][c1]] = "private"
            BY <1>11, <3>2, <1>1, <1>3a DEF ReqInv
          <5>2. t[c2][k0] = tab[r][c2][k0]
            BY <4>1, <5>1
          <5> QED
            BY <5>2 DEF PrivUnique
        <4> QED
          BY <3>2, <1>3a, <4>2, <4>3 DEF PrivUnique
      <3>3. CASE x # r
        <4>1. tab'[x] = tab[x] /\ live'[x] = live[x]
          BY <3>3, <1>3a
        <4>2. \A c1 \in Appended, k1 \in Indices :
                tab[x][c1][k1] # None /\ bstate'[tab[x][c1][k1]] = "private"
                  => bstate[tab[x][c1][k1]] = "private"
          BY <2>1 DEF Appended
        <4> QED
          BY <3>3, <4>1, <4>2 DEF PrivUnique
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>4, <2>5 DEF PrivUnique
  <1>16. Bounded'
    <2> SUFFICES ASSUME NEW g0 \in Groups PROVE Used(g0)' <= Cap[g0]
      BY DEF Bounded
    <2> DEFINE U1 == {b \in Blocks : bstate[b] # "free" /\ bgrp[b] = g0}
               U2 == {b \in Blocks : bstate'[b] # "free" /\ bgrp'[b] = g0}
    <2>0. /\ g0 \in Groups
          /\ IsFiniteSet(U1) /\ IsFiniteSet(U2)
          /\ Used(g0) \in Nat /\ Used(g0)' \in Nat /\ Cap[g0] \in Nat
      <3>1. IsFiniteSet(U1) /\ IsFiniteSet(U2)
        BY FS_Subset
      <3> QED
        BY <1>9, <3>1, FS_CardinalityType DEF Used, TypeInv
    <2>1. IsFiniteSet(newSnaps)
      BY AppendedDisjointOverwritten, FS_Subset
    <2>2. CASE g0 = g
      <3> DEFINE Im == {f[c] : c \in newSnaps}
      <3>1. U2 \subseteq U1 \cup Im
        BY <1>3a, <1>5, <2>2
      <3>2. f \in [newSnaps -> Blocks]
        <4>1. \A c \in newSnaps : f[c] \in Blocks
          BY <1>8
        <4> QED
          BY <1>3, <4>1
      <3>3a. IsFiniteSet(Im) /\ Cardinality(Im) <= Cardinality(newSnaps)
        BY ONLY <2>1, <3>2, CardImageBound
      <3>3b. IsFiniteSet(U1 \cup Im) /\ Cardinality(U1 \cup Im) <= Cardinality(U1) + Cardinality(Im)
        BY ONLY <2>0, <3>3a, CardUnionBound
      <3>3c. Cardinality(U2) <= Cardinality(U1 \cup Im)
        BY ONLY <3>1, <3>3b, FS_Subset
      <3>3d. Cardinality(U1) \in Nat /\ Cardinality(U2) \in Nat /\ Cardinality(Im) \in Nat
             /\ Cardinality(newSnaps) \in Nat /\ Cardinality(U1 \cup Im) \in Nat
        BY ONLY <2>0, <2>1, <3>3a, <3>3b, FS_CardinalityType
      <3>3e. Cardinality(U2) <= Cardinality(U1) + Cardinality(newSnaps)
        BY ONLY <3>3a, <3>3b, <3>3c, <3>3d
      <3>3. Used(g0)' <= Used(g) + Cardinality(newSnaps)
        BY ONLY <2>2, <3>3e DEF Used
      <3>4. Used(g) + Cardinality(newSnaps) <= Cap[g]
        BY <1>3b DEF Room
      <3> QED
        BY ONLY <2>0, <2>2, <3>3, <3>3d, <3>4
    <2>3. CASE g0 # g
      <3>1. U2 \subseteq U1
        BY <1>3a, <1>5, <2>3
      <3>2. Used(g0)' <= Used(g0)
        BY ONLY <2>0, <3>1, FS_Subset DEF Used
      <3>3. Used(g0) <= Cap[g0]
        BY ONLY <1>0, <2>0 DEF Bounded
      <3> QED
        BY ONLY <2>0, <3>2, <3>3
    <2> QED
      BY <2>2, <2>3
  <1>17. FcnInv'
    BY ONLY <1>0f, <1>1, <1>3a DEF FcnInv, Blank
  <1> QED
    BY <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17 DEF IndInv

=============================================================================
