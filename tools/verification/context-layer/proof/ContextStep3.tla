----------------------------- MODULE ContextStep3 -----------------------------
(***************************************************************************)
(* Inductive step of IndInv for Preempt, Replace, Discard, Reclaim, Fault, *)
(* and Move (multi-step in-flight queue model).                            *)
(***************************************************************************)
EXTENDS ContextProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* Shared lemma for ReleaseAll(R): releasing every private block of R      *)
(* leaves all requests outside R and all shared blocks intact. Covers      *)
(* Preempt, Replace, and Discard uniformly.                                *)

LEMMA ReleaseAllPreserves ==
  ASSUME IndInv, NEW R \in SUBSET Requests,
         NEW targetPhase \in {"waiting", "done"},
         \A r \in R : phase[r] = "running",
         ReleaseAll(R),
         phase' = [r \in Requests |-> IF r \in R THEN targetPhase ELSE phase[r]],
         n' = [r \in Requests |-> IF r \in R THEN 0 ELSE n[r]],
         steps' = [r \in Requests |-> IF r \in R THEN <<>> ELSE steps[r]],
         UNCHANGED <<rec, grp, ever>>,
         ver' \in ver .. MaxVersions,
         ver' > ver => \A r \in Requests : r \notin R => phase[r] # "running",
         faults' \in 0 .. MaxFaults,
         moves' \in 0 .. MaxMoves,
         preempts' \in 0 .. MaxPreempts
  PROVE  IndInv'
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>0f. FcnInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE S == UNION {PrivateOf(r) : r \in R}
  <1>1. /\ tab' = [r \in Requests |-> IF r \in R THEN Empty ELSE tab[r]]
        /\ live' = [r \in Requests |-> IF r \in R THEN NoLive ELSE live[r]]
        /\ bstate' = FreeState(S)
        /\ bkey' = FreeKey(S)
        /\ bval' = FreeVal(S)
        /\ bgrp' = FreeGrp(S)
    BY DEF ReleaseAll
  <1>2. \A b \in Blocks : b \in S => bstate[b] = "private" /\ \E r \in R : Holds(r, b)
    BY HoldsInHeld DEF PrivateOf
  <1>3. \A b \in Blocks : b \in S => \A x \in Requests : x \notin R => ~Holds(x, b)
    <2> SUFFICES ASSUME NEW b \in Blocks, b \in S, NEW x \in Requests, x \notin R, Holds(x, b)
                 PROVE  FALSE
      OBVIOUS
    <2>1. bstate[b] = "private" /\ \E r \in R : Holds(r, b)
      BY <1>2
    <2>2. PICK r \in R : Holds(r, b)
      BY <2>1
    <2> QED
      BY <2>1, <2>2 DEF PrivUnique
  <1>4. \A b \in Blocks : b \notin S =>
          bstate'[b] = bstate[b] /\ bkey'[b] = bkey[b] /\ bval'[b] = bval[b] /\ bgrp'[b] = bgrp[b]
    BY <1>1 DEF FreeState, FreeKey, FreeVal, FreeGrp
  <1>5. TypeInv'
    <2>1. \A b \in Blocks : DOMAIN bval'[b] = Slots
      BY <1>1 DEF FreeVal, Blank
    <2>2. /\ Empty \in [Contexts -> [Indices -> Blocks \cup {None}]]
          /\ NoLive \in [Contexts -> Blocks \cup {None}]
      BY DEF Empty, NoLive
    <2>3. /\ tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
          /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
          /\ steps' \in [Requests -> Seq(StepRec)]
          /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
          /\ phase' \in [Requests -> {"waiting", "running", "done"}]
          /\ \A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen
          /\ n' \in [Requests -> 0 .. MaxLen]
          /\ bstate' \in [Blocks -> {"free", "private", "shared"}]
          /\ bgrp' \in [Blocks -> Groups \cup {None}]
          /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
          /\ ver' \in 1 .. MaxVersions
      <3>1. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
            /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
            /\ steps' \in [Requests -> Seq(StepRec)]
            /\ (\A x \in Requests : Len(steps'[x]) <= MaxInFlight)
        <4>1. <<>> \in Seq(StepRec) /\ Len(<<>>) = 0 /\ 0 <= MaxInFlight
          BY EmptySeq, Assumptions DEF Sizes
        <4>2. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
              /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
          BY <1>1, <2>2 DEF TypeInv
        <4>3. steps' \in [Requests -> Seq(StepRec)]
              /\ (\A x \in Requests : Len(steps'[x]) <= MaxInFlight)
          BY <1>1, <4>1 DEF TypeInv
        <4> QED
          BY ONLY <4>2, <4>3
      <3>2. phase' \in [Requests -> {"waiting", "running", "done"}]
            /\ (\A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen)
            /\ n' \in [Requests -> 0 .. MaxLen]
            /\ ver' \in 1 .. MaxVersions
        <4>0. 0 \in 0 .. MaxLen
          BY ONLY Assumptions DEF Sizes
        <4>1. phase' \in [Requests -> {"waiting", "running", "done"}] /\ n' \in [Requests -> 0 .. MaxLen]
          BY <1>1, <4>0 DEF TypeInv
        <4>2. \A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen
          BY <1>1 DEF TypeInv
        <4>3. ver' \in 1 .. MaxVersions
          BY Assumptions DEF TypeInv, Sizes
        <4> QED
          BY ONLY <4>1, <4>2, <4>3
      <3>3. bstate' \in [Blocks -> {"free", "private", "shared"}]
            /\ bgrp' \in [Blocks -> Groups \cup {None}]
            /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
        BY <1>1 DEF FreeState, FreeKey, FreeVal, FreeGrp
      <3> QED
        BY ONLY <3>1, <3>2, <3>3
    <2> QED
      BY <2>1, <2>3 DEF TypeInv
  <1>6. BlockInv'
    <2> SUFFICES ASSUME NEW b \in Blocks
                 PROVE  /\ bstate'[b] = "free" => bgrp'[b] = None /\ bkey'[b] = Nothing /\ bval'[b] = Blank
                        /\ bstate'[b] # "free" => bgrp'[b] \in Groups
                        /\ bstate'[b] = "private" => bkey'[b] = Nothing
                        /\ bstate'[b] = "shared" => ValidKey(bkey[b])' /\ bval'[b] = KeyContent(bkey'[b])
      BY DEF BlockInv
    <2>1. CASE b \in S
      BY <2>1, <1>1 DEF FreeState, FreeKey, FreeVal, FreeGrp
    <2>2. CASE b \notin S
      BY <2>2, <1>4 DEF BlockInv, ValidKey, ValidKeyAt
    <2> QED
      BY <2>1, <2>2
  <1>7. ReqInv'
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
    <2>1. CASE x \in R
      BY <2>1, <1>1
    <2>2. CASE x \notin R
      <3>1. \A b \in Blocks : Holds(x, b) => b \notin S
        BY <2>2, <1>3
      <3>2. phase'[x] = phase[x] /\ n'[x] = n[x] /\ tab'[x] = tab[x] /\ live'[x] = live[x]
            /\ steps'[x] = steps[x] /\ grp'[x] = grp[x] /\ rec'[x] = rec[x] /\ Upper(x)' = Upper(x)
        BY <2>2, <1>1 DEF Upper
      <3>3. \A c \in Contexts, k \in Indices : tab[x][c][k] # None =>
              tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = bstate[tab[x][c][k]]
              /\ bgrp'[tab[x][c][k]] = bgrp[tab[x][c][k]]
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, tab[x][c][k] # None
                     PROVE  tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = bstate[tab[x][c][k]]
                            /\ bgrp'[tab[x][c][k]] = bgrp[tab[x][c][k]]
          OBVIOUS
        <4>1. tab[x][c][k] \in Blocks /\ Holds(x, tab[x][c][k])
          BY DEF Holds
        <4> QED
          BY <4>1, <3>1, <1>4
      <3>4. \A c \in Overwritten : live[x][c] \in Blocks =>
              bstate'[live[x][c]] = bstate[live[x][c]] /\ bgrp'[live[x][c]] = bgrp[live[x][c]]
        <4> SUFFICES ASSUME NEW c \in Overwritten, live[x][c] \in Blocks
                     PROVE  bstate'[live[x][c]] = bstate[live[x][c]] /\ bgrp'[live[x][c]] = bgrp[live[x][c]]
          OBVIOUS
        <4>1. Holds(x, live[x][c])
          BY DEF Holds, Overwritten
        <4> QED
          BY <4>1, <3>1, <1>4
      <3> QED
        BY <3>2, <3>3, <3>4 DEF ReqInv, Appended, Overwritten
    <2> QED
      BY <2>1, <2>2
  <1>8. StepInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, k \in StepIndices(n'[x], Upper(x)') :
                              tab'[x][c][k] # None /\ bstate'[tab'[x][c][k]] = "private"
                        /\ \A i, j \in 1 .. Len(steps'[x]) :
                              (j < i /\ steps'[x][i].fwd) => steps'[x][j].fwd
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
    <2>1. x \in Requests /\ x \notin R /\ x \in Running
          /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x]
          /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
      BY <1>1 DEF Running, Upper
    <2>2. \A c \in Appended, k \in StepIndices(n[x], Upper(x)) :
            tab[x][c][k] # None /\ bstate'[tab[x][c][k]] = "private"
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(n[x], Upper(x))
                   PROVE  tab[x][c][k] # None /\ bstate'[tab[x][c][k]] = "private"
        OBVIOUS
      <3>1. tab[x][c][k] # None /\ tab[x][c][k] \in Blocks /\ bstate[tab[x][c][k]] = "private"
            /\ Holds(x, tab[x][c][k])
        BY <2>1 DEF StepInv, StepIndices, Holds, Appended
      <3>2. tab[x][c][k] \notin S
        BY <2>1, <3>1, <1>3
      <3> QED
        BY <3>1, <3>2, <1>4
    <2> QED
      BY <2>1, <2>2 DEF StepInv
  <1>9. ContentInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, i \in 1 .. DevN(x)' :
                              tab'[x][c][BlockOf(i)] # None =>
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, DevRec(x)', i)
                        /\ \A c \in Overwritten :
                              bval'[live'[x][c]][1] = StateAt(ver', c, DevRec(x)', DevN(x)')
      BY DEF ContentInv
    <2>1b. x \in Requests /\ x \notin R /\ x \in Running
      BY <1>1 DEF Running
    <2>1c. ver' = ver
      <3>1. ~(ver' > ver)
        BY <2>1b DEF Running
      <3> QED
        BY <3>1, Assumptions DEF TypeInv, Sizes
    <2>1a. x \in Requests /\ x \notin R /\ x \in Running /\ ver' = ver
           /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x] /\ live'[x] = live[x]
           /\ steps'[x] = steps[x] /\ DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
      BY <1>1, <2>1b, <2>1c DEF DevN, DevRec, LastRan, Ran
    <2>1. x \in Requests /\ x \notin R /\ x \in Running /\ ver' = ver
          /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x] /\ live'[x] = live[x]
          /\ steps'[x] = steps[x] /\ DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
          /\ DevN(x) \in 0 .. MaxLen
      BY <2>1a, RanStepBounds
    <2>2. \A b \in Blocks : Holds(x, b) => bval'[b] = bval[b]
      <3> SUFFICES ASSUME NEW b \in Blocks, Holds(x, b) PROVE bval'[b] = bval[b]
        OBVIOUS
      <3>1. b \notin S
        BY <2>1, <1>3
      <3> QED
        BY <3>1, <1>4
    <2>3. \A c \in Appended, i \in 1 .. DevN(x) :
            tab[x][c][BlockOf(i)] # None => bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
      <3> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(x), tab[x][c][BlockOf(i)] # None
                   PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        OBVIOUS
      <3>0. i \in Nat /\ i >= 1 /\ i <= MaxLen
        BY <2>1
      <3>1. BlockOf(i) \in Indices
        BY <3>0, BlockSlotProps
      <3>2. tab[x][c][BlockOf(i)] \in Blocks /\ Holds(x, tab[x][c][BlockOf(i)])
        BY <2>1, <3>1 DEF Holds, Appended
      <3> QED
        BY <2>2, <3>2
    <2>4. \A c \in Overwritten : bval'[live[x][c]] = bval[live[x][c]]
      <3> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live[x][c]] = bval[live[x][c]]
        OBVIOUS
      <3>1. live[x][c] \in Blocks /\ Holds(x, live[x][c])
        BY <2>1 DEF ReqInv, Running, Holds, Overwritten
      <3> QED
        BY <2>2, <3>1
    <2> QED
      BY <2>1, <2>3, <2>4 DEF ContentInv
  <1>10. RetainedInv'
    <2> SUFFICES ASSUME NEW x \in Running', NEW c \in Appended, NEW i \in 1 .. n'[x], Reads(x, c, i)'
                 PROVE  tab'[x][c][BlockOf(i)] # None
      BY DEF RetainedInv
    <2>1. x \in Requests /\ x \notin R /\ x \in Running /\ n'[x] = n[x] /\ tab'[x] = tab[x]
      BY <1>1 DEF Running
    <2> QED
      BY <2>1 DEF RetainedInv, Reads
  <1>11. PrivUnique'
    <2>1. \A b \in Blocks : bstate'[b] = "private" => bstate[b] = "private" /\ b \notin S
      BY <1>1 DEF FreeState
    <2>2. \A x \in Requests, b \in Blocks : Holds(x, b)' => x \notin R /\ Holds(x, b)
      BY <1>1 DEF Holds, Empty, NoLive
    <2>3. \A b \in Blocks : bstate'[b] = "private" =>
            \A r1, r2 \in Requests : Holds(r1, b)' /\ Holds(r2, b)' => r1 = r2
      BY <2>1, <2>2 DEF PrivUnique
    <2>4. \A x \in Requests :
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
      <3>1. CASE x \in R
        <4>1. tab'[x] = Empty /\ live'[x] = NoLive
          BY <3>1, <1>1
        <4> QED
          BY <4>1 DEF Empty, NoLive, Appended, Overwritten
      <3>2. CASE x \notin R
        <4>1. tab'[x] = tab[x] /\ live'[x] = live[x]
          BY <3>2, <1>1
        <4>2. \A c1 \in Appended, k1 \in Indices :
                tab[x][c1][k1] # None /\ bstate'[tab[x][c1][k1]] = "private"
                  => bstate[tab[x][c1][k1]] = "private"
          BY <2>1 DEF Appended
        <4> QED
          BY <4>1, <4>2 DEF PrivUnique
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>3, <2>4 DEF PrivUnique
  <1>12. Bounded'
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
        BY <1>5, <3>1, FS_CardinalityType DEF Used, TypeInv
    <2>1. U2 \subseteq U1
      BY <1>1 DEF FreeState, FreeGrp
    <2>2. Used(g0)' <= Used(g0)
      BY ONLY <2>0, <2>1, FS_Subset DEF Used
    <2>3. Used(g0) <= Cap[g0]
      BY ONLY <1>0, <2>0 DEF Bounded
    <2> QED
      BY ONLY <2>0, <2>2, <2>3
  <1>13. FcnInv'
    BY ONLY <1>0f, <1>1 DEF FcnInv, FreeKey, FreeVal, Blank
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF IndInv

-----------------------------------------------------------------------------
(* Preempt(r)                                                              *)

THEOREM StepPreempt ==
  ASSUME IndInv, NEW r \in Requests, Preempt(r)
  PROVE  IndInv'
  <1>1. TypeInv
    BY DEF IndInv
  <1>2. /\ phase[r] = "running" /\ steps[r] = <<>> /\ preempts < MaxPreempts
        /\ ReleaseAll({r})
        /\ phase' = [x \in Requests |-> IF x \in {r} THEN "waiting" ELSE phase[x]]
        /\ n' = [x \in Requests |-> IF x \in {r} THEN 0 ELSE n[x]]
        /\ steps' = [x \in Requests |-> IF x \in {r} THEN <<>> ELSE steps[x]]
        /\ preempts' = preempts + 1
        /\ UNCHANGED <<rec, grp, ver, faults, moves, ever>>
    <2>1. "PreemptStep" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>2. [phase EXCEPT ![r] = "waiting"] = [x \in Requests |-> IF x \in {r} THEN "waiting" ELSE phase[x]]
          /\ [n EXCEPT ![r] = 0] = [x \in Requests |-> IF x \in {r} THEN 0 ELSE n[x]]
          /\ (steps[r] = <<>> => steps = [x \in Requests |-> IF x \in {r} THEN <<>> ELSE steps[x]])
      BY <1>1 DEF TypeInv
    <2> QED
      BY <2>1, <2>2 DEF Preempt
  <1>3. /\ {r} \in SUBSET Requests
        /\ "waiting" \in {"waiting", "done"}
        /\ \A x \in {r} : phase[x] = "running"
        /\ ver' \in ver .. MaxVersions
        /\ ~(ver' > ver)
        /\ faults' \in 0 .. MaxFaults
        /\ moves' \in 0 .. MaxMoves
        /\ preempts' \in 0 .. MaxPreempts
    BY <1>1, <1>2, Assumptions DEF TypeInv, Sizes
  <1> QED
    BY <1>2, <1>3, ReleaseAllPreserves

-----------------------------------------------------------------------------
(* Discard(r)                                                              *)

THEOREM StepDiscard ==
  ASSUME IndInv, NEW r \in Requests, Discard(r)
  PROVE  IndInv'
  <1>1. TypeInv
    BY DEF IndInv
  <1>2. /\ phase[r] = "running" /\ steps[r] # <<>>
        /\ ReleaseAll({r})
        /\ phase' = [x \in Requests |-> IF x \in {r} THEN "done" ELSE phase[x]]
        /\ n' = [x \in Requests |-> IF x \in {r} THEN 0 ELSE n[x]]
        /\ steps' = [x \in Requests |-> IF x \in {r} THEN <<>> ELSE steps[x]]
        /\ UNCHANGED <<rec, grp, ver, faults, moves, preempts, ever>>
    <2>1. "DiscardKeeps" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>2. DOMAIN phase = Requests /\ DOMAIN n = Requests /\ DOMAIN steps = Requests
      BY <1>1 DEF TypeInv
    <2>3. [phase EXCEPT ![r] = "done"] = [x \in Requests |-> IF x \in {r} THEN "done" ELSE phase[x]]
          /\ [n EXCEPT ![r] = 0] = [x \in Requests |-> IF x \in {r} THEN 0 ELSE n[x]]
          /\ [steps EXCEPT ![r] = <<>>] = [x \in Requests |-> IF x \in {r} THEN <<>> ELSE steps[x]]
      BY <2>2
    <2> QED
      BY <2>1, <2>3 DEF Discard
  <1>3. /\ {r} \in SUBSET Requests
        /\ "done" \in {"waiting", "done"}
        /\ \A x \in {r} : phase[x] = "running"
        /\ ver' \in ver .. MaxVersions
        /\ ~(ver' > ver)
        /\ faults' \in 0 .. MaxFaults
        /\ moves' \in 0 .. MaxMoves
        /\ preempts' \in 0 .. MaxPreempts
    BY <1>1, <1>2, Assumptions DEF TypeInv, Sizes
  <1> QED
    BY <1>2, <1>3, ReleaseAllPreserves

-----------------------------------------------------------------------------
(* Replace                                                                 *)

THEOREM StepReplace ==
  ASSUME IndInv, Replace
  PROVE  IndInv'
  <1>1. TypeInv
    BY DEF IndInv
  <1> DEFINE R == {r \in Requests : phase[r] = "running"}
  <1>2. /\ R \in SUBSET Requests
        /\ "waiting" \in {"waiting", "done"}
        /\ ver < MaxVersions
        /\ \A r \in Requests : steps[r] = <<>>
        /\ ReleaseAll(R)
        /\ ver' = ver + 1
        /\ phase' = [r \in Requests |-> IF r \in R THEN "waiting" ELSE phase[r]]
        /\ n' = [r \in Requests |-> IF r \in R THEN 0 ELSE n[r]]
        /\ steps' = [r \in Requests |-> IF r \in R THEN <<>> ELSE steps[r]]
        /\ UNCHANGED <<rec, grp, faults, moves, preempts, ever>>
    <2>1. (\A r \in Requests : steps[r] = <<>>) =>
            steps = [r \in Requests |-> IF r \in R THEN <<>> ELSE steps[r]]
      BY <1>1 DEF TypeInv
    <2> QED
      BY <2>1 DEF Replace
  <1>3. /\ \A x \in R : phase[x] = "running"
        /\ ver' \in ver .. MaxVersions
        /\ ver' > ver => R = {x \in Requests : phase[x] = "running"}
        /\ faults' \in 0 .. MaxFaults
        /\ moves' \in 0 .. MaxMoves
        /\ preempts' \in 0 .. MaxPreempts
    BY <1>1, <1>2, Assumptions DEF TypeInv, Sizes
  <1> QED
    BY <1>2, <1>3, ReleaseAllPreserves

-----------------------------------------------------------------------------
(* Reclaim(b)                                                              *)

THEOREM StepReclaim ==
  ASSUME IndInv, NEW b \in Blocks, Reclaim(b)
  PROVE  IndInv'
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>0f. FcnInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ bstate[b] = "shared"
        /\ HoldersOf(b) = {}
        /\ bstate' = [bstate EXCEPT ![b] = "free"]
        /\ bkey' = [bkey EXCEPT ![b] = Nothing]
        /\ bval' = [bval EXCEPT ![b] = Blank]
        /\ bgrp' = [bgrp EXCEPT ![b] = None]
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, steps, ver, faults, moves, preempts, ever>>
    BY DEF Reclaim
  <1>2. \A x \in Requests : ~Holds(x, b)
    BY ONLY <1>1 DEF HoldersOf
  <1>3. \A b0 \in Blocks : b0 # b =>
          bstate'[b0] = bstate[b0] /\ bkey'[b0] = bkey[b0] /\ bval'[b0] = bval[b0] /\ bgrp'[b0] = bgrp[b0]
    BY <1>0f, <1>1 DEF FcnInv
  <1>4. TypeInv'
    <2>1. /\ bstate' \in [Blocks -> {"free", "private", "shared"}]
          /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
          /\ \A b0 \in Blocks : DOMAIN bval'[b0] = Slots
          /\ bgrp' \in [Blocks -> Groups \cup {None}]
      BY <1>0f, <1>1 DEF FcnInv, Blank
    <2> QED
      BY <1>1, <2>1 DEF TypeInv
  <1>5. BlockInv'
    BY <1>1, <1>3 DEF BlockInv, ValidKey, ValidKeyAt
  <1>6. ReqInv'
    <2>1. \A x \in Requests, c \in Contexts, k \in Indices : tab[x][c][k] # b
      BY <1>2 DEF Holds
    <2>2. \A x \in Requests, c \in Contexts : live[x][c] # b
      BY <1>2 DEF Holds
    <2>3. \A x \in Requests, c \in Contexts, k \in Indices : tab[x][c][k] # None =>
            tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = bstate[tab[x][c][k]]
            /\ bgrp'[tab[x][c][k]] = bgrp[tab[x][c][k]]
      BY <1>3, <2>1
    <2>4. \A x \in Requests, c \in Overwritten : live[x][c] \in Blocks =>
            bstate'[live[x][c]] = bstate[live[x][c]] /\ bgrp'[live[x][c]] = bgrp[live[x][c]]
      BY <1>3, <2>2 DEF Overwritten
    <2>5. \A x \in Requests : Upper(x)' = Upper(x)
      BY <1>1 DEF Upper
    <2> QED
      BY <1>1, <2>3, <2>4, <2>5 DEF ReqInv, Appended, Overwritten
  <1>7. StepInv'
    <2>1. \A x \in Requests, c \in Appended, k \in Indices : tab[x][c][k] # None =>
            tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = bstate[tab[x][c][k]]
      BY <1>2, <1>3 DEF Holds, Appended
    <2>2. \A x \in Requests : Upper(x)' = Upper(x)
      BY <1>1 DEF Upper
    <2> QED
      BY <1>1, <2>1, <2>2 DEF StepInv, StepIndices, Running
  <1>8. ContentInv'
    <2>1. \A x \in Requests, c \in Contexts, k \in Indices : tab[x][c][k] # b
      BY <1>2 DEF Holds
    <2>2. \A x \in Requests, c \in Contexts : live[x][c] # b
      BY <1>2 DEF Holds
    <2>3. \A x \in Running : \A c \in Appended, i \in 1 .. DevN(x) :
            tab[x][c][BlockOf(i)] # None =>
              bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
      <3> SUFFICES ASSUME NEW x \in Running, NEW c \in Appended, NEW i \in 1 .. DevN(x),
                          tab[x][c][BlockOf(i)] # None
                   PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        OBVIOUS
      <3>0. x \in Requests /\ DevN(x) \in 0 .. MaxLen /\ i \in Nat /\ i >= 1 /\ i <= MaxLen
        BY RanStepBounds DEF Running
      <3>1. BlockOf(i) \in Indices
        BY ONLY <3>0, BlockSlotProps
      <3>2. tab[x][c][BlockOf(i)] \in Blocks /\ tab[x][c][BlockOf(i)] # b
        BY <2>1, <3>0, <3>1 DEF Appended
      <3> QED
        BY <1>3, <3>2
    <2>4. \A x \in Running, c \in Overwritten : bval'[live[x][c]] = bval[live[x][c]]
      <3> SUFFICES ASSUME NEW x \in Running, NEW c \in Overwritten
                   PROVE  bval'[live[x][c]] = bval[live[x][c]]
        OBVIOUS
      <3>1. live[x][c] \in Blocks /\ live[x][c] # b
        BY <2>2 DEF Running, ReqInv, Overwritten
      <3> QED
        BY <1>3, <3>1
    <2>5. \A x \in Running : DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
      BY <1>1 DEF DevN, DevRec, LastRan, Ran
    <2> QED
      BY <1>1, <2>3, <2>4, <2>5 DEF ContentInv, Running
  <1>9. RetainedInv'
    BY <1>1 DEF RetainedInv, Running, Reads
  <1>10. PrivUnique'
    <2>1. \A b0 \in Blocks : bstate'[b0] = "private" => b0 # b /\ bstate[b0] = "private"
      BY <1>1
    <2>2. \A x \in Requests, c1 \in Appended, k1 \in Indices :
            tab[x][c1][k1] # None /\ bstate'[tab[x][c1][k1]] = "private"
              => bstate[tab[x][c1][k1]] = "private"
      BY <2>1 DEF Appended
    <2>3. \A x \in Requests, b0 \in Blocks : Holds(x, b0)' <=> Holds(x, b0)
      BY <1>1 DEF Holds
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3 DEF PrivUnique
  <1>11. Bounded'
    <2> SUFFICES ASSUME NEW g0 \in Groups PROVE Used(g0)' <= Cap[g0]
      BY DEF Bounded
    <2> DEFINE U1 == {b0 \in Blocks : bstate[b0] # "free" /\ bgrp[b0] = g0}
               U2 == {b0 \in Blocks : bstate'[b0] # "free" /\ bgrp'[b0] = g0}
    <2>0. /\ g0 \in Groups
          /\ IsFiniteSet(U1) /\ IsFiniteSet(U2)
          /\ Used(g0) \in Nat /\ Used(g0)' \in Nat /\ Cap[g0] \in Nat
      <3>1. IsFiniteSet(U1) /\ IsFiniteSet(U2)
        BY FS_Subset
      <3> QED
        BY <1>4, <3>1, FS_CardinalityType DEF Used, TypeInv
    <2>1. U2 \subseteq U1
      BY <1>1
    <2>2. Used(g0)' <= Used(g0)
      BY ONLY <2>0, <2>1, FS_Subset DEF Used
    <2>3. Used(g0) <= Cap[g0]
      BY ONLY <1>0, <2>0 DEF Bounded
    <2> QED
      BY ONLY <2>0, <2>2, <2>3
  <1>12. FcnInv'
    BY ONLY <1>0f, <1>1 DEF FcnInv, Blank
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF IndInv

-----------------------------------------------------------------------------
(* Fault                                                                   *)

THEOREM StepFault ==
  ASSUME IndInv, Fault
  PROVE  IndInv'
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>0f. FcnInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE lost == {r \in Requests : steps[r] # <<>> /\ phase[r] = "running"}
             invalid == {r \in lost : Ran(r) # {} /\ Overwritten # {}}
             kept == lost \ invalid
             stepBlocks(r) == {tab[r][x[1]][x[2]] : x \in Appended \X {k \in Indices : (k - 1) * B >= n[r]}} \ {None}
             S == (UNION {PrivateOf(r) : r \in invalid}) \cup (UNION {stepBlocks(r) : r \in kept})
             clear(b, j) == \E r \in kept, c \in Appended, k \in Indices :
                                tab[r][c][k] = b /\ (k - 1) * B + j > n[r]
  <1> HIDE DEF stepBlocks
  <1>1. /\ faults < MaxFaults
        /\ lost # {}
        /\ tab' = [r \in Requests |->
                     IF r \in invalid THEN Empty
                     ELSE IF r \in kept
                     THEN [c \in Contexts |-> [k \in Indices |->
                             IF c \in Appended /\ (k - 1) * B >= n[r] THEN None ELSE tab[r][c][k]]]
                     ELSE tab[r]]
        /\ live' = [r \in Requests |-> IF r \in invalid THEN NoLive ELSE live[r]]
        /\ bstate' = FreeState(S)
        /\ bkey' = FreeKey(S)
        /\ bval' = [b \in Blocks |-> IF b \in S THEN Blank
                       ELSE [j \in Slots |-> IF clear(b, j) THEN Nothing ELSE bval[b][j]]]
        /\ bgrp' = FreeGrp(S)
        /\ phase' = [r \in Requests |-> IF r \in invalid THEN "waiting" ELSE phase[r]]
        /\ n' = [r \in Requests |-> IF r \in invalid THEN 0 ELSE n[r]]
        /\ steps' = [r \in Requests |-> IF r \in lost THEN <<>> ELSE steps[r]]
        /\ faults' = faults + 1
        /\ UNCHANGED <<rec, grp, ver, moves, preempts, ever>>
    <2>1. "FaultReleases" \notin Hazards /\ "FaultKeep" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2> QED
      BY ONLY <2>1, Fault DEF Fault, stepBlocks
  <1>1b. \A x \in Requests : steps'[x] = <<>> /\ Upper(x)' = n'[x]
    <2> SUFFICES ASSUME NEW x \in Requests PROVE steps'[x] = <<>> /\ Upper(x)' = n'[x]
      OBVIOUS
    <2>1. steps'[x] = <<>>
      <3>1. CASE x \in lost
        BY <1>1, <3>1
      <3>2. CASE x \notin lost
        <4>1. CASE phase[x] = "running"
          BY <1>1, <3>2, <4>1
        <4>2. CASE phase[x] # "running"
          BY <1>1, <3>2, <4>2 DEF ReqInv
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>2
    <2>2. n'[x] \in Nat
      BY <1>1
    <2> QED
      BY <2>1, <2>2, SumBoundsEmpty DEF Upper
  <1>1a. \A r \in Requests : \A b :
           b \in stepBlocks(r) <=>
             \E c \in Appended, k \in Indices :
               (k - 1) * B >= n[r] /\ tab[r][c][k] = b /\ b # None
    <2> SUFFICES ASSUME NEW r \in Requests, NEW b
                 PROVE  b \in stepBlocks(r) <=>
                        \E c \in Appended, k \in Indices :
                          (k - 1) * B >= n[r] /\ tab[r][c][k] = b /\ b # None
      OBVIOUS
    <2>1. b \in stepBlocks(r) =>
            \E c \in Appended, k \in Indices :
              (k - 1) * B >= n[r] /\ tab[r][c][k] = b /\ b # None
      <3> SUFFICES ASSUME b \in stepBlocks(r)
                   PROVE  \E c \in Appended, k \in Indices :
                            (k - 1) * B >= n[r] /\ tab[r][c][k] = b /\ b # None
        OBVIOUS
      <3>1. b # None /\ \E x \in Appended \X {k \in Indices : (k - 1) * B >= n[r]} : tab[r][x[1]][x[2]] = b
        BY DEF stepBlocks
      <3>2. PICK x \in Appended \X {k \in Indices : (k - 1) * B >= n[r]} : tab[r][x[1]][x[2]] = b
        BY <3>1
      <3>3. x[1] \in Appended /\ x[2] \in Indices /\ (x[2] - 1) * B >= n[r]
        BY <3>2
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>2. (\E c \in Appended, k \in Indices :
            (k - 1) * B >= n[r] /\ tab[r][c][k] = b /\ b # None)
          => b \in stepBlocks(r)
      <3> SUFFICES ASSUME \E c \in Appended, k \in Indices :
                            (k - 1) * B >= n[r] /\ tab[r][c][k] = b /\ b # None
                   PROVE  b \in stepBlocks(r)
        OBVIOUS
      <3>1. PICK c \in Appended, k \in Indices : (k - 1) * B >= n[r] /\ tab[r][c][k] = b /\ b # None
        OBVIOUS
      <3>2. <<c, k>> \in Appended \X {k0 \in Indices : (k0 - 1) * B >= n[r]}
            /\ tab[r][<<c, k>>[1]][<<c, k>>[2]] = b
        BY <3>1
      <3> QED
        BY <3>1, <3>2 DEF stepBlocks
    <2> QED
      BY <2>1, <2>2
  (* Every block in S or cleared is private to a request in lost. *)
  <1>2. /\ \A r \in kept : \A b \in stepBlocks(r) :
              b \in Blocks /\ bstate[b] = "private" /\ Holds(r, b)
        /\ \A b \in Blocks : b \in S =>
              bstate[b] = "private" /\ \E r \in lost : Holds(r, b)
        /\ \A b \in Blocks, j \in Slots : clear(b, j) =>
              bstate[b] = "private" /\ \E r \in kept : Holds(r, b)
    <2>1. \A r \in kept : \A b \in stepBlocks(r) : b \in Blocks /\ bstate[b] = "private" /\ Holds(r, b)
      <3> SUFFICES ASSUME NEW r \in kept, NEW b \in stepBlocks(r)
                   PROVE  b \in Blocks /\ bstate[b] = "private" /\ Holds(r, b)
        OBVIOUS
      <3>0. r \in Requests /\ phase[r] = "running"
        OBVIOUS
      <3>1. PICK c \in Appended, k \in Indices : (k - 1) * B >= n[r] /\ tab[r][c][k] = b /\ b # None
        BY <1>1a, <3>0
      <3>2. k * B > n[r]
        BY <3>0, <3>1, MulSub1 DEF Indices
      <3>3. b \in Blocks /\ bstate[b] = "private" /\ Holds(r, b)
        BY <3>0, <3>1, <3>2 DEF ReqInv, Holds, Appended
      <3> QED
        BY <3>3
    <2>2. \A b \in Blocks : b \in S => bstate[b] = "private" /\ \E r \in lost : Holds(r, b)
      BY <2>1, HoldsInHeld DEF PrivateOf
    <2>3. \A b \in Blocks, j \in Slots : clear(b, j) => bstate[b] = "private" /\ \E r \in kept : Holds(r, b)
      <3> SUFFICES ASSUME NEW b \in Blocks, NEW j \in Slots, clear(b, j)
                   PROVE  bstate[b] = "private" /\ \E r \in kept : Holds(r, b)
        OBVIOUS
      <3>1. PICK r \in kept, c \in Appended, k \in Indices : tab[r][c][k] = b /\ (k - 1) * B + j > n[r]
        OBVIOUS
      <3>2. k * B > n[r]
        <4>1. r \in Requests /\ n[r] \in Nat /\ k \in Nat /\ k >= 1 /\ B \in Nat /\ j \in Nat /\ j <= B
          BY <3>1, Assumptions DEF TypeInv, Sizes, Indices, Slots
        <4>2. (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B
          BY ONLY <4>1, MulSub1
        <4> QED
          BY ONLY <3>1, <4>1, <4>2
      <3>3. bstate[b] = "private" /\ Holds(r, b)
        BY <3>1, <3>2 DEF ReqInv, Holds, Appended
      <3> QED
        BY <3>3
    <2> QED
      BY <2>1, <2>2, <2>3
  (* Any block still held by r \in kept is NOT in S. *)
  <1>3. \A r \in kept :
          /\ \A c \in Contexts, k \in Indices : tab'[r][c][k] # None => tab'[r][c][k] \notin S
          /\ \A c \in Overwritten : live[r][c] \notin S /\ \A j \in Slots : ~clear(live[r][c], j)
    <2> SUFFICES ASSUME NEW r \in kept
                 PROVE  /\ \A c \in Contexts, k \in Indices : tab'[r][c][k] # None => tab'[r][c][k] \notin S
                        /\ \A c \in Overwritten : live[r][c] \notin S /\ \A j \in Slots : ~clear(live[r][c], j)
      OBVIOUS
    <2>1. \A c \in Contexts, k \in Indices : tab'[r][c][k] # None => tab'[r][c][k] \notin S
      <3> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices,
                          tab'[r][c][k] # None, tab'[r][c][k] \in S
                   PROVE  FALSE
        OBVIOUS
      <3> DEFINE b == tab'[r][c][k]
      <3>1. b = tab[r][c][k] /\ ~(c \in Appended /\ (k - 1) * B >= n[r])
        BY <1>1
      <3>1a. r \in Requests /\ b \in Blocks /\ Holds(r, b)
        <4>1. r \in Requests
          OBVIOUS
        <4>2. b \in Blocks
          BY <3>1, <4>1 DEF TypeInv
        <4> QED
          BY <3>1, <4>1, <4>2 DEF Holds
      <3>2. b \in Blocks /\ Holds(r, b) /\ bstate[b] = "private"
        BY <3>1a, <1>2
      <3>3. \A r2 \in Requests : Holds(r2, b) => r2 = r
        BY <3>2 DEF PrivUnique
      <3>4. b \notin UNION {PrivateOf(r2) : r2 \in invalid}
        <4> SUFFICES ASSUME \E r2 \in invalid : b \in PrivateOf(r2) PROVE FALSE
          OBVIOUS
        <4>1. PICK r2 \in invalid : b \in PrivateOf(r2)
          OBVIOUS
        <4>2. r2 \in Requests /\ Holds(r2, b)
          BY <3>2, <4>1, HoldsInHeld DEF PrivateOf
        <4> QED
          BY <3>3, <4>1, <4>2
      <3>5. b \in stepBlocks(r)
        <4>1. PICK r2 \in kept : b \in stepBlocks(r2)
          BY <3>4
        <4>2. r2 = r
          BY <1>2, <3>3, <4>1
        <4> QED
          BY <4>1, <4>2
      <3>6. PICK c2 \in Appended, k2 \in Indices : (k2 - 1) * B >= n[r] /\ tab[r][c2][k2] = b
        BY <1>1a, <3>5
      <3>7. c \in Appended
        <4> SUFFICES ASSUME c \notin Appended PROVE FALSE
          OBVIOUS
        <4>1. c \in Overwritten
          BY AppendedDisjointOverwritten
        <4>2. bstate[tab[r][c][k]] = "shared"
          BY <3>1, <4>1 DEF ReqInv
        <4> QED
          BY <3>1, <3>2, <4>2
      <3>8. c = c2 /\ k = k2
        BY <3>1, <3>2, <3>6, <3>7 DEF PrivUnique
      <3> QED
        BY <3>1, <3>6, <3>7, <3>8
    <2>2. \A c \in Overwritten : live[r][c] \notin S /\ \A j \in Slots : ~clear(live[r][c], j)
      <3> SUFFICES ASSUME NEW c \in Overwritten
                   PROVE  live[r][c] \notin S /\ \A j \in Slots : ~clear(live[r][c], j)
        OBVIOUS
      <3> DEFINE b == live[r][c]
      <3>1. b \in Blocks /\ bstate[b] = "private" /\ Holds(r, b)
        BY DEF ReqInv, Holds, Overwritten
      <3>2. \A r2 \in Requests : Holds(r2, b) => r2 = r
        BY <3>1 DEF PrivUnique
      <3>3. b \notin S
        <4> SUFFICES ASSUME b \in S PROVE FALSE
          OBVIOUS
        <4>1. b \notin UNION {PrivateOf(r2) : r2 \in invalid}
          <5> SUFFICES ASSUME \E r2 \in invalid : b \in PrivateOf(r2) PROVE FALSE
            OBVIOUS
          <5>1. PICK r2 \in invalid : b \in PrivateOf(r2)
            OBVIOUS
          <5>2. r2 \in Requests /\ Holds(r2, b)
            BY <3>1, <5>1, HoldsInHeld DEF PrivateOf
          <5> QED
            BY <3>2, <5>1, <5>2
        <4>2. PICK r2 \in kept : b \in stepBlocks(r2)
          BY <4>1
        <4>3. r2 = r
          BY <1>2, <3>2, <4>2
        <4>4. PICK c2 \in Appended, k2 \in Indices : tab[r][c2][k2] = b
          BY <1>1a, <4>2, <4>3
        <4> QED
          BY <3>1, <4>4 DEF PrivUnique, Appended
      <3>4. \A j \in Slots : ~clear(b, j)
        <4> SUFFICES ASSUME NEW j \in Slots, clear(b, j) PROVE FALSE
          OBVIOUS
        <4>1. PICK r2 \in kept, c2 \in Appended, k2 \in Indices : tab[r2][c2][k2] = b
          OBVIOUS
        <4>2. r2 = r
          BY <3>2, <4>1 DEF Holds, Appended
        <4> QED
          BY <3>1, <4>1, <4>2 DEF PrivUnique, Appended
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <2>1, <2>2
  (* Any block held by x \notin lost is neither in S nor cleared. *)
  <1>4. \A x \in Requests : x \notin lost =>
          \A b \in Blocks : Holds(x, b) =>
            b \notin S /\ bstate'[b] = bstate[b] /\ bkey'[b] = bkey[b] /\ bval'[b] = bval[b] /\ bgrp'[b] = bgrp[b]
    <2> SUFFICES ASSUME NEW x \in Requests, x \notin lost, NEW b \in Blocks, Holds(x, b)
                 PROVE  b \notin S /\ bstate'[b] = bstate[b] /\ bkey'[b] = bkey[b]
                        /\ bval'[b] = bval[b] /\ bgrp'[b] = bgrp[b]
      OBVIOUS
    <2>1. b \notin S
      <3> SUFFICES ASSUME b \in S PROVE FALSE
        OBVIOUS
      <3>1. bstate[b] = "private" /\ \E r \in lost : Holds(r, b)
        BY <1>2
      <3> QED
        BY <3>1 DEF PrivUnique
    <2>2. \A j \in Slots : ~clear(b, j)
      <3> SUFFICES ASSUME NEW j \in Slots, clear(b, j) PROVE FALSE
        OBVIOUS
      <3>1. bstate[b] = "private" /\ \E r \in kept : Holds(r, b)
        BY <1>2
      <3> QED
        BY <3>1 DEF PrivUnique
    <2> QED
      BY <1>0f, <1>1, <2>1, <2>2 DEF FreeState, FreeKey, FreeGrp, FcnInv
  <1>5. TypeInv'
    <2>1. \A b \in Blocks : DOMAIN bval'[b] = Slots
      BY <1>1 DEF Blank
    <2>2. Empty \in [Contexts -> [Indices -> Blocks \cup {None}]]
          /\ NoLive \in [Contexts -> Blocks \cup {None}]
      BY DEF Empty, NoLive
    <2>3. /\ tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
          /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
          /\ phase' \in [Requests -> {"waiting", "running", "done"}]
          /\ \A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen
          /\ n' \in [Requests -> 0 .. MaxLen]
          /\ steps' \in [Requests -> Seq(StepRec)]
          /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
          /\ bstate' \in [Blocks -> {"free", "private", "shared"}]
          /\ bgrp' \in [Blocks -> Groups \cup {None}]
          /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
          /\ faults' \in 0 .. MaxFaults
      <3>1. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
            /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
        <4>1. \A r \in kept :
                [c \in Contexts |-> [k \in Indices |->
                  IF c \in Appended /\ (k - 1) * B >= n[r] THEN None ELSE tab[r][c][k]]]
                  \in [Contexts -> [Indices -> Blocks \cup {None}]]
          <5> SUFFICES ASSUME NEW r \in kept
                       PROVE  [c \in Contexts |-> [k \in Indices |->
                                IF c \in Appended /\ (k - 1) * B >= n[r] THEN None ELSE tab[r][c][k]]]
                                \in [Contexts -> [Indices -> Blocks \cup {None}]]
            OBVIOUS
          <5>1. r \in Requests
            OBVIOUS
          <5> QED
            BY <5>1 DEF TypeInv
        <4>2. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
          BY <1>1, <2>2, <4>1 DEF TypeInv
        <4>3. live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
          BY <1>1, <2>2 DEF TypeInv
        <4> QED
          BY ONLY <4>2, <4>3
      <3>2. phase' \in [Requests -> {"waiting", "running", "done"}]
            /\ (\A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen)
            /\ n' \in [Requests -> 0 .. MaxLen]
            /\ steps' \in [Requests -> Seq(StepRec)]
            /\ (\A x \in Requests : Len(steps'[x]) <= MaxInFlight)
            /\ faults' \in 0 .. MaxFaults
        <4>1. phase' \in [Requests -> {"waiting", "running", "done"}]
              /\ (\A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen)
          BY <1>1 DEF TypeInv
        <4>2a. 0 \in 0 .. MaxLen /\ <<>> \in Seq(StepRec) /\ Len(<<>>) = 0 /\ 0 <= MaxInFlight
          BY EmptySeq, Assumptions DEF Sizes
        <4>2. n' \in [Requests -> 0 .. MaxLen]
              /\ steps' \in [Requests -> Seq(StepRec)]
              /\ (\A x \in Requests : Len(steps'[x]) <= MaxInFlight)
          BY <1>1, <4>2a DEF TypeInv
        <4>3. faults' \in 0 .. MaxFaults
          <5>1. faults < MaxFaults /\ faults' = faults + 1
            BY ONLY <1>1
          <5>2. faults \in 0 .. MaxFaults /\ MaxFaults \in Nat
            BY ONLY <1>0, Assumptions DEF TypeInv, Sizes
          <5> QED
            BY ONLY <5>1, <5>2
        <4> QED
          BY ONLY <4>1, <4>2, <4>3
      <3>3. bstate' \in [Blocks -> {"free", "private", "shared"}]
            /\ bgrp' \in [Blocks -> Groups \cup {None}]
            /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
        BY <1>1 DEF FreeState, FreeKey, FreeGrp
      <3> QED
        BY ONLY <3>1, <3>2, <3>3
    <2> QED
      BY <1>1, <2>1, <2>3 DEF TypeInv
  <1>6. BlockInv'
    <2> SUFFICES ASSUME NEW b \in Blocks
                 PROVE  /\ bstate'[b] = "free" => bgrp'[b] = None /\ bkey'[b] = Nothing /\ bval'[b] = Blank
                        /\ bstate'[b] # "free" => bgrp'[b] \in Groups
                        /\ bstate'[b] = "private" => bkey'[b] = Nothing
                        /\ bstate'[b] = "shared" => ValidKey(bkey[b])' /\ bval'[b] = KeyContent(bkey'[b])
      BY DEF BlockInv
    <2>1. CASE b \in S
      BY <2>1, <1>1 DEF FreeState, FreeKey, FreeGrp
    <2>2. CASE b \notin S
      <3>1. bstate'[b] = bstate[b] /\ bkey'[b] = bkey[b] /\ bgrp'[b] = bgrp[b]
        BY <2>2, <1>1 DEF FreeState, FreeKey, FreeGrp
      <3>2. bstate[b] # "private" => bval'[b] = bval[b]
        BY <2>2, <1>0f, <1>1, <1>2 DEF FcnInv
      <3> QED
        BY <1>1, <3>1, <3>2 DEF BlockInv, ValidKey, ValidKeyAt
    <2> QED
      BY <2>1, <2>2
  <1>7. ReqInv'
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
    <2>1. CASE x \in invalid
      BY <2>1, <1>1
    <2>2. CASE x \in kept
      <3>1. phase'[x] = "running" /\ n'[x] = n[x] /\ steps'[x] = <<>> /\ Upper(x)' = n[x]
            /\ live'[x] = live[x] /\ grp'[x] = grp[x] /\ rec'[x] = rec[x]
        BY <2>2, <1>1, <1>1b
      <3>2. \A c \in Appended, k \in Indices :
              tab'[x][c][k] # None =>
                tab'[x][c][k] = tab[x][c][k] /\ tab[x][c][k] \in Blocks /\ (k - 1) * B < n[x]
                /\ tab[x][c][k] \notin S
        <4> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[x][c][k] # None
                     PROVE  tab'[x][c][k] = tab[x][c][k] /\ tab[x][c][k] \in Blocks /\ (k - 1) * B < n[x]
                            /\ tab[x][c][k] \notin S
          OBVIOUS
        <4>1. (k - 1) * B \in Nat /\ n[x] \in Nat
          BY MulSub1 DEF Indices
        <4>2. tab'[x][c][k] = tab[x][c][k] /\ ~((k - 1) * B >= n[x])
          BY <2>2, <1>1 DEF Appended
        <4> QED
          BY <2>2, <1>3, <3>1, <4>1, <4>2 DEF Appended
      <3>3. \A c \in Overwritten, k \in Indices :
              tab'[x][c][k] = tab[x][c][k] /\ (tab[x][c][k] # None => tab[x][c][k] \in Blocks /\ tab[x][c][k] \notin S)
        <4> SUFFICES ASSUME NEW c \in Overwritten, NEW k \in Indices
                     PROVE  tab'[x][c][k] = tab[x][c][k] /\ (tab[x][c][k] # None => tab[x][c][k] \in Blocks /\ tab[x][c][k] \notin S)
          OBVIOUS
        <4>1. c \in Contexts /\ c \notin Appended
          BY AppendedDisjointOverwritten DEF Overwritten
        <4>2. tab'[x][c][k] = tab[x][c][k]
          BY <2>2, <1>1, <4>1
        <4> QED
          BY <2>2, <1>3, <4>1, <4>2
      <3>4. \A b \in Blocks : b \notin S => bstate'[b] = bstate[b] /\ bgrp'[b] = bgrp[b]
        BY <1>1 DEF FreeState, FreeGrp
      <3> QED
        BY <2>2, <1>3, <3>1, <3>2, <3>3, <3>4 DEF ReqInv
    <2>3. CASE x \notin lost
      <3>1. phase'[x] = phase[x] /\ n'[x] = n[x] /\ tab'[x] = tab[x] /\ live'[x] = live[x]
            /\ steps'[x] = steps[x] /\ grp'[x] = grp[x] /\ rec'[x] = rec[x] /\ Upper(x)' = Upper(x)
        BY <2>3, <1>1 DEF Upper
      <3>2. \A c \in Contexts, k \in Indices : tab[x][c][k] # None =>
              tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = bstate[tab[x][c][k]]
              /\ bgrp'[tab[x][c][k]] = bgrp[tab[x][c][k]]
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, tab[x][c][k] # None
                     PROVE  tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = bstate[tab[x][c][k]]
                            /\ bgrp'[tab[x][c][k]] = bgrp[tab[x][c][k]]
          OBVIOUS
        <4>1. tab[x][c][k] \in Blocks /\ Holds(x, tab[x][c][k])
          BY DEF Holds
        <4> QED
          BY <2>3, <4>1, <1>4
      <3>3. \A c \in Overwritten : live[x][c] \in Blocks =>
              bstate'[live[x][c]] = bstate[live[x][c]] /\ bgrp'[live[x][c]] = bgrp[live[x][c]]
        <4> SUFFICES ASSUME NEW c \in Overwritten, live[x][c] \in Blocks
                     PROVE  bstate'[live[x][c]] = bstate[live[x][c]] /\ bgrp'[live[x][c]] = bgrp[live[x][c]]
          OBVIOUS
        <4>1. Holds(x, live[x][c])
          BY DEF Holds, Overwritten
        <4> QED
          BY <2>3, <4>1, <1>4
      <3> QED
        BY <3>1, <3>2, <3>3 DEF ReqInv, Appended, Overwritten
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>8. RetainedInv'
    <2> SUFFICES ASSUME NEW x \in Running', NEW c \in Appended, NEW i \in 1 .. n'[x], Reads(x, c, i)'
                 PROVE  tab'[x][c][BlockOf(i)] # None
      BY DEF RetainedInv
    <2>1. x \notin invalid /\ x \in Running /\ x \in Requests /\ n[x] \in 0 .. MaxLen /\ n'[x] = n[x] /\ Reads(x, c, i)
      <3>1. x \in Requests /\ phase'[x] = "running"
        BY DEF Running
      <3>2. x \notin invalid /\ phase[x] = "running" /\ x \in Running /\ n'[x] = n[x]
        BY <1>1, <3>1 DEF Running
      <3> QED
        BY <1>1, <3>1, <3>2 DEF Reads, TypeInv
    <2>1a. i \in Nat /\ i >= 1 /\ i <= MaxLen
      BY ONLY <2>1, Assumptions DEF Sizes
    <2>2. BlockOf(i) \in Indices /\ (BlockOf(i) - 1) * B < i /\ tab[x][c][BlockOf(i)] # None
      BY <2>1, <2>1a, BlockSlotProps DEF RetainedInv
    <2>3. CASE x \in kept
      <3>1a. i \in Nat /\ i <= n[x] /\ n[x] \in Nat
        BY <2>1, <2>1a, Assumptions DEF Sizes
      <3>1b. (BlockOf(i) - 1) * B \in Nat
        BY <2>2, Assumptions, MulSub1 DEF Sizes, Indices
      <3>1. ~((BlockOf(i) - 1) * B >= n[x])
        BY ONLY <2>2, <3>1a, <3>1b
      <3>2. tab'[x][c][BlockOf(i)] = tab[x][c][BlockOf(i)]
        BY <2>1, <2>3, <1>1, <2>2, <3>1 DEF Appended
      <3> QED
        BY <2>2, <3>2
    <2>4. CASE x \notin kept
      <3>1. tab'[x] = tab[x]
        BY <2>1, <2>4, <1>1
      <3> QED
        BY <2>2, <3>1
    <2> QED
      BY <2>3, <2>4
  <1>9. StepInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, k \in StepIndices(n'[x], Upper(x)') :
                              tab'[x][c][k] # None /\ bstate'[tab'[x][c][k]] = "private"
                        /\ \A i, j \in 1 .. Len(steps'[x]) :
                              (j < i /\ steps'[x][i].fwd) => steps'[x][j].fwd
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
    <2>1. x \in Requests /\ steps'[x] = <<>> /\ Len(steps'[x]) = 0 /\ Upper(x)' = n'[x]
      BY <1>1b, EmptySeq DEF Running
    <2>2. \A c \in Appended, k \in StepIndices(n'[x], Upper(x)') :
            tab'[x][c][k] # None /\ bstate'[tab'[x][c][k]] = "private"
      BY <1>5, <1>7, <1>8, <2>1, PartialBlockReservedPrime
    <2> QED
      BY <2>1, <2>2
  <1>10. ContentInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, i \in 1 .. DevN(x)' :
                              tab'[x][c][BlockOf(i)] # None =>
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, DevRec(x)', i)
                        /\ \A c \in Overwritten :
                              bval'[live'[x][c]][1] = StateAt(ver', c, DevRec(x)', DevN(x)')
      BY DEF ContentInv
    <2>1. x \notin invalid /\ x \in Running /\ x \in Requests /\ n[x] \in 0 .. MaxLen
          /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ ver' = ver /\ live'[x] = live[x]
          /\ steps'[x] = <<>> /\ DevN(x)' = n[x] /\ DevRec(x)' = rec[x]
      <3>1. x \in Requests /\ phase'[x] = "running"
        BY DEF Running
      <3>2. x \notin invalid /\ phase[x] = "running" /\ x \in Running /\ n'[x] = n[x]
        BY <1>1, <3>1 DEF Running
      <3>3. steps'[x] = <<>> /\ DevN(x)' = n[x] /\ DevRec(x)' = rec[x]
        <4>1. steps'[x] = <<>> /\ Len(steps'[x]) = 0 /\ Ran(x)' = {} /\ LastRan(x)' = 0
          BY <1>1b, <3>1, EmptySeq DEF Ran, LastRan
        <4> QED
          BY <1>1, <3>2, <4>1 DEF DevN, DevRec
      <3> QED
        BY <1>1, <3>1, <3>2, <3>3 DEF TypeInv
    <2>2. CASE x \in kept
      <3>1. DevN(x) \in 0 .. MaxLen /\ n[x] <= DevN(x)
            /\ Prefix(DevRec(x), Len(rec[x])) = rec[x]
            /\ DevRec(x) \in Seq(Vocab) /\ Len(rec[x]) \in Nat /\ Len(DevRec(x)) \in Nat
            /\ n[x] < Len(rec[x]) /\ Len(rec[x]) <= Len(DevRec(x))
        BY <2>1, RanStepBounds, LenProperties DEF ReqInv, Running
      <3>2. \A c \in Appended, i \in 1 .. n[x] :
              tab'[x][c][BlockOf(i)] # None =>
                bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, rec[x], i)
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[x], tab'[x][c][BlockOf(i)] # None
                     PROVE  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, rec[x], i)
          OBVIOUS
        <4> DEFINE k == BlockOf(i)
                   j == SlotOf(i)
                   b == tab'[x][c][k]
        <4>0. i \in Nat /\ i >= 1 /\ i <= MaxLen /\ i \in 1 .. DevN(x) /\ i <= Len(rec[x])
          BY <2>1, <3>1
        <4>1. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = i
          BY ONLY <4>0, BlockSlotProps
        <4>2. b = tab[x][c][k] /\ b \in Blocks /\ b \notin S
          BY <2>1, <2>2, <1>1, <1>3, <4>1 DEF Appended
        <4>3. ~clear(b, j)
          <5> SUFFICES ASSUME clear(b, j) PROVE FALSE
            OBVIOUS
          <5>1. PICK r2 \in kept, c2 \in Appended, k2 \in Indices :
                  tab[r2][c2][k2] = b /\ (k2 - 1) * B + j > n[r2]
            OBVIOUS
          <5>2. bstate[b] = "private" /\ Holds(x, b) /\ Holds(r2, b) /\ r2 \in Requests
            BY <1>2, <2>1, <4>1, <4>2, <5>1 DEF Holds, Appended
          <5>3. r2 = x /\ c2 = c /\ k2 = k
            BY <2>1, <4>1, <4>2, <5>1, <5>2 DEF PrivUnique
          <5> QED
            BY <4>1, <5>1, <5>3
        <4>4. bval'[b][j] = bval[b][j]
          BY <1>1, <4>1, <4>2, <4>3
        <4>5. bval[b][j] = PosContent(ver, c, DevRec(x), i)
          BY <2>1, <4>0, <4>2 DEF ContentInv
        <4>6. DevRec(x)[i] = rec[x][i] /\ Prefix(DevRec(x), i) = Prefix(rec[x], i)
          <5>1. Prefix(rec[x], Len(rec[x])) = rec[x]
            BY <2>1, PrefixFull
          <5>2. Prefix(DevRec(x), Len(rec[x])) = Prefix(rec[x], Len(rec[x]))
            BY <3>1, <5>1
          <5>3. i \in 1 .. Len(rec[x])
            BY <4>0
          <5> QED
            BY <2>1, <3>1, <4>0, <5>2, <5>3, PrefixAgree
        <4> QED
          BY <4>4, <4>5, <4>6 DEF PosContent
      <3>3. \A c \in Overwritten : bval'[live[x][c]][1] = StateAt(ver, c, rec[x], n[x])
        <4> SUFFICES ASSUME NEW c \in Overwritten
                     PROVE  bval'[live[x][c]][1] = StateAt(ver, c, rec[x], n[x])
          OBVIOUS
        <4>1. Overwritten # {} /\ Ran(x) = {} /\ LastRan(x) = 0
              /\ DevN(x) = n[x] /\ DevRec(x) = rec[x]
          BY <2>1, <2>2, RanPrefix DEF DevN, DevRec
        <4>2. live[x][c] \in Blocks /\ 1 \in Slots /\ live[x][c] \notin S /\ ~clear(live[x][c], 1)
          BY <2>1, <2>2, <1>3 DEF ReqInv, Running, Slots
        <4>3. bval'[live[x][c]][1] = bval[live[x][c]][1]
          BY <1>1, <4>2
        <4> QED
          BY <2>1, <4>1, <4>3 DEF ContentInv
      <3> QED
        BY <2>1, <3>2, <3>3
    <2>3. CASE x \notin lost
      <3>1. tab'[x] = tab[x] /\ steps[x] = <<>> /\ DevN(x) = n[x] /\ DevRec(x) = rec[x]
        BY <2>1, <2>3, <1>1, RanPrefix
      <3>2. \A c \in Appended, i \in 1 .. n[x] :
              tab[x][c][BlockOf(i)] # None => bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[x], tab[x][c][BlockOf(i)] # None
                     PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
          OBVIOUS
        <4>0. i \in Nat /\ i >= 1 /\ i <= MaxLen
          BY ONLY <2>1, Assumptions DEF Sizes
        <4>1. BlockOf(i) \in Indices
          BY ONLY <4>0, BlockSlotProps
        <4>2. tab[x][c][BlockOf(i)] \in Blocks /\ Holds(x, tab[x][c][BlockOf(i)])
          BY <2>1, <4>1 DEF Holds, Appended
        <4> QED
          BY <2>1, <2>3, <1>4, <4>2
      <3>3. \A c \in Overwritten : bval'[live[x][c]] = bval[live[x][c]]
        <4> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live[x][c]] = bval[live[x][c]]
          OBVIOUS
        <4>1. live[x][c] \in Blocks /\ Holds(x, live[x][c])
          BY <2>1 DEF ReqInv, Running, Holds, Overwritten
        <4> QED
          BY <2>1, <2>3, <1>4, <4>1
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3 DEF ContentInv
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>11. PrivUnique'
    <2>1. \A b \in Blocks : bstate'[b] = "private" => bstate[b] = "private" /\ b \notin S
      BY <1>1 DEF FreeState
    <2>2. \A x \in Requests, b \in Blocks : Holds(x, b)' => Holds(x, b)
      <3> SUFFICES ASSUME NEW x \in Requests, NEW b \in Blocks, Holds(x, b)' PROVE Holds(x, b)
        OBVIOUS
      <3>1. CASE x \in invalid
        BY <3>1, <1>1 DEF Holds, Empty, NoLive
      <3>2. CASE x \in kept
        BY <3>2, <1>1 DEF Holds
      <3>3. CASE x \notin lost
        BY <3>3, <1>1 DEF Holds
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>3. \A b \in Blocks : bstate'[b] = "private" =>
            \A r1, r2 \in Requests : Holds(r1, b)' /\ Holds(r2, b)' => r1 = r2
      BY <2>1, <2>2 DEF PrivUnique
    <2>4. \A x \in Requests :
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
      <3>1. CASE x \in invalid
        <4>1. tab'[x] = Empty /\ live'[x] = NoLive
          BY <3>1, <1>1
        <4> QED
          BY <4>1 DEF Empty, NoLive, Appended, Overwritten
      <3>2. CASE x \notin invalid
        <4>1. live'[x] = live[x]
          BY <3>2, <1>1
        <4>2. \A c \in Contexts, k \in Indices : tab'[x][c][k] # None => tab'[x][c][k] = tab[x][c][k]
          BY <3>2, <1>1
        <4>3. \A c1 \in Appended, k1 \in Indices :
                tab'[x][c1][k1] # None /\ bstate'[tab'[x][c1][k1]] = "private"
                  => tab[x][c1][k1] # None /\ bstate[tab[x][c1][k1]] = "private"
          BY <4>2, <2>1 DEF Appended
        <4> QED
          BY <4>1, <4>2, <4>3 DEF PrivUnique, Appended
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>3, <2>4 DEF PrivUnique
  <1>12. Bounded'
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
        BY <1>5, <3>1, FS_CardinalityType DEF Used, TypeInv
    <2>1. U2 \subseteq U1
      BY <1>1 DEF FreeState, FreeGrp
    <2>2. Used(g0)' <= Used(g0)
      BY ONLY <2>0, <2>1, FS_Subset DEF Used
    <2>3. Used(g0) <= Cap[g0]
      BY ONLY <1>0, <2>0 DEF Bounded
    <2> QED
      BY ONLY <2>0, <2>2, <2>3
  <1>13. FcnInv'
    BY ONLY <1>0f, <1>1 DEF FcnInv, FreeKey, Blank
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF IndInv

-----------------------------------------------------------------------------
(* Move(r, g2)                                                             *)

THEOREM StepMove ==
  ASSUME IndInv, NEW r \in Requests, NEW g2 \in Groups, Move(r, g2)
  PROVE  IndInv'
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>0f. FcnInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ g2 # grp[r] /\ moves < MaxMoves /\ steps[r] = <<>> /\ phase[r] # "done"
        /\ grp' = [grp EXCEPT ![r] = g2]
        /\ moves' = moves + 1
        /\ UNCHANGED <<rec, steps, ver, faults, preempts, ever>>
    BY DEF Move
  <1>2. CASE phase[r] = "waiting"
    <2>1. UNCHANGED <<phase, n, tab, live, bstate, bkey, bval, bgrp>>
      BY <1>2 DEF Move
    <2>2. TypeInv'
      <3>1. grp' \in [Requests -> Groups] /\ moves' \in 0 .. MaxMoves
        <4>1. grp' \in [Requests -> Groups]
          BY <1>1 DEF TypeInv
        <4>2. moves' \in 0 .. MaxMoves
          BY ONLY <1>0, <1>1, Assumptions DEF TypeInv, Sizes
        <4> QED
          BY ONLY <4>1, <4>2
      <3> QED
        BY <1>1, <2>1, <3>1 DEF TypeInv
    <2>3. BlockInv'
      BY <1>1, <2>1 DEF BlockInv, ValidKey, ValidKeyAt
    <2>4. ReqInv'
      <3>1. \A x \in Requests : Upper(x)' = Upper(x)
        BY <1>1, <2>1 DEF Upper
      <3> QED
        BY <1>1, <1>2, <2>1, <3>1 DEF ReqInv
    <2>5. StepInv'
      <3>1. \A x \in Requests : Upper(x)' = Upper(x)
        BY <1>1, <2>1 DEF Upper
      <3> QED
        BY <1>1, <2>1, <3>1 DEF StepInv, Running
    <2>6. ContentInv'
      <3>1. \A x \in Requests : DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
        BY <1>1, <2>1 DEF DevN, DevRec, LastRan, Ran
      <3> QED
        BY <1>1, <2>1, <3>1 DEF ContentInv, Running
    <2>7. RetainedInv'
      BY <1>1, <2>1 DEF RetainedInv, Running, Reads
    <2>8. PrivUnique'
      BY <1>1, <2>1 DEF PrivUnique, Holds
    <2>9. Bounded'
      <3>1. \A g0 \in Groups : {b \in Blocks : bstate'[b] # "free" /\ bgrp'[b] = g0}
              = {b \in Blocks : bstate[b] # "free" /\ bgrp[b] = g0}
        BY <2>1
      <3> QED
        BY <3>1 DEF Bounded, Used
    <2>10. FcnInv'
      BY ONLY <1>0f, <1>1, <2>1 DEF FcnInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10 DEF IndInv
  <1>3. CASE phase[r] = "running"
    <2> DEFINE H == Held(r)
               N == {b \in H : bstate[b] = "private" \/ ~Found(g2, bkey[b])}
               S == {b \in H : bstate[b] = "private"}
    <2>1. /\ Room(g2, Cardinality(N))
          /\ UNCHANGED <<phase, n>>
      <3>1. "MoveAppended" \notin Hazards
        BY ONLY Assumptions DEF Design
      <3> QED
        BY <1>3, <3>1 DEF Move
    <2>2. PICK f \in [N -> FreeBlocks] :
            /\ Injective(f)
            /\ LET to(b) == IF b = None THEN None
                            ELSE IF b \in N THEN f[b] ELSE TheBlock(g2, bkey[b])
                   isNew(b) == \E x \in N : f[x] = b
                   src(b) == CHOOSE x \in N : f[x] = b
               IN
               /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> to(tab[r][c][k])]]]
               /\ live' = [live EXCEPT ![r] = [c \in Contexts |-> to(live[r][c])]]
               /\ bstate' = [b \in Blocks |-> IF isNew(b) THEN bstate[src(b)]
                                ELSE IF b \in S THEN "free" ELSE bstate[b]]
               /\ bkey' = [b \in Blocks |-> IF isNew(b) THEN bkey[src(b)]
                              ELSE IF b \in S THEN Nothing ELSE bkey[b]]
               /\ bval' = [b \in Blocks |-> IF isNew(b) THEN bval[src(b)]
                              ELSE IF b \in S THEN Blank ELSE bval[b]]
               /\ bgrp' = [b \in Blocks |-> IF isNew(b) THEN g2
                              ELSE IF b \in S THEN None ELSE bgrp[b]]
      <3>1. "MoveAppended" \notin Hazards
        BY ONLY Assumptions DEF Design
      <3> QED
        BY <1>3, <3>1, Zenon DEF Move
    <2> DEFINE to(b) == IF b = None THEN None
                        ELSE IF b \in N THEN f[b] ELSE TheBlock(g2, bkey[b])
               isNew(b) == \E x \in N : f[x] = b
               src(b) == CHOOSE x \in N : f[x] = b
    (* Properties of H, N, S, f, and to. *)
    <2>3. /\ H \subseteq Blocks
          /\ \A b \in H : bstate[b] # "free" /\ bgrp[b] = grp[r] /\ Holds(r, b)
          /\ \A b \in S : bstate[b] = "private" /\ Holds(r, b) /\ \A x \in Requests : x # r => ~Holds(x, b)
          /\ \A b \in Blocks : isNew(b) => bstate[b] = "free" /\ b \notin S /\ \A x \in Requests : ~Holds(x, b)
          /\ \A y \in N :
                /\ f[y] \in Blocks /\ f[y] # None /\ bstate[f[y]] = "free" /\ src(f[y]) = y
                /\ bstate'[f[y]] = bstate[y] /\ bkey'[f[y]] = bkey[y]
                /\ bval'[f[y]] = bval[y] /\ bgrp'[f[y]] = g2
      <3>1. H \subseteq Blocks
        <4> SUFFICES ASSUME NEW b \in H PROVE b \in Blocks
          OBVIOUS
        <4>1. b # None /\ Holds(r, b)
          BY HeldDef
        <4>2. (\E c \in Contexts, k \in Indices : tab[r][c][k] = b) \/ (\E c \in Contexts : live[r][c] = b)
          BY <4>1 DEF Holds
        <4>3. CASE \E c \in Contexts, k \in Indices : tab[r][c][k] = b
          <5>1. PICK c \in Contexts, k \in Indices : tab[r][c][k] = b
            BY <4>3
          <5> QED
            BY <4>1, <5>1 DEF TypeInv
        <4>4. CASE \E c \in Contexts : live[r][c] = b
          <5>1. PICK c \in Contexts : live[r][c] = b
            BY <4>4
          <5> QED
            BY <4>1, <5>1 DEF TypeInv
        <4> QED
          BY <4>2, <4>3, <4>4
      <3>2. \A b \in H : bstate[b] # "free" /\ bgrp[b] = grp[r] /\ Holds(r, b)
        <4> SUFFICES ASSUME NEW b \in H PROVE bstate[b] # "free" /\ bgrp[b] = grp[r] /\ Holds(r, b)
          OBVIOUS
        <4>1. b \in Blocks /\ Holds(r, b)
          BY <3>1, HoldsInHeld
        <4>2. \A c \in Contexts : c \in Appended \/ c \in Overwritten
          BY AppendedDisjointOverwritten
        <4> QED
          BY <1>3, <4>1, <4>2 DEF Holds, ReqInv
      <3>3. \A b \in S : bstate[b] = "private" /\ Holds(r, b) /\ \A x \in Requests : x # r => ~Holds(x, b)
        BY <3>1, <3>2 DEF PrivUnique
      <3>4. \A b \in Blocks : bstate[b] = "free" => \A x \in Requests : ~Holds(x, b)
        <4> SUFFICES ASSUME NEW b \in Blocks, bstate[b] = "free", NEW x \in Requests, Holds(x, b)
                     PROVE  FALSE
          OBVIOUS
        <4>1. phase[x] = "running"
          BY DEF Holds, ReqInv, Empty, NoLive
        <4>2. \A c \in Contexts : c \in Appended \/ c \in Overwritten
          BY AppendedDisjointOverwritten
        <4> QED
          BY <4>1, <4>2 DEF Holds, ReqInv
      <3>5. \A b \in Blocks : isNew(b) => bstate[b] = "free" /\ b \notin S /\ \A x \in Requests : ~Holds(x, b)
        BY <2>2, <3>3, <3>4 DEF FreeBlocks
      <3>6. \A y \in N :
              /\ f[y] \in Blocks /\ f[y] # None /\ bstate[f[y]] = "free" /\ src(f[y]) = y
              /\ bstate'[f[y]] = bstate[y] /\ bkey'[f[y]] = bkey[y]
              /\ bval'[f[y]] = bval[y] /\ bgrp'[f[y]] = g2
        <4> SUFFICES ASSUME NEW y \in N
                     PROVE  /\ f[y] \in Blocks /\ f[y] # None /\ bstate[f[y]] = "free" /\ src(f[y]) = y
                            /\ bstate'[f[y]] = bstate[y] /\ bkey'[f[y]] = bkey[y]
                            /\ bval'[f[y]] = bval[y] /\ bgrp'[f[y]] = g2
          OBVIOUS
        <4>1. f[y] \in FreeBlocks /\ f[y] \in Blocks /\ bstate[f[y]] = "free"
          BY <2>2 DEF FreeBlocks
        <4>2. \A y2 \in N : f[y2] = f[y] => y2 = y
          BY <2>2 DEF Injective
        <4>3. src(f[y]) = y /\ isNew(f[y])
          BY <4>2
        <4>4. bstate'[f[y]] = bstate[src(f[y])] /\ bkey'[f[y]] = bkey[src(f[y])]
              /\ bval'[f[y]] = bval[src(f[y])] /\ bgrp'[f[y]] = g2
          BY <2>2, <4>1, <4>3
        <4> QED
          BY <4>1, <4>3, <4>4
      <3> QED
        BY <3>1, <3>2, <3>3, <3>5, <3>6
    (* Properties of to(b) for any block b \in H. *)
    <2>4. \A b \in H :
            /\ to(b) \in Blocks /\ to(b) # None
            /\ bstate'[to(b)] = bstate[b]
            /\ bkey'[to(b)] = bkey[b]
            /\ bval'[to(b)] = bval[b]
            /\ bgrp'[to(b)] = g2
            /\ (bstate[b] = "private" => b \in N /\ to(b) = f[b])
      <3> SUFFICES ASSUME NEW b \in H
                   PROVE  /\ to(b) \in Blocks /\ to(b) # None
                          /\ bstate'[to(b)] = bstate[b]
                          /\ bkey'[to(b)] = bkey[b]
                          /\ bval'[to(b)] = bval[b]
                          /\ bgrp'[to(b)] = g2
                          /\ (bstate[b] = "private" => b \in N /\ to(b) = f[b])
        OBVIOUS
      <3>1. b # None /\ b \in Blocks
        BY <2>3
      <3>2. CASE b \in N
        BY <3>1, <3>2, <2>3
      <3>3. CASE b \notin N
        <4>1. bstate[b] = "shared" /\ Found(g2, bkey[b])
          BY <3>1, <2>3, <3>3
        <4> DEFINE tb == TheBlock(g2, bkey[b])
        <4>2. to(b) = tb /\ tb \in Blocks /\ bstate[tb] = "shared" /\ bgrp[tb] = g2
              /\ bkey[tb] = bkey[b] /\ bval[tb] = KeyContent(bkey[b])
          BY <3>1, <3>3, <4>1, TheBlockProps
        <4>3. bval[b] = KeyContent(bkey[b])
          BY <3>1, <4>1 DEF BlockInv
        <4>4. ~isNew(tb) /\ tb \notin S
          BY <4>2, <2>3
        <4> QED
          BY <2>2, <4>1, <4>2, <4>3, <4>4
      <3> QED
        BY <3>2, <3>3
    (* Untouched blocks: not isNew and not in S. *)
    <2>5. \A b \in Blocks : (~isNew(b) /\ b \notin S) =>
            bstate'[b] = bstate[b] /\ bkey'[b] = bkey[b] /\ bval'[b] = bval[b] /\ bgrp'[b] = bgrp[b]
      BY <2>2
    <2>6. TypeInv'
      <3>1. \A c \in Contexts, k \in Indices : to(tab[r][c][k]) \in Blocks \cup {None}
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices
                     PROVE  to(tab[r][c][k]) \in Blocks \cup {None}
          OBVIOUS
        <4>1. CASE tab[r][c][k] = None
          BY <4>1
        <4>2. CASE tab[r][c][k] # None
          <5>1. tab[r][c][k] \in H
            BY <4>2, HeldDef DEF Holds
          <5> QED
            BY <5>1, <2>4
        <4> QED
          BY <4>1, <4>2
      <3>2. \A c \in Contexts : to(live[r][c]) \in Blocks \cup {None}
        <4> SUFFICES ASSUME NEW c \in Contexts PROVE to(live[r][c]) \in Blocks \cup {None}
          OBVIOUS
        <4>1. CASE live[r][c] = None
          BY <4>1
        <4>2. CASE live[r][c] # None
          <5>1. live[r][c] \in H
            BY <4>2, HeldDef DEF Holds
          <5> QED
            BY <5>1, <2>4
        <4> QED
          BY <4>1, <4>2
      <3>3. \A b \in Blocks : DOMAIN bval'[b] = Slots
        BY <2>2, <2>3 DEF Blank
      <3>4. /\ tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
            /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
            /\ grp' \in [Requests -> Groups]
            /\ moves' \in 0 .. MaxMoves
            /\ bstate' \in [Blocks -> {"free", "private", "shared"}]
            /\ bgrp' \in [Blocks -> Groups \cup {None}]
            /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
        <4>1. moves' \in 0 .. MaxMoves /\ grp' \in [Requests -> Groups]
          <5>1. grp' \in [Requests -> Groups]
            BY <1>1 DEF TypeInv
          <5>2. moves' \in 0 .. MaxMoves
            BY ONLY <1>0, <1>1, Assumptions DEF TypeInv, Sizes
          <5> QED
            BY ONLY <5>1, <5>2
        <4>2. \A b \in Blocks : isNew(b) => src(b) \in Blocks
          <5> SUFFICES ASSUME NEW b \in Blocks, isNew(b) PROVE src(b) \in Blocks
            OBVIOUS
          <5>1. PICK y \in N : f[y] = b
            OBVIOUS
          <5> QED
            BY <5>1, <2>3
        <4>3. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
              /\ live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
          BY <2>2, <3>1, <3>2
        <4>4. bstate' \in [Blocks -> {"free", "private", "shared"}]
              /\ bgrp' \in [Blocks -> Groups \cup {None}]
              /\ DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
          <5>1. bstate' \in [Blocks -> {"free", "private", "shared"}]
            BY <2>2, <4>2 DEF TypeInv
          <5>2. bgrp' \in [Blocks -> Groups \cup {None}]
            BY <2>2 DEF TypeInv
          <5>3. DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
            BY <2>2
          <5> QED
            BY ONLY <5>1, <5>2, <5>3
        <4> QED
          BY ONLY <4>1, <4>3, <4>4
      <3> QED
        BY <1>1, <2>1, <3>3, <3>4 DEF TypeInv
    <2>7. BlockInv'
      <3> SUFFICES ASSUME NEW b \in Blocks
                   PROVE  /\ bstate'[b] = "free" => bgrp'[b] = None /\ bkey'[b] = Nothing /\ bval'[b] = Blank
                          /\ bstate'[b] # "free" => bgrp'[b] \in Groups
                          /\ bstate'[b] = "private" => bkey'[b] = Nothing
                          /\ bstate'[b] = "shared" => ValidKey(bkey[b])' /\ bval'[b] = KeyContent(bkey'[b])
        BY DEF BlockInv
      <3>1. CASE isNew(b)
        <4>1. PICK y \in N : f[y] = b
          BY <3>1
        <4>2. y \in Blocks /\ bstate[y] # "free"
          BY <2>3
        <4> QED
          BY <1>1, <4>1, <4>2, <2>3 DEF BlockInv, ValidKey, ValidKeyAt
      <3>2. CASE ~isNew(b) /\ b \in S
        BY <3>2, <2>2
      <3>3. CASE ~isNew(b) /\ b \notin S
        BY <3>3, <1>1, <2>5 DEF BlockInv, ValidKey, ValidKeyAt
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>8. ReqInv'
      <3> SUFFICES ASSUME NEW x \in Requests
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
      <3>0. \A y \in Requests : Upper(y)' = Upper(y)
        BY <1>1, <2>1 DEF Upper
      <3>1. CASE x = r
        <4>1. \A c \in Contexts, k \in Indices : tab'[r][c][k] # None <=> tab[r][c][k] # None
          <5> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices
                       PROVE  tab'[r][c][k] # None <=> tab[r][c][k] # None
            OBVIOUS
          <5>1. tab'[r][c][k] = to(tab[r][c][k])
            BY <2>2
          <5>2. CASE tab[r][c][k] = None
            BY <5>1, <5>2
          <5>3. CASE tab[r][c][k] # None
            <6>1. tab[r][c][k] \in H
              BY <5>3, HeldDef DEF Holds
            <6> QED
              BY <5>1, <6>1, <2>4
          <5> QED
            BY <5>2, <5>3
        <4>2. \A c \in Contexts, k \in Indices : tab[r][c][k] # None =>
                bstate'[tab'[r][c][k]] = bstate[tab[r][c][k]] /\ bgrp'[tab'[r][c][k]] = g2
          <5> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, tab[r][c][k] # None
                       PROVE  bstate'[tab'[r][c][k]] = bstate[tab[r][c][k]] /\ bgrp'[tab'[r][c][k]] = g2
            OBVIOUS
          <5>1. tab[r][c][k] \in H /\ tab'[r][c][k] = to(tab[r][c][k])
            BY <2>2, HeldDef DEF Holds
          <5> QED
            BY <5>1, <2>4
        <4>3. \A c \in Overwritten : live'[r][c] \in Blocks
                /\ bstate'[live'[r][c]] = "private" /\ bgrp'[live'[r][c]] = g2
          <5> SUFFICES ASSUME NEW c \in Overwritten
                       PROVE  live'[r][c] \in Blocks /\ bstate'[live'[r][c]] = "private" /\ bgrp'[live'[r][c]] = g2
            OBVIOUS
          <5>1. live[r][c] \in Blocks /\ live[r][c] # None /\ live[r][c] \in H /\ bstate[live[r][c]] = "private"
            BY <1>3, HeldDef DEF ReqInv, Holds, Overwritten
          <5> QED
            BY <2>2, <2>4, <5>1 DEF Overwritten
        <4>4. \A c \in Appended : live'[r][c] = None
          BY <1>3, <2>2 DEF ReqInv, Appended
        <4> QED
          BY <3>0, <3>1, <1>1, <1>3, <2>1, <4>1, <4>2, <4>3, <4>4 DEF ReqInv, Appended, Overwritten
      <3>2. CASE x # r
        <4>1. \A b \in Blocks : Holds(x, b) => ~isNew(b) /\ b \notin S
          BY <3>2, <2>3
        <4>2. phase'[x] = phase[x] /\ n'[x] = n[x] /\ tab'[x] = tab[x] /\ live'[x] = live[x]
              /\ steps'[x] = steps[x] /\ grp'[x] = grp[x] /\ rec'[x] = rec[x]
          BY <3>2, <1>1, <2>1, <2>2
        <4>3. \A c \in Contexts, k \in Indices : tab[x][c][k] # None =>
                tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = bstate[tab[x][c][k]]
                /\ bgrp'[tab[x][c][k]] = bgrp[tab[x][c][k]]
          <5> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, tab[x][c][k] # None
                       PROVE  tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = bstate[tab[x][c][k]]
                              /\ bgrp'[tab[x][c][k]] = bgrp[tab[x][c][k]]
            OBVIOUS
          <5>1. tab[x][c][k] \in Blocks /\ Holds(x, tab[x][c][k])
            BY DEF Holds
          <5> QED
            BY <5>1, <4>1, <2>5
        <4>4. \A c \in Overwritten : live[x][c] \in Blocks =>
                bstate'[live[x][c]] = bstate[live[x][c]] /\ bgrp'[live[x][c]] = bgrp[live[x][c]]
          <5> SUFFICES ASSUME NEW c \in Overwritten, live[x][c] \in Blocks
                       PROVE  bstate'[live[x][c]] = bstate[live[x][c]] /\ bgrp'[live[x][c]] = bgrp[live[x][c]]
            OBVIOUS
          <5>1. Holds(x, live[x][c])
            BY DEF Holds, Overwritten
          <5> QED
            BY <5>1, <4>1, <2>5
        <4> QED
          BY <3>0, <4>2, <4>3, <4>4 DEF ReqInv, Appended, Overwritten
      <3> QED
        BY <3>1, <3>2
    <2>9. RetainedInv'
      <3> SUFFICES ASSUME NEW x \in Running', NEW c \in Appended, NEW i \in 1 .. n'[x], Reads(x, c, i)'
                   PROVE  tab'[x][c][BlockOf(i)] # None
        BY DEF RetainedInv
      <3>1. x \in Running /\ x \in Requests /\ n[x] \in 0 .. MaxLen /\ n'[x] = n[x] /\ Reads(x, c, i)
        <4>1. x \in Requests /\ phase'[x] = "running"
          BY DEF Running
        <4>2. x \in Running /\ n[x] \in 0 .. MaxLen /\ n'[x] = n[x]
          BY <2>1, <4>1 DEF Running, TypeInv
        <4> QED
          BY <2>1, <4>1, <4>2 DEF Reads
      <3>1a. i \in Nat /\ i >= 1 /\ i <= MaxLen
        BY ONLY <3>1, Assumptions DEF Sizes
      <3>2. BlockOf(i) \in Indices /\ tab[x][c][BlockOf(i)] # None
        BY <3>1, <3>1a, BlockSlotProps DEF RetainedInv
      <3>3. CASE x = r
        <4>1. tab[r][c][BlockOf(i)] \in H /\ tab'[r][c][BlockOf(i)] = to(tab[r][c][BlockOf(i)])
          BY <3>2, <3>3, <2>2, HeldDef DEF Holds, Appended
        <4> QED
          BY <3>3, <4>1, <2>4
      <3>4. CASE x # r
        <4>1. tab'[x] = tab[x]
          BY <3>1, <3>4, <2>2
        <4> QED
          BY <3>2, <4>1
      <3> QED
        BY <3>3, <3>4
    <2>10. StepInv'
      <3> SUFFICES ASSUME NEW x \in Running'
                   PROVE  /\ \A c \in Appended, k \in StepIndices(n'[x], Upper(x)') :
                                tab'[x][c][k] # None /\ bstate'[tab'[x][c][k]] = "private"
                          /\ \A i, j \in 1 .. Len(steps'[x]) :
                                (j < i /\ steps'[x][i].fwd) => steps'[x][j].fwd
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
      <3>1. CASE x = r
        <4>1. steps'[r] = <<>> /\ Len(steps'[r]) = 0 /\ Upper(r)' = n'[r]
          BY <1>1, <2>1, EmptySeq, SumBoundsEmpty DEF Upper
        <4>2. \A c \in Appended, k \in StepIndices(n'[r], Upper(r)') :
                tab'[r][c][k] # None /\ bstate'[tab'[r][c][k]] = "private"
          BY <2>6, <2>8, <2>9, <3>1, <4>1, PartialBlockReservedPrime
        <4> QED
          BY <3>1, <4>1, <4>2
      <3>2. CASE x # r
        <4>1. x \in Running /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x]
              /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
          BY <1>1, <2>1, <2>2, <3>2 DEF Running, Upper
        <4>2. \A c \in Appended, k \in StepIndices(n[x], Upper(x)) :
                tab[x][c][k] # None /\ bstate'[tab[x][c][k]] = "private"
          <5> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(n[x], Upper(x))
                       PROVE  tab[x][c][k] # None /\ bstate'[tab[x][c][k]] = "private"
            OBVIOUS
          <5>1a. tab[x][c][k] # None /\ bstate[tab[x][c][k]] = "private"
            BY <4>1 DEF StepInv
          <5>1. tab[x][c][k] # None /\ tab[x][c][k] \in Blocks /\ Holds(x, tab[x][c][k])
                /\ bstate[tab[x][c][k]] = "private"
            BY <4>1, <5>1a DEF StepIndices, Holds, Appended, Running, TypeInv
          <5> QED
            BY <3>2, <4>1, <5>1, <2>3, <2>5 DEF Running
        <4> QED
          BY <4>1, <4>2 DEF StepInv
      <3> QED
        BY <3>1, <3>2
    <2>11. ContentInv'
      <3> SUFFICES ASSUME NEW x \in Running'
                   PROVE  /\ \A c \in Appended, i \in 1 .. DevN(x)' :
                                tab'[x][c][BlockOf(i)] # None =>
                                    bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, DevRec(x)', i)
                          /\ \A c \in Overwritten :
                                bval'[live'[x][c]][1] = StateAt(ver', c, DevRec(x)', DevN(x)')
        BY DEF ContentInv
      <3>0. \A y \in Requests : DevN(y)' = DevN(y) /\ DevRec(y)' = DevRec(y)
        BY <1>1, <2>1 DEF DevN, DevRec, LastRan, Ran
      <3>1. CASE x = r
        <4>0. DevN(r) = n[r] /\ DevRec(r) = rec[r]
          BY <1>1, <1>3, RanPrefix DEF Running
        <4>1. \A c \in Appended, i \in 1 .. n[r] :
                tab'[r][c][BlockOf(i)] # None =>
                  tab[r][c][BlockOf(i)] # None /\ bval'[tab'[r][c][BlockOf(i)]] = bval[tab[r][c][BlockOf(i)]]
          <5> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[r], tab'[r][c][BlockOf(i)] # None
                       PROVE  tab[r][c][BlockOf(i)] # None /\ bval'[tab'[r][c][BlockOf(i)]] = bval[tab[r][c][BlockOf(i)]]
            OBVIOUS
          <5>1. BlockOf(i) \in Indices
            BY <1>3, BlockSlotProps
          <5>2. tab'[r][c][BlockOf(i)] = to(tab[r][c][BlockOf(i)])
            BY <2>2, <5>1 DEF Appended
          <5>3. tab[r][c][BlockOf(i)] # None /\ tab[r][c][BlockOf(i)] \in H
            BY <5>1, <5>2, HeldDef DEF Holds, Appended
          <5> QED
            BY <5>2, <5>3, <2>4
        <4>2. \A c \in Overwritten : bval'[live'[r][c]] = bval[live[r][c]]
          <5> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live'[r][c]] = bval[live[r][c]]
            OBVIOUS
          <5>1. live[r][c] \in H /\ live'[r][c] = to(live[r][c])
            BY <1>3, <2>2, HeldDef DEF ReqInv, Holds, Overwritten
          <5> QED
            BY <5>1, <2>4
        <4> QED
          BY <3>0, <3>1, <1>1, <1>3, <2>1, <4>0, <4>1, <4>2 DEF ContentInv, Running
      <3>2. CASE x # r
        <4>1. x \in Running /\ x \in Requests /\ DevN(x) \in 0 .. MaxLen /\ tab'[x] = tab[x] /\ live'[x] = live[x]
          <5>1. x \in Requests /\ phase'[x] = "running"
            BY DEF Running
          <5>2. x \in Running /\ DevN(x) \in 0 .. MaxLen
            BY <2>1, <5>1, RanStepBounds DEF Running
          <5>3. tab'[x] = tab[x] /\ live'[x] = live[x]
            BY <3>2, <2>2, <5>1
          <5> QED
            BY ONLY <5>1, <5>2, <5>3
        <4>2. \A b \in Blocks : Holds(x, b) => bval'[b] = bval[b]
          <5> SUFFICES ASSUME NEW b \in Blocks, Holds(x, b) PROVE bval'[b] = bval[b]
            OBVIOUS
          <5>1. ~isNew(b) /\ b \notin S
            BY <3>2, <4>1, <2>3
          <5> QED
            BY <5>1, <2>5
        <4>3. \A c \in Appended, i \in 1 .. DevN(x) :
                tab[x][c][BlockOf(i)] # None => bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
          <5> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(x), tab[x][c][BlockOf(i)] # None
                       PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
            OBVIOUS
          <5>0. i \in Nat /\ i >= 1 /\ i <= MaxLen
            BY ONLY <4>1, Assumptions DEF Sizes
          <5>1. BlockOf(i) \in Indices
            BY ONLY <5>0, BlockSlotProps
          <5>2. tab[x][c][BlockOf(i)] \in Blocks /\ Holds(x, tab[x][c][BlockOf(i)])
            BY <4>1, <5>1 DEF Holds, Appended
          <5> QED
            BY <4>2, <5>2
        <4>4. \A c \in Overwritten : bval'[live[x][c]] = bval[live[x][c]]
          <5> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live[x][c]] = bval[live[x][c]]
            OBVIOUS
          <5>1. live[x][c] \in Blocks /\ Holds(x, live[x][c])
            BY <4>1 DEF ReqInv, Running, Holds, Overwritten
          <5> QED
            BY <4>2, <5>1
        <4> QED
          BY <3>0, <3>2, <1>1, <2>1, <4>1, <4>3, <4>4 DEF ContentInv
      <3> QED
        BY <3>1, <3>2
    <2>12. PrivUnique'
      <3>1. \A x \in Requests : x # r => \A b \in Blocks : Holds(x, b)' <=> Holds(x, b)
        <4> SUFFICES ASSUME NEW x \in Requests, x # r, NEW b \in Blocks
                     PROVE  Holds(x, b)' <=> Holds(x, b)
          OBVIOUS
        <4>1. tab'[x] = tab[x] /\ live'[x] = live[x]
          BY <2>2
        <4> QED
          BY <4>1 DEF Holds
      <3>2. \A b \in Blocks : (bstate'[b] = "private" /\ Holds(r, b)') => isNew(b)
        <4> SUFFICES ASSUME NEW b \in Blocks, bstate'[b] = "private", Holds(r, b)'
                     PROVE  isNew(b)
          OBVIOUS
        <4>1. CASE \E c \in Contexts, k \in Indices : tab'[r][c][k] = b
          <5>1. PICK c \in Contexts, k \in Indices : to(tab[r][c][k]) = b
            BY <4>1, <2>2
          <5>2. tab[r][c][k] # None /\ tab[r][c][k] \in H
            BY <5>1, HeldDef DEF Holds
          <5>3. bstate[tab[r][c][k]] = "private"
            BY <5>1, <5>2, <2>4
          <5>4. tab[r][c][k] \in N /\ b = f[tab[r][c][k]]
            BY <5>1, <5>2, <5>3, <2>4
          <5> QED
            BY <5>4
        <4>2. CASE \E c \in Contexts : live'[r][c] = b
          <5>1. PICK c \in Contexts : to(live[r][c]) = b
            BY <4>2, <2>2
          <5>2. live[r][c] # None /\ live[r][c] \in H
            BY <5>1, HeldDef DEF Holds
          <5>3. bstate[live[r][c]] = "private"
            BY <5>1, <5>2, <2>4
          <5>4. live[r][c] \in N /\ b = f[live[r][c]]
            BY <5>1, <5>2, <5>3, <2>4
          <5> QED
            BY <5>4
        <4> QED
          BY <4>1, <4>2 DEF Holds
      <3>3. \A b \in Blocks : bstate'[b] = "private" =>
              \A r1, r2 \in Requests : Holds(r1, b)' /\ Holds(r2, b)' => r1 = r2
        <4> SUFFICES ASSUME NEW b \in Blocks, bstate'[b] = "private",
                            NEW r1 \in Requests, NEW r2 \in Requests,
                            Holds(r1, b)', Holds(r2, b)'
                     PROVE  r1 = r2
          OBVIOUS
        <4>1. CASE isNew(b)
          <5>1. \A x \in Requests : x # r => ~Holds(x, b)'
            BY <4>1, <2>3, <3>1
          <5> QED
            BY <5>1
        <4>2. CASE ~isNew(b)
          <5>1. b \notin S /\ bstate[b] = "private"
            BY <4>2, <2>2
          <5>2. r1 # r /\ r2 # r
            BY <4>2, <3>2
          <5> QED
            BY <3>1, <5>1, <5>2 DEF PrivUnique
        <4> QED
          BY <4>1, <4>2
      <3>4. \A x \in Requests :
              /\ \A c1, c2 \in Appended, k1, k2 \in Indices :
                    tab'[x][c1][k1] # None /\ tab'[x][c1][k1] = tab'[x][c2][k2]
                        /\ bstate'[tab'[x][c1][k1]] = "private"
                        => c1 = c2 /\ k1 = k2
              /\ \A c1, c2 \in Overwritten :
                    live'[x][c1] # None /\ live'[x][c1] = live'[x][c2] => c1 = c2
              /\ \A c1 \in Overwritten, c2 \in Contexts, k0 \in Indices :
                    live'[x][c1] # None => live'[x][c1] # tab'[x][c2][k0]
        <4> SUFFICES ASSUME NEW x \in Requests
                     PROVE  /\ \A c1, c2 \in Appended, k1, k2 \in Indices :
                                  tab'[x][c1][k1] # None /\ tab'[x][c1][k1] = tab'[x][c2][k2]
                                      /\ bstate'[tab'[x][c1][k1]] = "private"
                                      => c1 = c2 /\ k1 = k2
                            /\ \A c1, c2 \in Overwritten :
                                  live'[x][c1] # None /\ live'[x][c1] = live'[x][c2] => c1 = c2
                            /\ \A c1 \in Overwritten, c2 \in Contexts, k0 \in Indices :
                                  live'[x][c1] # None => live'[x][c1] # tab'[x][c2][k0]
          OBVIOUS
        <4>1. CASE x = r
          <5>1. \A b1, b2 \in H : bstate[b1] = "private" /\ to(b1) = to(b2) => b1 = b2
            <6> SUFFICES ASSUME NEW b1 \in H, NEW b2 \in H, bstate[b1] = "private", to(b1) = to(b2)
                         PROVE  b1 = b2
              OBVIOUS
            <6>1. bstate'[to(b1)] = "private" /\ bstate[b2] = "private"
              BY <2>4
            <6>2. b1 \in N /\ b2 \in N /\ f[b1] = f[b2]
              BY <6>1, <2>4
            <6> QED
              BY <6>2, <2>2 DEF Injective
          <5>2. \A c1, c2 \in Appended, k1, k2 \in Indices :
                  tab'[r][c1][k1] # None /\ tab'[r][c1][k1] = tab'[r][c2][k2]
                      /\ bstate'[tab'[r][c1][k1]] = "private"
                      => c1 = c2 /\ k1 = k2
            <6> SUFFICES ASSUME NEW c1 \in Appended, NEW c2 \in Appended,
                                NEW k1 \in Indices, NEW k2 \in Indices,
                                tab'[r][c1][k1] # None, tab'[r][c1][k1] = tab'[r][c2][k2],
                                bstate'[tab'[r][c1][k1]] = "private"
                         PROVE  c1 = c2 /\ k1 = k2
              OBVIOUS
            <6>1. tab[r][c1][k1] # None /\ tab[r][c2][k2] # None
                  /\ tab[r][c1][k1] \in H /\ tab[r][c2][k2] \in H
              BY <2>2, HeldDef DEF Holds, Appended
            <6>2. bstate[tab[r][c1][k1]] = "private" /\ to(tab[r][c1][k1]) = to(tab[r][c2][k2])
              BY <2>2, <2>4, <6>1 DEF Appended
            <6>3. tab[r][c1][k1] = tab[r][c2][k2]
              BY <5>1, <6>1, <6>2
            <6> QED
              BY <6>1, <6>2, <6>3 DEF PrivUnique
          <5>3. \A c1, c2 \in Overwritten :
                  live'[r][c1] # None /\ live'[r][c1] = live'[r][c2] => c1 = c2
            <6> SUFFICES ASSUME NEW c1 \in Overwritten, NEW c2 \in Overwritten,
                                live'[r][c1] # None, live'[r][c1] = live'[r][c2]
                         PROVE  c1 = c2
              OBVIOUS
            <6>1. live[r][c1] \in H /\ live[r][c2] \in H /\ bstate[live[r][c1]] = "private"
              BY <1>3, HeldDef DEF ReqInv, Holds, Overwritten
            <6>2. live[r][c1] = live[r][c2]
              <7>1. to(live[r][c1]) = to(live[r][c2])
                BY <2>2 DEF Overwritten
              <7> QED
                BY ONLY <5>1, <6>1, <7>1
            <6> QED
              BY <1>3, <6>1, <6>2 DEF ReqInv, PrivUnique
          <5>4. \A c1 \in Overwritten, c2 \in Contexts, k0 \in Indices :
                  live'[r][c1] # None => live'[r][c1] # tab'[r][c2][k0]
            <6> SUFFICES ASSUME NEW c1 \in Overwritten, NEW c2 \in Contexts, NEW k0 \in Indices,
                                live'[r][c1] # None, live'[r][c1] = tab'[r][c2][k0]
                         PROVE  FALSE
              OBVIOUS
            <6>1. live[r][c1] \in H /\ bstate[live[r][c1]] = "private" /\ live[r][c1] # None
              BY <1>3, HeldDef DEF ReqInv, Holds, Overwritten
            <6>2. tab[r][c2][k0] # None /\ tab[r][c2][k0] \in H
              BY <2>2, HeldDef DEF Holds
            <6>3. live[r][c1] = tab[r][c2][k0]
              <7>1. to(live[r][c1]) = to(tab[r][c2][k0])
                BY <2>2 DEF Overwritten
              <7> QED
                BY <5>1, <6>1, <6>2, <7>1
            <6> QED
              BY <6>1, <6>3 DEF PrivUnique
          <5> QED
            BY <4>1, <5>2, <5>3, <5>4
        <4>2. CASE x # r
          <5>1. tab'[x] = tab[x] /\ live'[x] = live[x]
            BY <4>2, <2>2
          <5>2. \A c1 \in Appended, k1 \in Indices :
                  tab[x][c1][k1] # None /\ bstate'[tab[x][c1][k1]] = "private"
                    => bstate[tab[x][c1][k1]] = "private"
            <6> SUFFICES ASSUME NEW c1 \in Appended, NEW k1 \in Indices,
                                tab[x][c1][k1] # None, bstate'[tab[x][c1][k1]] = "private"
                         PROVE  bstate[tab[x][c1][k1]] = "private"
              OBVIOUS
            <6>1. tab[x][c1][k1] \in Blocks /\ Holds(x, tab[x][c1][k1])
              BY DEF Holds, Appended
            <6> QED
              BY <4>2, <6>1, <2>3, <2>5
          <5> QED
            BY <4>2, <5>1, <5>2 DEF PrivUnique
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>3, <3>4 DEF PrivUnique
    <2>13. Bounded'
      <3> SUFFICES ASSUME NEW g0 \in Groups PROVE Used(g0)' <= Cap[g0]
        BY DEF Bounded
      <3> DEFINE U1 == {b \in Blocks : bstate[b] # "free" /\ bgrp[b] = g0}
                 U2 == {b \in Blocks : bstate'[b] # "free" /\ bgrp'[b] = g0}
      <3>0. /\ g0 \in Groups
            /\ IsFiniteSet(U1) /\ IsFiniteSet(U2)
            /\ Used(g0) \in Nat /\ Used(g0)' \in Nat /\ Cap[g0] \in Nat
        <4>1. IsFiniteSet(U1) /\ IsFiniteSet(U2)
          BY FS_Subset
        <4> QED
          BY <2>6, <4>1, FS_CardinalityType DEF Used, TypeInv
      <3>1. IsFiniteSet(N)
        BY <2>3, FS_Subset
      <3>2. CASE g0 = g2
        <4> DEFINE Im == {f[y] : y \in N}
        <4>1. U2 \subseteq U1 \cup Im
          BY <2>2, <3>2
        <4>2. f \in [N -> Blocks]
          <5>1. \A y \in N : f[y] \in Blocks
            BY <2>3
          <5> QED
            BY <2>2, <5>1
        <4>3a. IsFiniteSet(Im) /\ Cardinality(Im) <= Cardinality(N)
          BY ONLY <3>1, <4>2, CardImageBound
        <4>3b. IsFiniteSet(U1 \cup Im) /\ Cardinality(U1 \cup Im) <= Cardinality(U1) + Cardinality(Im)
          BY ONLY <3>0, <4>3a, CardUnionBound
        <4>3c. Cardinality(U2) <= Cardinality(U1 \cup Im)
          BY ONLY <4>1, <4>3b, FS_Subset
        <4>3d. Cardinality(U1) \in Nat /\ Cardinality(U2) \in Nat /\ Cardinality(Im) \in Nat
               /\ Cardinality(N) \in Nat /\ Cardinality(U1 \cup Im) \in Nat
          BY ONLY <3>0, <3>1, <4>3a, <4>3b, FS_CardinalityType
        <4>3e. Cardinality(U2) <= Cardinality(U1) + Cardinality(N)
          BY ONLY <4>3a, <4>3b, <4>3c, <4>3d
        <4>3. Used(g0)' <= Used(g2) + Cardinality(N)
          BY ONLY <3>2, <4>3e DEF Used
        <4>4. Used(g2) + Cardinality(N) <= Cap[g2]
          BY <2>1 DEF Room
        <4> QED
          BY ONLY <3>0, <3>2, <4>3, <4>3d, <4>4
      <3>3. CASE g0 # g2
        <4>1. U2 \subseteq U1
          BY <2>2, <3>3
        <4>2. Used(g0)' <= Used(g0)
          BY ONLY <3>0, <4>1, FS_Subset DEF Used
        <4>3. Used(g0) <= Cap[g0]
          BY ONLY <1>0, <3>0 DEF Bounded
        <4> QED
          BY ONLY <3>0, <4>2, <4>3
      <3> QED
        BY <3>2, <3>3
    <2>14. FcnInv'
      <3>1. \A b \in Blocks : isNew(b) => src(b) \in Blocks
        <4> SUFFICES ASSUME NEW b \in Blocks, isNew(b) PROVE src(b) \in Blocks
          OBVIOUS
        <4>1. PICK y \in N : f[y] = b
          OBVIOUS
        <4> QED
          BY <4>1, <2>3
      <3> QED
        BY ONLY <1>0f, <1>1, <2>2, <3>1 DEF FcnInv, Blank
    <2> QED
      BY <2>6, <2>7, <2>8, <2>9, <2>10, <2>11, <2>12, <2>13, <2>14 DEF IndInv
  <1> QED
    BY <1>1, <1>2, <1>3

=============================================================================
