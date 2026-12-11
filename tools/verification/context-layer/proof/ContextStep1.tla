----------------------------- MODULE ContextStep1 -----------------------------
(***************************************************************************)
(* Inductive steps of IndInv for Admit(r), Pick(r), Placed(r), and        *)
(* Forward(r).                                                             *)
(***************************************************************************)
EXTENDS ContextProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* Placed: the pool places the oldest reservation it was asked for.        *)

THEOREM StepPlaced ==
  ASSUME IndInv, NEW r \in Requests, Placed(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv /\ ReqInv /\ IsoInv /\ StepInv
    BY DEF IndInv
  <1>R. RInv(r)
    BY IndInvRInv
  <1> DEFINE l == Least(Placing(r))
             s == steps[r][l]
             s2 == [s EXCEPT !.placed = TRUE]
  <1>1. /\ phase[r] = "running" /\ Placing(r) # {}
        /\ steps' = [steps EXCEPT ![r][l].placed = TRUE]
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, shared, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF Placed
  <1>2. /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
        /\ l \in 1 .. Len(steps[r]) /\ s \in StepRec
    <2>1. steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
      BY <1>0, ReqTypes
    <2>2. Placing(r) \in SUBSET Nat /\ IsFiniteSet(Placing(r))
      <3>1. IsFiniteSet(1 .. Len(steps[r]))
        BY <2>1, FS_Interval
      <3> QED
        BY <2>1, <3>1, FS_Subset DEF Placing
    <2>3. l \in Placing(r)
      BY <1>1, <2>2, FiniteMinProp
    <2> QED
      BY <2>1, <2>3, ElementOfSeq DEF Placing
  <1>3. /\ steps'[r] = [steps[r] EXCEPT ![l] = s2]
        /\ \A x \in Requests \ {r} : steps'[x] = steps[x]
    BY <1>0, <1>1, <1>2 DEF TypeInv
  <1>4. /\ s2 \in StepRec
        /\ s2.bound = s.bound /\ s2.fwd = s.fwd /\ s2.base = s.base /\ s2.top = s.top
        /\ s2.inputs = s.inputs /\ s2.m = s.m /\ s2.out = s.out /\ s2.placed
    BY <1>2 DEF StepRec
  <1>5. /\ steps'[r] \in Seq(StepRec) /\ Len(steps'[r]) = Len(steps[r])
        /\ \A j \in 1 .. Len(steps[r]) :
              /\ steps'[r][j].bound = steps[r][j].bound /\ steps'[r][j].fwd = steps[r][j].fwd
              /\ steps'[r][j].base = steps[r][j].base /\ steps'[r][j].top = steps[r][j].top
              /\ steps'[r][j].inputs = steps[r][j].inputs /\ steps'[r][j].m = steps[r][j].m
              /\ steps'[r][j].out = steps[r][j].out
              /\ (steps[r][j].placed => steps'[r][j].placed)
    <2>1. steps'[r] \in Seq(StepRec) /\ Len(steps'[r]) = Len(steps[r])
      BY <1>2, <1>3, <1>4, ExceptSeq
    <2>2. \A j \in 1 .. Len(steps[r]) : steps'[r][j] = IF j = l THEN s2 ELSE steps[r][j]
      BY <1>2, <1>3
    <2> QED
      BY <1>4, <2>1, <2>2
  <1>6. /\ SumBounds(steps'[r]) = SumBounds(steps[r])
        /\ Upper(r)' = Upper(r)
        /\ \A c \in Contexts : UpperC(r, c)' = UpperC(r, c)
    <2>1. SumBounds(steps'[r]) = SumBounds(steps[r])
      BY <1>2, <1>5, SumBoundsExt
    <2>2. steps'[r] # <<>> <=> steps[r] # <<>>
      BY <1>2, <1>5, EmptySeq
    <2> QED
      BY <1>1, <2>1, <2>2 DEF Upper, UpperC
  <1>7. /\ Ran(r)' = Ran(r) /\ LastRan(r)' = LastRan(r)
        /\ DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
    <2>1. Ran(r)' = Ran(r)
      BY <1>5 DEF Ran
    <2>2. LastRan(r)' = LastRan(r)
      BY <2>1 DEF LastRan
    <2>3. LastRan(r) \in 0 .. Len(steps[r])
      BY <1>0, <1>1, RanPrefix DEF Running
    <2> QED
      BY <1>1, <1>5, <2>1, <2>2, <2>3 DEF DevN, DevRec
  <1>8. TypeInv'
    <2>1. steps' \in [Requests -> Seq(StepRec)] /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      BY <1>0, <1>1, <1>3, <1>5 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv
  <1>9. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>10. RInv(r)'
    <2>1. ReqI(r)'
      BY <1>R, <1>1, <1>6 DEF RInv, ReqI
    <2>2. IsoI(r)'
      BY <1>R, <1>1 DEF RInv, IsoI, SaltI, Found, Lookup
    <2>3. RunI(r)
      BY <1>R, <1>1 DEF RInv
    <2>4. StepI(r)'
      <3>1. \A i, j \in 1 .. Len(steps'[r]) : (j < i /\ steps'[r][i].fwd) => steps'[r][j].fwd
        BY <1>5, <2>3 DEF RunI, StepI
      <3>2. \A j \in 1 .. Len(steps'[r]) : steps'[r][j].fwd => steps'[r][j].placed
        BY <1>5, <2>3 DEF RunI, StepI
      <3>3. \A j \in 1 .. Len(steps'[r]) :
              steps'[r][j].fwd =>
                  LET t == steps'[r][j]
                      prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                      prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
                  IN
                  /\ t.base = prevN
                  /\ t.top = t.base + t.bound
                  /\ t.base < t.m /\ t.m <= t.top
                  /\ Len(t.inputs) = t.top
                  /\ Len(t.out) >= Len(prevRec)
                  /\ t.m < Len(t.out)
                  /\ Prefix(t.out, Len(prevRec)) = prevRec
                  /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
                  /\ \A p \in (Len(prevRec) + 1) .. Len(t.out) :
                         t.out[p] = NextToken(Prefix(t.out, p - 1))
        <4> SUFFICES ASSUME NEW j \in 1 .. Len(steps'[r]), steps'[r][j].fwd
                     PROVE  LET t == steps'[r][j]
                                prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                                prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
                            IN
                            /\ t.base = prevN
                            /\ t.top = t.base + t.bound
                            /\ t.base < t.m /\ t.m <= t.top
                            /\ Len(t.inputs) = t.top
                            /\ Len(t.out) >= Len(prevRec)
                            /\ t.m < Len(t.out)
                            /\ Prefix(t.out, Len(prevRec)) = prevRec
                            /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
                            /\ \A p \in (Len(prevRec) + 1) .. Len(t.out) :
                                   t.out[p] = NextToken(Prefix(t.out, p - 1))
          OBVIOUS
        <4>1. j \in 1 .. Len(steps[r]) /\ steps[r][j].fwd
          BY <1>5
        <4>2. j # 1 => j - 1 \in 1 .. Len(steps[r])
          BY <1>2, <4>1
        <4> QED
          BY <1>1, <1>5, <2>3, <4>1, <4>2 DEF RunI, StepI
      <3> QED
        BY <3>1, <3>2, <3>3 DEF StepI
    <2>5. ResI(r)' /\ OwnBI(r)' /\ RefI(r)'
      BY <1>1, <1>6, <2>3 DEF RunI, ResI, OwnBI, RefI, Appended
    <2>6. OwnI(r)' /\ LiveI(r)' /\ RetI(r)'
      BY <1>1, <1>7, <2>3 DEF RunI, OwnI, LiveI, RetI, Reads
    <2>7. FillI(r)' /\ WinI(r)'
      BY <1>1, <2>3 DEF RunI, FillI, WinI, Appended
    <2> QED
      BY <2>1, <2>2, <2>4, <2>5, <2>6, <2>7 DEF RInv, RunI
  <1>11. \A x \in Requests \ {r} : RInv(x)'
    BY <1>1, <1>3, OthersFrame
  <1> QED
    <2>1. \A x \in Requests : RInv(x)'
      BY <1>10, <1>11
    <2> QED
      BY <1>8, <1>9, <2>1, RInvIndInvPrime

-----------------------------------------------------------------------------
(* Admit: the request maps the shared blocks its prefix's keys name,       *)
(* copies each overwritten context's value from its snapshot, and past the *)
(* block boundary it starts at clones the deepest tail every context       *)
(* holds into a private block.                                             *)

AdD(r) == Start(r, grp[r])

AdEnds(r) == TailEnds(r, grp[r], AdD(r))

AdE(r) == IF AdEnds(r) = {} THEN AdD(r) ELSE Max(AdEnds(r))

AdK(r) == AdD(r) \div B + 1

AdMapped(r, c, k) ==
    IF Kind[c] = "append"
    THEN IF k * B <= AdD(r)
            /\ (Window[c] = 0 \/ k * B > AdE(r) - Window[c])
            /\ Found(grp[r], BlockKey(ver, c, Salt[r], rec[r], k))
         THEN Ref(BlockKey(ver, c, Salt[r], rec[r], k))
         ELSE IF AdE(r) > AdD(r) /\ k = AdK(r) THEN Own ELSE None
    ELSE IF AdD(r) > 0 /\ k * B = AdD(r)
         THEN Ref(SnapKey(ver, c, Salt[r], rec[r], AdD(r))) ELSE None

(* The clone: the tail of each context copied into the private block after *)
(* the boundary.                                                           *)
AdPval(r) ==
    [c \in Contexts |-> [k \in Indices |->
        IF k = AdK(r) THEN ValOf(grp[r], TailKey(ver, c, Salt[r], rec[r], AdE(r))) ELSE pval[r][c][k]]]

AdTab(r) == [c \in Contexts |-> [k \in Indices |-> AdMapped(r, c, k)]]

AdLive == [c \in Contexts |-> c \in Overwritten]

AdLval(r) ==
    [c \in Contexts |-> IF c \in Overwritten THEN StateAt(ver, c, rec[r], AdD(r)) ELSE Nothing]

LEMMA AdmitAction ==
  ASSUME NEW r \in Requests, Admit(r)
  PROVE  /\ phase[r] = "waiting"
         /\ steps[r] = <<>>
         /\ phase' = [phase EXCEPT ![r] = "running"]
         /\ n' = [n EXCEPT ![r] = AdE(r)]
         /\ tab' = [tab EXCEPT ![r] = AdTab(r)]
         /\ pval' = IF AdE(r) > AdD(r) THEN [pval EXCEPT ![r] = AdPval(r)] ELSE pval
         /\ live' = [live EXCEPT ![r] = AdLive]
         /\ lval' = [lval EXCEPT ![r] = AdLval(r)]
         /\ UNCHANGED <<rec, grp, steps, shared, ver, publishing, replaces, faults, moves,
                        preempts, forgets, ever, pubs, skipped>>
  <1>1. "MapDeepest" \notin Hazards /\ "TailHeld" \notin Hazards
    BY Assumptions DEF Design
  <1> QED
    BY <1>1 DEF Admit, AdD, AdEnds, AdE, AdK, AdMapped, AdTab, AdPval, AdLive, AdLval

(* The depth admission starts from: a block boundary short of the record   *)
(* that every context reaches.                                             *)
LEMMA AdmitDepth ==
  ASSUME TypeInv, NEW r \in Requests, phase[r] = "waiting"
  PROVE  /\ AdD(r) \in Nat
         /\ AdD(r) % B = 0
         /\ AdD(r) < Len(rec[r])
         /\ AdD(r) <= MaxLen
         /\ \A c \in Contexts : Reaches(r, grp[r], c, AdD(r))
  <1> DEFINE DS == {d \in Depths(r) : \A c \in Contexts : Reaches(r, grp[r], c, d)}
  <1>1. rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ Len(rec[r]) >= 1 /\ Len(rec[r]) <= MaxLen
    <2>1. Len(rec[r]) <= MaxLen
      BY DEF TypeInv
    <2> QED
      BY <2>1, ReqTypes
  <1>2. r \notin SkipReading => AdD(r) = Max(DS)
    BY Assumptions DEF AdD, Start, Design
  <1>2a. r \in SkipReading => AdD(r) = 0
    BY Assumptions DEF AdD, Start, Design
  <1>3. 0 \in DS
    <2>1. B \in Nat /\ B >= 1 /\ 0 % B = 0 /\ 0 \div B = 0
      BY Assumptions DEF Sizes
    <2>2. 0 \in Depths(r)
      BY <1>1, <2>1 DEF Depths
    <2>3. \A c \in Contexts : Reaches(r, grp[r], c, 0)
      <3> SUFFICES ASSUME NEW c \in Contexts PROVE Reaches(r, grp[r], c, 0)
        OBVIOUS
      <3>1. 1 .. (0 \div B) = {}
        BY <2>1
      <3> QED
        BY <3>1 DEF Reaches
    <2> QED
      BY <2>2, <2>3
  <1>4. DS \in SUBSET Nat /\ IsFiniteSet(DS) /\ DS # {}
    <2>1. DS \subseteq 0 .. (Len(rec[r]) - 1)
      BY DEF Depths
    <2>2. IsFiniteSet(0 .. (Len(rec[r]) - 1))
      BY <1>1, FS_Interval
    <2> QED
      BY <1>1, <1>3, <2>1, <2>2, FS_Subset
  <1>5. Max(DS) \in DS
    BY <1>4, FiniteMaxProp
  <1>6. Max(DS) \in 0 .. (Len(rec[r]) - 1) /\ Max(DS) % B = 0
        /\ \A c \in Contexts : Reaches(r, grp[r], c, Max(DS))
    BY <1>5 DEF Depths
  <1>6a. 0 \in 0 .. (Len(rec[r]) - 1) /\ 0 % B = 0
        /\ \A c \in Contexts : Reaches(r, grp[r], c, 0)
    BY <1>3 DEF Depths
  <1> HIDE DEF DS
  \* A request that skips reading the prefix cache starts at 0; any other at
  \* the deepest depth every context reaches.
  <1>7. /\ AdD(r) \in 0 .. (Len(rec[r]) - 1) /\ AdD(r) % B = 0
        /\ \A c \in Contexts : Reaches(r, grp[r], c, AdD(r))
    <2>1. CASE r \in SkipReading
      BY <1>2a, <1>6a, <2>1
    <2>2. CASE r \notin SkipReading
      BY <1>2, <1>6, <2>2
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>1, <1>7

(* The block after a boundary d: the only block holding a position past d  *)
(* and short of the next boundary.                                         *)
LEMMA NextBlock ==
  ASSUME NEW d \in Nat, d % B = 0, NEW k \in Nat, k >= 1, k * B > d, (k - 1) * B < d + B
  PROVE  k = d \div B + 1
  <1>1. B \in Nat /\ B >= 1
    BY Assumptions DEF Sizes
  <1> DEFINE q == d \div B
  <1>2. q \in Nat /\ q * B \in Nat /\ q * B = d
    BY <1>1, DivModDef
  <1> HIDE DEF q
  <1>3. k > q
    <2> SUFFICES ASSUME k <= q PROVE FALSE
      BY <1>2
    <2>1. k * B <= q * B
      BY <1>1, <1>2, MulLe
    <2> QED
      BY <1>2, <2>1
  <1>4. k - 1 <= q
    <2> SUFFICES ASSUME k - 1 > q PROVE FALSE
      BY <1>2
    <2>1. (k - 1) * B >= q * B + B
      BY <1>1, <1>2, MulStrictStep
    <2> QED
      BY <1>2, <2>1
  <1>5. k = q + 1
    <2>1. k \in Nat /\ q \in Nat /\ k > q /\ k - 1 <= q
      BY <1>2, <1>3, <1>4
    <2> QED
      BY ONLY <2>1
  <1> QED
    BY <1>5 DEF q

(* Where admission starts: at the boundary d, or past it at the deepest    *)
(* tail every context holds, inside the block after d and short of the     *)
(* record's last token. A request starts past d only when every context    *)
(* takes a tail (no overwritten one), and that block is index AdK(r).      *)
LEMMA AdmitTail ==
  ASSUME TypeInv, NEW r \in Requests, phase[r] = "waiting"
  PROVE  /\ AdE(r) \in Nat
         /\ AdD(r) <= AdE(r) /\ AdE(r) < Len(rec[r]) /\ AdE(r) <= MaxLen
         /\ AdK(r) \in Indices /\ (AdK(r) - 1) * B = AdD(r) /\ AdK(r) * B = AdD(r) + B
         /\ AdE(r) > AdD(r) =>
               /\ AdE(r) < AdD(r) + B
               /\ AdE(r) % B = AdE(r) - AdD(r)
               /\ AdE(r) \div B = AdD(r) \div B
               /\ AdE(r) % B # 0
               /\ TailContexts = Contexts
               /\ Overwritten = {}
               /\ r \notin SkipReading
               /\ \A c \in Contexts : Found(grp[r], TailKey(ver, c, Salt[r], rec[r], AdE(r)))
  <1>1. AdD(r) \in Nat /\ AdD(r) % B = 0 /\ AdD(r) < Len(rec[r]) /\ AdD(r) <= MaxLen
    BY AdmitDepth
  <1>2. B \in Nat /\ B >= 1 /\ MaxAhead \in Nat /\ MaxLen \in Nat
    BY Assumptions, MaxAheadProps DEF Sizes
  <1>3. rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ Len(rec[r]) <= MaxLen
    BY ReqTypes DEF TypeInv
  <1>4. AdD(r) \div B \in Nat /\ (AdD(r) \div B) * B = AdD(r)
    BY <1>1, <1>2, DivModDef
  <1>5. (AdK(r) - 1) * B = AdD(r) /\ AdK(r) * B = AdD(r) + B /\ AdK(r) \in Nat /\ AdK(r) >= 1
    BY <1>2, <1>4, MulStep1 DEF AdK
  <1> DEFINE g == grp[r]
             d == AdD(r)
             ES == AdEnds(r)
  <1>6. ES \subseteq (d + 1) .. Min(d + B - 1, Len(rec[r]) - 1)
    BY DEF AdEnds, TailEnds, d
  <1>7. ES \in SUBSET Nat /\ IsFiniteSet(ES)
    <2>0. d + B - 1 \in Nat /\ Len(rec[r]) - 1 \in Nat /\ d + 1 \in Nat
      BY <1>1, <1>2, <1>3 DEF d
    <2>1. IsFiniteSet((d + 1) .. Min(d + B - 1, Len(rec[r]) - 1))
      BY <2>0, MinProps, FS_Interval
    <2> QED
      BY <1>1, <1>6, <2>1, FS_Subset
  <1>8. ES # {} =>
          /\ Max(ES) \in (d + 1) .. Min(d + B - 1, Len(rec[r]) - 1)
          /\ TailContexts = Contexts /\ r \notin SkipReading
          /\ \A c \in Contexts : Found(g, TailKey(ver, c, Salt[r], rec[r], Max(ES)))
    <2> SUFFICES ASSUME ES # {}
                 PROVE  /\ Max(ES) \in (d + 1) .. Min(d + B - 1, Len(rec[r]) - 1)
                        /\ TailContexts = Contexts /\ r \notin SkipReading
                        /\ \A c \in Contexts : Found(g, TailKey(ver, c, Salt[r], rec[r], Max(ES)))
      OBVIOUS
    <2>1. Max(ES) \in ES
      BY <1>7, FiniteMaxProp
    <2>2. TailContexts = Contexts /\ r \notin SkipReading
      BY DEF AdEnds, TailEnds, d
    <2> QED
      BY <1>6, <2>1, <2>2 DEF AdEnds, TailEnds, d, g
  <1> HIDE DEF g, d, ES
  <1>9. AdK(r) \in Indices
    <2>0. /\ AdD(r) \in Nat /\ AdD(r) < Len(rec[r])
          /\ Len(rec[r]) \in Nat /\ Len(rec[r]) <= MaxLen
          /\ MaxLen \in Nat /\ MaxAhead \in Nat
      BY ONLY <1>1, <1>2, <1>3, Zenon
    <2>1. AdD(r) + 1 \in Nat /\ AdD(r) + 1 >= 1 /\ AdD(r) + 1 <= MaxLen + MaxAhead
      BY ONLY <2>0
    <2>2. BlockOf(AdD(r) + 1) \in Indices /\ (BlockOf(AdD(r) + 1) - 1) * B < AdD(r) + 1
          /\ AdD(r) + 1 <= BlockOf(AdD(r) + 1) * B /\ BlockOf(AdD(r) + 1) \in Nat
          /\ BlockOf(AdD(r) + 1) >= 1
      BY <2>1, BlockSlotProps DEF Indices
    <2>3. BlockOf(AdD(r) + 1) = AdK(r)
      BY ONLY <1>1, <1>2, <2>2, NextBlock DEF AdK
    <2> QED
      BY <2>2, <2>3
  <1>10. CASE ES = {}
    BY <1>1, <1>5, <1>9, <1>10 DEF AdE, ES
  <1>11. CASE ES # {}
    <2>1. AdE(r) = Max(ES) /\ AdE(r) \in (d + 1) .. Min(d + B - 1, Len(rec[r]) - 1)
      BY <1>8, <1>11 DEF AdE, ES
    <2>2. AdE(r) \in Nat /\ d < AdE(r) /\ AdE(r) < d + B /\ AdE(r) < Len(rec[r])
      BY <1>1, <1>2, <1>3, <2>1, MinProps DEF d
    <2>3. AdE(r) % B = AdE(r) - d /\ AdE(r) \div B = d \div B
      <3>1. AdE(r) = (d \div B) * B + (AdE(r) - d) /\ AdE(r) - d \in 0 .. (B - 1)
        BY <1>4, <2>2 DEF d
      <3> QED
        BY <1>2, <1>4, <2>2, <3>1, DivModUnique DEF d
    <2>4. Overwritten = {}
      <3>1. TailContexts = Contexts
        BY <1>8, <1>11
      <3> QED
        BY <3>1 DEF TailContexts, Overwritten, Appended
    <2>5. AdE(r) <= MaxLen
      <3>1. Len(rec[r]) \in Nat /\ Len(rec[r]) <= MaxLen
        BY ONLY <1>3, Zenon
      <3>2. AdE(r) \in Nat /\ AdE(r) < Len(rec[r])
        BY ONLY <2>2, Zenon
      <3> QED
        BY ONLY <1>2, <3>1, <3>2
    <2>6. AdD(r) <= AdE(r) /\ AdE(r) % B # 0
      BY ONLY <1>1, <2>2, <2>3 DEF d
    <2>7. \A c \in Contexts : Found(grp[r], TailKey(ver, c, Salt[r], rec[r], AdE(r)))
      BY ONLY <1>8, <1>11, <2>1, Zenon DEF g
    <2> QED
      BY ONLY <1>1, <1>5, <1>8, <1>9, <1>11, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, Zenon DEF d, g, ES
  <1> QED
    BY <1>10, <1>11

(* A position through a block boundary d lies in a block that ends by d,   *)
(* one of the d \div B blocks before it.                                   *)
LEMMA BoundaryIndex ==
  ASSUME NEW d \in Nat, d % B = 0, d <= MaxLen, NEW i \in 1 .. d
  PROVE  /\ BlockOf(i) \in Indices
         /\ BlockOf(i) \in 1 .. (d \div B)
         /\ BlockOf(i) * B <= d
         /\ i <= BlockOf(i) * B
  <1>1. B \in Nat /\ B >= 1 /\ MaxAhead \in Nat /\ MaxLen \in Nat
    BY MaxAheadProps, Assumptions DEF Sizes
  <1>2. BlockOf(i) \in Indices /\ i <= BlockOf(i) * B
    <2>1. i \in Nat /\ i >= 1 /\ i <= MaxLen + MaxAhead
      BY <1>1
    <2> QED
      BY <2>1, BlockSlotProps
  <1>3. BlockOf(i) * B <= d
    BY BlockOfBoundary
  <1> DEFINE q == d \div B
             k == BlockOf(i)
  <1>4. q \in Nat /\ q * B \in Nat /\ q * B = d
    BY <1>1, DivModDef
  <1>5. k \in Nat /\ k >= 1
    BY <1>2 DEF Indices
  <1> HIDE DEF q, k
  <1>6. k <= q
    <2> SUFFICES ASSUME k > q PROVE FALSE
      BY <1>4, <1>5
    <2>1. q + 1 <= k
      BY <1>4, <1>5
    <2>2. (q + 1) * B <= k * B
      BY <1>1, <1>4, <1>5, <2>1, MulLe
    <2>3. (q + 1) * B = q * B + B
      BY <1>1, <1>4, MulStep1
    <2> QED
      BY <1>1, <1>3, <1>4, <1>5, <2>2, <2>3 DEF k
  <1> QED
    BY <1>2, <1>3, <1>5, <1>6 DEF q, k

THEOREM StepAdmit ==
  ASSUME IndInv, NEW r \in Requests, Admit(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv /\ ReqInv /\ IsoInv
    BY DEF IndInv
  <1>1. /\ phase[r] = "waiting"
        /\ steps[r] = <<>>
        /\ phase' = [phase EXCEPT ![r] = "running"]
        /\ n' = [n EXCEPT ![r] = AdE(r)]
        /\ tab' = [tab EXCEPT ![r] = AdTab(r)]
        /\ pval' = IF AdE(r) > AdD(r) THEN [pval EXCEPT ![r] = AdPval(r)] ELSE pval
        /\ live' = [live EXCEPT ![r] = AdLive]
        /\ lval' = [lval EXCEPT ![r] = AdLval(r)]
        /\ UNCHANGED <<rec, grp, steps, shared, ver, publishing, replaces, faults, moves,
                       preempts, forgets, ever, pubs, skipped>>
    BY AdmitAction
  <1> DEFINE d == AdD(r)
             e == AdE(r)
             q == AdK(r)
             g == grp[r]
  <1>2. /\ d \in Nat /\ d % B = 0 /\ d < Len(rec[r]) /\ d <= MaxLen
        /\ \A c \in Contexts : Reaches(r, g, c, d)
        /\ e \in Nat /\ d <= e /\ e < Len(rec[r]) /\ e <= MaxLen
        /\ q \in Indices /\ (q - 1) * B = d /\ q * B = d + B
        /\ e > d =>
              /\ e < d + B /\ e % B = e - d /\ e \div B = d \div B /\ e % B # 0
              /\ TailContexts = Contexts /\ Overwritten = {}
              /\ \A c \in Contexts : Found(g, TailKey(ver, c, Salt[r], rec[r], e))
    BY <1>0, <1>1, AdmitDepth, AdmitTail
  <1>3. /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ Len(rec[r]) <= MaxLen
        /\ ver \in Nat /\ grp[r] \in Groups
        /\ pval[r] = BlankTab /\ n[r] = 0
        /\ B \in Nat /\ B >= 1 /\ MaxAhead \in Nat
    <2>1. rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ grp[r] \in Groups
      BY <1>0, ReqTypes
    <2>2. Len(rec[r]) <= MaxLen /\ ver \in Nat
      BY <1>0, <1>1 DEF TypeInv
    <2>3. pval[r] = BlankTab /\ n[r] = 0
      BY <1>0, <1>1 DEF ReqInv
    <2>4. B \in Nat /\ B >= 1 /\ MaxAhead \in Nat
      BY Assumptions, MaxAheadProps DEF Sizes
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1> HIDE DEF d, e, q, g
  (* The tail each context clones: its committed positions past d. *)
  <1>T. e > d =>
          \A c \in Contexts :
            /\ c \in Appended /\ ~ByContent[c] /\ After[c] = 0
            /\ ValOf(g, TailKey(ver, c, Salt[r], rec[r], e))
                 = [j \in Slots |-> IF j <= e - d THEN PosContent(ver, c, rec[r], d + j) ELSE Nothing]
    <2> SUFFICES ASSUME e > d, NEW c \in Contexts
                 PROVE  /\ c \in Appended /\ ~ByContent[c] /\ After[c] = 0
                        /\ ValOf(g, TailKey(ver, c, Salt[r], rec[r], e))
                             = [j \in Slots |-> IF j <= e - d THEN PosContent(ver, c, rec[r], d + j) ELSE Nothing]
      OBVIOUS
    <2>1. c \in TailContexts
      BY <1>2
    <2>2. c \in Appended /\ ~ByContent[c] /\ After[c] = 0
      BY <2>1 DEF TailContexts
    <2>3. ValOf(g, TailKey(ver, c, Salt[r], rec[r], e)) = KeyContent(TailKey(ver, c, Salt[r], rec[r], e))
      BY <1>0, <1>2, ValOfKeyed DEF CatalogInv
    <2>4. KeyContent(TailKey(ver, c, Salt[r], rec[r], e))
            = [j \in Slots |-> IF j <= e % B THEN PosContent(ver, c, rec[r], (e \div B) * B + j) ELSE Nothing]
      BY <1>2, <1>3, <2>2, TailKeyContent
    <2>5. (e \div B) * B = d /\ e % B = e - d
      <3>1. (d \div B) * B = d
        BY <1>2, <1>3, DivModDef
      <3> QED
        BY <1>2, <3>1
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5
  (* The cells admission maps. *)
  <1>4. \A c \in Contexts, k \in Indices :
          /\ AdTab(r)[c][k] = AdMapped(r, c, k)
          /\ AdMapped(r, c, k) \in Cell
          /\ AdMapped(r, c, k) = Own => (c \in Appended /\ e > d /\ k = q)
          /\ (c \in Appended /\ e > d /\ k = q) => AdMapped(r, c, k) = Own
          /\ IsRef(AdMapped(r, c, k)) => Found(g, KeyOf(AdMapped(r, c, k)))
          /\ (c \in Appended /\ IsRef(AdMapped(r, c, k))) =>
                 /\ k * B <= d
                 /\ KeyOf(AdMapped(r, c, k)) = BlockKey(ver, c, Salt[r], rec[r], k)
                 /\ (Window[c] = 0 \/ k * B > e - Window[c])
    <2> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices
                 PROVE  /\ AdTab(r)[c][k] = AdMapped(r, c, k)
                        /\ AdMapped(r, c, k) \in Cell
                        /\ AdMapped(r, c, k) = Own => (c \in Appended /\ e > d /\ k = q)
                        /\ (c \in Appended /\ e > d /\ k = q) => AdMapped(r, c, k) = Own
                        /\ IsRef(AdMapped(r, c, k)) => Found(g, KeyOf(AdMapped(r, c, k)))
                        /\ (c \in Appended /\ IsRef(AdMapped(r, c, k))) =>
                               /\ k * B <= d
                               /\ KeyOf(AdMapped(r, c, k)) = BlockKey(ver, c, Salt[r], rec[r], k)
                               /\ (Window[c] = 0 \/ k * B > e - Window[c])
      OBVIOUS
    <2>0. AdTab(r)[c][k] = AdMapped(r, c, k) /\ k \in Nat
      BY DEF AdTab, Indices
    <2>1. CASE Kind[c] = "append"
      <3>0. c \in Appended
        BY <2>1 DEF Appended
      <3>1. CASE k * B <= d /\ (Window[c] = 0 \/ k * B > e - Window[c])
                 /\ Found(g, BlockKey(ver, c, Salt[r], rec[r], k))
        <4>1. AdMapped(r, c, k) = Ref(BlockKey(ver, c, Salt[r], rec[r], k))
          BY <2>1, <3>1 DEF AdMapped, d, e, g
        <4>2. Ref(BlockKey(ver, c, Salt[r], rec[r], k)) \in Cell
          BY <1>3, <2>0, CellProps
        <4>3. k # q
          BY <1>2, <3>1
        <4> QED
          BY <2>0, <3>1, <4>1, <4>2, <4>3, CellProps
      <3>2. CASE ~(k * B <= d /\ (Window[c] = 0 \/ k * B > e - Window[c])
                   /\ Found(g, BlockKey(ver, c, Salt[r], rec[r], k)))
        <4>0. k = q => ~(k * B <= d)
          BY <1>2
        <4>1. AdMapped(r, c, k) = IF e > d /\ k = q THEN Own ELSE None
          BY <2>1, <3>2 DEF AdMapped, d, e, q, g
        <4> QED
          BY <2>0, <3>0, <4>0, <4>1, CellProps
      <3> QED
        BY <3>1, <3>2
    <2>2. CASE Kind[c] # "append"
      <3>0. c \notin Appended
        BY <2>2 DEF Appended
      <3>1. CASE d > 0 /\ k * B = d
        <4>1. AdMapped(r, c, k) = Ref(SnapKey(ver, c, Salt[r], rec[r], d))
          BY <2>2, <3>1 DEF AdMapped, d
        <4>2. Ref(SnapKey(ver, c, Salt[r], rec[r], d)) \in Cell
          BY <1>2, <1>3, CellProps
        <4>3. Found(g, SnapKey(ver, c, Salt[r], rec[r], d))
          <5>1. Reaches(r, g, c, d)
            BY <1>2
          <5> QED
            BY <2>2, <3>1, <5>1 DEF Reaches
        <4> QED
          BY <2>0, <3>0, <4>1, <4>2, <4>3, CellProps
      <3>2. CASE ~(d > 0 /\ k * B = d)
        <4>1. AdMapped(r, c, k) = None
          BY <2>2, <3>2 DEF AdMapped, d
        <4> QED
          BY <2>0, <3>0, <4>1, CellProps
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2
  <1>5. /\ AdTab(r) \in [Contexts -> [Indices -> Cell]]
        /\ AdLive \in [Contexts -> BOOLEAN]
        /\ AdLval(r) \in [Contexts -> Val]
        /\ \A c \in Contexts : AdLive[c] = (c \in Overwritten)
        /\ \A c \in Appended : AdLval(r)[c] = Nothing
        /\ \A c \in Overwritten : AdLval(r)[c] = StateAt(ver, c, rec[r], d)
    <2>1. AdTab(r) \in [Contexts -> [Indices -> Cell]]
      BY <1>4 DEF AdTab
    <2>2. \A c \in Contexts : StateAt(ver, c, rec[r], d) \in Val
      BY <1>2, <1>3, ValProps
    <2>3. AdLval(r) \in [Contexts -> Val]
      BY <2>2, ValProps DEF AdLval, d
    <2>4. \A c \in Appended : AdLval(r)[c] = Nothing
      BY AppendedDisjointOverwritten DEF AdLval, Appended
    <2>5. \A c \in Overwritten : AdLval(r)[c] = StateAt(ver, c, rec[r], d)
      BY DEF AdLval, Overwritten, d
    <2> QED
      BY <2>1, <2>3, <2>4, <2>5 DEF AdLive
  (* The request's private values: the clone in block q, blank elsewhere. *)
  <1>P. /\ \A c \in Contexts, k \in Indices :
             pval'[r][c][k] = IF e > d /\ k = q
                              THEN ValOf(g, TailKey(ver, c, Salt[r], rec[r], e))
                              ELSE Blank
        /\ pval'[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
        /\ \A x \in Requests \ {r} : pval'[x] = pval[x]
    <2>1. pval \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
      BY <1>0 DEF TypeInv
    <2>2. CASE e > d
      <3>1. pval' = [pval EXCEPT ![r] = AdPval(r)]
        BY <1>1, <2>2 DEF d, e
      <3>2. \A c \in Contexts, k \in Indices :
              pval'[r][c][k] = IF k = q THEN ValOf(g, TailKey(ver, c, Salt[r], rec[r], e)) ELSE Blank
        BY <1>3, <2>1, <3>1, EmptyProps DEF AdPval, q, g, e
      <3>3. \A c \in Contexts : ValOf(g, TailKey(ver, c, Salt[r], rec[r], e)) \in [Slots -> Val]
        <4> SUFFICES ASSUME NEW c \in Contexts
                     PROVE  ValOf(g, TailKey(ver, c, Salt[r], rec[r], e)) \in [Slots -> Val]
          OBVIOUS
        <4>1. \A j \in Slots : j \in Nat /\ d + j \in Nat
          BY <1>2 DEF Slots
        <4>2. \A j \in Slots : PosContent(ver, c, rec[r], d + j) \in Val
          BY <1>3, <4>1, ValProps
        <4> QED
          BY <1>T, <2>2, <4>2, ValProps
      <3>4. pval'[r] = AdPval(r) /\ AdPval(r) \in [Contexts -> [Indices -> [Slots -> Val]]]
        BY <1>3, <2>1, <3>1, <3>3, ValProps DEF AdPval, q, g, e
      <3> QED
        BY <2>1, <2>2, <3>1, <3>2, <3>4
    <2>3. CASE ~(e > d)
      <3>1. pval' = pval
        BY <1>1, <2>3 DEF d, e
      <3> QED
        BY <1>3, <2>1, <2>3, <3>1, EmptyProps, ValProps
    <2> QED
      BY <2>2, <2>3
  (* The request's new variables. *)
  <1>6. /\ phase'[r] = "running" /\ n'[r] = e /\ tab'[r] = AdTab(r) /\ live'[r] = AdLive
        /\ lval'[r] = AdLval(r) /\ steps'[r] = <<>>
        /\ rec'[r] = rec[r] /\ grp'[r] = grp[r]
    BY <1>0, <1>1, <1>3 DEF TypeInv, e
  <1>7. /\ Upper(r)' = e
        /\ \A c \in Contexts : UpperC(r, c)' = e
        /\ DevN(r)' = e /\ DevRec(r)' = rec[r]
    <2>1. SumBounds(steps'[r]) = 0
      BY <1>6, SumBoundsEmpty
    <2>2. Upper(r)' = e
      BY <1>2, <1>6, <2>1 DEF Upper
    <2>3. Ran(r)' = {} /\ LastRan(r)' = 0
      BY <1>6, EmptySeq DEF Ran, LastRan
    <2> QED
      BY <1>2, <1>6, <2>2, <2>3 DEF UpperC, DevN, DevRec
  <1>8. TypeInv'
    <2>1. phase' \in [Requests -> {"waiting", "running", "done", "free"}]
      BY <1>0, <1>1 DEF TypeInv
    <2>2. n' \in [Requests -> 0 .. MaxLen]
      BY <1>0, <1>1, <1>2 DEF TypeInv, e
    <2>3. tab' \in [Requests -> [Contexts -> [Indices -> Cell]]]
      BY <1>0, <1>1, <1>5 DEF TypeInv
    <2>4. live' \in [Requests -> [Contexts -> BOOLEAN]] /\ lval' \in [Requests -> [Contexts -> Val]]
      BY <1>0, <1>1, <1>5 DEF TypeInv
    <2>5. \A x \in Requests : phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
      BY <1>0, <1>1, <1>3 DEF TypeInv
    <2>6. pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
      <3>1. pval \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
        BY <1>0 DEF TypeInv
      <3>2. pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
        <4>1. CASE e > d
          <5>1. pval' = [pval EXCEPT ![r] = AdPval(r)]
            BY <1>1, <4>1 DEF d, e
          <5> QED
            BY <1>P, <3>1, <5>1
        <4>2. CASE ~(e > d)
          BY <1>1, <3>1, <4>2 DEF d, e
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>2
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF TypeInv
  <1>9. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>10. RInv(r)'
    <2>1. ReqI(r)'
      <3>1. n'[r] < Len(rec'[r]) /\ Upper(r)' <= MaxLen
        BY <1>2, <1>6, <1>7
      <3>2. live'[r] = [c \in Contexts |-> c \in Overwritten]
        BY <1>5, <1>6 DEF AdLive
      <3>3. \A c \in Appended : lval'[r][c] = Nothing
        BY <1>5, <1>6
      <3>4. \A c \in Overwritten, k \in Indices : tab'[r][c][k] # Own
        BY <1>4, <1>6 DEF Overwritten, Appended
      <3> QED
        BY <1>6, <3>1, <3>2, <3>3, <3>4 DEF ReqI
    <2>2. IsoI(r)'
      <3>1. \A c \in Contexts, k \in Indices : tab'[r][c][k] # Own => pval'[r][c][k] = Blank
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, tab'[r][c][k] # Own
                     PROVE  pval'[r][c][k] = Blank
          OBVIOUS
        <4>1. ~(e > d /\ k = q)
          <5> SUFFICES ASSUME e > d, k = q PROVE FALSE
            OBVIOUS
          <5>1. c \in Appended
            BY <1>2 DEF TailContexts
          <5> QED
            BY <1>4, <1>6, <5>1
        <4> QED
          BY <1>P, <4>1
      <3>2. \A c \in Contexts, k \in Indices :
              IsRef(tab'[r][c][k]) => Known(shared', grp'[r], KeyOf(tab'[r][c][k]))
        BY <1>1, <1>4, <1>6 DEF Found, Lookup, Known, g
      <3>3. SaltI(r)'
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, IsRef(AdMapped(r, c, k))
                     PROVE  SaltOf(KeyOf(AdMapped(r, c, k))) = Salt[r]
          BY <1>6 DEF SaltI, AdTab
        <4>1. AdMapped(r, c, k) = Ref(BlockKey(ver, c, Salt[r], rec[r], k))
              \/ AdMapped(r, c, k) = Ref(SnapKey(ver, c, Salt[r], rec[r], AdD(r)))
          BY CellProps DEF AdMapped
        <4> QED
          BY <4>1, CellProps, SaltOfKey
      <3> QED
        BY <3>1, <3>2, <3>3 DEF IsoI, Found, Lookup, Known
    <2>3. StepI(r)'
      BY <1>6, EmptySeq DEF StepI
    <2>4. ResI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(e, e)
                   PROVE  tab'[r][c][k] = Own
        BY <1>6, <1>7 DEF ResI, Appended
      <3>1. k \in Indices /\ (k - 1) * B < e /\ k * B > e
        BY DEF StepIndices
      <3>2. e > d
        <4> SUFFICES ASSUME e <= d PROVE FALSE
          BY <1>2
        <4>1. e = d
          BY <1>2
        <4>2. StepIndices(d, d) = {}
          BY <1>2, StepIndicesBoundary
        <4> QED
          BY <4>1, <4>2
      <3>3. k = q
        <4>1. k \in Nat /\ k >= 1
          BY <3>1 DEF Indices
        <4>2. k * B > d /\ (k - 1) * B < d + B
          BY <1>2, <1>3, <3>1, <3>2, <4>1
        <4> QED
          BY <1>2, <4>1, <4>2, NextBlock DEF q, AdK, d
      <3> QED
        BY <1>4, <1>6, <3>1, <3>2, <3>3 DEF Appended
    <2>5. OwnBI(r)' /\ OwnI(r)'
      <3>1. OwnBI(r)'
        <4> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] = Own
                     PROVE  (k - 1) * B < UpperC(r, c)'
          BY DEF OwnBI
        <4>1. e > d /\ k = q
          BY <1>4, <1>6 DEF Appended
        <4> QED
          BY <1>2, <1>7, <4>1 DEF Appended
      <3>2. OwnI(r)'
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(r)',
                            tab'[r][c][BlockOf(i)] = Own
                     PROVE  pval'[r][c][BlockOf(i)][SlotOf(i)] = PosContent(ver, c, DevRec(r)', i)
          BY <1>1 DEF OwnI
        <4>1. i \in 1 .. e /\ i <= MaxLen + MaxAhead /\ i \in Nat /\ i >= 1
          BY <1>2, <1>3, <1>7
        <4>2. BlockOf(i) \in Indices /\ SlotOf(i) \in Slots /\ (BlockOf(i) - 1) * B + SlotOf(i) = i
          BY <4>1, BlockSlotProps
        <4>3. e > d /\ BlockOf(i) = q
          BY <1>4, <1>6, <4>2 DEF Appended
        <4>4. SlotOf(i) = i - d /\ SlotOf(i) <= e - d /\ d + SlotOf(i) = i
          BY <1>2, <4>1, <4>2, <4>3 DEF Slots
        <4>5. c \in Contexts
          BY DEF Appended
        <4>6. pval'[r][c][BlockOf(i)] = ValOf(g, TailKey(ver, c, Salt[r], rec[r], e))
          BY <1>P, <4>2, <4>3, <4>5
        <4> QED
          BY <1>7, <1>T, <4>2, <4>3, <4>4, <4>5, <4>6
      <3> QED
        BY <3>1, <3>2
    <2>6. RefI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, IsRef(tab'[r][c][k])
                   PROVE  /\ k * B <= n'[r]
                          /\ KeyOf(tab'[r][c][k]) = BlockKey(ver, c, Salt[r], rec'[r], k)
        BY <1>1 DEF RefI
      <3>0. c \in Contexts /\ tab'[r][c][k] = AdMapped(r, c, k)
        BY <1>4, <1>6 DEF Appended
      <3>1. k * B <= d /\ KeyOf(AdMapped(r, c, k)) = BlockKey(ver, c, Salt[r], rec[r], k)
        BY <1>4, <3>0 DEF Appended
      <3>2. k \in Nat /\ k * B \in Nat
        BY <1>3 DEF Indices
      <3> QED
        BY <1>1, <1>2, <1>6, <3>0, <3>1, <3>2
    <2>7. LiveI(r)'
      <3> SUFFICES ASSUME NEW c \in Overwritten
                   PROVE  lval'[r][c] = StateAt(ver, c, DevRec(r)', DevN(r)')
        BY <1>1 DEF LiveI
      <3>1. e = d
        BY <1>2
      <3> QED
        BY <1>5, <1>6, <1>7, <3>1
    <2>8. RetI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n'[r], Reads(r, c, i)'
                   PROVE  tab'[r][c][BlockOf(i)] # None
        BY DEF RetI
      <3>0. i \in 1 .. e /\ i \in Nat /\ i >= 1 /\ i <= MaxLen + MaxAhead
        BY <1>2, <1>3, <1>6
      <3>1. Kind[c] = "append" /\ c \in Contexts /\ Window[c] \in Nat
        BY DEF Appended
      <3>2. Window[c] = 0 \/ i > e - Window[c]
        BY <1>6 DEF Reads
      <3>3. CASE i <= d
        <4> DEFINE k == BlockOf(i)
        <4>1. k \in Indices /\ k \in 1 .. (d \div B) /\ k * B <= d /\ i <= k * B
          BY <1>2, <3>3, <3>0, BoundaryIndex
        <4>2. k \in Nat /\ k * B \in Nat
          BY <1>3, <4>1 DEF Indices
        <4>3. Window[c] = 0 \/ k * B > e - Window[c]
          BY <3>2, <4>1, <4>2, <3>1, <1>2, <3>0
        <4>4. Window[c] = 0 \/ k * B > d - Window[c]
          BY <4>3, <4>2, <3>1, <1>2
        <4>5. Found(g, BlockKey(ver, c, Salt[r], rec[r], k))
          <5>1. Reaches(r, g, c, d)
            BY <1>2, <3>1
          <5> QED
            BY <4>1, <4>4, <3>1, <5>1 DEF Reaches
        <4>6. AdMapped(r, c, k) = Ref(BlockKey(ver, c, Salt[r], rec[r], k))
          BY <4>1, <4>3, <3>1, <4>5 DEF AdMapped, d, e, g
        <4> QED
          BY <1>4, <1>6, <4>1, <3>1, <4>6, CellProps
      <3>4. CASE i > d
        <4>1. BlockOf(i) \in Indices /\ (BlockOf(i) - 1) * B < i /\ i <= BlockOf(i) * B
          BY <3>0, BlockSlotProps
        <4>2. e > d /\ i < d + B
          BY <1>2, <3>0, <3>4
        <4>3. BlockOf(i) \in Nat /\ BlockOf(i) >= 1
          BY <4>1 DEF Indices
        <4>4. BlockOf(i) = q
          BY <1>2, <4>1, <4>2, <4>3, <3>4, NextBlock DEF q, AdK, d
        <4> QED
          BY <1>4, <1>6, <4>1, <4>2, <4>4, <3>1, CellProps DEF Appended
      <3> QED
        BY <1>2, <3>0, <3>3, <3>4
    (* Admission maps one private block, the clone's, past the positions    *)
    (* it starts at; and only blocks the window reads.                     *)
    <2>9. FillI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] = Own
                   PROVE  k * B > n'[r]
        BY DEF FillI
      <3>1. e > d /\ k = q
        BY <1>4, <1>6 DEF Appended
      <3> QED
        BY <1>2, <1>6, <3>1
    <2>10. WinI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] # None
                   PROVE  Window[c] = 0 \/ k * B > n'[r] - Window[c]
        BY DEF WinI
      <3>1. c \in Contexts /\ Window[c] \in Nat
        BY DEF Appended
      <3>2. CASE IsRef(AdMapped(r, c, k))
        BY <1>4, <1>6, <3>1, <3>2
      <3>3. CASE ~IsRef(AdMapped(r, c, k))
        <4>1. AdMapped(r, c, k) = Own
          BY <1>4, <1>6, <3>1, <3>3, CellProps
        <4>2. e > d /\ k = q
          BY <1>4, <3>1, <4>1
        <4> QED
          BY <1>2, <1>6, <3>1, <4>2
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10 DEF RInv, RunI
  <1>11. \A x \in Requests \ {r} : RInv(x)'
    <2>1. \A x \in Requests \ {r} :
            /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
            /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ pval'[x] = pval[x]
            /\ lval'[x] = lval[x] /\ steps'[x] = steps[x]
      BY <1>0, <1>1, <1>P DEF TypeInv
    <2> QED
      BY <1>1, <2>1, OthersFrame
  <1> QED
    <2>1. \A x \in Requests : RInv(x)'
      BY <1>10, <1>11
    <2> QED
      BY <1>8, <1>9, <2>1, RInvIndInvPrime

-----------------------------------------------------------------------------
(* Pick: the base reserves private positions for a step's bound past every *)
(* step in flight and each appended context's `ahead` past it.             *)

PkTab(r, k) ==
    [c \in Contexts |-> [i \in Indices |->
        IF c \in Appended /\ i \in StepIndices(Upper(r), Upper(r) + k + Ahead[c])
           /\ tab[r][c][i] = None
        THEN Own ELSE tab[r][c][i]]]

\* The step the reservation of bound k queues: each context's reach before it
\* as its watermark, and the blocks it makes private as what it grew.
PkStep(r, k) ==
    Picked(k,
           [c \in Contexts |-> UpperC(r, c)],
           [c \in Contexts |-> {i \in Indices :
               c \in Appended /\ i \in StepIndices(Upper(r), Upper(r) + k + Ahead[c]) /\ tab[r][c][i] = None}])

LEMMA PickAction ==
  ASSUME NEW r \in Requests, Pick(r)
  PROVE  /\ phase[r] = "running"
         /\ Len(steps[r]) < MaxInFlight
         /\ \E k \in 1 .. MaxBound :
               /\ Upper(r) + k <= MaxLen
               /\ tab' = [tab EXCEPT ![r] = PkTab(r, k)]
               /\ steps' = [steps EXCEPT ![r] = Append(steps[r], PkStep(r, k))]
         /\ UNCHANGED <<phase, rec, n, grp, live, pval, lval, shared, ver, publishing,
                        replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
  <1>1. "ReserveLanded" \notin Hazards /\ "AheadUnreserved" \notin Hazards
    BY Assumptions DEF Design
  <1> QED
    BY <1>1 DEF Pick, Reserve, PkTab, PkStep

(* Import: the reservation of a step of bound d - n[r] for a running       *)
(* request with no step in flight, whose bound reaches into its record.     *)
LEMMA ImportAction ==
  ASSUME NEW r \in Requests, NEW d, Import(r, d)
  PROVE  /\ phase[r] = "running"
         /\ Len(steps[r]) < MaxInFlight
         /\ steps[r] = <<>>
         /\ n[r] < d
         /\ d <= Len(rec[r])
         /\ Upper(r) + (d - n[r]) <= MaxLen
         /\ tab' = [tab EXCEPT ![r] = PkTab(r, d - n[r])]
         /\ steps' = [steps EXCEPT ![r] = Append(steps[r], PkStep(r, d - n[r]))]
         /\ UNCHANGED <<phase, rec, n, grp, live, pval, lval, shared, ver, publishing,
                        replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
  <1>1. "ReserveLanded" \notin Hazards /\ "AheadUnreserved" \notin Hazards
    BY Assumptions DEF Design
  <1> QED
    BY <1>1 DEF Import, Reserve, PkTab, PkStep

(* The reservation of a step of any bound k that fits the request's length *)
(* keeps IndInv: Pick's, of at most MaxBound positions, and Import's.      *)
LEMMA StepReserve ==
  ASSUME IndInv, NEW r \in Requests, NEW k \in Nat, k >= 1,
         phase[r] = "running",
         Len(steps[r]) < MaxInFlight,
         Upper(r) + k <= MaxLen,
         tab' = [tab EXCEPT ![r] = PkTab(r, k)],
         steps' = [steps EXCEPT ![r] = Append(steps[r], PkStep(r, k))],
         UNCHANGED <<phase, rec, n, grp, live, pval, lval, shared, ver, publishing,
                     replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv /\ ReqInv /\ IsoInv /\ StepInv
    BY DEF IndInv
  <1>R. RInv(r)
    BY IndInvRInv
  <1>RR. RunI(r) /\ ReqI(r) /\ IsoI(r)
    BY <1>R DEF RInv
  <1>1. /\ phase[r] = "running"
        /\ Len(steps[r]) < MaxInFlight
        /\ UNCHANGED <<phase, rec, n, grp, live, pval, lval, shared, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
    OBVIOUS
  <1>2. /\ Upper(r) + k <= MaxLen
        /\ tab' = [tab EXCEPT ![r] = PkTab(r, k)]
        /\ steps' = [steps EXCEPT ![r] = Append(steps[r], PkStep(r, k))]
    OBVIOUS
  <1> DEFINE top == Upper(r) + k
             e == PkStep(r, k)
  <1>3. /\ r \in Running
        /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
        /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab)
        /\ tab[r] \in [Contexts -> [Indices -> Cell]]
        /\ SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat /\ n[r] <= Upper(r)
        /\ k \in Nat /\ k >= 1 /\ top \in Nat /\ top <= MaxLen
        /\ B \in Nat /\ B >= 1
        /\ e \in StepRec /\ e.bound = k /\ ~e.fwd
        /\ DevN(r) <= Upper(r) /\ DevN(r) \in Nat
    <2>1. r \in Running
      BY <1>1 DEF Running
    <2>2. steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab)
          /\ tab[r] \in [Contexts -> [Indices -> Cell]]
      BY <1>0, ReqTypes
    <2>3. SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat /\ n[r] <= Upper(r)
      BY <1>0, UpperProps
    <2>4. e \in StepRec /\ e.bound = k /\ ~e.fwd
      <3>1. 0 \in 0 .. MaxLen /\ <<>> \in Seq(Vocab)
        BY EmptySeq
      <3>2. k \in 1 .. MaxLen
        BY <1>2, <2>3
      <3>3. [c \in Contexts |-> UpperC(r, c)] \in [Contexts -> Nat]
        BY <2>3, Assumptions DEF Sizes, UpperC
      <3> QED
        BY <3>1, <3>2, <3>3 DEF PkStep, Picked, StepRec
    <2>5. DevN(r) <= Upper(r) /\ DevN(r) \in 0 .. MaxLen
      BY <1>0, <2>1, RanStepBounds
    <2> QED
      BY <1>2, <2>1, <2>2, <2>3, <2>4, <2>5
  <1> HIDE DEF top, e
  <1>4. /\ steps'[r] = Append(steps[r], e)
        /\ steps'[r] \in Seq(StepRec) /\ Len(steps'[r]) = Len(steps[r]) + 1
        /\ \A j \in 1 .. Len(steps[r]) : steps'[r][j] = steps[r][j]
        /\ steps'[r][Len(steps[r]) + 1] = e
        /\ steps'[r] # <<>>
        /\ tab'[r] = PkTab(r, k)
        /\ \A x \in Requests \ {r} : steps'[x] = steps[x] /\ tab'[x] = tab[x]
    <2>1. steps'[r] = Append(steps[r], e) /\ tab'[r] = PkTab(r, k)
          /\ \A x \in Requests \ {r} : steps'[x] = steps[x] /\ tab'[x] = tab[x]
      BY <1>0, <1>2 DEF TypeInv, e
    <2>2. Append(steps[r], e) \in Seq(StepRec) /\ Len(Append(steps[r], e)) = Len(steps[r]) + 1
          /\ \A j \in 1 .. Len(steps[r]) + 1 :
                Append(steps[r], e)[j] = IF j <= Len(steps[r]) THEN steps[r][j] ELSE e
      BY <1>3, AppendProperties
    <2>3. Append(steps[r], e) # <<>>
      BY <1>3, <2>2, EmptySeq
    <2> QED
      BY <1>3, <2>1, <2>2, <2>3
  <1>5. /\ SumBounds(steps'[r]) = SumBounds(steps[r]) + k
        /\ Upper(r)' = top
        /\ \A c \in Contexts : UpperC(r, c)' = top + Ahead[c]
    <2>1. SumBounds(Append(steps[r], e)) = SumBounds(steps[r]) + e.bound
      BY <1>3, SumBoundsAppend
    <2>2. Upper(r)' = top
      BY <1>1, <1>3, <1>4, <2>1 DEF Upper, top
    <2> QED
      BY <1>3, <1>4, <2>1, <2>2 DEF UpperC
  <1>6. /\ Ran(r)' = Ran(r) /\ LastRan(r)' = LastRan(r)
        /\ DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
    <2>1. Ran(r)' = Ran(r)
      BY <1>3, <1>4 DEF Ran
    <2>2. LastRan(r)' = LastRan(r)
      BY <2>1 DEF LastRan
    <2>3. LastRan(r) \in 0 .. Len(steps[r])
      BY <1>0, <1>3, RanPrefix
    <2> QED
      BY <1>1, <1>4, <2>1, <2>2, <2>3 DEF DevN, DevRec
  (* The cells of the new reservation. *)
  <1>7. \A c \in Contexts, i \in Indices :
          /\ PkTab(r, k)[c][i] \in Cell
          /\ PkTab(r, k)[c][i] = Own \/ PkTab(r, k)[c][i] = tab[r][c][i]
          /\ PkTab(r, k)[c][i] # tab[r][c][i] =>
                /\ c \in Appended /\ tab[r][c][i] = None /\ PkTab(r, k)[c][i] = Own
                /\ i \in StepIndices(Upper(r), top + Ahead[c])
          /\ tab[r][c][i] = Own => PkTab(r, k)[c][i] = Own
    BY <1>3, CellProps DEF PkTab, top
  (* Facts on the old reservation of an appended context. *)
  <1>8. \A c \in Appended :
          /\ Ahead[c] \in Nat
          /\ UpperC(r, c) \in Nat
          /\ Upper(r) <= UpperC(r, c)
          /\ UpperC(r, c) <= Upper(r) + Ahead[c]
          /\ top + Ahead[c] \in Nat
    BY <1>3, MaxAheadProps DEF UpperC, Appended, top
  <1>9. TypeInv'
    <2>1. tab' \in [Requests -> [Contexts -> [Indices -> Cell]]]
      <3>1. PkTab(r, k) \in [Contexts -> [Indices -> Cell]]
        BY <1>7 DEF PkTab
      <3> QED
        BY <1>0, <1>2, <3>1 DEF TypeInv
    <2>2. steps' \in [Requests -> Seq(StepRec)] /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      BY <1>0, <1>1, <1>2, <1>3, <1>4 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TypeInv
  <1>10. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>11. ReqI(r)'
    <2>1. Upper(r)' <= MaxLen
      BY <1>3, <1>5 DEF top
    <2>2. \A c \in Overwritten, i \in Indices : tab'[r][c][i] # Own
      <3>1. \A c \in Overwritten, i \in Indices : tab'[r][c][i] = tab[r][c][i]
        BY <1>4, AppendedDisjointOverwritten DEF PkTab, Overwritten
      <3> QED
        BY <1>RR, <1>1, <3>1 DEF ReqI
    <2> QED
      BY <1>RR, <1>1, <2>1, <2>2 DEF ReqI
  <1>12. IsoI(r)'
    <2>1. \A c \in Contexts, i \in Indices : tab'[r][c][i] # Own => tab'[r][c][i] = tab[r][c][i]
      BY <1>4, <1>7
    <2>2. \A c \in Contexts, i \in Indices :
            IsRef(tab'[r][c][i]) => tab'[r][c][i] = tab[r][c][i]
      BY <2>1, CellProps
    <2>3. \A c \in Contexts, i \in Indices : tab'[r][c][i] # Own => pval'[r][c][i] = Blank
      BY <1>RR, <1>1, <2>1 DEF IsoI
    <2>4. \A c \in Contexts, i \in Indices :
            IsRef(tab'[r][c][i]) => Known(shared', grp'[r], KeyOf(tab'[r][c][i]))
      BY <1>RR, <1>1, <2>2 DEF IsoI, Found, Lookup, Known
    <2>5. SaltI(r)'
      BY <1>RR, <2>2 DEF IsoI, SaltI
    <2> QED
      BY <2>3, <2>4, <2>5 DEF IsoI, Found, Lookup, Known
  <1>13. StepI(r)'
    <2>1. \A j \in 1 .. Len(steps'[r]) :
            steps'[r][j].fwd => j \in 1 .. Len(steps[r]) /\ steps'[r][j] = steps[r][j]
      BY <1>3, <1>4
    <2>2. \A i, j \in 1 .. Len(steps'[r]) : (j < i /\ steps'[r][i].fwd) => steps'[r][j].fwd
      BY <1>RR, <1>3, <1>4, <2>1 DEF RunI, StepI
    <2>3. \A j \in 1 .. Len(steps'[r]) : steps'[r][j].fwd => steps'[r][j].placed
      BY <1>RR, <2>1 DEF RunI, StepI
    <2>4. \A j \in 1 .. Len(steps'[r]) :
            steps'[r][j].fwd =>
                LET t == steps'[r][j]
                    prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                    prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
                IN
                /\ t.base = prevN
                /\ t.top = t.base + t.bound
                /\ t.base < t.m /\ t.m <= t.top
                /\ Len(t.inputs) = t.top
                /\ Len(t.out) >= Len(prevRec)
                /\ t.m < Len(t.out)
                /\ Prefix(t.out, Len(prevRec)) = prevRec
                /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
                /\ \A p \in (Len(prevRec) + 1) .. Len(t.out) :
                       t.out[p] = NextToken(Prefix(t.out, p - 1))
      <3> SUFFICES ASSUME NEW j \in 1 .. Len(steps'[r]), steps'[r][j].fwd
                   PROVE  LET t == steps'[r][j]
                              prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                              prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
                          IN
                          /\ t.base = prevN
                          /\ t.top = t.base + t.bound
                          /\ t.base < t.m /\ t.m <= t.top
                          /\ Len(t.inputs) = t.top
                          /\ Len(t.out) >= Len(prevRec)
                          /\ t.m < Len(t.out)
                          /\ Prefix(t.out, Len(prevRec)) = prevRec
                          /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
                          /\ \A p \in (Len(prevRec) + 1) .. Len(t.out) :
                                 t.out[p] = NextToken(Prefix(t.out, p - 1))
        OBVIOUS
      <3>1. j \in 1 .. Len(steps[r]) /\ steps'[r][j] = steps[r][j] /\ steps[r][j].fwd
        BY <2>1
      <3>2. j # 1 => j - 1 \in 1 .. Len(steps[r]) /\ steps'[r][j - 1] = steps[r][j - 1]
        BY <1>3, <1>4, <3>1
      <3> QED
        BY <1>RR, <1>1, <3>1, <3>2 DEF RunI, StepI
    <2> QED
      BY <2>2, <2>3, <2>4 DEF StepI
  <1>14. ResI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in StepIndices(n[r], top + Ahead[c])
                 PROVE  tab'[r][c][i] = Own
      BY <1>1, <1>5 DEF ResI, Appended
    <2>1. i \in Indices /\ i \in Nat /\ i >= 1 /\ (i - 1) * B < top + Ahead[c] /\ i * B > n[r]
          /\ (i - 1) * B \in Nat /\ i * B \in Nat /\ i * B = (i - 1) * B + B
      <3>1. i \in Indices /\ i \in Nat /\ i >= 1 /\ (i - 1) * B < top + Ahead[c] /\ i * B > n[r]
        BY DEF StepIndices, Indices
      <3> QED
        BY <1>3, <3>1, MulSub1
    <2>2. CASE (i - 1) * B < UpperC(r, c)
      <3>1. i \in StepIndices(n[r], UpperC(r, c))
        BY <1>3, <1>8, <2>1, <2>2 DEF StepIndices
      <3>2. tab[r][c][i] = Own
        BY <1>RR, <3>1 DEF RunI, ResI
      <3> QED
        BY <1>4, <1>7, <2>1, <3>2 DEF Appended
    <2>3. CASE ~((i - 1) * B < UpperC(r, c))
      <3>1. i \in StepIndices(Upper(r), top + Ahead[c]) /\ i * B > Upper(r)
        BY <1>3, <1>8, <2>1, <2>3 DEF StepIndices
      <3>2. ~IsRef(tab[r][c][i])
        <4> SUFFICES ASSUME IsRef(tab[r][c][i]) PROVE FALSE
          OBVIOUS
        <4>1. i * B <= n[r]
          BY <1>RR, <2>1 DEF RunI, RefI
        <4>2. n[r] \in Nat /\ Upper(r) \in Nat /\ n[r] <= Upper(r) /\ i * B \in Nat
          BY <1>3, <2>1
        <4> QED
          BY ONLY <3>1, <4>1, <4>2
      <3>3. tab[r][c][i] \in Cell
        BY <1>3, <2>1 DEF Appended
      <3>4. tab[r][c][i] = None \/ tab[r][c][i] = Own
        BY <3>2, <3>3, CellProps
      <3>5. PkTab(r, k)[c][i] = Own
        BY <1>3, <2>1, <3>1, <3>4 DEF PkTab, top, Appended
      <3> QED
        BY <1>4, <3>5
    <2> QED
      BY <2>2, <2>3
  <1>15. OwnBI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in Indices, tab'[r][c][i] = Own
                 PROVE  (i - 1) * B < top + Ahead[c]
      BY <1>5 DEF OwnBI, Appended
    <2>1. CASE tab[r][c][i] = Own
      <3>1. (i - 1) * B < UpperC(r, c)
        BY <1>RR, <2>1 DEF RunI, OwnBI
      <3>2. (i - 1) * B \in Nat /\ i \in Nat
        BY <1>3, MulSub1 DEF Indices
      <3> QED
        BY <1>3, <1>8, <3>1, <3>2 DEF top
    <2>2. CASE tab[r][c][i] # Own
      <3>1. i \in StepIndices(Upper(r), top + Ahead[c])
        BY <1>4, <1>7, <2>2 DEF Appended
      <3> QED
        BY <3>1 DEF StepIndices
    <2> QED
      BY <2>1, <2>2
  <1>16. RefI(r)'
    <2>1. \A c \in Appended, i \in Indices :
            IsRef(tab'[r][c][i]) => tab'[r][c][i] = tab[r][c][i]
      BY <1>4, <1>7, CellProps DEF Appended
    <2> QED
      BY <1>RR, <1>1, <2>1 DEF RunI, RefI
  <1>17. OwnI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(r),
                        tab'[r][c][BlockOf(i)] = Own
                 PROVE  pval[r][c][BlockOf(i)][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)
      BY <1>1, <1>6 DEF OwnI
    <2> DEFINE kk == BlockOf(i)
    <2>1. kk \in Indices /\ kk \in Nat /\ kk >= 1 /\ (kk - 1) * B < i /\ i <= kk * B
          /\ (kk - 1) * B \in Nat /\ kk * B \in Nat /\ kk * B = (kk - 1) * B + B
      <3>1. i \in Nat /\ i >= 1 /\ i <= MaxLen + MaxAhead
        <4>1. MaxAhead \in Nat /\ DevN(r) <= MaxLen
          BY <1>0, <1>3, MaxAheadProps, RanStepBounds
        <4> QED
          BY <1>3, <4>1
      <3>2. kk \in Indices /\ (kk - 1) * B < i /\ i <= kk * B
        BY <3>1, BlockSlotProps
      <3> QED
        BY <1>3, <3>2, MulSub1 DEF Indices
    <2> HIDE DEF kk
    <2>2. tab[r][c][kk] = Own
      <3> SUFFICES ASSUME tab[r][c][kk] # Own PROVE FALSE
        OBVIOUS
      <3>1. tab[r][c][kk] = None /\ kk \in StepIndices(Upper(r), top + Ahead[c])
        BY <1>4, <1>7, <2>1 DEF Appended, kk
      <3>2. kk * B > Upper(r) /\ kk * B > n[r]
        BY <1>3, <2>1, <3>1 DEF StepIndices
      <3>3. CASE (kk - 1) * B < UpperC(r, c)
        <4>1. kk \in StepIndices(n[r], UpperC(r, c))
          BY <1>8, <2>1, <3>2, <3>3 DEF StepIndices
        <4> QED
          BY <1>RR, <3>1, <4>1 DEF RunI, ResI
      <3>4. CASE ~((kk - 1) * B < UpperC(r, c))
        \* Past every position the steps reserve, kk's block starts past the device's
        \* progress, which i does not pass: no position i lies in it.
        <4> DEFINE first == (kk - 1) * B
        <4>1. first \in Nat /\ UpperC(r, c) \in Nat /\ Upper(r) \in Nat
              /\ Upper(r) <= UpperC(r, c)
          BY <1>3, <1>8, <2>1
        <4>2. i \in Nat /\ i <= DevN(r) /\ DevN(r) \in Nat /\ DevN(r) <= Upper(r)
          BY <1>3
        <4>3. first < i
          BY <2>1
        <4>4. UpperC(r, c) <= first
          BY <3>4, <4>1
        <4> HIDE DEF first
        <4> QED
          BY ONLY <4>1, <4>2, <4>3, <4>4
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <1>RR, <2>2 DEF RunI, OwnI, kk
  <1>18. LiveI(r)' /\ RetI(r)'
    <2>1. LiveI(r)'
      BY <1>RR, <1>1, <1>6 DEF RunI, LiveI
    <2>2. \A c \in Appended, i \in Indices : tab[r][c][i] # None => tab'[r][c][i] # None
      BY <1>4, <1>7, CellProps DEF Appended
    <2>3. \A c \in Appended, i \in 1 .. n[r] : BlockOf(i) \in Indices
      <3> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[r] PROVE BlockOf(i) \in Indices
        OBVIOUS
      <3>1. MaxAhead \in Nat /\ n[r] <= MaxLen
        BY <1>0, <1>3, MaxAheadProps, ReqTypes
      <3> QED
        BY <1>3, <3>1, BlockSlotProps
    <2>4. RetI(r)'
      BY <1>RR, <1>1, <2>2, <2>3 DEF RunI, RetI, Reads
    <2> QED
      BY <2>1, <2>4
  (* The positions a pick reserves lie past the reservation of the steps   *)
  (* in flight, so past the committed ones and inside every window.         *)
  <1>18a. \A c \in Appended, i \in Indices :
            tab'[r][c][i] # tab[r][c][i] => tab'[r][c][i] = Own /\ i * B > n[r]
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in Indices, tab'[r][c][i] # tab[r][c][i]
                 PROVE  tab'[r][c][i] = Own /\ i * B > n[r]
      OBVIOUS
    <2>1. c \in Contexts /\ i \in StepIndices(Upper(r), top + Ahead[c]) /\ tab'[r][c][i] = Own
      BY <1>4, <1>7 DEF Appended
    <2>2. i * B > Upper(r) /\ i \in Nat
      BY <2>1 DEF StepIndices, Indices
    <2> QED
      BY <1>3, <2>1, <2>2
  <1>18b. FillI(r)'
    <2> SUFFICES ASSUME r \notin NoWrite,
                        NEW c \in Appended, NEW i \in Indices, tab'[r][c][i] = Own
                 PROVE  \/ i * B > n[r]
                        \/ BlockKey(ver, c, Salt[r], rec[r], i) \in pubs \cup skipped
      BY <1>1 DEF FillI
    <2>1. CASE tab'[r][c][i] = tab[r][c][i]
      BY <1>RR, <2>1 DEF RunI, FillI
    <2>2. CASE tab'[r][c][i] # tab[r][c][i]
      BY <1>18a, <2>2
    <2> QED
      BY <2>1, <2>2
  <1>18c. WinI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in Indices, tab'[r][c][i] # None
                 PROVE  Window[c] = 0 \/ i * B > n[r] - Window[c]
      BY <1>1 DEF WinI
    <2>1. CASE tab'[r][c][i] = tab[r][c][i]
      BY <1>RR, <2>1 DEF RunI, WinI
    <2>2. CASE tab'[r][c][i] # tab[r][c][i]
      <3>1. i * B > n[r] /\ i \in Nat /\ Window[c] \in Nat
        BY <1>18a, <2>2 DEF Indices, Appended
      <3> QED
        BY <1>3, <3>1
    <2> QED
      BY <2>1, <2>2
  <1>19. \A x \in Requests \ {r} : RInv(x)'
    <2>1. \A x \in Requests \ {r} :
            /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
            /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ pval'[x] = pval[x]
            /\ lval'[x] = lval[x] /\ steps'[x] = steps[x]
      BY <1>1, <1>4
    <2> QED
      BY <1>1, <2>1, OthersFrame
  <1> QED
    <2>1. RInv(r)'
      BY <1>1, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>18b, <1>18c
         DEF RInv, RunI
    <2>2. \A x \in Requests : RInv(x)'
      BY <1>19, <2>1
    <2> QED
      BY <1>9, <1>10, <2>2, RInvIndInvPrime

THEOREM StepPick ==
  ASSUME IndInv, NEW r \in Requests, Pick(r)
  PROVE  IndInv'
  <1>1. PICK k \in 1 .. MaxBound :
          /\ Upper(r) + k <= MaxLen
          /\ tab' = [tab EXCEPT ![r] = PkTab(r, k)]
          /\ steps' = [steps EXCEPT ![r] = Append(steps[r], PkStep(r, k))]
    BY PickAction
  <1>2. k \in Nat /\ k >= 1
    BY Assumptions DEF Sizes
  <1> QED
    BY <1>1, <1>2, PickAction, StepReserve

THEOREM StepImport ==
  ASSUME IndInv, NEW r \in Requests, NEW d \in 1 .. MaxLen, Import(r, d)
  PROVE  IndInv'
  <1>1. n[r] \in Nat
    BY DEF IndInv, TypeInv
  <1>2. d - n[r] \in Nat /\ d - n[r] >= 1
    BY <1>1, ImportAction
  <1> QED
    BY <1>2, ImportAction, StepReserve

-----------------------------------------------------------------------------
(* Forward: the device computes the oldest step that has not run from its  *)
(* progress. FInputs, FM and FOut are the step's inputs, the positions     *)
(* that stood and the record they leave, computed from the device's record *)
(* dev through position top over the proposals ds.                         *)

FInputs(dev, top, ds) == IF top > Len(dev) THEN dev \o ds ELSE Prefix(dev, top)

FM(dev, top, ds) ==
    IF top > Len(dev) THEN Len(dev) + Accepted(FInputs(dev, top, ds), Len(dev), top) ELSE top

FOut(dev, top, ds) ==
    IF top < Len(dev) THEN dev
    ELSE Prefix(FInputs(dev, top, ds), FM(dev, top, ds))
           \o <<NextToken(Prefix(FInputs(dev, top, ds), FM(dev, top, ds)))>>

LEMMA ForwardFacts ==
  ASSUME NEW dev \in Seq(Vocab), NEW base \in Nat, NEW top \in Nat,
         base < top, base < Len(dev),
         NEW ds \in [1 .. (IF top > Len(dev) THEN top - Len(dev) ELSE 0) -> Vocab]
  PROVE  LET L == Len(dev)
             inputs == FInputs(dev, top, ds)
             m == FM(dev, top, ds)
             out == FOut(dev, top, ds)
         IN  /\ inputs \in Seq(Vocab) /\ Len(inputs) = top
             /\ m \in Nat /\ base < m /\ m <= top
             /\ out \in Seq(Vocab) /\ Len(out) >= L /\ m < Len(out)
             /\ Prefix(out, L) = dev
             /\ Prefix(out, m) = Prefix(inputs, m)
             /\ \A p \in (L + 1) .. Len(out) : out[p] = NextToken(Prefix(out, p - 1))
  <1> DEFINE L == Len(dev)
             inputs == FInputs(dev, top, ds)
             m == FM(dev, top, ds)
             out == FOut(dev, top, ds)
  <1>0. L \in Nat /\ base < L
    BY LenProperties
  <1>1. CASE top < L
    <2>1. ~(top > L) /\ inputs = Prefix(dev, top) /\ m = top /\ out = dev
      BY <1>0, <1>1 DEF FInputs, FM, FOut
    <2>2. inputs \in Seq(Vocab) /\ Len(inputs) = top
      BY <1>0, <1>1, <2>1, PrefixProps
    <2>3. Prefix(out, L) = dev
      BY <2>1, PrefixFull
    <2>4. Prefix(out, m) = Prefix(inputs, m)
      <3>1. Prefix(Prefix(dev, top), top) = Prefix(dev, top)
        BY <1>0, <1>1, PrefixOfPrefix
      <3> QED
        BY <2>1, <3>1
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4
  <1>2. CASE top = L
    <2>1. inputs = dev /\ m = L /\ out = dev \o <<NextToken(dev)>>
      <3>1. Prefix(dev, L) = dev
        BY PrefixFull
      <3>2. ~(top > L) /\ ~(top < L)
        BY <1>0, <1>2
      <3> QED
        BY <1>2, <3>1, <3>2 DEF FInputs, FM, FOut
    <2> DEFINE v == NextToken(dev)
    <2>2. v \in Vocab /\ out = Append(dev, v)
      BY <2>1, AppendIsConcat
    <2>3. out \in Seq(Vocab) /\ Len(out) = L + 1
          /\ (\A p \in 1 .. L : out[p] = dev[p]) /\ out[L + 1] = v
      BY <1>0, <2>2, AppendProperties
    <2>4. Prefix(out, L) = dev
      <3>1. Prefix(out, L) \in Seq(Vocab) /\ Len(Prefix(out, L)) = L
            /\ \A p \in 1 .. L : Prefix(out, L)[p] = out[p]
        BY <1>0, <2>3, PrefixProps
      <3> QED
        BY <1>0, <2>3, <3>1, SeqEqual
    <2>5. \A p \in (L + 1) .. Len(out) : out[p] = NextToken(Prefix(out, p - 1))
      BY <1>0, <2>3, <2>4
    <2> QED
      BY <1>0, <1>2, <2>1, <2>3, <2>4, <2>5, PrefixFull
  <1>3. CASE top > L
    <2>1. ds \in Seq(Vocab) /\ Len(ds) = top - L
      <3>1. top - L \in Nat /\ ds \in [1 .. (top - L) -> Vocab]
        BY <1>0, <1>3
      <3>2. ds = [q \in 1 .. (top - L) |-> ds[q]] /\ \A q \in 1 .. (top - L) : ds[q] \in Vocab
        BY <3>1
      <3>3. [q \in 1 .. (top - L) |-> ds[q]] \in Seq(Vocab)
        BY ONLY <3>1, <3>2, IsASeq
      <3>4. ds \in Seq(Vocab)
        BY ONLY <3>2, <3>3
      <3>5. Len(ds) \in Nat /\ DOMAIN ds = 1 .. Len(ds) /\ DOMAIN ds = 1 .. (top - L)
        BY <3>1, <3>4, LenProperties
      <3>6. Len(ds) = top - L
        <4>1. CASE Len(ds) < top - L
          <5>1. top - L \in 1 .. (top - L) /\ top - L \notin 1 .. Len(ds)
            BY <3>1, <3>5, <4>1
          <5> QED
            BY <3>5, <5>1
        <4>2. CASE top - L < Len(ds)
          <5>1. Len(ds) \in 1 .. Len(ds) /\ Len(ds) \notin 1 .. (top - L)
            BY <3>1, <3>5, <4>2
          <5> QED
            BY <3>5, <5>1
        <4> QED
          BY <3>1, <3>5, <4>1, <4>2
      <3> QED
        BY <3>4, <3>6
    <2>2. inputs = dev \o ds /\ inputs \in Seq(Vocab) /\ Len(inputs) = top /\ Prefix(inputs, L) = dev
      <3>1. inputs = dev \o ds
        BY <1>3 DEF FInputs
      <3> QED
        BY <1>0, <2>1, <3>1, PrefixConcat
    <2> DEFINE a == Accepted(inputs, L, top)
    <2>3. a \in 0 .. (top - L) /\ \A j \in 1 .. a : inputs[L + j] = NextToken(Prefix(inputs, L + j - 1))
      <3> DEFINE A == {u \in 0 .. (top - L) :
                         \A j \in 1 .. u : inputs[L + j] = NextToken(Prefix(inputs, L + j - 1))}
      <3>1. top - L \in Nat /\ 0 \in A /\ A \subseteq 0 .. (top - L) /\ A \in SUBSET Nat /\ A # {}
        BY <1>0, <1>3
      <3>2. IsFiniteSet(A)
        <4>1. IsFiniteSet(0 .. (top - L))
          BY ONLY <3>1, FS_Interval
        <4> QED
          BY ONLY <3>1, <4>1, FS_Subset
      <3>3. a = Max(A)
        BY DEF Accepted
      <3>4. a \in A
        BY ONLY <3>1, <3>2, <3>3, FiniteMaxProp
      <3> QED
        BY <3>4
    <2>4. m = L + a /\ base < m /\ m <= top /\ m \in Nat /\ L <= m
      <3>1. m = L + a
        BY <1>3 DEF FM
      <3> QED
        BY <1>0, <1>3, <2>3, <3>1
    <2> DEFINE pref == Prefix(inputs, m)
               v == NextToken(pref)
    <2>5. pref \in Seq(Vocab) /\ Len(pref) = m /\ v \in Vocab /\ out = Append(pref, v)
      <3>1. pref \in Seq(Vocab) /\ Len(pref) = m
        BY <2>2, <2>4, PrefixProps
      <3>2. v \in Vocab
        BY <3>1
      <3>3. ~(top < L) /\ out = pref \o <<v>>
        BY <1>0, <1>3 DEF FOut
      <3>4. Append(pref, v) = pref \o <<v>>
        BY ONLY <3>1, <3>2, AppendIsConcat
      <3> QED
        BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>6. out \in Seq(Vocab) /\ Len(out) = m + 1
          /\ (\A p \in 1 .. m : out[p] = pref[p]) /\ out[m + 1] = v
      BY <2>4, <2>5, AppendProperties
    <2>7. Prefix(out, m) = pref /\ Prefix(out, L) = dev
      <3>1. Prefix(out, m) \in Seq(Vocab) /\ Len(Prefix(out, m)) = m
            /\ \A p \in 1 .. m : Prefix(out, m)[p] = out[p]
        BY <2>4, <2>6, PrefixProps
      <3>2. \A p \in 1 .. m : Prefix(out, m)[p] = pref[p]
        BY <2>6, <3>1
      <3>3. Prefix(out, m) = pref
        BY ONLY <2>5, <3>1, <3>2, SeqEqual
      <3>4. Prefix(out, L) = Prefix(inputs, L)
        BY <1>0, <2>2, <2>4, <2>6, <3>3, PrefixAgree
      <3> QED
        BY <2>2, <3>3, <3>4
    <2>8. \A p \in (L + 1) .. Len(out) : out[p] = NextToken(Prefix(out, p - 1))
      <3> SUFFICES ASSUME NEW p \in (L + 1) .. Len(out)
                   PROVE  out[p] = NextToken(Prefix(out, p - 1))
        OBVIOUS
      <3>1. CASE p = m + 1
        BY <2>4, <2>6, <2>7, <3>1
      <3>2. CASE p <= m
        <4> DEFINE j == p - L
        <4>1. j \in 1 .. a /\ L + j = p /\ L + j - 1 = p - 1 /\ p \in 1 .. m
              /\ p - 1 \in Nat /\ p - 1 <= m
          BY <1>0, <2>3, <2>4, <3>2
        <4>2. inputs[p] = NextToken(Prefix(inputs, p - 1))
          BY <2>3, <4>1
        <4>3. out[p] = inputs[p] /\ Prefix(out, p - 1) = Prefix(inputs, p - 1)
          <5>1. Prefix(out, m) = Prefix(inputs, m) /\ m <= Len(out) /\ m <= Len(inputs)
            BY <2>2, <2>4, <2>6, <2>7
          <5> QED
            BY ONLY <2>2, <2>4, <2>6, <4>1, <5>1, PrefixAgree
        <4> QED
          BY <4>2, <4>3
      <3> QED
        BY <1>0, <2>4, <2>6, <3>1, <3>2
    <2> QED
      BY <1>0, <1>3, <2>2, <2>4, <2>6, <2>7, <2>8
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3

(* The step that runs, where it starts and ends, and what it writes. *)
FwI(r) == LastRan(r) + 1
FwS(r) == steps[r][FwI(r)]
FwTop(r) == DevN(r) + FwS(r).bound
FwDom(r) == 1 .. (IF FwTop(r) > Len(DevRec(r)) THEN FwTop(r) - Len(DevRec(r)) ELSE 0)

FwSeq(r, ds, p) ==
    IF FwTop(r) < Len(DevRec(r)) \/ p <= FM(DevRec(r), FwTop(r), ds)
    THEN FOut(DevRec(r), FwTop(r), ds)
    ELSE FInputs(DevRec(r), FwTop(r), ds) \o <<NextToken(FInputs(DevRec(r), FwTop(r), ds))>>

FwVal(r, ds, c, p) ==
    IF p <= FwTop(r) THEN PosContent(ver, c, FwSeq(r, ds, p), p) ELSE Draft(ver, c)

FwWrites(r, c, k, j) ==
    /\ c \in Appended
    /\ DevN(r) < (k - 1) * B + j
    /\ (k - 1) * B + j <= FwTop(r) + Ahead[c]

FwPval(r, ds) ==
    [c \in Contexts |-> [k \in Indices |-> [j \in Slots |->
        IF FwWrites(r, c, k, j) THEN FwVal(r, ds, c, (k - 1) * B + j) ELSE pval[r][c][k][j]]]]

FwLval(r, ds) ==
    [c \in Contexts |->
        IF c \in Overwritten /\ live[r][c]
        THEN StateAt(ver, c, FInputs(DevRec(r), FwTop(r), ds), FM(DevRec(r), FwTop(r), ds))
        ELSE lval[r][c]]

FwStep(r, ds) ==
    [FwS(r) EXCEPT !.fwd = TRUE, !.base = DevN(r), !.top = FwTop(r),
                   !.inputs = FInputs(DevRec(r), FwTop(r), ds),
                   !.m = FM(DevRec(r), FwTop(r), ds),
                   !.out = FOut(DevRec(r), FwTop(r), ds)]

LEMMA ForwardAction ==
  ASSUME NEW r \in Requests, Forward(r)
  PROVE  /\ FwI(r) <= Len(steps[r])
         /\ phase[r] = "running"
         /\ FwS(r).placed
         /\ \E ds \in [FwDom(r) -> Vocab] :
               /\ pval' = [pval EXCEPT ![r] = FwPval(r, ds)]
               /\ lval' = [lval EXCEPT ![r] = FwLval(r, ds)]
               /\ steps' = [steps EXCEPT ![r] = [steps[r] EXCEPT ![FwI(r)] = FwStep(r, ds)]]
         /\ UNCHANGED <<phase, rec, n, grp, tab, live, shared, ver, publishing, replaces,
                        faults, moves, preempts, forgets, ever, pubs, skipped>>
  <1>1. "PreemptStep" \notin Hazards /\ "ForwardUnplaced" \notin Hazards
        /\ "KeepLive" \notin Hazards
    BY Assumptions DEF Design
  <1> QED
    BY <1>1 DEF Forward, FwI, FwS, FwTop, FwDom, FwSeq, FwVal, FwWrites, FwPval, FwLval,
                FwStep, FInputs, FM, FOut

THEOREM StepForward ==
  ASSUME IndInv, NEW r \in Requests, Forward(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv /\ ReqInv /\ IsoInv /\ StepInv
    BY DEF IndInv
  <1>1. /\ FwI(r) <= Len(steps[r])
        /\ phase[r] = "running"
        /\ FwS(r).placed
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, shared, ver, publishing, replaces,
                       faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY ForwardAction
  <1>RR. RunI(r) /\ ReqI(r) /\ IsoI(r)
    <2>1. RInv(r)
      BY IndInvRInv
    <2> QED
      BY <1>1, <2>1 DEF RInv
  <1>2. PICK ds \in [FwDom(r) -> Vocab] :
          /\ pval' = [pval EXCEPT ![r] = FwPval(r, ds)]
          /\ lval' = [lval EXCEPT ![r] = FwLval(r, ds)]
          /\ steps' = [steps EXCEPT ![r] = [steps[r] EXCEPT ![FwI(r)] = FwStep(r, ds)]]
    BY ForwardAction
  <1> DEFINE i == FwI(r)
             s == FwS(r)
             base == DevN(r)
             top == FwTop(r)
             dev == DevRec(r)
             L == Len(dev)
             inputs == FInputs(dev, top, ds)
             m == FM(dev, top, ds)
             out == FOut(dev, top, ds)
             s2 == FwStep(r, ds)
  (* Where the step runs: from the device's progress, within the reservation. *)
  <1>3. /\ r \in Running
        /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
        /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab)
        /\ LastRan(r) \in 0 .. Len(steps[r]) /\ i = LastRan(r) + 1
        /\ i \in 1 .. Len(steps[r]) /\ s \in StepRec /\ ~s.fwd /\ s.placed
        /\ s.bound \in Nat /\ s.bound >= 1
        /\ base \in 0 .. MaxLen /\ base \in Nat /\ n[r] <= base /\ base < L
        /\ dev \in Seq(Vocab) /\ L \in Nat
        /\ top = base + s.bound /\ top \in Nat /\ base < top
        /\ top <= Upper(r) /\ top <= MaxLen /\ Upper(r) \in Nat
        /\ \A j \in 1 .. Len(steps[r]) : steps[r][j].fwd <=> j <= LastRan(r)
        /\ ds \in [1 .. (IF top > L THEN top - L ELSE 0) -> Vocab]
        /\ s = steps[r][i]
    <2>0. s = steps[r][i] /\ i = LastRan(r) + 1
      BY DEF FwS, FwI
    <2>1. r \in Running
      BY <1>1 DEF Running
    <2>2. steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab)
      BY <1>0, ReqTypes
    <2>3. LastRan(r) \in 0 .. Len(steps[r])
          /\ \A j \in 1 .. Len(steps[r]) : steps[r][j].fwd <=> j <= LastRan(r)
      BY <1>0, <2>1, RanPrefix
    <2>4. i \in 1 .. Len(steps[r]) /\ s \in StepRec /\ ~s.fwd /\ s.placed
          /\ s.bound \in Nat /\ s.bound >= 1
      <3>1. i \in 1 .. Len(steps[r])
        BY <1>1, <2>2, <2>3 DEF FwI
      <3> QED
        BY <1>1, <2>2, <2>3, <3>1, ElementOfSeq DEF StepRec, FwI, FwS
    <2>5. /\ base \in 0 .. MaxLen /\ dev \in Seq(Vocab) /\ L \in Nat
          /\ n[r] <= base /\ base < L
          /\ Upper(r) \in Nat /\ Upper(r) <= MaxLen /\ SumBounds(steps[r]) \in Nat
          /\ (LastRan(r) > 0 => base <= n[r] + SumBounds(SubSeq(steps[r], 1, LastRan(r))))
      <3>1. Upper(r) \in Nat /\ SumBounds(steps[r]) \in Nat
        BY <1>0, UpperProps
      <3>2. Upper(r) <= MaxLen
        BY <1>RR, <1>1 DEF ReqI
      <3>3. base \in 0 .. MaxLen /\ dev \in Seq(Vocab) /\ n[r] <= base /\ base < L
            /\ (LastRan(r) > 0 => base <= n[r] + SumBounds(SubSeq(steps[r], 1, LastRan(r))))
        BY <1>0, <2>1, RanStepBounds
      <3> QED
        BY <3>1, <3>2, <3>3, LenProperties
    <2>6. top <= n[r] + SumBounds(SubSeq(steps[r], 1, i)) /\ top <= Upper(r)
      <3>1. i - 1 = LastRan(r) /\ i \in 0 .. Len(steps[r])
        BY <2>3, <2>4 DEF FwI
      <3>2. SumBounds(SubSeq(steps[r], 1, i)) = SumBounds(SubSeq(steps[r], 1, LastRan(r))) + s.bound
            /\ SumBounds(SubSeq(steps[r], 1, i)) \in Nat
            /\ SumBounds(SubSeq(steps[r], 1, i)) <= SumBounds(steps[r])
        BY <2>2, <2>4, <3>1, SumBoundsSubSeqStep, SumBoundsPrefixLe DEF FwS
      <3>3. top = base + s.bound
        BY DEF FwTop
      <3>4. CASE LastRan(r) = 0
        <4>1. base = n[r] /\ SubSeq(steps[r], 1, 0) = <<>> /\ SumBounds(SubSeq(steps[r], 1, 0)) = 0
          BY <3>4, SubSeqEmpty, SumBoundsEmpty DEF DevN
        <4> QED
          BY <2>2, <2>4, <2>5, <3>2, <3>3, <3>4, <4>1 DEF Upper
      <3>5. CASE LastRan(r) > 0
        <4>1. SumBounds(SubSeq(steps[r], 1, LastRan(r))) \in Nat
          BY <2>2, <2>3, SumBoundsPrefixLe
        <4> QED
          BY <2>2, <2>4, <2>5, <3>2, <3>3, <3>5, <4>1 DEF Upper
      <3> QED
        BY <2>3, <3>4, <3>5
    <2>7. ds \in [1 .. (IF top > L THEN top - L ELSE 0) -> Vocab]
      BY <1>2 DEF FwDom
    <2>8. top = base + s.bound
      BY DEF FwTop
    <2>9. top \in Nat /\ base < top /\ top <= MaxLen /\ base \in Nat
      BY <2>4, <2>5, <2>6, <2>8
    <2> QED
      BY <2>0, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9
  (* The previous step's progress, which this one runs from. *)
  <1>4. /\ (i = 1 => base = n[r] /\ dev = rec[r])
        /\ (i # 1 => i - 1 \in 1 .. Len(steps[r]) /\ base = steps[r][i - 1].m
                     /\ dev = steps[r][i - 1].out)
    BY <1>3 DEF DevN, DevRec
  <1>5. /\ inputs \in Seq(Vocab) /\ Len(inputs) = top
        /\ m \in Nat /\ base < m /\ m <= top
        /\ out \in Seq(Vocab) /\ Len(out) >= L /\ m < Len(out)
        /\ Prefix(out, L) = dev
        /\ Prefix(out, m) = Prefix(inputs, m)
        /\ \A p \in (L + 1) .. Len(out) : out[p] = NextToken(Prefix(out, p - 1))
    <2>1. base \in Nat /\ top \in Nat /\ base < top /\ base < Len(dev) /\ dev \in Seq(Vocab)
          /\ ds \in [1 .. (IF top > Len(dev) THEN top - Len(dev) ELSE 0) -> Vocab]
      BY <1>3
    <2> QED
      BY <2>1, ForwardFacts
  <1> HIDE DEF i, s, base, top, dev, L, inputs, m, out
  <1>6. /\ s2 \in StepRec
        /\ s2.bound = s.bound /\ s2.placed = s.placed /\ s2.fwd
        /\ s2.base = base /\ s2.top = top /\ s2.inputs = inputs /\ s2.m = m /\ s2.out = out
    <2>1. base \in 0 .. MaxLen /\ top \in 0 .. MaxLen /\ m \in 0 .. MaxLen
      BY <1>3, <1>5
    <2> QED
      BY <1>3, <1>5, <2>1 DEF FwStep, StepRec, s, base, top, inputs, m, out, dev
  <1> HIDE DEF s2
  <1>7. /\ steps'[r] \in Seq(StepRec) /\ Len(steps'[r]) = Len(steps[r])
        /\ \A j \in 1 .. Len(steps[r]) : steps'[r][j] = IF j = i THEN s2 ELSE steps[r][j]
        /\ \A x \in Requests \ {r} : steps'[x] = steps[x]
        /\ pval'[r] = FwPval(r, ds) /\ lval'[r] = FwLval(r, ds)
        /\ \A x \in Requests \ {r} : pval'[x] = pval[x] /\ lval'[x] = lval[x]
    <2>1. /\ steps'[r] = [steps[r] EXCEPT ![i] = s2]
          /\ \A x \in Requests \ {r} : steps'[x] = steps[x]
          /\ pval'[r] = FwPval(r, ds) /\ lval'[r] = FwLval(r, ds)
          /\ \A x \in Requests \ {r} : pval'[x] = pval[x] /\ lval'[x] = lval[x]
      BY <1>0, <1>2 DEF TypeInv, i, s2
    <2>2. /\ steps'[r] \in Seq(StepRec)
          /\ Len(steps'[r]) = Len(steps[r])
          /\ \A j \in 1 .. Len(steps[r]) : steps'[r][j] = IF j = i THEN s2 ELSE steps[r][j]
      BY <1>3, <1>6, <2>1, ExceptSeq
    <2> QED
      BY <2>1, <2>2
  <1>8. /\ SumBounds(steps'[r]) = SumBounds(steps[r])
        /\ Upper(r)' = Upper(r)
        /\ \A c \in Contexts : UpperC(r, c)' = UpperC(r, c)
    <2>1. \A j \in 1 .. Len(steps[r]) : steps'[r][j].bound = steps[r][j].bound
      BY <1>3, <1>6, <1>7
    <2>2. SumBounds(steps'[r]) = SumBounds(steps[r])
      BY <1>3, <1>7, <2>1, SumBoundsExt
    <2>3. steps'[r] # <<>> /\ steps[r] # <<>>
      BY <1>3, <1>7, EmptySeq
    <2> QED
      BY <1>1, <2>2, <2>3 DEF Upper, UpperC
  <1>9. /\ Ran(r)' = 1 .. i /\ LastRan(r)' = i
        /\ DevN(r)' = m /\ DevRec(r)' = out
        /\ \A j \in 1 .. Len(steps[r]) : steps'[r][j].fwd <=> j <= i
    <2>1. \A j \in 1 .. Len(steps[r]) : steps'[r][j].fwd <=> j <= i
      BY <1>3, <1>6, <1>7 DEF i
    <2>2. Ran(r)' = 1 .. i
      BY <1>3, <1>7, <2>1 DEF Ran
    <2>3. i \in Nat /\ i >= 1
      BY <1>3
    <2>4. LastRan(r)' = i
      <3>1. 1 .. i # {}
        BY <2>3
      <3>2. Max(1 .. i) = i
        BY <2>3, MaxInterval
      <3> QED
        BY <2>2, <3>1, <3>2 DEF LastRan
    <2>5. steps'[r][i] = s2
      BY <1>3, <1>7
    <2> QED
      BY <1>1, <1>6, <2>1, <2>2, <2>3, <2>4, <2>5 DEF DevN, DevRec
  (* A step writes only positions the request reserved privately. *)
  <1>10. \A c \in Contexts, k \in Indices, j \in Slots :
           FwWrites(r, c, k, j) => tab[r][c][k] = Own
    <2> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, NEW j \in Slots,
                        FwWrites(r, c, k, j)
                 PROVE  tab[r][c][k] = Own
      OBVIOUS
    <2>1. c \in Appended /\ base < (k - 1) * B + j /\ (k - 1) * B + j <= top + Ahead[c]
      BY DEF FwWrites, base, top
    <2>2. Ahead[c] \in Nat /\ top + Ahead[c] <= UpperC(r, c) /\ UpperC(r, c) \in Nat
      <3>1. steps[r] # <<>>
        BY <1>3, EmptySeq
      <3> QED
        BY <1>3, <3>1, MaxAheadProps DEF UpperC
    <2>3. k \in StepIndices(n[r], UpperC(r, c))
      <3>1. k \in StepIndices(base, top + Ahead[c])
        BY <1>3, <2>1, <2>2, IndexPosInStep
      <3>2. k \in Indices /\ (k - 1) * B < top + Ahead[c] /\ k * B > base
        BY <3>1 DEF StepIndices
      <3>3. k \in Nat /\ (k - 1) * B \in Nat /\ k * B \in Nat
        BY <1>3, <3>2, MulSub1 DEF Indices
      <3>4. (k - 1) * B < UpperC(r, c) /\ k * B > n[r]
        BY ONLY <1>3, <2>2, <3>2, <3>3
      <3> QED
        BY <3>2, <3>4 DEF StepIndices
    <2> QED
      BY <1>RR, <2>1, <2>3 DEF RunI, ResI
  <1>11. \A c \in Contexts, k \in Indices, j \in Slots :
           FwPval(r, ds)[c][k][j] =
               IF FwWrites(r, c, k, j) THEN FwVal(r, ds, c, (k - 1) * B + j) ELSE pval[r][c][k][j]
    BY DEF FwPval
  <1>12. \A c \in Contexts, p \in Nat : FwVal(r, ds, c, p) \in Val
    <2> SUFFICES ASSUME NEW c \in Contexts, NEW p \in Nat PROVE FwVal(r, ds, c, p) \in Val
      OBVIOUS
    <2>1. FwSeq(r, ds, p) \in Seq(Vocab)
      <3>1. NextToken(inputs) \in Vocab /\ inputs \o <<NextToken(inputs)>> \in Seq(Vocab)
        <4>1. NextToken(inputs) \in Vocab /\ <<NextToken(inputs)>> \in Seq(Vocab)
          BY <1>5
        <4> QED
          BY <1>5, <4>1, ConcatProperties
      <3> QED
        BY <1>5, <3>1 DEF FwSeq, inputs, out, m, top, dev
    <2>2. ver \in Nat
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1, <2>2, ValProps DEF FwVal
  <1>13. TypeInv'
    <2>1. FwPval(r, ds) \in [Contexts -> [Indices -> [Slots -> Val]]]
      <3>1. pval[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
        BY <1>0, ReqTypes
      <3>2. \A c \in Contexts, k \in Indices, j \in Slots : (k - 1) * B + j \in Nat
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, NEW j \in Slots
                     PROVE  (k - 1) * B + j \in Nat
          OBVIOUS
        <4>1. k \in Nat /\ k >= 1 /\ j \in Nat
          BY DEF Indices, Slots
        <4> QED
          BY <4>1, MulSub1
      <3>3. \A c \in Contexts, k \in Indices, j \in Slots : FwPval(r, ds)[c][k][j] \in Val
        BY <1>11, <1>12, <3>1, <3>2
      <3>4. \A c \in Contexts, k \in Indices :
              FwPval(r, ds)[c][k] = [j \in Slots |-> FwPval(r, ds)[c][k][j]]
        BY DEF FwPval
      <3>5. \A c \in Contexts, k \in Indices : FwPval(r, ds)[c][k] \in [Slots -> Val]
        BY <3>3, <3>4
      <3>6. \A c \in Contexts : FwPval(r, ds)[c] = [k \in Indices |-> FwPval(r, ds)[c][k]]
        BY DEF FwPval
      <3>7. \A c \in Contexts : FwPval(r, ds)[c] \in [Indices -> [Slots -> Val]]
        BY <3>5, <3>6
      <3>8. FwPval(r, ds) = [c \in Contexts |-> FwPval(r, ds)[c]]
        BY DEF FwPval
      <3> QED
        BY <3>7, <3>8
    <2>2. FwLval(r, ds) \in [Contexts -> Val]
      <3>1. lval[r] \in [Contexts -> Val] /\ ver \in Nat
        BY <1>0, ReqTypes DEF TypeInv
      <3>2. \A c \in Contexts : StateAt(ver, c, inputs, m) \in Val
        BY <1>5, <3>1, ValProps
      <3> QED
        BY <3>1, <3>2 DEF FwLval, inputs, m, top, dev
    <2>3. pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
          /\ lval' \in [Requests -> [Contexts -> Val]]
      BY <1>0, <1>2, <2>1, <2>2 DEF TypeInv
    <2>4. steps' \in [Requests -> Seq(StepRec)] /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      BY <1>0, <1>2, <1>7 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>3, <2>4 DEF TypeInv
  <1>14. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>15. ReqI(r)'
    <2>1. \A c \in Appended : lval'[r][c] = Nothing
      <3>1. \A c \in Appended : FwLval(r, ds)[c] = lval[r][c]
        BY AppendedDisjointOverwritten DEF FwLval, Appended
      <3> QED
        BY <1>RR, <1>1, <1>7, <3>1 DEF ReqI
    <2> QED
      BY <1>RR, <1>1, <1>8, <2>1 DEF ReqI
  <1>16. IsoI(r)'
    <2>1. \A c \in Contexts, k \in Indices : tab[r][c][k] # Own => pval'[r][c][k] = pval[r][c][k]
      <3> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, tab[r][c][k] # Own
                   PROVE  pval'[r][c][k] = pval[r][c][k]
        OBVIOUS
      <3>1. \A j \in Slots : pval'[r][c][k][j] = pval[r][c][k][j]
        BY <1>7, <1>10, <1>11
      <3>2. pval'[r][c][k] = [j \in Slots |-> pval'[r][c][k][j]]
        BY <1>7 DEF FwPval
      <3>3. pval[r][c][k] = [j \in Slots |-> pval[r][c][k][j]]
        <4>1. pval[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
          BY <1>0, ReqTypes
        <4> QED
          BY <4>1
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <1>RR, <1>1, <2>1 DEF IsoI, SaltI, Found, Lookup
  <1>17. StepI(r)'
    <2>1. \A i2, j \in 1 .. Len(steps'[r]) : (j < i2 /\ steps'[r][i2].fwd) => steps'[r][j].fwd
      BY <1>3, <1>7, <1>9
    <2>2. \A j \in 1 .. Len(steps'[r]) : steps'[r][j].fwd => steps'[r][j].placed
      <3> SUFFICES ASSUME NEW j \in 1 .. Len(steps'[r]), steps'[r][j].fwd
                   PROVE  steps'[r][j].placed
        OBVIOUS
      <3>1. CASE j = i
        BY <1>3, <1>6, <1>7, <3>1 DEF s
      <3>2. CASE j # i
        BY <1>RR, <1>7, <3>2 DEF RunI, StepI
      <3> QED
        BY <3>1, <3>2
    <2>3. \A j \in 1 .. Len(steps'[r]) :
            steps'[r][j].fwd =>
                LET t == steps'[r][j]
                    prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                    prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
                IN
                /\ t.base = prevN
                /\ t.top = t.base + t.bound
                /\ t.base < t.m /\ t.m <= t.top
                /\ Len(t.inputs) = t.top
                /\ Len(t.out) >= Len(prevRec)
                /\ t.m < Len(t.out)
                /\ Prefix(t.out, Len(prevRec)) = prevRec
                /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
                /\ \A p \in (Len(prevRec) + 1) .. Len(t.out) :
                       t.out[p] = NextToken(Prefix(t.out, p - 1))
      <3> SUFFICES ASSUME NEW j \in 1 .. Len(steps'[r]), steps'[r][j].fwd
                   PROVE  LET t == steps'[r][j]
                              prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                              prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
                          IN
                          /\ t.base = prevN
                          /\ t.top = t.base + t.bound
                          /\ t.base < t.m /\ t.m <= t.top
                          /\ Len(t.inputs) = t.top
                          /\ Len(t.out) >= Len(prevRec)
                          /\ t.m < Len(t.out)
                          /\ Prefix(t.out, Len(prevRec)) = prevRec
                          /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
                          /\ \A p \in (Len(prevRec) + 1) .. Len(t.out) :
                                 t.out[p] = NextToken(Prefix(t.out, p - 1))
        OBVIOUS
      <3>0. j \in 1 .. Len(steps[r]) /\ j <= i
        BY <1>7, <1>9
      <3>1. CASE j = i
        <4>1. steps'[r][j] = s2
          BY <1>7, <3>1
        <4>2. /\ (IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m) = base
              /\ (IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out) = dev
          <5>1. j # 1 => steps'[r][j - 1] = steps[r][j - 1]
            BY <1>3, <1>4, <1>7, <3>1
          <5> QED
            BY <1>1, <1>4, <3>1, <5>1
        <4>3. s2.top = s2.base + s2.bound
          BY <1>3, <1>6 DEF top, base, s
        <4> QED
          BY <1>3, <1>5, <1>6, <4>1, <4>2, <4>3 DEF L
      <3>2. CASE j < i
        <4>1. steps'[r][j] = steps[r][j] /\ steps[r][j].fwd
          BY <1>3, <1>7, <3>0, <3>2
        <4>2. j # 1 => j - 1 \in 1 .. Len(steps[r]) /\ steps'[r][j - 1] = steps[r][j - 1]
          BY <1>3, <1>7, <3>0, <3>2
        <4> QED
          BY <1>RR, <1>1, <3>0, <4>1, <4>2 DEF RunI, StepI
      <3> QED
        BY <1>3, <3>0, <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3 DEF StepI
  <1>18. ResI(r)' /\ OwnBI(r)' /\ RefI(r)' /\ RetI(r)'
    BY <1>RR, <1>1, <1>8 DEF RunI, ResI, OwnBI, RefI, RetI, Reads, Appended
  <1>18a. FillI(r)' /\ WinI(r)'
    BY <1>RR, <1>1 DEF RunI, FillI, WinI, Appended
  <1>19. OwnI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW p \in 1 .. m, tab[r][c][BlockOf(p)] = Own
                 PROVE  pval'[r][c][BlockOf(p)][SlotOf(p)] = PosContent(ver, c, out, p)
      BY <1>1, <1>9 DEF OwnI
    <2> DEFINE kk == BlockOf(p)
               jj == SlotOf(p)
    <2>1. p \in Nat /\ p >= 1 /\ kk \in Indices /\ jj \in Slots /\ (kk - 1) * B + jj = p
      <3>1. MaxAhead \in Nat
        BY MaxAheadProps
      <3>2. p <= MaxLen + MaxAhead
        BY <1>3, <1>5, <3>1
      <3> QED
        BY <1>5, <3>2, BlockSlotProps
    <2>2. c \in Contexts /\ After[c] \in Nat /\ After[c] <= 1 /\ ver \in Nat
      BY <1>0, AfterProps DEF Appended, TypeInv
    <2> HIDE DEF kk, jj
    <2>3. pval'[r][c][kk][jj] =
            IF FwWrites(r, c, kk, jj) THEN FwVal(r, ds, c, p) ELSE pval[r][c][kk][jj]
      BY <1>7, <1>11, <2>1, <2>2
    <2>4. CASE p <= base
      <3>1. ~FwWrites(r, c, kk, jj)
        BY <1>3, <2>1, <2>4 DEF FwWrites, base
      <3>2. pval[r][c][kk][jj] = PosContent(ver, c, dev, p)
        <4>1. p \in 1 .. DevN(r)
          BY <1>3, <2>1, <2>4 DEF base
        <4> QED
          BY <1>RR, <4>1 DEF RunI, OwnI, kk, jj, dev
      <3>3. PosContent(ver, c, dev, p) = PosContent(ver, c, out, p)
        <4>1. p + After[c] <= Len(dev)
          BY <1>3, <2>1, <2>2, <2>4 DEF L
        <4> QED
          BY <1>3, <1>5, <2>1, <2>2, <4>1, PosContentExtend DEF L
      <3> QED
        BY <2>3, <3>1, <3>2, <3>3 DEF kk, jj
    <2>5. CASE ~(p <= base)
      <3>1. FwWrites(r, c, kk, jj)
        <4>1. Ahead[c] \in Nat
          BY MaxAheadProps DEF Appended
        <4> QED
          BY <1>3, <1>5, <2>1, <2>5, <4>1 DEF FwWrites, base, top
      <3>2. FwVal(r, ds, c, p) = PosContent(ver, c, out, p)
        <4>1. p <= top /\ p <= m
          BY <1>5, <2>1
        <4>2. FwSeq(r, ds, p) = out
          BY <4>1 DEF FwSeq, out, m, top, dev
        <4> QED
          BY <4>1, <4>2 DEF FwVal, top
      <3> QED
        BY <2>3, <3>1, <3>2 DEF kk, jj
    <2> QED
      BY <2>4, <2>5
  <1>20. LiveI(r)'
    <2> SUFFICES ASSUME NEW c \in Overwritten
                 PROVE  lval'[r][c] = StateAt(ver, c, out, m)
      BY <1>1, <1>9 DEF LiveI
    <2>1. c \in Contexts /\ live[r][c]
      BY <1>RR, <1>1 DEF ReqI, Overwritten
    <2>2. lval'[r][c] = StateAt(ver, c, inputs, m)
      BY <1>7, <2>1 DEF FwLval, inputs, m, top, dev
    <2> QED
      BY <1>5, <2>2 DEF StateAt
  <1>21. \A x \in Requests \ {r} : RInv(x)'
    <2>1. \A x \in Requests \ {r} :
            /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
            /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ pval'[x] = pval[x]
            /\ lval'[x] = lval[x] /\ steps'[x] = steps[x]
      BY <1>1, <1>7
    <2> QED
      BY <1>1, <2>1, OthersFrame
  <1> QED
    <2>1. RInv(r)'
      BY <1>1, <1>15, <1>16, <1>17, <1>18, <1>18a, <1>19, <1>20 DEF RInv, RunI
    <2>2. \A x \in Requests : RInv(x)'
      BY <1>21, <2>1
    <2> QED
      BY <1>13, <1>14, <2>2, RInvIndInvPrime

=============================================================================
