----------------------------- MODULE ContextStep1 -----------------------------
(***************************************************************************)
(* Inductive step of IndInv for Admit, Pick, and Forward.                  *)
(***************************************************************************)
EXTENDS ContextProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* Admit(r)                                                                *)

THEOREM StepAdmit ==
  ASSUME IndInv, NEW r \in Requests, Admit(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>0f. FcnInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE g == grp[r]
             d == Start(r, g)
             mapped(c, k) ==
               IF Kind[c] = "append"
               THEN IF k * B <= d
                       /\ (Window[c] = 0 \/ k * B > d - Window[c])
                       /\ Found(g, BlockKey(ver, c, rec[r], k))
                    THEN TheBlock(g, BlockKey(ver, c, rec[r], k)) ELSE None
               ELSE IF d > 0 /\ k * B = d
                    THEN TheBlock(g, SnapKey(ver, c, rec[r], d)) ELSE None
  <1> HIDE DEF mapped
  <1>1. /\ phase[r] = "waiting"
        /\ ~step[r].on
        /\ Room(g, Cardinality(Overwritten))
        /\ UNCHANGED <<rec, grp, step, ver, faults, moves, preempts, ever>>
    BY DEF Admit
  <1>2. PICK f \in [Overwritten -> FreeBlocks] :
          /\ Injective(f)
          /\ phase' = [phase EXCEPT ![r] = "running"]
          /\ n' = [n EXCEPT ![r] = d]
          /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> mapped(c, k)]]]
          /\ live' = [live EXCEPT ![r] = [c \in Contexts |-> IF c \in Overwritten THEN f[c] ELSE None]]
          /\ bstate' = [b \in Blocks |-> IF \E c \in Overwritten : f[c] = b THEN "private" ELSE bstate[b]]
          /\ bval' = [b \in Blocks |->
                         IF \E c \in Overwritten : f[c] = b
                         THEN LET c == CHOOSE c \in Overwritten : f[c] = b IN
                              [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], d) ELSE Nothing]
                         ELSE bval[b]]
          /\ bgrp' = [b \in Blocks |-> IF \E c \in Overwritten : f[c] = b THEN g ELSE bgrp[b]]
          /\ bkey' = bkey
    <2>1. "MapDeepest" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>2. PICK f \in [Overwritten -> FreeBlocks] :
            /\ Injective(f)
            /\ LET from(c) == IF "MapDeepest" \in Hazards THEN Deepest(r, g, c) ELSE d
                   m2(c, k) ==
                     IF Kind[c] = "append"
                     THEN IF k * B <= d
                             /\ (Window[c] = 0 \/ k * B > d - Window[c])
                             /\ Found(g, BlockKey(ver, c, rec[r], k))
                          THEN TheBlock(g, BlockKey(ver, c, rec[r], k)) ELSE None
                     ELSE IF from(c) > 0 /\ k * B = from(c)
                          THEN TheBlock(g, SnapKey(ver, c, rec[r], from(c))) ELSE None
               IN
               /\ phase' = [phase EXCEPT ![r] = "running"]
               /\ n' = [n EXCEPT ![r] = d]
               /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> m2(c, k)]]]
               /\ live' = [live EXCEPT ![r] = [c \in Contexts |-> IF c \in Overwritten THEN f[c] ELSE None]]
               /\ bstate' = [b \in Blocks |-> IF \E c \in Overwritten : f[c] = b THEN "private" ELSE bstate[b]]
               /\ bval' = [b \in Blocks |->
                              IF \E c \in Overwritten : f[c] = b
                              THEN LET c == CHOOSE c \in Overwritten : f[c] = b IN
                                   [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], from(c)) ELSE Nothing]
                              ELSE bval[b]]
               /\ bgrp' = [b \in Blocks |-> IF \E c \in Overwritten : f[c] = b THEN g ELSE bgrp[b]]
               /\ bkey' = bkey
      BY ONLY Admit(r), Zenon DEF Admit
    <2>3. \A c \in Contexts, k \in Indices :
            (IF Kind[c] = "append"
             THEN IF k * B <= d
                     /\ (Window[c] = 0 \/ k * B > d - Window[c])
                     /\ Found(g, BlockKey(ver, c, rec[r], k))
                  THEN TheBlock(g, BlockKey(ver, c, rec[r], k)) ELSE None
             ELSE IF (IF "MapDeepest" \in Hazards THEN Deepest(r, g, c) ELSE d) > 0
                     /\ k * B = (IF "MapDeepest" \in Hazards THEN Deepest(r, g, c) ELSE d)
                  THEN TheBlock(g, SnapKey(ver, c, rec[r], IF "MapDeepest" \in Hazards THEN Deepest(r, g, c) ELSE d)) ELSE None)
            = mapped(c, k)
      BY <2>1 DEF mapped
    <2>4. \A b \in Blocks :
            (IF \E c \in Overwritten : f[c] = b
             THEN LET c == CHOOSE c \in Overwritten : f[c] = b IN
                  [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], IF "MapDeepest" \in Hazards THEN Deepest(r, g, c) ELSE d) ELSE Nothing]
             ELSE bval[b])
            = (IF \E c \in Overwritten : f[c] = b
               THEN LET c == CHOOSE c \in Overwritten : f[c] = b IN
                    [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], d) ELSE Nothing]
               ELSE bval[b])
      BY <2>1
    <2>5a. tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> mapped(c, k)]]]
      BY <2>1, <2>2, <2>3
    <2>5b. bval' = [b \in Blocks |->
                       IF \E c \in Overwritten : f[c] = b
                       THEN LET c == CHOOSE c \in Overwritten : f[c] = b IN
                            [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], d) ELSE Nothing]
                       ELSE bval[b]]
      BY <2>1, <2>2, <2>4
    <2> QED
      BY <2>2, <2>5a, <2>5b
  <1>3. /\ d \in Depths(r)
        /\ \A c \in Contexts : Reaches(r, g, c, d)
        /\ d \in 0 .. MaxLen
        /\ d < Len(rec[r]) /\ d < MaxLen
        /\ d % B = 0
    <2> DEFINE D == {x \in Depths(r) : \A c \in Contexts : Reaches(r, g, c, x)}
    <2>1. Len(rec[r]) \in Nat /\ Len(rec[r]) >= 1 /\ Len(rec[r]) <= MaxLen
      BY <1>1 DEF TypeInv
    <2>2. 0 \in Depths(r)
      <3>1. 0 \in Nat /\ B \in Nat /\ B >= 1 /\ 0 \in 0 .. (B - 1) /\ 0 = 0 * B + 0
        OBVIOUS
      <3>2. 0 % B = 0
        BY <3>1, DivModUnique
      <3> QED
        BY <2>1, <3>2 DEF Depths
    <2>3. \A c \in Contexts : Reaches(r, g, c, 0)
      <3> SUFFICES ASSUME NEW c \in Contexts PROVE Reaches(r, g, c, 0)
        OBVIOUS
      <3>1. 0 \div B = 0
        OBVIOUS
      <3> QED
        BY <3>1 DEF Reaches
    <2>4. 0 \in D /\ D \subseteq 0 .. (Len(rec[r]) - 1) /\ D \subseteq Nat
      BY <2>1, <2>2, <2>3 DEF Depths
    <2>4a. D \in SUBSET Nat /\ D # {}
      BY ONLY <2>4
    <2>5. IsFiniteSet(D)
      <3>1. IsFiniteSet(0 .. (Len(rec[r]) - 1))
        BY ONLY <2>1, FS_Interval
      <3> QED
        BY ONLY <2>4, <3>1, FS_Subset
    <2>6. d = Max(D)
      <3>1. "MapDeepest" \notin Hazards
        BY ONLY Assumptions DEF Design
      <3>2. {d0 \in Depths(r) : \A c \in Contexts : Reaches(r, g, c, d0)} = D
        OBVIOUS
      <3> QED
        BY <3>1, <3>2 DEF Start
    <2>7. d \in D
      BY ONLY <2>4a, <2>5, <2>6, FiniteMaxProp
    <2> QED
      BY <2>1, <2>7 DEF Depths
  <1>4. \A c \in Contexts, k \in Indices :
          mapped(c, k) # None =>
            /\ mapped(c, k) \in Blocks
            /\ bstate[mapped(c, k)] = "shared"
            /\ bgrp[mapped(c, k)] = g
            /\ c \in Appended =>
                  /\ k * B <= d
                  /\ (Window[c] = 0 \/ k * B > d - Window[c])
                  /\ Found(g, BlockKey(ver, c, rec[r], k))
                  /\ mapped(c, k) = TheBlock(g, BlockKey(ver, c, rec[r], k))
                  /\ bval[mapped(c, k)] = KeyContent(BlockKey(ver, c, rec[r], k))
            /\ c \in Overwritten =>
                  /\ d > 0 /\ k * B = d
                  /\ Found(g, SnapKey(ver, c, rec[r], d))
                  /\ mapped(c, k) = TheBlock(g, SnapKey(ver, c, rec[r], d))
    <2> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, mapped(c, k) # None
                 PROVE  /\ mapped(c, k) \in Blocks
                        /\ bstate[mapped(c, k)] = "shared"
                        /\ bgrp[mapped(c, k)] = g
                        /\ c \in Appended =>
                              /\ k * B <= d
                              /\ (Window[c] = 0 \/ k * B > d - Window[c])
                              /\ Found(g, BlockKey(ver, c, rec[r], k))
                              /\ mapped(c, k) = TheBlock(g, BlockKey(ver, c, rec[r], k))
                              /\ bval[mapped(c, k)] = KeyContent(BlockKey(ver, c, rec[r], k))
                        /\ c \in Overwritten =>
                              /\ d > 0 /\ k * B = d
                              /\ Found(g, SnapKey(ver, c, rec[r], d))
                              /\ mapped(c, k) = TheBlock(g, SnapKey(ver, c, rec[r], d))
      OBVIOUS
    <2>1. CASE Kind[c] = "append"
      <3>1. c \in Appended /\ c \notin Overwritten
        BY <2>1 DEF Appended, Overwritten
      <3>2. k * B <= d /\ (Window[c] = 0 \/ k * B > d - Window[c])
            /\ Found(g, BlockKey(ver, c, rec[r], k))
            /\ mapped(c, k) = TheBlock(g, BlockKey(ver, c, rec[r], k))
        BY <2>1 DEF mapped
      <3> QED
        BY <3>1, <3>2, TheBlockProps
    <2>2. CASE Kind[c] # "append"
      <3>1. c \in Overwritten /\ c \notin Appended
        BY <2>2 DEF Appended, Overwritten
      <3>2. d > 0 /\ k * B = d /\ mapped(c, k) = TheBlock(g, SnapKey(ver, c, rec[r], d))
        BY <2>2 DEF mapped
      <3>3. Found(g, SnapKey(ver, c, rec[r], d))
        BY <1>3, <2>2, <3>2 DEF Reaches
      <3> QED
        BY <3>1, <3>2, <3>3, TheBlockProps
    <2> QED
      BY <2>1, <2>2
  <1>5. \A b \in Blocks : (\E c \in Overwritten : f[c] = b) => bstate[b] = "free"
    BY <1>2 DEF FreeBlocks
  <1>6. \A c \in Overwritten :
          /\ f[c] \in Blocks /\ f[c] # None
          /\ bstate[f[c]] = "free"
          /\ bstate'[f[c]] = "private"
          /\ bgrp'[f[c]] = g
          /\ bkey'[f[c]] = Nothing
          /\ bval'[f[c]] = [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], d) ELSE Nothing]
          /\ \A c2 \in Overwritten : f[c2] = f[c] => c2 = c
    <2> SUFFICES ASSUME NEW c \in Overwritten
                 PROVE  /\ f[c] \in Blocks /\ f[c] # None
                        /\ bstate[f[c]] = "free"
                        /\ bstate'[f[c]] = "private"
                        /\ bgrp'[f[c]] = g
                        /\ bkey'[f[c]] = Nothing
                        /\ bval'[f[c]] = [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], d) ELSE Nothing]
                        /\ \A c2 \in Overwritten : f[c2] = f[c] => c2 = c
      OBVIOUS
    <2>1. f[c] \in FreeBlocks /\ f[c] \in Blocks /\ bstate[f[c]] = "free"
      BY <1>2 DEF FreeBlocks
    <2>2. \A c2 \in Overwritten : f[c2] = f[c] => c2 = c
      BY <1>2 DEF Injective
    <2>3. (CHOOSE c2 \in Overwritten : f[c2] = f[c]) = c
      BY <2>2
    <2>4. bkey[f[c]] = Nothing
      BY <2>1 DEF BlockInv
    <2>5. \E c2 \in Overwritten : f[c2] = f[c]
      OBVIOUS
    <2>6. bstate'[f[c]] = "private" /\ bgrp'[f[c]] = g /\ bkey'[f[c]] = Nothing
      BY <1>2, <2>1, <2>4, <2>5
    <2>6a. bval'[f[c]] =
             (LET c2 == CHOOSE c2 \in Overwritten : f[c2] = f[c] IN
              [j \in Slots |-> IF j = 1 THEN StateAt(ver, c2, rec[r], d) ELSE Nothing])
      BY <1>2, <2>1, <2>5
    <2>7. bval'[f[c]] = [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], d) ELSE Nothing]
      BY <2>3, <2>6a
    <2> QED
      BY <2>1, <2>2, <2>6, <2>7
  <1>7. \A b \in Blocks : bstate[b] # "free" =>
          bstate'[b] = bstate[b] /\ bgrp'[b] = bgrp[b] /\ bkey'[b] = bkey[b] /\ bval'[b] = bval[b]
    BY <1>2, <1>5
  <1>8. TypeInv'
    <2>1. \A b \in Blocks : DOMAIN bval'[b] = Slots
      BY <1>2
    <2>2. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
      <3>1. [c \in Contexts |-> [k \in Indices |-> mapped(c, k)]]
              \in [Contexts -> [Indices -> Blocks \cup {None}]]
        BY <1>4
      <3> QED
        BY <1>2, <3>1
    <2>3. live' \in [Requests -> [Contexts -> Blocks \cup {None}]]
      <3>1. [c \in Contexts |-> IF c \in Overwritten THEN f[c] ELSE None]
              \in [Contexts -> Blocks \cup {None}]
        BY <1>6
      <3> QED
        BY <1>2, <3>1
    <2>4. /\ phase' \in [Requests -> {"waiting", "running", "done"}]
          /\ n' \in [Requests -> 0 .. MaxLen]
          /\ bstate' \in [Blocks -> {"free", "private", "shared"}]
          /\ bgrp' \in [Blocks -> Groups \cup {None}]
          /\ DOMAIN bkey' = Blocks
          /\ DOMAIN bval' = Blocks
      <3>1. phase' \in [Requests -> {"waiting", "running", "done"}] /\ n' \in [Requests -> 0 .. MaxLen]
        BY <1>2, <1>3
      <3>2. bstate' \in [Blocks -> {"free", "private", "shared"}] /\ bgrp' \in [Blocks -> Groups \cup {None}]
        BY <1>2
      <3>3. DOMAIN bkey' = Blocks /\ DOMAIN bval' = Blocks
        BY <1>2
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>5. \A x \in Requests : phase'[x] # "done" => Len(rec'[x]) <= MaxLen
      BY <1>1, <1>2 DEF TypeInv
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5 DEF TypeInv
  <1>9. BlockInv'
    <2> SUFFICES ASSUME NEW b \in Blocks
                 PROVE  /\ bstate'[b] = "free" => bgrp'[b] = None /\ bkey'[b] = Nothing /\ bval'[b] = Blank
                        /\ bstate'[b] # "free" => bgrp'[b] \in Groups
                        /\ bstate'[b] = "private" => bkey'[b] = Nothing
                        /\ bstate'[b] = "shared" => ValidKey(bkey[b])' /\ bval'[b] = KeyContent(bkey'[b])
      BY DEF BlockInv
    <2>1. CASE \E c \in Overwritten : f[c] = b
      <3>1. PICK c \in Overwritten : f[c] = b
        BY <2>1
      <3> QED
        BY <3>1, <1>6
    <2>2. CASE ~\E c \in Overwritten : f[c] = b
      BY <2>2, <1>1, <1>2 DEF BlockInv, ValidKey
    <2> QED
      BY <2>1, <2>2
  <1>10. ReqInv'
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ phase'[x] # "running" =>
                              n'[x] = 0 /\ ~step'[x].on /\ tab'[x] = Empty /\ live'[x] = NoLive
                        /\ phase'[x] = "running" =>
                              /\ n'[x] < Len(rec'[x])
                              /\ n'[x] < MaxLen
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
                                        /\ k * B > n'[x] => bstate'[tab'[x][c][k]] = "private"
                              /\ ~step'[x].on =>
                                    \A c \in Appended, k \in Indices :
                                        tab'[x][c][k] # None => (k - 1) * B < n'[x]
      BY DEF ReqInv
    <2>1. CASE x = r
      <3>1. phase'[r] = "running" /\ n'[r] = d /\ ~step'[r].on /\ grp'[r] = g /\ rec'[r] = rec[r]
        BY <1>1, <1>2
      <3>2. \A c \in Appended : live'[r][c] = None
        BY <1>2, AppendedDisjointOverwritten DEF Appended
      <3>3. \A c \in Overwritten :
              /\ live'[r][c] \in Blocks /\ bstate'[live'[r][c]] = "private" /\ bgrp'[live'[r][c]] = g
              /\ \A k \in Indices : tab'[r][c][k] # None =>
                    bstate'[tab'[r][c][k]] = "shared" /\ bgrp'[tab'[r][c][k]] = g
        <4>1. \A c \in Overwritten :
                live'[r][c] = f[c] /\ live'[r][c] \in Blocks
                /\ bstate'[live'[r][c]] = "private" /\ bgrp'[live'[r][c]] = g
          BY <1>2, <1>6 DEF Overwritten
        <4>2. \A c \in Overwritten, k \in Indices :
                tab'[r][c][k] # None =>
                  bstate'[tab'[r][c][k]] = "shared" /\ bgrp'[tab'[r][c][k]] = g
          <5> SUFFICES ASSUME NEW c \in Overwritten, NEW k \in Indices, tab'[r][c][k] # None
                       PROVE  bstate'[tab'[r][c][k]] = "shared" /\ bgrp'[tab'[r][c][k]] = g
            OBVIOUS
          <5>1. tab'[r][c][k] = mapped(c, k)
            BY <1>2 DEF Overwritten
          <5>2. mapped(c, k) \in Blocks /\ bstate[mapped(c, k)] = "shared" /\ bgrp[mapped(c, k)] = g
            BY <5>1, <1>4 DEF Overwritten
          <5> QED
            BY <5>1, <5>2, <1>7
        <4> QED
          BY <4>1, <4>2
      <3>4. \A c \in Appended, k \in Indices :
              tab'[r][c][k] # None =>
                /\ bstate'[tab'[r][c][k]] # "free"
                /\ bgrp'[tab'[r][c][k]] = g
                /\ k * B <= d
                /\ (k - 1) * B < d
        <4> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] # None
                     PROVE  /\ bstate'[tab'[r][c][k]] # "free"
                            /\ bgrp'[tab'[r][c][k]] = g
                            /\ k * B <= d
                            /\ (k - 1) * B < d
          OBVIOUS
        <4>1. tab'[r][c][k] = mapped(c, k)
          BY <1>2 DEF Appended
        <4>2. mapped(c, k) \in Blocks /\ bstate[mapped(c, k)] = "shared"
              /\ bgrp[mapped(c, k)] = g /\ k * B <= d
          BY <4>1, <1>4 DEF Appended
        <4>3. (k - 1) * B \in Nat /\ k * B \in Nat /\ k * B = (k - 1) * B + B /\ (k - 1) * B < d
          BY ONLY <1>3, <4>2, Assumptions, MulSub1 DEF Sizes, Indices
        <4> QED
          BY <4>1, <4>2, <4>3, <1>7
      <3>5. \A c \in Appended, k \in Indices : tab'[r][c][k] # None => ~(k * B > d)
        BY <1>3, <3>4, MulNonNeg DEF Indices
      <3> QED
        BY <2>1, <1>3, <3>1, <3>2, <3>3, <3>4, <3>5
    <2>2. CASE x # r
      <3>1. phase'[x] = phase[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x] /\ rec'[x] = rec[x]
            /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ step'[x] = step[x]
        BY <2>2, <1>1, <1>2
      <3>2. phase[x] = "running" =>
              /\ \A c \in Overwritten :
                    /\ live[x][c] \in Blocks /\ bstate'[live[x][c]] = "private" /\ bgrp'[live[x][c]] = grp[x]
                    /\ \A k \in Indices : tab[x][c][k] # None =>
                          bstate'[tab[x][c][k]] = "shared" /\ bgrp'[tab[x][c][k]] = grp[x]
              /\ \A c \in Appended, k \in Indices :
                    tab[x][c][k] # None =>
                      /\ bstate'[tab[x][c][k]] # "free"
                      /\ bgrp'[tab[x][c][k]] = grp[x]
                      /\ k * B > n[x] => bstate'[tab[x][c][k]] = "private"
        <4> SUFFICES ASSUME phase[x] = "running"
                     PROVE  /\ \A c \in Overwritten :
                                  /\ live[x][c] \in Blocks /\ bstate'[live[x][c]] = "private" /\ bgrp'[live[x][c]] = grp[x]
                                  /\ \A k \in Indices : tab[x][c][k] # None =>
                                        bstate'[tab[x][c][k]] = "shared" /\ bgrp'[tab[x][c][k]] = grp[x]
                            /\ \A c \in Appended, k \in Indices :
                                  tab[x][c][k] # None =>
                                    /\ bstate'[tab[x][c][k]] # "free"
                                    /\ bgrp'[tab[x][c][k]] = grp[x]
                                    /\ k * B > n[x] => bstate'[tab[x][c][k]] = "private"
          OBVIOUS
        <4>1. \A c \in Contexts, k \in Indices : tab[x][c][k] # None => tab[x][c][k] \in Blocks
          OBVIOUS
        <4> QED
          BY <4>1, <1>7 DEF ReqInv, Appended, Overwritten
      <3> QED
        BY <2>2, <3>1, <3>2 DEF ReqInv
    <2> QED
      BY <2>1, <2>2
  <1>11. StepInv'
    <2> SUFFICES ASSUME NEW x \in Requests, step'[x].on
                 PROVE  /\ phase'[x] = "running"
                        /\ step'[x].base = n'[x]
                        /\ step'[x].base < step'[x].top
                        /\ step'[x].top <= MaxLen
                        /\ Len(step'[x].inputs) = step'[x].top
                        /\ Prefix(step'[x].inputs, Min(Len(rec'[x]), step'[x].top))
                               = Prefix(rec'[x], Min(Len(rec'[x]), step'[x].top))
                        /\ \A c \in Appended : step'[x].blk[c] = tab'[x][c]
                        /\ \A c \in Appended, k \in Indices :
                              tab'[x][c][k] # None => (k - 1) * B < step'[x].top
                        /\ \A c \in Appended, k \in StepIndices(step'[x].base, step'[x].top) :
                              tab'[x][c][k] # None /\ bstate'[tab'[x][c][k]] = "private"
      BY DEF StepInv
    <2>1. x # r
      BY <1>1
    <2>2. phase'[x] = phase[x] /\ n'[x] = n[x] /\ rec'[x] = rec[x]
          /\ tab'[x] = tab[x] /\ step'[x] = step[x]
      BY <2>1, <1>1, <1>2
    <2>3. \A c \in Appended, k \in StepIndices(step[x].base, step[x].top) :
            tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = "private"
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(step[x].base, step[x].top)
                   PROVE  tab[x][c][k] \in Blocks /\ bstate'[tab[x][c][k]] = "private"
        OBVIOUS
      <3>1. tab[x][c][k] # None /\ bstate[tab[x][c][k]] = "private"
        BY <2>2 DEF StepInv
      <3>2. tab[x][c][k] \in Blocks
        BY <3>1 DEF Appended, StepIndices
      <3> QED
        BY <3>1, <3>2, <1>7
    <2> QED
      BY <2>2, <2>3 DEF StepInv, StepIndices
  <1>12. ContentInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, i \in 1 .. n'[x] :
                              tab'[x][c][BlockOf(i)] # None =>
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, rec'[x], i)
                        /\ step'[x].on /\ step'[x].fwd =>
                              \A c \in Appended, i \in (step'[x].base + 1) .. step'[x].top :
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, step'[x].inputs, i)
                        /\ \A c \in Overwritten :
                              IF step'[x].on /\ step'[x].fwd
                              THEN bval'[live'[x][c]][1] = StateAt(ver', c, step'[x].inputs, step'[x].top)
                              ELSE bval'[live'[x][c]][1] = StateAt(ver', c, rec'[x], n'[x])
      BY DEF ContentInv
    <2>1. CASE x = r
      <3>1. ~step'[r].on /\ n'[r] = d /\ rec'[r] = rec[r] /\ ver' = ver
        BY <1>1, <1>2
      <3>2. \A c \in Appended, i \in 1 .. d :
              tab'[r][c][BlockOf(i)] # None =>
                bval'[tab'[r][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, rec[r], i)
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. d,
                            tab'[r][c][BlockOf(i)] # None
                     PROVE  bval'[tab'[r][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, rec[r], i)
          OBVIOUS
        <4> DEFINE k == BlockOf(i)
                   j == SlotOf(i)
                   b == tab'[r][c][k]
        <4>1. i \in Nat /\ i >= 1 /\ i <= MaxLen
          BY <1>3
        <4>2. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = i
          BY <4>1, BlockSlotProps
        <4>3. b = mapped(c, k)
          BY <1>2, <4>2 DEF Appended
        <4>4. b \in Blocks /\ bstate[b] = "shared" /\ k * B <= d
              /\ bval[b] = KeyContent(BlockKey(ver, c, rec[r], k))
          BY <4>2, <4>3, <1>4 DEF Appended
        <4>5. bval'[b] = bval[b]
          BY <4>4, <1>7
        <4>6. k * B <= Len(rec[r])
          BY <4>2, <4>4, <1>3, MulNonNeg DEF Indices
        <4>7. KeyContent(BlockKey(ver, c, rec[r], k))[j] = PosContent(ver, c, rec[r], (k - 1) * B + j)
          <5>1. ver \in 1 .. ver
            OBVIOUS
          <5> QED
            BY <4>2, <4>6, <5>1, BlockKeyContent
        <4> QED
          BY <4>2, <4>4, <4>5, <4>7
      <3>3. \A c \in Overwritten : bval'[live'[r][c]][1] = StateAt(ver, c, rec[r], d)
        <4> SUFFICES ASSUME NEW c \in Overwritten
                     PROVE  bval'[live'[r][c]][1] = StateAt(ver, c, rec[r], d)
          OBVIOUS
        <4>1. 1 \in Slots
          BY DEF Slots
        <4>2. live'[r][c] = f[c]
          BY <1>2 DEF Overwritten
        <4> QED
          BY <4>1, <4>2, <1>6
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3
    <2>2. CASE x # r
      <3>1. x \in Running /\ x \in Requests /\ n[x] \in 0 .. MaxLen
            /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ ver' = ver
            /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ step'[x] = step[x]
        BY <2>2, <1>1, <1>2 DEF Running, TypeInv
      <3>2. \A c \in Appended, i \in 1 .. n[x] :
              tab[x][c][BlockOf(i)] # None => bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[x], tab[x][c][BlockOf(i)] # None
                     PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
          OBVIOUS
        <4>1. BlockOf(i) \in Indices
          <5>1. i \in Nat /\ i >= 1 /\ i <= MaxLen
            BY ONLY <3>1, Assumptions DEF Sizes
          <5> QED
            BY ONLY <5>1, BlockSlotProps
        <4>2. tab[x][c][BlockOf(i)] \in Blocks /\ bstate[tab[x][c][BlockOf(i)]] # "free"
          BY <3>1, <4>1 DEF ReqInv, Running, Appended
        <4> QED
          BY <4>2, <1>7
      <3>3. step[x].on /\ step[x].fwd =>
              \A c \in Appended, i \in (step[x].base + 1) .. step[x].top :
                bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        <4> SUFFICES ASSUME step[x].on /\ step[x].fwd,
                            NEW c \in Appended, NEW i \in (step[x].base + 1) .. step[x].top
                     PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
          OBVIOUS
        <4>1. BlockOf(i) \in StepIndices(step[x].base, step[x].top)
          BY <3>1, StepIndicesMem DEF Running
        <4>2. tab[x][c][BlockOf(i)] \in Blocks /\ bstate[tab[x][c][BlockOf(i)]] = "private"
          BY <3>1, <4>1 DEF StepInv, StepIndices, Running, Appended
        <4> QED
          BY <4>2, <1>7
      <3>4. \A c \in Overwritten : bval'[live[x][c]] = bval[live[x][c]]
        <4> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live[x][c]] = bval[live[x][c]]
          OBVIOUS
        <4>1. live[x][c] \in Blocks /\ bstate[live[x][c]] = "private"
          BY <3>1 DEF ReqInv, Running
        <4> QED
          BY <4>1, <1>7
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3, <3>4 DEF ContentInv
    <2> QED
      BY <2>1, <2>2
  <1>13. RetainedInv'
    <2> SUFFICES ASSUME NEW x \in Running', NEW c \in Appended, NEW i \in 1 .. n'[x],
                        Reads(x, c, i)'
                 PROVE  tab'[x][c][BlockOf(i)] # None
      BY DEF RetainedInv
    <2>1. CASE x = r
      <3> DEFINE k == BlockOf(i)
      <3>1. n'[r] = d /\ i \in 1 .. d /\ i <= MaxLen /\ i >= 1 /\ i \in Nat
        BY <2>1, <1>2, <1>3
      <3>2. k \in Indices /\ (k - 1) * B < i /\ i <= k * B
        BY <3>1, BlockSlotProps
      <3>3. k \in 1 .. (d \div B) /\ k * B <= d
        <4> DEFINE q == d \div B
        <4>1. d \in Nat /\ d % B = 0 /\ i <= d
          BY <1>3, <3>1
        <4>2. q \in Nat /\ q * B = d
          BY <4>1, DivModDef
        <4> HIDE DEF q
        <4>3. k \in Nat /\ k >= 1 /\ k - 1 \in Nat /\ (k - 1) * B \in Nat /\ (k - 1) * B < d
          BY ONLY <3>1, <3>2, <4>1, Assumptions, MulSub1 DEF Sizes, Indices
        <4>4. k <= q
          <5> SUFFICES ASSUME k > q PROVE FALSE
            BY <4>2, <4>3
          <5>0. k > q
            OBVIOUS
          <5>1. k - 1 >= q
            BY ONLY <4>2, <4>3, <5>0
          <5>2. (k - 1) * B >= q * B
            <6>1. CASE k - 1 = q
              BY ONLY <4>1, <4>2, <6>1
            <6>2. CASE k - 1 > q
              BY ONLY <4>2, <4>3, <6>2, Assumptions, MulStrictStep DEF Sizes
            <6> QED
              BY ONLY <4>2, <4>3, <5>1, <6>1, <6>2
          <5> QED
            BY ONLY <4>2, <4>3, <5>2, Assumptions, MulNonNeg DEF Sizes
        <4>5. k * B <= d
          <5>1. CASE k = q
            BY <4>2, <5>1
          <5>2. CASE k < q
            BY ONLY <4>2, <4>3, <5>2, Assumptions, MulStrictStep, MulNonNeg DEF Sizes
          <5> QED
            BY ONLY <4>2, <4>3, <4>4, <5>1, <5>2
        <4> QED
          BY ONLY <4>2, <4>3, <4>4, <4>5 DEF q
      <3>4. Window[c] = 0 \/ k * B > d - Window[c]
        <4>1. k * B \in Nat /\ Window[c] \in Nat /\ i \in Nat /\ d \in Nat
          BY ONLY <1>3, <3>1, <3>2, Assumptions, MulNonNeg DEF Sizes, Indices, Appended
        <4> QED
          BY <2>1, <3>1, <3>2, <4>1 DEF Reads
      <3>5. Found(g, BlockKey(ver, c, rec[r], k))
        BY <1>3, <3>3, <3>4 DEF Reaches, Appended
      <3>6. tab'[r][c][k] = TheBlock(g, BlockKey(ver, c, rec[r], k))
        BY <1>2, <3>2, <3>3, <3>4, <3>5 DEF Appended, mapped
      <3>7. TheBlock(g, BlockKey(ver, c, rec[r], k)) \in Blocks
        BY <3>5, TheBlockProps
      <3> QED
        BY <2>1, <3>6, <3>7
    <2>2. CASE x # r
      <3>1. x \in Running /\ n'[x] = n[x] /\ tab'[x] = tab[x]
        BY <2>2, <1>2 DEF Running
      <3> QED
        BY <2>2, <3>1 DEF RetainedInv, Reads
    <2> QED
      BY <2>1, <2>2
  <1>14. PrivUnique'
    <2>1. \A x \in Requests : x # r =>
            \A b \in Blocks : Holds(x, b)' <=> Holds(x, b)
      <3> SUFFICES ASSUME NEW x \in Requests, x # r, NEW b \in Blocks
                   PROVE  Holds(x, b)' <=> Holds(x, b)
        OBVIOUS
      <3>1. tab'[x] = tab[x] /\ live'[x] = live[x]
        BY <1>2
      <3> QED
        BY <3>1 DEF Holds
    <2>2. \A b \in Blocks : bstate[b] = "free" => \A x \in Requests : ~Holds(x, b)
      <3> SUFFICES ASSUME NEW b \in Blocks, bstate[b] = "free", NEW x \in Requests, Holds(x, b)
                   PROVE  FALSE
        OBVIOUS
      <3>1. b \in Held(x)
        BY HoldsInHeld
      <3>2. phase[x] = "running"
        BY <3>1 DEF Held, ReqInv, Empty, NoLive
      <3>3. \/ \E c \in Contexts, k \in Indices : tab[x][c][k] = b
            \/ \E c \in Contexts : live[x][c] = b
        BY DEF Holds
      <3>4. \A c \in Contexts : c \in Appended \/ c \in Overwritten
        BY AppendedDisjointOverwritten
      <3> QED
        BY <3>2, <3>3, <3>4 DEF ReqInv
    <2>3. \A b \in Blocks : Holds(r, b)' =>
            (\E c \in Overwritten : f[c] = b) \/ bstate[b] = "shared"
      <3> SUFFICES ASSUME NEW b \in Blocks, Holds(r, b)'
                   PROVE  (\E c \in Overwritten : f[c] = b) \/ bstate[b] = "shared"
        OBVIOUS
      <3>1. CASE \E c \in Contexts, k \in Indices : tab'[r][c][k] = b
        <4>1. PICK c \in Contexts, k \in Indices : tab'[r][c][k] = b
          BY <3>1
        <4>2. tab'[r][c][k] = mapped(c, k) /\ mapped(c, k) # None
          BY <1>2, <4>1
        <4> QED
          BY <4>1, <4>2, <1>4
      <3>2. CASE \E c \in Contexts : live'[r][c] = b
        <4>1. PICK c \in Contexts : live'[r][c] = b
          BY <3>2
        <4>2. c \in Overwritten /\ f[c] = b
          BY <1>2, <4>1
        <4> QED
          BY <4>2
      <3> QED
        BY <3>1, <3>2 DEF Holds
    <2>4. \A b \in Blocks : bstate'[b] = "private" =>
            \A r1, r2 \in Requests : Holds(r1, b)' /\ Holds(r2, b)' => r1 = r2
      <3> SUFFICES ASSUME NEW b \in Blocks, bstate'[b] = "private",
                          NEW r1 \in Requests, NEW r2 \in Requests,
                          Holds(r1, b)', Holds(r2, b)'
                   PROVE  r1 = r2
        OBVIOUS
      <3>1. CASE \E c \in Overwritten : f[c] = b
        <4>1. bstate[b] = "free"
          BY <3>1, <1>5
        <4>2. \A x \in Requests : x # r => ~Holds(x, b)'
          BY <2>1, <2>2, <4>1
        <4> QED
          BY <4>2
      <3>2. CASE ~\E c \in Overwritten : f[c] = b
        <4>1. bstate[b] = "private"
          BY <3>2, <1>2
        <4>2. ~Holds(r, b)'
          BY <3>2, <4>1, <2>3
        <4>3. r1 # r /\ r2 # r
          BY <4>2
        <4> QED
          BY <2>1, <4>1, <4>3 DEF PrivUnique
      <3> QED
        BY <3>1, <3>2
    <2>5. \A x \in Requests :
            /\ \A c1, c2 \in Appended, k1, k2 \in Indices :
                  tab'[x][c1][k1] # None /\ tab'[x][c1][k1] = tab'[x][c2][k2]
                      /\ bstate'[tab'[x][c1][k1]] = "private"
                      => c1 = c2 /\ k1 = k2
            /\ \A c1, c2 \in Overwritten :
                  live'[x][c1] # None /\ live'[x][c1] = live'[x][c2] => c1 = c2
            /\ \A c1 \in Overwritten, c2 \in Contexts, k \in Indices :
                  live'[x][c1] # None => live'[x][c1] # tab'[x][c2][k]
      <3> SUFFICES ASSUME NEW x \in Requests
                   PROVE  /\ \A c1, c2 \in Appended, k1, k2 \in Indices :
                                tab'[x][c1][k1] # None /\ tab'[x][c1][k1] = tab'[x][c2][k2]
                                    /\ bstate'[tab'[x][c1][k1]] = "private"
                                    => c1 = c2 /\ k1 = k2
                          /\ \A c1, c2 \in Overwritten :
                                live'[x][c1] # None /\ live'[x][c1] = live'[x][c2] => c1 = c2
                          /\ \A c1 \in Overwritten, c2 \in Contexts, k \in Indices :
                                live'[x][c1] # None => live'[x][c1] # tab'[x][c2][k]
        OBVIOUS
      <3>1. CASE x = r
        <4>1. \A c \in Contexts, k \in Indices :
                tab'[r][c][k] # None => bstate'[tab'[r][c][k]] = "shared"
          <5> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, tab'[r][c][k] # None
                       PROVE  bstate'[tab'[r][c][k]] = "shared"
            OBVIOUS
          <5>1. tab'[r][c][k] = mapped(c, k)
            BY <1>2
          <5> QED
            BY <5>1, <1>4, <1>7
        <4>2. \A c1, c2 \in Overwritten :
                live'[r][c1] # None /\ live'[r][c1] = live'[r][c2] => c1 = c2
          BY <1>2, <1>6 DEF Overwritten
        <4>3. \A c1 \in Overwritten, c2 \in Contexts, k \in Indices :
                live'[r][c1] # None => live'[r][c1] # tab'[r][c2][k]
          <5> SUFFICES ASSUME NEW c1 \in Overwritten, NEW c2 \in Contexts, NEW k \in Indices,
                              live'[r][c1] = tab'[r][c2][k]
                       PROVE  FALSE
            OBVIOUS
          <5>1. bstate'[live'[r][c1]] = "private" /\ live'[r][c1] # None
            BY <1>2, <1>6 DEF Overwritten
          <5>2. bstate'[tab'[r][c2][k]] = "shared"
            BY <4>1, <5>1
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <3>1, <4>1, <4>2, <4>3 DEF Appended
      <3>2. CASE x # r
        <4>1. tab'[x] = tab[x] /\ live'[x] = live[x]
          BY <3>2, <1>2
        <4>2. \A c1, c2 \in Appended, k1, k2 \in Indices :
                tab[x][c1][k1] # None /\ bstate'[tab[x][c1][k1]] = "private"
                  => bstate[tab[x][c1][k1]] = "private"
          <5> SUFFICES ASSUME NEW c1 \in Appended, NEW k1 \in Indices,
                              tab[x][c1][k1] # None, bstate'[tab[x][c1][k1]] = "private"
                       PROVE  bstate[tab[x][c1][k1]] = "private"
            OBVIOUS
          <5>1. Holds(x, tab[x][c1][k1]) /\ tab[x][c1][k1] \in Blocks
            BY DEF Holds, Appended
          <5>2. bstate[tab[x][c1][k1]] # "free"
            BY <2>2, <5>1
          <5> QED
            BY <5>1, <5>2, <1>7
        <4> QED
          BY <3>2, <4>1, <4>2 DEF PrivUnique
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>4, <2>5 DEF PrivUnique
  <1>15. Bounded'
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
        BY <1>8, <3>1, FS_CardinalityType DEF Used, TypeInv
    <2>1. CASE g0 = g
      <3> DEFINE Im == {f[c] : c \in Overwritten}
      <3>1. U2 \subseteq U1 \cup Im
        BY <1>2, <2>1
      <3>2. f \in [Overwritten -> Blocks]
        <4>1. \A c \in Overwritten : f[c] \in Blocks
          BY <1>6
        <4> QED
          BY <1>2, <4>1
      <3>3a. IsFiniteSet(Im) /\ Cardinality(Im) <= Cardinality(Overwritten)
        BY ONLY <3>2, AppendedDisjointOverwritten, CardImageBound
      <3>3b. IsFiniteSet(U1 \cup Im) /\ Cardinality(U1 \cup Im) <= Cardinality(U1) + Cardinality(Im)
        BY ONLY <2>0, <3>3a, CardUnionBound
      <3>3c. Cardinality(U2) <= Cardinality(U1 \cup Im)
        BY ONLY <3>1, <3>3b, FS_Subset
      <3>3d. Cardinality(U1) \in Nat /\ Cardinality(U2) \in Nat /\ Cardinality(Im) \in Nat
             /\ Cardinality(Overwritten) \in Nat /\ Cardinality(U1 \cup Im) \in Nat
        BY ONLY <2>0, <3>3a, <3>3b, AppendedDisjointOverwritten, FS_CardinalityType
      <3>3e. Cardinality(U2) <= Cardinality(U1) + Cardinality(Overwritten)
        BY ONLY <3>3a, <3>3b, <3>3c, <3>3d
      <3>3. Used(g0)' <= Used(g) + Cardinality(Overwritten)
        BY ONLY <2>1, <3>3e DEF Used
      <3>4. Used(g) + Cardinality(Overwritten) <= Cap[g]
        BY <1>1 DEF Room
      <3> QED
        BY ONLY <2>0, <2>1, <3>3, <3>3d, <3>4
    <2>2. CASE g0 # g
      <3>1. U2 \subseteq U1
        BY <1>2, <2>2
      <3>2. Used(g0)' <= Used(g0)
        BY ONLY <2>0, <3>1, FS_Subset DEF Used
      <3>3. Used(g0) <= Cap[g0]
        BY ONLY <1>0, <2>0 DEF Bounded
      <3> QED
        BY ONLY <2>0, <3>2, <3>3
    <2> QED
      BY <2>1, <2>2
  <1>16. FcnInv'
    BY ONLY <1>0f, <1>1, <1>2 DEF FcnInv
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16 DEF IndInv

-----------------------------------------------------------------------------
(* Pick(r)                                                                 *)

THEOREM StepPick ==
  ASSUME IndInv, NEW r \in Requests, Pick(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>0f. FcnInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE L == Len(rec[r])
  <1>1. /\ phase[r] = "running" /\ ~step[r].on
        /\ UNCHANGED <<bkey, bval, phase, rec, n, grp, live, ver, faults, moves, preempts, ever>>
    BY DEF Pick
  <1>2. PICK k \in 1 .. (MaxLen - n[r]), d \in 0 .. MaxDrafts :
          LET top == n[r] + k
              need == {x \in Appended \X StepIndices(n[r], top) : tab[r][x[1]][x[2]] = None}
          IN /\ IF d = 0 THEN top <= L ELSE top = L + d
             /\ Room(grp[r], Cardinality(need))
             /\ \E ds \in [1 .. d -> Vocab], f \in [need -> FreeBlocks] :
                  /\ Injective(f)
                  /\ LET t == [c \in Contexts |-> [i \in Indices |->
                                 IF <<c, i>> \in need THEN f[<<c, i>>] ELSE tab[r][c][i]]]
                     IN
                     /\ tab' = [tab EXCEPT ![r] = t]
                     /\ step' = [step EXCEPT ![r] =
                           [on |-> TRUE, base |-> n[r], top |-> top,
                            inputs |-> Prefix(rec[r], Min(L, top)) \o ds,
                            fwd |-> FALSE,
                            blk |-> [c \in Appended |-> t[c]]]]
                  /\ bstate' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN "private" ELSE bstate[b]]
                  /\ bgrp' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN grp[r] ELSE bgrp[b]]
                  /\ UNCHANGED <<bkey, bval>>
    BY ONLY Pick(r), Zenon DEF Pick
  <1> DEFINE top == n[r] + k
             need == {x \in Appended \X StepIndices(n[r], top) : tab[r][x[1]][x[2]] = None}
  <1>3. PICK ds \in [1 .. d -> Vocab], f \in [need -> FreeBlocks] :
          /\ Injective(f)
          /\ LET t == [c \in Contexts |-> [i \in Indices |->
                         IF <<c, i>> \in need THEN f[<<c, i>>] ELSE tab[r][c][i]]]
             IN
             /\ tab' = [tab EXCEPT ![r] = t]
             /\ step' = [step EXCEPT ![r] =
                   [on |-> TRUE, base |-> n[r], top |-> top,
                    inputs |-> Prefix(rec[r], Min(L, top)) \o ds,
                    fwd |-> FALSE,
                    blk |-> [c \in Appended |-> t[c]]]]
          /\ bstate' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN "private" ELSE bstate[b]]
          /\ bgrp' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN grp[r] ELSE bgrp[b]]
          /\ UNCHANGED <<bkey, bval>>
    BY <1>2, Zenon
  <1>4. /\ n[r] < L /\ n[r] < MaxLen /\ L <= MaxLen
        /\ n[r] < top /\ top <= MaxLen
        /\ ds \in Seq(Vocab) /\ Len(ds) = d
        /\ Prefix(rec[r], Min(L, top)) \o ds \in Seq(Vocab)
        /\ Len(Prefix(rec[r], Min(L, top)) \o ds) = top
        /\ Prefix(Prefix(rec[r], Min(L, top)) \o ds, Min(L, top)) = Prefix(rec[r], Min(L, top))
    <2>1. n[r] < L /\ n[r] < MaxLen /\ L <= MaxLen
      BY <1>1 DEF ReqInv
    <2>2. n[r] < top /\ top <= MaxLen
      BY <1>2, <2>1
    <2>3. ds \in Seq(Vocab) /\ Len(ds) = d
      <3>1. d \in Nat
        BY <1>2
      <3>2. ds = [i \in 1 .. d |-> ds[i]] /\ \A i \in 1 .. d : ds[i] \in Vocab
        BY <1>3
      <3>2a. [i \in 1 .. d |-> ds[i]] \in Seq(Vocab)
        BY ONLY <3>1, <3>2, IsASeq
      <3>3. ds \in Seq(Vocab)
        BY ONLY <3>2, <3>2a
      <3>4. Len(ds) \in Nat /\ DOMAIN ds = 1 .. Len(ds) /\ DOMAIN ds = 1 .. d
        BY <1>3, <3>3, LenProperties
      <3>5. Len(ds) = d
        <4>1. CASE Len(ds) < d
          <5>1. d \in 1 .. d /\ d \notin 1 .. Len(ds)
            BY <3>1, <3>4, <4>1
          <5> QED
            BY <3>4, <5>1
        <4>2. CASE d < Len(ds)
          <5>1. Len(ds) \in 1 .. Len(ds) /\ Len(ds) \notin 1 .. d
            BY <3>1, <3>4, <4>2
          <5> QED
            BY <3>4, <5>1
        <4> QED
          BY <3>1, <3>4, <4>1, <4>2
      <3> QED
        BY <3>3, <3>5
    <2>4. Min(L, top) \in Nat /\ Min(L, top) <= L /\ Min(L, top) <= top
      BY <2>1, <2>2, MinProps
    <2>5. Prefix(rec[r], Min(L, top)) \in Seq(Vocab) /\ Len(Prefix(rec[r], Min(L, top))) = Min(L, top)
      BY <2>4, PrefixProps
    <2>6. Min(L, top) + d = top
      <3>1. CASE d = 0
        BY <3>1, <1>2, <2>1, <2>2, MinProps
      <3>2. CASE d # 0
        <4>1. d \in Nat /\ top = L + d /\ L <= top
          BY <1>2, <2>1, <2>2, <3>2
        <4>2. Min(L, top) = L
          BY <2>1, <2>2, <4>1, MinProps
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3, <2>5, <2>6, PrefixConcat
  <1>5. \A b \in Blocks : (\E x \in need : f[x] = b) => bstate[b] = "free"
    BY <1>3 DEF FreeBlocks
  <1>6. \A x \in need :
          /\ f[x] \in Blocks /\ f[x] # None
          /\ bstate[f[x]] = "free"
          /\ bstate'[f[x]] = "private"
          /\ bgrp'[f[x]] = grp[r]
          /\ bkey'[f[x]] = Nothing
          /\ (x[2] - 1) * B >= n[r]
          /\ (x[2] - 1) * B < top
    <2> SUFFICES ASSUME NEW x \in need
                 PROVE  /\ f[x] \in Blocks /\ f[x] # None
                        /\ bstate[f[x]] = "free"
                        /\ bstate'[f[x]] = "private"
                        /\ bgrp'[f[x]] = grp[r]
                        /\ bkey'[f[x]] = Nothing
                        /\ (x[2] - 1) * B >= n[r]
                        /\ (x[2] - 1) * B < top
      OBVIOUS
    <2>1. x[1] \in Appended /\ x[2] \in StepIndices(n[r], top) /\ tab[r][x[1]][x[2]] = None
      OBVIOUS
    <2>2. x[2] \in Indices /\ (x[2] - 1) * B < top /\ x[2] * B > n[r]
      BY <2>1 DEF StepIndices
    <2>3. (x[2] - 1) * B >= n[r]
      <3>0. (x[2] - 1) * B \in Nat /\ x[2] * B \in Nat /\ x[2] * B = (x[2] - 1) * B + B /\ n[r] \in Nat
        BY <2>2, MulSub1 DEF Indices
      <3> SUFFICES ASSUME (x[2] - 1) * B < n[r] PROVE FALSE
        BY <3>0
      <3>0a. (x[2] - 1) * B < n[r]
        OBVIOUS
      <3>1. n[r] >= 1 /\ n[r] \in 1 .. n[r]
        BY ONLY <3>0, <3>0a
      <3>2. BlockOf(n[r]) = x[2]
        <4>1. n[r] - (x[2] - 1) * B \in Slots
          BY <2>2, <3>0, <3>1 DEF Slots
        <4>2. (x[2] - 1) * B + (n[r] - (x[2] - 1) * B) = n[r]
          BY <3>0
        <4> QED
          BY <2>2, <4>1, <4>2, BlockSlotUnique
      <3>3. Reads(r, x[1], n[r])
        <4>1. Window[x[1]] \in Nat
          BY <2>1, Assumptions DEF Sizes, Appended
        <4> QED
          BY <3>0, <4>1 DEF Reads
      <3>4. tab[r][x[1]][BlockOf(n[r])] # None
        BY <1>1, <2>1, <3>1, <3>3 DEF RetainedInv, Running
      <3> QED
        BY <2>1, <3>2, <3>4
    <2>4. f[x] \in FreeBlocks /\ f[x] \in Blocks /\ bstate[f[x]] = "free"
      BY <1>3 DEF FreeBlocks
    <2>5. bkey[f[x]] = Nothing
      BY <2>4 DEF BlockInv
    <2> QED
      BY <1>1, <1>3, <2>2, <2>3, <2>4, <2>5
  <1>7. \A b \in Blocks : bstate[b] # "free" =>
          bstate'[b] = bstate[b] /\ bgrp'[b] = bgrp[b]
    BY <1>3, <1>5
  <1>8. TypeInv'
    <2>1. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
      <3>0. r \in Requests /\ tab \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
        BY <1>0 DEF TypeInv
      <3>1. [c \in Contexts |-> [i \in Indices |->
                IF <<c, i>> \in need THEN f[<<c, i>>] ELSE tab[r][c][i]]]
              \in [Contexts -> [Indices -> Blocks \cup {None}]]
        BY <1>6
      <3> QED
        BY ONLY <1>3, <3>0, <3>1
    <2>2a. step'[r].blk \in [Appended -> [Indices -> Blocks \cup {None}]]
      <3>1. tab'[r] \in [Contexts -> [Indices -> Blocks \cup {None}]]
        BY <2>1
      <3>2. step'[r].blk = [c \in Appended |-> tab'[r][c]]
        BY <1>3
      <3> QED
        BY <3>1, <3>2 DEF Appended
    <2>2. DOMAIN step' = Requests /\ step'[r].on \in BOOLEAN
          /\ step'[r].base \in 0 .. MaxLen /\ step'[r].top \in 0 .. MaxLen
          /\ step'[r].inputs \in Seq(Vocab) /\ step'[r].fwd \in BOOLEAN
          /\ step'[r].blk \in [Appended -> [Indices -> Blocks \cup {None}]]
      BY <1>3, <1>4, <2>2a
    <2>3. bstate' \in [Blocks -> {"free", "private", "shared"}]
          /\ bgrp' \in [Blocks -> Groups \cup {None}]
      <3>1. bstate' \in [Blocks -> {"free", "private", "shared"}]
        BY <1>3
      <3>2. grp[r] \in Groups /\ bgrp' \in [Blocks -> Groups \cup {None}]
        BY <1>3
      <3> QED
        BY ONLY <3>1, <3>2
    <2> QED
      BY <1>1, <1>3, <2>1, <2>2, <2>3 DEF TypeInv
  <1>9. BlockInv'
    <2> SUFFICES ASSUME NEW b \in Blocks
                 PROVE  /\ bstate'[b] = "free" => bgrp'[b] = None /\ bkey'[b] = Nothing /\ bval'[b] = Blank
                        /\ bstate'[b] # "free" => bgrp'[b] \in Groups
                        /\ bstate'[b] = "private" => bkey'[b] = Nothing
                        /\ bstate'[b] = "shared" => ValidKey(bkey[b])' /\ bval'[b] = KeyContent(bkey'[b])
      BY DEF BlockInv
    <2>1. CASE \E x \in need : f[x] = b
      <3>1. PICK x \in need : f[x] = b
        BY <2>1
      <3> QED
        BY <3>1, <1>6
    <2>2. CASE ~\E x \in need : f[x] = b
      BY <2>2, <1>1, <1>3 DEF BlockInv, ValidKey
    <2> QED
      BY <2>1, <2>2
  <1>10. ReqInv'
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ phase'[x] # "running" =>
                              n'[x] = 0 /\ ~step'[x].on /\ tab'[x] = Empty /\ live'[x] = NoLive
                        /\ phase'[x] = "running" =>
                              /\ n'[x] < Len(rec'[x])
                              /\ n'[x] < MaxLen
                              /\ \A c \in Appended : live'[x][c] = None
                              /\ \A c \in Overwritten :
                                    /\ live'[x][c] \in Blocks
                                    /\ bstate'[live'[x][c]] = "private"
                                    /\ bgrp'[live'[x][c]] = grp'[x]
                                    /\ \A idx \in Indices :
                                          tab'[x][c][idx] # None =>
                                              bstate'[tab'[x][c][idx]] = "shared" /\ bgrp'[tab'[x][c][idx]] = grp'[x]
                              /\ \A c \in Appended, idx \in Indices :
                                    tab'[x][c][idx] # None =>
                                        /\ bstate'[tab'[x][c][idx]] # "free"
                                        /\ bgrp'[tab'[x][c][idx]] = grp'[x]
                                        /\ idx * B > n'[x] => bstate'[tab'[x][c][idx]] = "private"
                              /\ ~step'[x].on =>
                                    \A c \in Appended, idx \in Indices :
                                        tab'[x][c][idx] # None => (idx - 1) * B < n'[x]
      BY DEF ReqInv
    <2>1. CASE x = r
      <3>1. \A c \in Overwritten, idx \in Indices : tab'[r][c][idx] = tab[r][c][idx]
        <4> SUFFICES ASSUME NEW c \in Overwritten, NEW idx \in Indices
                     PROVE  tab'[r][c][idx] = tab[r][c][idx]
          OBVIOUS
        <4>1. c \in Contexts /\ c \notin Appended
          <5>1. c \in Overwritten
            OBVIOUS
          <5> QED
            BY ONLY <5>1, AppendedDisjointOverwritten DEF Overwritten
        <4>2. <<c, idx>> \notin need
          BY <4>1
        <4> QED
          BY <4>1, <4>2, <1>3
      <3>2. \A c \in Appended, idx \in Indices :
              tab'[r][c][idx] # None =>
                /\ bstate'[tab'[r][c][idx]] # "free"
                /\ bgrp'[tab'[r][c][idx]] = grp[r]
                /\ idx * B > n[r] => bstate'[tab'[r][c][idx]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW idx \in Indices, tab'[r][c][idx] # None
                     PROVE  /\ bstate'[tab'[r][c][idx]] # "free"
                            /\ bgrp'[tab'[r][c][idx]] = grp[r]
                            /\ idx * B > n[r] => bstate'[tab'[r][c][idx]] = "private"
          OBVIOUS
        <4>1. CASE <<c, idx>> \in need
          BY <4>1, <1>3, <1>6 DEF Appended
        <4>2. CASE <<c, idx>> \notin need
          <5>1. tab'[r][c][idx] = tab[r][c][idx] /\ tab[r][c][idx] \in Blocks
            BY <4>2, <1>3 DEF Appended
          <5>2. bstate[tab[r][c][idx]] # "free" /\ bgrp[tab[r][c][idx]] = grp[r]
                /\ (idx * B > n[r] => bstate[tab[r][c][idx]] = "private")
            BY <5>1, <1>1 DEF ReqInv
          <5> QED
            BY <5>1, <5>2, <1>7
        <4> QED
          BY <4>1, <4>2
      <3>3. \A c \in Overwritten :
              /\ live'[r][c] \in Blocks /\ bstate'[live'[r][c]] = "private" /\ bgrp'[live'[r][c]] = grp[r]
              /\ \A idx \in Indices : tab'[r][c][idx] # None =>
                    bstate'[tab'[r][c][idx]] = "shared" /\ bgrp'[tab'[r][c][idx]] = grp[r]
        <4> SUFFICES ASSUME NEW c \in Overwritten
                     PROVE  /\ live[r][c] \in Blocks /\ bstate'[live[r][c]] = "private" /\ bgrp'[live[r][c]] = grp[r]
                            /\ \A idx \in Indices : tab[r][c][idx] # None =>
                                  bstate'[tab[r][c][idx]] = "shared" /\ bgrp'[tab[r][c][idx]] = grp[r]
          BY <1>1, <3>1
        <4>1. live[r][c] \in Blocks /\ bstate[live[r][c]] = "private" /\ bgrp[live[r][c]] = grp[r]
          BY <1>1 DEF ReqInv
        <4>2. \A idx \in Indices : tab[r][c][idx] # None =>
                tab[r][c][idx] \in Blocks /\ bstate[tab[r][c][idx]] = "shared" /\ bgrp[tab[r][c][idx]] = grp[r]
          BY <1>1 DEF ReqInv, Overwritten
        <4> QED
          BY <4>1, <4>2, <1>7
      <3> QED
        BY <2>1, <1>1, <1>3, <3>2, <3>3 DEF ReqInv
    <2>2. CASE x # r
      <3>1. tab'[x] = tab[x] /\ step'[x] = step[x]
        BY <2>2, <1>3
      <3>2. phase[x] = "running" =>
              /\ \A c \in Overwritten :
                    /\ live[x][c] \in Blocks /\ bstate'[live[x][c]] = "private" /\ bgrp'[live[x][c]] = grp[x]
                    /\ \A idx \in Indices : tab[x][c][idx] # None =>
                          bstate'[tab[x][c][idx]] = "shared" /\ bgrp'[tab[x][c][idx]] = grp[x]
              /\ \A c \in Appended, idx \in Indices :
                    tab[x][c][idx] # None =>
                      /\ bstate'[tab[x][c][idx]] # "free"
                      /\ bgrp'[tab[x][c][idx]] = grp[x]
                      /\ idx * B > n[x] => bstate'[tab[x][c][idx]] = "private"
        <4> SUFFICES ASSUME phase[x] = "running"
                     PROVE  /\ \A c \in Overwritten :
                                  /\ live[x][c] \in Blocks /\ bstate'[live[x][c]] = "private" /\ bgrp'[live[x][c]] = grp[x]
                                  /\ \A idx \in Indices : tab[x][c][idx] # None =>
                                        bstate'[tab[x][c][idx]] = "shared" /\ bgrp'[tab[x][c][idx]] = grp[x]
                            /\ \A c \in Appended, idx \in Indices :
                                  tab[x][c][idx] # None =>
                                    /\ bstate'[tab[x][c][idx]] # "free"
                                    /\ bgrp'[tab[x][c][idx]] = grp[x]
                                    /\ idx * B > n[x] => bstate'[tab[x][c][idx]] = "private"
          OBVIOUS
        <4>1. \A c \in Contexts, idx \in Indices : tab[x][c][idx] # None => tab[x][c][idx] \in Blocks
          OBVIOUS
        <4> QED
          BY <4>1, <1>7 DEF ReqInv, Appended, Overwritten
      <3> QED
        BY <2>2, <3>1, <3>2, <1>1 DEF ReqInv
    <2> QED
      BY <2>1, <2>2
  <1>11. StepInv'
    <2> SUFFICES ASSUME NEW x \in Requests, step'[x].on
                 PROVE  /\ phase'[x] = "running"
                        /\ step'[x].base = n'[x]
                        /\ step'[x].base < step'[x].top
                        /\ step'[x].top <= MaxLen
                        /\ Len(step'[x].inputs) = step'[x].top
                        /\ Prefix(step'[x].inputs, Min(Len(rec'[x]), step'[x].top))
                               = Prefix(rec'[x], Min(Len(rec'[x]), step'[x].top))
                        /\ \A c \in Appended : step'[x].blk[c] = tab'[x][c]
                        /\ \A c \in Appended, idx \in Indices :
                              tab'[x][c][idx] # None => (idx - 1) * B < step'[x].top
                        /\ \A c \in Appended, idx \in StepIndices(step'[x].base, step'[x].top) :
                              tab'[x][c][idx] # None /\ bstate'[tab'[x][c][idx]] = "private"
      BY DEF StepInv
    <2>1. CASE x = r
      <3>1. \A c \in Appended, idx \in Indices :
              tab'[r][c][idx] # None => (idx - 1) * B < top
        <4> SUFFICES ASSUME NEW c \in Appended, NEW idx \in Indices, tab'[r][c][idx] # None
                     PROVE  (idx - 1) * B < top
          OBVIOUS
        <4>1. CASE <<c, idx>> \in need
          BY <4>1, <1>6
        <4>2. CASE <<c, idx>> \notin need
          <5>1. tab[r][c][idx] # None
            BY <4>2, <1>3 DEF Appended
          <5>2. (idx - 1) * B < n[r]
            BY <5>1, <1>1 DEF ReqInv
          <5> QED
            BY <5>2, <1>4, MulSub1 DEF Indices
        <4> QED
          BY <4>1, <4>2
      <3>2. \A c \in Appended, idx \in StepIndices(n[r], top) :
              tab'[r][c][idx] # None /\ bstate'[tab'[r][c][idx]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW idx \in StepIndices(n[r], top)
                     PROVE  tab'[r][c][idx] # None /\ bstate'[tab'[r][c][idx]] = "private"
          OBVIOUS
        <4>1. idx \in Indices /\ idx * B > n[r]
          BY DEF StepIndices
        <4>2. CASE tab[r][c][idx] = None
          <5>1. <<c, idx>> \in need
            BY <4>2
          <5> QED
            BY <5>1, <1>3, <1>6, <4>1 DEF Appended
        <4>3. CASE tab[r][c][idx] # None
          <5>1. <<c, idx>> \notin need /\ tab'[r][c][idx] = tab[r][c][idx]
            BY <4>3, <1>3, <4>1 DEF Appended
          <5>2. tab[r][c][idx] \in Blocks /\ bstate[tab[r][c][idx]] = "private"
            BY <4>1, <4>3, <1>1 DEF ReqInv, Appended
          <5> QED
            BY <5>1, <5>2, <4>3, <1>7
        <4> QED
          BY <4>2, <4>3
      <3>3. step'[r].base = n[r] /\ step'[r].top = top
            /\ step'[r].inputs = Prefix(rec[r], Min(L, top)) \o ds
            /\ \A c \in Appended : step'[r].blk[c] = tab'[r][c]
        BY <1>3
      <3> QED
        BY <2>1, <1>1, <1>4, <3>1, <3>2, <3>3
    <2>2. CASE x # r
      <3>1. tab'[x] = tab[x] /\ step'[x] = step[x]
        BY <2>2, <1>3
      <3>2. \A c \in Appended, idx \in StepIndices(step[x].base, step[x].top) :
              tab[x][c][idx] \in Blocks /\ bstate'[tab[x][c][idx]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW idx \in StepIndices(step[x].base, step[x].top)
                     PROVE  tab[x][c][idx] \in Blocks /\ bstate'[tab[x][c][idx]] = "private"
          OBVIOUS
        <4>1. tab[x][c][idx] # None /\ bstate[tab[x][c][idx]] = "private"
          BY <3>1 DEF StepInv
        <4>2. tab[x][c][idx] \in Blocks
          BY <4>1 DEF Appended, StepIndices
        <4> QED
          BY <4>1, <4>2, <1>7
      <3> QED
        BY <2>2, <3>1, <3>2, <1>1 DEF StepInv, StepIndices
    <2> QED
      BY <2>1, <2>2
  <1>12. ContentInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, i \in 1 .. n'[x] :
                              tab'[x][c][BlockOf(i)] # None =>
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, rec'[x], i)
                        /\ step'[x].on /\ step'[x].fwd =>
                              \A c \in Appended, i \in (step'[x].base + 1) .. step'[x].top :
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, step'[x].inputs, i)
                        /\ \A c \in Overwritten :
                              IF step'[x].on /\ step'[x].fwd
                              THEN bval'[live'[x][c]][1] = StateAt(ver', c, step'[x].inputs, step'[x].top)
                              ELSE bval'[live'[x][c]][1] = StateAt(ver', c, rec'[x], n'[x])
      BY DEF ContentInv
    <2>1. x \in Running /\ x \in Requests /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ ver' = ver /\ live'[x] = live[x]
      BY <1>1 DEF Running
    <2>2. CASE x = r
      <3>1. ~step'[r].fwd /\ ~step[r].on
        BY <1>1, <1>3
      <3>2. \A c \in Appended, i \in 1 .. n[r] : tab'[r][c][BlockOf(i)] = tab[r][c][BlockOf(i)]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[r]
                     PROVE  tab'[r][c][BlockOf(i)] = tab[r][c][BlockOf(i)]
          OBVIOUS
        <4>1. BlockOf(i) \in Indices /\ (BlockOf(i) - 1) * B < i
          BY <1>4, BlockSlotProps
        <4>2. <<c, BlockOf(i)>> \notin need
          <5> SUFFICES ASSUME <<c, BlockOf(i)>> \in need PROVE FALSE
            OBVIOUS
          <5>1. (BlockOf(i) - 1) * B >= n[r]
            BY <1>6
          <5>0. r \in Requests /\ i \in 1 .. n[r]
            OBVIOUS
          <5>0a. i \in Nat /\ i <= n[r] /\ n[r] \in Nat /\ (BlockOf(i) - 1) * B \in Nat
            BY ONLY <1>0, <1>4, <4>1, <5>0, Assumptions, MulSub1 DEF TypeInv, Sizes, Indices
          <5> QED
            BY ONLY <4>1, <5>0a, <5>1
        <4> QED
          BY <4>1, <4>2, <1>3 DEF Appended
      <3> QED
        BY <2>1, <2>2, <3>1, <3>2, <1>1 DEF ContentInv
    <2>3. CASE x # r
      <3>1. tab'[x] = tab[x] /\ step'[x] = step[x]
        BY <2>1, <2>3, <1>3
      <3> QED
        BY <2>1, <2>3, <3>1, <1>1 DEF ContentInv
    <2> QED
      BY <2>2, <2>3
  <1>13. RetainedInv'
    <2> SUFFICES ASSUME NEW x \in Running', NEW c \in Appended, NEW i \in 1 .. n'[x], Reads(x, c, i)'
                 PROVE  tab'[x][c][BlockOf(i)] # None
      BY DEF RetainedInv
    <2>1. x \in Running /\ x \in Requests /\ n[x] \in 0 .. MaxLen /\ n'[x] = n[x] /\ Reads(x, c, i)
      <3>1. x \in Requests /\ phase'[x] = "running"
        BY DEF Running
      <3>2. phase[x] = "running" /\ n'[x] = n[x]
        BY <1>1, <3>1
      <3> QED
        BY <1>1, <3>1, <3>2 DEF Running, Reads, TypeInv
    <2>2. tab[x][c][BlockOf(i)] # None /\ BlockOf(i) \in Indices
      <3>1. i \in Nat /\ i >= 1 /\ i <= MaxLen
        BY ONLY <2>1, Assumptions DEF Sizes
      <3> QED
        BY <2>1, <3>1, BlockSlotProps DEF RetainedInv
    <2>3. CASE x = r
      <3>1. <<c, BlockOf(i)>> \notin need
        BY <2>2, <2>3
      <3> QED
        BY <2>2, <2>3, <3>1, <1>3 DEF Appended
    <2>4. CASE x # r
      <3>1. tab'[x] = tab[x]
        BY <2>1, <2>4, <1>3
      <3> QED
        BY <2>2, <3>1
    <2> QED
      BY <2>3, <2>4
  <1>14. PrivUnique'
    <2>1. \A b \in Blocks : bstate[b] = "free" => \A x \in Requests : ~Holds(x, b)
      <3> SUFFICES ASSUME NEW b \in Blocks, bstate[b] = "free", NEW x \in Requests, Holds(x, b)
                   PROVE  FALSE
        OBVIOUS
      <3>1. phase[x] = "running"
        BY DEF Holds, ReqInv, Empty, NoLive
      <3>2. \A c \in Contexts : c \in Appended \/ c \in Overwritten
        BY AppendedDisjointOverwritten
      <3> QED
        BY <3>1, <3>2 DEF Holds, ReqInv
    <2>2. \A x \in Requests : x # r => \A b \in Blocks : Holds(x, b)' <=> Holds(x, b)
      <3> SUFFICES ASSUME NEW x \in Requests, x # r, NEW b \in Blocks
                   PROVE  Holds(x, b)' <=> Holds(x, b)
        OBVIOUS
      <3>1. tab'[x] = tab[x] /\ live'[x] = live[x]
        BY <1>1, <1>3
      <3> QED
        BY <3>1 DEF Holds
    <2>3. \A b \in Blocks : Holds(r, b)' <=> (Holds(r, b) \/ \E z \in need : f[z] = b)
      <3> SUFFICES ASSUME NEW b \in Blocks
                   PROVE  Holds(r, b)' <=> (Holds(r, b) \/ \E z \in need : f[z] = b)
        OBVIOUS
      <3>1. Holds(r, b)' => (Holds(r, b) \/ \E z \in need : f[z] = b)
        <4> SUFFICES ASSUME Holds(r, b)' PROVE Holds(r, b) \/ \E z \in need : f[z] = b
          OBVIOUS
        <4>1. CASE \E c \in Contexts, idx \in Indices : tab'[r][c][idx] = b
          <5>1. PICK c \in Contexts, idx \in Indices : tab'[r][c][idx] = b
            BY <4>1
          <5>2. CASE <<c, idx>> \in need
            BY <5>1, <5>2, <1>3
          <5>3. CASE <<c, idx>> \notin need
            BY <5>1, <5>3, <1>3 DEF Holds
          <5> QED
            BY <5>2, <5>3
        <4>2. CASE \E c \in Contexts : live'[r][c] = b
          BY <4>2, <1>1 DEF Holds
        <4> QED
          BY <4>1, <4>2 DEF Holds
      <3>2. (Holds(r, b) \/ \E z \in need : f[z] = b) => Holds(r, b)'
        <4>1. CASE Holds(r, b)
          <5>1. CASE \E c \in Contexts, idx \in Indices : tab[r][c][idx] = b
            <6>1. PICK c \in Contexts, idx \in Indices : tab[r][c][idx] = b
              BY <5>1
            <6>2. <<c, idx>> \notin need
              BY <6>1
            <6>3. tab'[r][c][idx] = b
              BY <6>1, <6>2, <1>3
            <6> QED
              BY <6>3 DEF Holds
          <5>2. CASE \E c \in Contexts : live[r][c] = b
            BY <5>2, <1>1 DEF Holds
          <5> QED
            BY <4>1, <5>1, <5>2 DEF Holds
        <4>2. CASE \E z \in need : f[z] = b
          <5>1. PICK z \in need : f[z] = b
            BY <4>2
          <5>2. z[1] \in Contexts /\ z[2] \in Indices /\ <<z[1], z[2]>> = z
            BY DEF Appended, StepIndices
          <5>3. tab'[r][z[1]][z[2]] = b
            BY <5>1, <5>2, <1>3
          <5> QED
            BY <5>2, <5>3 DEF Holds
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>2
    <2>4. \A b \in Blocks : bstate'[b] = "private" =>
            \A r1, r2 \in Requests : Holds(r1, b)' /\ Holds(r2, b)' => r1 = r2
      <3> SUFFICES ASSUME NEW b \in Blocks, bstate'[b] = "private",
                          NEW r1 \in Requests, NEW r2 \in Requests,
                          Holds(r1, b)', Holds(r2, b)'
                   PROVE  r1 = r2
        OBVIOUS
      <3>1. CASE \E z \in need : f[z] = b
        <4>1. bstate[b] = "free"
          BY <3>1, <1>5
        <4>2. \A x \in Requests : x # r => ~Holds(x, b)'
          BY <2>1, <2>2, <4>1
        <4> QED
          BY <4>2
      <3>2. CASE ~\E z \in need : f[z] = b
        <4>1. bstate[b] = "private"
          BY <3>2, <1>3
        <4>2. Holds(r1, b) /\ Holds(r2, b)
          <5>0. r1 \in Requests /\ r2 \in Requests /\ b \in Blocks /\ Holds(r1, b)' /\ Holds(r2, b)'
            OBVIOUS
          <5>1. Holds(r1, b)
            BY ONLY <5>0, <3>2, <2>2, <2>3
          <5>2. Holds(r2, b)
            BY ONLY <5>0, <3>2, <2>2, <2>3
          <5> QED
            BY ONLY <5>1, <5>2
        <4> QED
          BY <4>1, <4>2 DEF PrivUnique
      <3> QED
        BY <3>1, <3>2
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
      <3>1. CASE x = r
        <4>1. \A c1, c2 \in Appended, k1, k2 \in Indices :
                tab'[r][c1][k1] # None /\ tab'[r][c1][k1] = tab'[r][c2][k2]
                    /\ bstate'[tab'[r][c1][k1]] = "private"
                    => c1 = c2 /\ k1 = k2
          <5> SUFFICES ASSUME NEW c1 \in Appended, NEW c2 \in Appended,
                              NEW k1 \in Indices, NEW k2 \in Indices,
                              tab'[r][c1][k1] # None, tab'[r][c1][k1] = tab'[r][c2][k2],
                              bstate'[tab'[r][c1][k1]] = "private"
                       PROVE  c1 = c2 /\ k1 = k2
            OBVIOUS
          <5>1. CASE <<c1, k1>> \in need /\ <<c2, k2>> \in need
            <6>1. f[<<c1, k1>>] = f[<<c2, k2>>]
              BY <5>1, <1>3 DEF Appended
            <6>2. <<c1, k1>> = <<c2, k2>>
              BY <5>1, <6>1, <1>3 DEF Injective
            <6> QED
              BY <6>2
          <5>2. CASE <<c1, k1>> \in need /\ <<c2, k2>> \notin need
            <6>1. tab[r][c2][k2] = f[<<c1, k1>>] /\ f[<<c1, k1>>] \in Blocks /\ bstate[f[<<c1, k1>>]] = "free"
              BY <5>2, <1>3, <1>6 DEF Appended
            <6>2. Holds(r, f[<<c1, k1>>])
              BY <6>1 DEF Holds, Appended
            <6> QED
              BY <6>1, <6>2, <2>1
          <5>3. CASE <<c1, k1>> \notin need /\ <<c2, k2>> \in need
            <6>1. tab[r][c1][k1] = f[<<c2, k2>>] /\ f[<<c2, k2>>] \in Blocks /\ bstate[f[<<c2, k2>>]] = "free"
              BY <5>3, <1>3, <1>6 DEF Appended
            <6>2. Holds(r, f[<<c2, k2>>])
              BY <6>1 DEF Holds, Appended
            <6> QED
              BY <6>1, <6>2, <2>1
          <5>4. CASE <<c1, k1>> \notin need /\ <<c2, k2>> \notin need
            <6>1. tab'[r][c1][k1] = tab[r][c1][k1] /\ tab'[r][c2][k2] = tab[r][c2][k2]
              BY <5>4, <1>3 DEF Appended
            <6>2. tab[r][c1][k1] \in Blocks /\ Holds(r, tab[r][c1][k1])
              BY <6>1 DEF Holds, Appended
            <6>3. bstate[tab[r][c1][k1]] = "private"
              BY <6>1, <6>2, <2>1, <1>7
            <6> QED
              BY <6>1, <6>3 DEF PrivUnique
          <5> QED
            BY <5>1, <5>2, <5>3, <5>4
        <4>2. \A c1 \in Overwritten, c2 \in Contexts, k0 \in Indices :
                live'[r][c1] # None => live'[r][c1] # tab'[r][c2][k0]
          <5> SUFFICES ASSUME NEW c1 \in Overwritten, NEW c2 \in Contexts, NEW k0 \in Indices,
                              live'[r][c1] # None, live'[r][c1] = tab'[r][c2][k0]
                       PROVE  FALSE
            OBVIOUS
          <5>1. live[r][c1] \in Blocks /\ Holds(r, live[r][c1])
            BY <1>1 DEF Holds, Overwritten
          <5>2. CASE <<c2, k0>> \in need
            <6>1. live[r][c1] = f[<<c2, k0>>] /\ bstate[f[<<c2, k0>>]] = "free"
              BY <5>2, <1>1, <1>3, <1>6
            <6> QED
              BY <5>1, <6>1, <2>1
          <5>3. CASE <<c2, k0>> \notin need
            <6>1. tab'[r][c2][k0] = tab[r][c2][k0]
              BY <5>3, <1>3
            <6> QED
              BY <6>1, <1>1 DEF PrivUnique
          <5> QED
            BY <5>2, <5>3
        <4> QED
          BY <3>1, <4>1, <4>2, <1>1 DEF PrivUnique
      <3>2. CASE x # r
        <4>1. tab'[x] = tab[x] /\ live'[x] = live[x]
          BY <3>2, <1>1, <1>3
        <4>2. \A c1 \in Appended, k1 \in Indices :
                tab[x][c1][k1] # None /\ bstate'[tab[x][c1][k1]] = "private"
                  => bstate[tab[x][c1][k1]] = "private"
          <5> SUFFICES ASSUME NEW c1 \in Appended, NEW k1 \in Indices,
                              tab[x][c1][k1] # None, bstate'[tab[x][c1][k1]] = "private"
                       PROVE  bstate[tab[x][c1][k1]] = "private"
            OBVIOUS
          <5>1. Holds(x, tab[x][c1][k1]) /\ tab[x][c1][k1] \in Blocks
            BY DEF Holds, Appended
          <5>2. bstate[tab[x][c1][k1]] # "free"
            BY <2>1, <5>1
          <5> QED
            BY <5>1, <5>2, <1>7
        <4> QED
          BY <3>2, <4>1, <4>2 DEF PrivUnique
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>4, <2>5 DEF PrivUnique
  <1>15. Bounded'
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
        BY <1>8, <3>1, FS_CardinalityType DEF Used, TypeInv
    <2>1. IsFiniteSet(need)
      <3>1. IsFiniteSet(StepIndices(n[r], top))
        BY IndicesFinite, FS_Subset DEF StepIndices
      <3>2. IsFiniteSet(Appended \X StepIndices(n[r], top))
        BY AppendedDisjointOverwritten, <3>1, FS_Product
      <3> QED
        BY <3>2, FS_Subset
    <2>2. CASE g0 = grp[r]
      <3> DEFINE Im == {f[z] : z \in need}
      <3>1. U2 \subseteq U1 \cup Im
        BY <1>3, <2>2
      <3>2. f \in [need -> Blocks]
        <4>1. \A z \in need : f[z] \in Blocks
          BY <1>6
        <4> QED
          BY <1>3, <4>1
      <3>3a. IsFiniteSet(Im) /\ Cardinality(Im) <= Cardinality(need)
        BY ONLY <2>1, <3>2, CardImageBound
      <3>3b. IsFiniteSet(U1 \cup Im) /\ Cardinality(U1 \cup Im) <= Cardinality(U1) + Cardinality(Im)
        BY ONLY <2>0, <3>3a, CardUnionBound
      <3>3c. Cardinality(U2) <= Cardinality(U1 \cup Im)
        BY ONLY <3>1, <3>3b, FS_Subset
      <3>3d. Cardinality(U1) \in Nat /\ Cardinality(U2) \in Nat /\ Cardinality(Im) \in Nat
             /\ Cardinality(need) \in Nat /\ Cardinality(U1 \cup Im) \in Nat
        BY ONLY <2>0, <2>1, <3>3a, <3>3b, FS_CardinalityType
      <3>3e. Cardinality(U2) <= Cardinality(U1) + Cardinality(need)
        BY ONLY <3>3a, <3>3b, <3>3c, <3>3d
      <3>3. Used(g0)' <= Used(grp[r]) + Cardinality(need)
        BY ONLY <2>2, <3>3e DEF Used
      <3>4. Used(grp[r]) + Cardinality(need) <= Cap[grp[r]]
        BY <1>2 DEF Room
      <3> QED
        BY ONLY <2>0, <2>2, <3>3, <3>3d, <3>4
    <2>3. CASE g0 # grp[r]
      <3>1. U2 \subseteq U1
        BY <1>3, <2>3
      <3>2. Used(g0)' <= Used(g0)
        BY ONLY <2>0, <3>1, FS_Subset DEF Used
      <3>3. Used(g0) <= Cap[g0]
        BY ONLY <1>0, <2>0 DEF Bounded
      <3> QED
        BY ONLY <2>0, <3>2, <3>3
    <2> QED
      BY <2>2, <2>3
  <1>16. FcnInv'
    <2>1. step'[r] \in [on : BOOLEAN, base : 0 .. MaxLen, top : 0 .. MaxLen,
                        inputs : Seq(Vocab), fwd : BOOLEAN,
                        blk : [Appended -> [Indices -> Blocks \cup {None}]]]
      BY <1>3, <1>8 DEF TypeInv
    <2> QED
      BY ONLY <1>0f, <1>1, <1>3, <2>1 DEF FcnInv
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16 DEF IndInv

-----------------------------------------------------------------------------
(* Forward(r)                                                              *)

THEOREM StepForward ==
  ASSUME IndInv, NEW r \in Requests, Forward(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ BlockInv /\ ReqInv /\ StepInv /\ ContentInv /\ RetainedInv /\ PrivUnique /\ Bounded
    BY DEF IndInv
  <1>0f. FcnInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE s == step[r]
             appWrites == {<<s.blk[x[1]][BlockOf(x[2])], SlotOf(x[2]), PosContent(ver, x[1], s.inputs, x[2])>> :
                             x \in Appended \X ((s.base + 1) .. s.top)}
             owWrites == {<<live[r][c], 1, StateAt(ver, c, s.inputs, s.top)>> :
                            c \in {c \in Overwritten : live[r][c] # None}}
             writes == appWrites \cup owWrites
             target(b, j) == {w \in writes : w[1] = b /\ w[2] = j}
  <1> HIDE DEF appWrites
  <1>1. /\ s.on /\ ~s.fwd /\ phase[r] = "running"
        /\ step' = [step EXCEPT ![r] = [s EXCEPT !.fwd = TRUE]]
        /\ bval' = [b \in Blocks |-> [j \in Slots |->
                       IF target(b, j) # {} THEN (CHOOSE w \in target(b, j) : TRUE)[3] ELSE bval[b][j]]]
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, bstate, bkey, bgrp, ver, faults, moves, preempts, ever>>
    <2>1. "PreemptStep" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2> QED
      BY ONLY <2>1, Forward(r) DEF Forward, appWrites
  <1>1a. \A w : w \in appWrites <=>
           \E c \in Appended, i \in (s.base + 1) .. s.top :
             w = <<s.blk[c][BlockOf(i)], SlotOf(i), PosContent(ver, c, s.inputs, i)>>
    <2> SUFFICES ASSUME NEW w
                 PROVE  w \in appWrites <=>
                        \E c \in Appended, i \in (s.base + 1) .. s.top :
                          w = <<s.blk[c][BlockOf(i)], SlotOf(i), PosContent(ver, c, s.inputs, i)>>
      OBVIOUS
    <2>1. w \in appWrites =>
            \E c \in Appended, i \in (s.base + 1) .. s.top :
              w = <<s.blk[c][BlockOf(i)], SlotOf(i), PosContent(ver, c, s.inputs, i)>>
      <3> SUFFICES ASSUME w \in appWrites
                   PROVE  \E c \in Appended, i \in (s.base + 1) .. s.top :
                            w = <<s.blk[c][BlockOf(i)], SlotOf(i), PosContent(ver, c, s.inputs, i)>>
        OBVIOUS
      <3>1. PICK x \in Appended \X ((s.base + 1) .. s.top) :
              w = <<s.blk[x[1]][BlockOf(x[2])], SlotOf(x[2]), PosContent(ver, x[1], s.inputs, x[2])>>
        BY DEF appWrites
      <3>2. x[1] \in Appended /\ x[2] \in (s.base + 1) .. s.top
        BY <3>1
      <3> QED
        BY <3>1, <3>2
    <2>2. (\E c \in Appended, i \in (s.base + 1) .. s.top :
             w = <<s.blk[c][BlockOf(i)], SlotOf(i), PosContent(ver, c, s.inputs, i)>>)
          => w \in appWrites
      <3> SUFFICES ASSUME \E c \in Appended, i \in (s.base + 1) .. s.top :
                            w = <<s.blk[c][BlockOf(i)], SlotOf(i), PosContent(ver, c, s.inputs, i)>>
                   PROVE  w \in appWrites
        OBVIOUS
      <3>1. PICK c \in Appended, i \in (s.base + 1) .. s.top :
              w = <<s.blk[c][BlockOf(i)], SlotOf(i), PosContent(ver, c, s.inputs, i)>>
        OBVIOUS
      <3>2. <<c, i>> \in Appended \X ((s.base + 1) .. s.top)
            /\ w = <<s.blk[<<c, i>>[1]][BlockOf(<<c, i>>[2])], SlotOf(<<c, i>>[2]), PosContent(ver, <<c, i>>[1], s.inputs, <<c, i>>[2])>>
        BY <3>1
      <3> QED
        BY <3>2 DEF appWrites
    <2> QED
      BY <2>1, <2>2
  <1>1b. /\ step' \in [Requests -> [on : BOOLEAN, base : 0 .. MaxLen, top : 0 .. MaxLen,
                                    inputs : Seq(Vocab), fwd : BOOLEAN,
                                    blk : [Appended -> [Indices -> Blocks \cup {None}]]]]
         /\ step'[r].on = s.on /\ step'[r].fwd = TRUE
         /\ step'[r].base = s.base /\ step'[r].top = s.top
         /\ step'[r].inputs = s.inputs /\ step'[r].blk = s.blk
         /\ \A x \in Requests : x # r => step'[x] = step[x]
    BY ONLY <1>0f, <1>1 DEF FcnInv
  <1>2. /\ s.base = n[r] /\ s.base < s.top /\ s.top <= MaxLen
        /\ \A c \in Appended : s.blk[c] = tab[r][c]
        /\ \A c \in Appended, k \in StepIndices(s.base, s.top) :
              tab[r][c][k] # None /\ bstate[tab[r][c][k]] = "private"
        /\ \A c \in Overwritten : live[r][c] \in Blocks /\ bstate[live[r][c]] = "private"
    BY <1>1 DEF StepInv, ReqInv
  (* Every write targets a private block held exclusively by r. *)
  <1>3. \A b \in Blocks, j \in Slots :
          target(b, j) # {} => bstate[b] = "private" /\ Holds(r, b)
    <2> SUFFICES ASSUME NEW b \in Blocks, NEW j \in Slots, target(b, j) # {}
                 PROVE  bstate[b] = "private" /\ Holds(r, b)
      OBVIOUS
    <2>1. PICK w \in writes : w[1] = b /\ w[2] = j
      OBVIOUS
    <2>2. CASE w \in appWrites
      <3>1. PICK c \in Appended, i \in (s.base + 1) .. s.top :
              b = s.blk[c][BlockOf(i)]
        BY <1>1a, <2>1, <2>2
      <3>2. BlockOf(i) \in StepIndices(s.base, s.top)
        BY <1>2, StepIndicesMem
      <3>3. b = tab[r][c][BlockOf(i)] /\ bstate[b] = "private"
        BY <1>2, <3>1, <3>2
      <3>4. Holds(r, b)
        BY <3>2, <3>3 DEF Holds, Appended, StepIndices
      <3> QED
        BY <3>3, <3>4
    <2>3. CASE w \in owWrites
      <3>1. PICK c \in Overwritten : live[r][c] # None /\ b = live[r][c]
        BY <2>1, <2>3
      <3>2. bstate[b] = "private" /\ Holds(r, b)
        BY <1>2, <3>1 DEF Holds, Overwritten
      <3> QED
        BY <3>2
    <2> QED
      BY <2>1, <2>2, <2>3
  (* Each written (b, j) has a unique write entry. *)
  <1>4. \A c \in Appended, i \in (s.base + 1) .. s.top :
          LET b == tab[r][c][BlockOf(i)]
              j == SlotOf(i)
          IN  /\ b \in Blocks /\ j \in Slots
              /\ target(b, j) = {<<b, j, PosContent(ver, c, s.inputs, i)>>}
              /\ bval'[b][j] = PosContent(ver, c, s.inputs, i)
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in (s.base + 1) .. s.top
                 PROVE  LET b == tab[r][c][BlockOf(i)]
                            j == SlotOf(i)
                        IN  /\ b \in Blocks /\ j \in Slots
                            /\ target(b, j) = {<<b, j, PosContent(ver, c, s.inputs, i)>>}
                            /\ bval'[b][j] = PosContent(ver, c, s.inputs, i)
      OBVIOUS
    <2> DEFINE k == BlockOf(i)
               j == SlotOf(i)
               b == tab[r][c][k]
    <2>1. i \in Nat /\ i >= 1 /\ i <= MaxLen
      BY <1>2
    <2>2. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = i
      BY <2>1, BlockSlotProps
    <2>3. k \in StepIndices(s.base, s.top) /\ b # None /\ b \in Blocks /\ bstate[b] = "private"
      BY <1>2, <2>2, StepIndicesMem DEF Appended
    <2>4. <<b, j, PosContent(ver, c, s.inputs, i)>> \in target(b, j)
      BY <1>1a, <1>2, <2>3
    <2>5. \A w \in target(b, j) : w = <<b, j, PosContent(ver, c, s.inputs, i)>>
      <3> SUFFICES ASSUME NEW w \in target(b, j)
                   PROVE  w = <<b, j, PosContent(ver, c, s.inputs, i)>>
        OBVIOUS
      <3>1. CASE w \in appWrites
        <4>1. PICK c2 \in Appended, i2 \in (s.base + 1) .. s.top :
                w = <<s.blk[c2][BlockOf(i2)], SlotOf(i2), PosContent(ver, c2, s.inputs, i2)>>
          BY <1>1a, <3>1
        <4>2. i2 \in Nat /\ i2 >= 1 /\ i2 <= MaxLen
          BY <1>2
        <4>3. BlockOf(i2) \in Indices /\ SlotOf(i2) \in Slots /\ (BlockOf(i2) - 1) * B + SlotOf(i2) = i2
          BY <4>2, BlockSlotProps
        <4>4. tab[r][c2][BlockOf(i2)] = b /\ SlotOf(i2) = j
          BY <1>2, <4>1
        <4>5. c2 = c /\ BlockOf(i2) = k
          BY <2>2, <2>3, <4>3, <4>4 DEF PrivUnique
        <4>6. i2 = i
          BY <2>2, <4>3, <4>4, <4>5
        <4> QED
          BY <1>2, <4>1, <4>5, <4>6
      <3>2. CASE w \in owWrites
        <4>1. PICK c2 \in Overwritten : live[r][c2] # None /\ live[r][c2] = b
          BY <3>2
        <4> QED
          BY <2>2, <4>1 DEF PrivUnique, Appended
      <3> QED
        BY <3>1, <3>2
    <2>6. target(b, j) = {<<b, j, PosContent(ver, c, s.inputs, i)>>}
      BY <2>4, <2>5
    <2>7. (CHOOSE w \in target(b, j) : TRUE) = <<b, j, PosContent(ver, c, s.inputs, i)>>
      BY <2>6
    <2>8. target(b, j) # {} /\ (CHOOSE w \in target(b, j) : TRUE)[3] = PosContent(ver, c, s.inputs, i)
      BY <2>6, <2>7
    <2> QED
      BY <2>2, <2>3, <2>6, <2>8, <1>1
  <1>5. \A c \in Overwritten :
          LET b == live[r][c] IN
          /\ b \in Blocks /\ 1 \in Slots
          /\ target(b, 1) = {<<b, 1, StateAt(ver, c, s.inputs, s.top)>>}
          /\ bval'[b][1] = StateAt(ver, c, s.inputs, s.top)
    <2> SUFFICES ASSUME NEW c \in Overwritten
                 PROVE  LET b == live[r][c] IN
                        /\ b \in Blocks /\ 1 \in Slots
                        /\ target(b, 1) = {<<b, 1, StateAt(ver, c, s.inputs, s.top)>>}
                        /\ bval'[b][1] = StateAt(ver, c, s.inputs, s.top)
      OBVIOUS
    <2> DEFINE b == live[r][c]
    <2>1. b \in Blocks /\ b # None /\ 1 \in Slots
      BY <1>2 DEF Slots
    <2>2. <<b, 1, StateAt(ver, c, s.inputs, s.top)>> \in target(b, 1)
      BY <2>1
    <2>3. \A w \in target(b, 1) : w = <<b, 1, StateAt(ver, c, s.inputs, s.top)>>
      <3> SUFFICES ASSUME NEW w \in target(b, 1)
                   PROVE  w = <<b, 1, StateAt(ver, c, s.inputs, s.top)>>
        OBVIOUS
      <3>1. CASE w \in appWrites
        <4>1. PICK c2 \in Appended, i2 \in (s.base + 1) .. s.top :
                s.blk[c2][BlockOf(i2)] = b
          BY <1>1a, <3>1
        <4>2. i2 \in Nat /\ i2 >= 1 /\ i2 <= MaxLen
          BY <1>2
        <4>3. BlockOf(i2) \in Indices /\ tab[r][c2][BlockOf(i2)] = b
          BY <1>2, <4>1, <4>2, BlockSlotProps
        <4> QED
          BY <2>1, <4>3 DEF PrivUnique, Appended
      <3>2. CASE w \in owWrites
        <4>1. PICK c2 \in Overwritten :
                live[r][c2] # None /\ w = <<live[r][c2], 1, StateAt(ver, c2, s.inputs, s.top)>>
          BY <3>2
        <4>2. live[r][c2] = b
          BY <4>1
        <4>3. c2 = c
          BY <2>1, <4>2 DEF PrivUnique
        <4> QED
          BY <4>1, <4>3
      <3> QED
        BY <3>1, <3>2
    <2>4. target(b, 1) = {<<b, 1, StateAt(ver, c, s.inputs, s.top)>>}
      BY <2>2, <2>3
    <2>5. (CHOOSE w \in target(b, 1) : TRUE) = <<b, 1, StateAt(ver, c, s.inputs, s.top)>>
      BY <2>4
    <2>6. target(b, 1) # {} /\ (CHOOSE w \in target(b, 1) : TRUE)[3] = StateAt(ver, c, s.inputs, s.top)
      BY <2>4, <2>5
    <2> QED
      BY <2>1, <2>4, <2>6, <1>1
  (* Committed positions 1..n[r] of r are untouched. *)
  <1>6. \A c \in Appended, i \in 1 .. n[r] :
          tab[r][c][BlockOf(i)] # None => target(tab[r][c][BlockOf(i)], SlotOf(i)) = {}
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[r],
                        tab[r][c][BlockOf(i)] # None,
                        NEW w \in target(tab[r][c][BlockOf(i)], SlotOf(i))
                 PROVE  FALSE
      OBVIOUS
    <2> DEFINE k == BlockOf(i)
               j == SlotOf(i)
               b == tab[r][c][k]
    <2>1. i \in Nat /\ i >= 1 /\ i <= MaxLen
      BY <1>2
    <2>2. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = i
      BY <2>1, BlockSlotProps
    <2>3. CASE w \in appWrites
      <3>1. PICK c2 \in Appended, i2 \in (s.base + 1) .. s.top :
              s.blk[c2][BlockOf(i2)] = b /\ SlotOf(i2) = j
        BY <1>1a, <2>3
      <3>1a. i2 \in Nat /\ i2 >= 1 /\ i2 <= MaxLen
        BY <1>2
      <3>2. BlockOf(i2) \in StepIndices(s.base, s.top) /\ BlockOf(i2) \in Indices
            /\ (BlockOf(i2) - 1) * B + SlotOf(i2) = i2
        BY <1>2, <3>1a, BlockSlotProps, StepIndicesMem
      <3>3. tab[r][c2][BlockOf(i2)] = b /\ bstate[b] = "private"
        BY <1>2, <3>1, <3>2
      <3>4. c2 = c /\ BlockOf(i2) = k
        BY <2>2, <3>2, <3>3 DEF PrivUnique
      <3>5. i2 = i
        BY <2>2, <3>1, <3>2, <3>4
      <3> QED
        BY <1>2, <3>5
    <2>4. CASE w \in owWrites
      <3>1. PICK c2 \in Overwritten : live[r][c2] # None /\ live[r][c2] = b
        BY <2>4
      <3> QED
        BY <2>2, <3>1 DEF PrivUnique, Appended
    <2> QED
      BY <2>3, <2>4
  <1>7. TypeInv'
    BY <1>1, <1>1b DEF TypeInv
  <1>8. BlockInv'
    <2> SUFFICES ASSUME NEW b \in Blocks
                 PROVE  /\ bstate'[b] = "free" => bgrp'[b] = None /\ bkey'[b] = Nothing /\ bval'[b] = Blank
                        /\ bstate'[b] # "free" => bgrp'[b] \in Groups
                        /\ bstate'[b] = "private" => bkey'[b] = Nothing
                        /\ bstate'[b] = "shared" => ValidKey(bkey[b])' /\ bval'[b] = KeyContent(bkey'[b])
      BY DEF BlockInv
    <2>1. bstate[b] # "private" => bval'[b] = bval[b]
      BY <1>0f, <1>1, <1>3 DEF FcnInv
    <2> QED
      BY <1>1, <2>1 DEF BlockInv, ValidKey
  <1>9. ReqInv'
    BY <1>1, <1>1b DEF ReqInv
  <1>10. StepInv'
    BY <1>1, <1>1b DEF StepInv
  <1>11. ContentInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, i \in 1 .. n'[x] :
                              tab'[x][c][BlockOf(i)] # None =>
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, rec'[x], i)
                        /\ step'[x].on /\ step'[x].fwd =>
                              \A c \in Appended, i \in (step'[x].base + 1) .. step'[x].top :
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, step'[x].inputs, i)
                        /\ \A c \in Overwritten :
                              IF step'[x].on /\ step'[x].fwd
                              THEN bval'[live'[x][c]][1] = StateAt(ver', c, step'[x].inputs, step'[x].top)
                              ELSE bval'[live'[x][c]][1] = StateAt(ver', c, rec'[x], n'[x])
      BY DEF ContentInv
    <2>1. CASE x = r
      <3>1. step'[r].on /\ step'[r].fwd /\ step'[r].base = s.base /\ step'[r].top = s.top
            /\ step'[r].inputs = s.inputs
        BY ONLY <1>1, <1>1b
      <3>2. \A c \in Appended, i \in 1 .. n[r] :
              tab[r][c][BlockOf(i)] # None =>
                bval'[tab[r][c][BlockOf(i)]][SlotOf(i)] = bval[tab[r][c][BlockOf(i)]][SlotOf(i)]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[r], tab[r][c][BlockOf(i)] # None
                     PROVE  bval'[tab[r][c][BlockOf(i)]][SlotOf(i)] = bval[tab[r][c][BlockOf(i)]][SlotOf(i)]
          OBVIOUS
        <4>1. BlockOf(i) \in Indices /\ SlotOf(i) \in Slots
          BY <1>2, BlockSlotProps
        <4>2. tab[r][c][BlockOf(i)] \in Blocks
          BY <4>1 DEF Appended
        <4> QED
          BY <1>1, <1>6, <4>1, <4>2
      <3> QED
        BY <2>1, <1>1, <1>4, <1>5, <3>1, <3>2 DEF ContentInv, Running
    <2>2. CASE x # r
      <3>2. x \in Running /\ x \in Requests /\ n[x] \in 0 .. MaxLen /\ step'[x] = step[x]
        <4>1. x \in Requests /\ phase'[x] = "running"
          BY DEF Running
        <4>2. phase[x] = "running" /\ x \in Running /\ n[x] \in 0 .. MaxLen
          BY <1>1, <4>1 DEF Running, TypeInv
        <4>3. step'[x] = step[x]
          BY <2>2, <1>1, <4>1
        <4> QED
          BY ONLY <4>1, <4>2, <4>3
      <3>1. \A b \in Blocks : Holds(x, b) => bval'[b] = bval[b]
        <4> SUFFICES ASSUME NEW b \in Blocks, Holds(x, b) PROVE bval'[b] = bval[b]
          OBVIOUS
        <4>1. \A j \in Slots : target(b, j) = {}
          <5> SUFFICES ASSUME NEW j \in Slots, target(b, j) # {} PROVE FALSE
            OBVIOUS
          <5>0. PICK w \in target(b, j) : TRUE
            OBVIOUS
          <5>0a. w \in writes /\ w[1] = b
            BY <5>0
          <5>1. bstate[b] = "private" /\ Holds(r, b)
            BY <1>3, <5>0a
          <5> QED
            BY <2>2, <3>2, <5>1 DEF PrivUnique
        <4> QED
          BY <1>0f, <1>1, <4>1 DEF FcnInv
      <3>3. \A c \in Appended, i \in 1 .. n[x] :
              tab[x][c][BlockOf(i)] # None => bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[x], tab[x][c][BlockOf(i)] # None
                     PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
          OBVIOUS
        <4>0. i \in Nat /\ i >= 1 /\ i <= MaxLen
          BY ONLY <3>2, Assumptions DEF Sizes
        <4>1. BlockOf(i) \in Indices
          BY ONLY <4>0, BlockSlotProps
        <4>2. Holds(x, tab[x][c][BlockOf(i)]) /\ tab[x][c][BlockOf(i)] \in Blocks
          BY <3>2, <4>1 DEF Holds, Appended
        <4> QED
          BY <3>1, <4>2
      <3>4. step[x].on /\ step[x].fwd =>
              \A c \in Appended, i \in (step[x].base + 1) .. step[x].top :
                bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        <4> SUFFICES ASSUME step[x].on /\ step[x].fwd,
                            NEW c \in Appended, NEW i \in (step[x].base + 1) .. step[x].top
                     PROVE  bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
          OBVIOUS
        <4>1. BlockOf(i) \in StepIndices(step[x].base, step[x].top)
          BY <3>2, StepIndicesMem DEF Running, StepInv
        <4>2. tab[x][c][BlockOf(i)] # None /\ tab[x][c][BlockOf(i)] \in Blocks
              /\ Holds(x, tab[x][c][BlockOf(i)])
          BY <3>2, <4>1 DEF StepInv, StepIndices, Holds, Appended
        <4> QED
          BY <3>1, <4>2
      <3>5. \A c \in Overwritten : bval'[live[x][c]] = bval[live[x][c]]
        <4> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live[x][c]] = bval[live[x][c]]
          OBVIOUS
        <4>1. live[x][c] \in Blocks /\ Holds(x, live[x][c])
          BY <3>2 DEF ReqInv, Running, Holds, Overwritten
        <4> QED
          BY <3>1, <4>1
      <3> QED
        BY <2>2, <3>2, <3>3, <3>4, <3>5, <1>1 DEF ContentInv
    <2> QED
      BY <2>1, <2>2
  <1>12. RetainedInv'
    BY <1>1 DEF RetainedInv, Running, Reads
  <1>13. PrivUnique'
    BY <1>1 DEF PrivUnique, Holds
  <1>14. Bounded'
    <2>1. \A g \in Groups : {b \in Blocks : bstate'[b] # "free" /\ bgrp'[b] = g} = {b \in Blocks : bstate[b] # "free" /\ bgrp[b] = g}
      BY <1>1
    <2> QED
      BY <2>1 DEF Bounded, Used
  <1>15. FcnInv'
    BY ONLY <1>0f, <1>1, <1>1b DEF FcnInv
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15 DEF IndInv

=============================================================================
