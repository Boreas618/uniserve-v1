----------------------------- MODULE ContextStep1 -----------------------------
(***************************************************************************)
(* Inductive step of IndInv for Admit, Pick, and Forward                   *)
(* (multi-step in-flight queue model).                                     *)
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
        /\ steps[r] = <<>>
        /\ Room(g, Cardinality(Overwritten))
        /\ UNCHANGED <<rec, grp, steps, ver, faults, moves, preempts, ever>>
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
      BY <2>2, <1>1, <1>2 DEF BlockInv, ValidKey, ValidKeyAt
    <2> QED
      BY <2>1, <2>2
  <1>10. ReqInv'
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
    <2>1. CASE x = r
      <3>1. phase'[r] = "running" /\ n'[r] = d /\ steps'[r] = <<>> /\ grp'[r] = g /\ rec'[r] = rec[r]
            /\ Upper(r)' = d
        BY <1>1, <1>2, <1>3, SumBoundsEmpty DEF Upper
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
            /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
        BY <2>2, <1>1, <1>2 DEF Upper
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
  <1>11. RetainedInv'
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
  <1>12. StepInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, k \in StepIndices(n'[x], Upper(x)') :
                              tab'[x][c][k] # None /\ bstate'[tab'[x][c][k]] = "private"
                        /\ \A i, j \in 1 .. Len(steps'[x]) :
                              (j < i /\ steps'[x][i].fwd) => steps'[x][j].fwd
                        /\ \A j \in 1 .. Len(steps'[x]) :
                              /\ \A c \in Appended, k \in StepIndices(n'[x], n'[x] + SumBounds(SubSeq(steps'[x], 1, j))) :
                                    steps'[x][j].blk[c][k] = tab'[x][c][k]
                              /\ steps'[x][j].fwd =>
                                    LET s == steps'[x][j]
                                        prevN == IF j = 1 THEN n'[x] ELSE steps'[x][j - 1].m
                                        prevRec == IF j = 1 THEN rec'[x] ELSE steps'[x][j - 1].out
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
      BY DEF StepInv
    <2>1. CASE x = r
      <3>1. steps'[r] = <<>> /\ Len(steps'[r]) = 0 /\ Upper(r)' = n'[r]
        BY <1>1, <1>2, <1>3, EmptySeq, SumBoundsEmpty DEF Upper
      <3>2. \A c \in Appended, k \in StepIndices(n'[r], Upper(r)') :
              tab'[r][c][k] # None /\ bstate'[tab'[r][c][k]] = "private"
        BY <1>8, <1>10, <1>11, <2>1, <3>1, PartialBlockReservedPrime
      <3> QED
        BY <2>1, <3>1, <3>2
    <2>2. CASE x # r
      <3>1. x \in Running /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x]
            /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
        BY <2>2, <1>1, <1>2 DEF Running, Upper
      <3>2. \A c \in Appended, k \in StepIndices(n[x], Upper(x)) :
              tab[x][c][k] # None /\ bstate'[tab[x][c][k]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(n[x], Upper(x))
                     PROVE  tab[x][c][k] # None /\ bstate'[tab[x][c][k]] = "private"
          OBVIOUS
        <4>1. tab[x][c][k] # None /\ bstate[tab[x][c][k]] = "private"
          BY <3>1 DEF StepInv
        <4>2. tab[x][c][k] \in Blocks
          BY <3>1, <4>1 DEF Running, Appended, StepIndices
        <4> QED
          BY <4>1, <4>2, <1>7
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
      <3>1. steps'[r] = <<>> /\ LastRan(r)' = 0 /\ DevN(r)' = d /\ DevRec(r)' = rec[r] /\ ver' = ver
        <4>1. steps'[r] = <<>> /\ Len(steps'[r]) = 0 /\ Ran(r)' = {} /\ LastRan(r)' = 0
          BY <1>1, <1>2, EmptySeq DEF Ran, LastRan
        <4> QED
          BY <1>1, <1>2, <4>1 DEF DevN, DevRec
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
          BY <4>2, <4>6, BlockKeyContent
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
      <3>1. x \in Running /\ x \in Requests /\ ver' = ver
            /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x] /\ live'[x] = live[x]
            /\ steps'[x] = steps[x] /\ DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
            /\ DevN(x) \in 0 .. MaxLen
        BY <2>2, <1>1, <1>2, RanStepBounds DEF Running, DevN, DevRec, LastRan, Ran
      <3>2. \A c \in Appended, i \in 1 .. DevN(x) :
              tab[x][c][BlockOf(i)] # None => bval'[tab[x][c][BlockOf(i)]] = bval[tab[x][c][BlockOf(i)]]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(x), tab[x][c][BlockOf(i)] # None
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
      <3>3. \A c \in Overwritten : bval'[live[x][c]] = bval[live[x][c]]
        <4> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live[x][c]] = bval[live[x][c]]
          OBVIOUS
        <4>1. live[x][c] \in Blocks /\ bstate[live[x][c]] = "private"
          BY <3>1 DEF ReqInv, Running
        <4> QED
          BY <4>1, <1>7
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3 DEF ContentInv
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
  <1>1. /\ phase[r] = "running" /\ r \in Running
        /\ Len(steps[r]) < MaxInFlight
        /\ UNCHANGED <<bkey, bval, phase, rec, n, grp, live, ver, faults, moves, preempts, ever>>
    BY DEF Pick, Running
  <1>2. PICK k \in 1 .. MaxBound :
          LET top == Upper(r) + k
              need == {x \in Appended \X StepIndices(Upper(r), top) : tab[r][x[1]][x[2]] = None}
          IN /\ top <= MaxLen
             /\ Room(grp[r], Cardinality(need))
             /\ \E f \in [need -> FreeBlocks] :
                  /\ Injective(f)
                  /\ LET t == [c \in Contexts |-> [i \in Indices |->
                                 IF <<c, i>> \in need THEN f[<<c, i>>] ELSE tab[r][c][i]]]
                     IN
                     /\ tab' = [tab EXCEPT ![r] = t]
                     /\ steps' = [steps EXCEPT ![r] = Append(steps[r], Picked(k, t))]
                  /\ bstate' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN "private" ELSE bstate[b]]
                  /\ bgrp' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN grp[r] ELSE bgrp[b]]
                  /\ UNCHANGED <<bkey, bval>>
    <2>1. "ReserveLanded" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>2. PICK k \in 1 .. MaxBound :
            LET from == IF "ReserveLanded" \in Hazards THEN n[r] ELSE Upper(r)
                top == from + k
                need == {x \in Appended \X StepIndices(from, top) : tab[r][x[1]][x[2]] = None}
            IN /\ top <= MaxLen
               /\ Room(grp[r], Cardinality(need))
               /\ \E f \in [need -> FreeBlocks] :
                    /\ Injective(f)
                    /\ LET t == [c \in Contexts |-> [i \in Indices |->
                                   IF <<c, i>> \in need THEN f[<<c, i>>] ELSE tab[r][c][i]]]
                       IN
                       /\ tab' = [tab EXCEPT ![r] = t]
                       /\ steps' = [steps EXCEPT ![r] = Append(steps[r], Picked(k, t))]
                    /\ bstate' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN "private" ELSE bstate[b]]
                    /\ bgrp' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN grp[r] ELSE bgrp[b]]
                    /\ UNCHANGED <<bkey, bval>>
      BY ONLY Pick(r), Zenon DEF Pick
    <2> QED
      BY <2>1, <2>2
  <1> DEFINE top == Upper(r) + k
             need == {x \in Appended \X StepIndices(Upper(r), top) : tab[r][x[1]][x[2]] = None}
  <1>3. PICK f \in [need -> FreeBlocks] :
          /\ Injective(f)
          /\ LET t == [c \in Contexts |-> [i \in Indices |->
                         IF <<c, i>> \in need THEN f[<<c, i>>] ELSE tab[r][c][i]]]
             IN
             /\ tab' = [tab EXCEPT ![r] = t]
             /\ steps' = [steps EXCEPT ![r] = Append(steps[r], Picked(k, t))]
          /\ bstate' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN "private" ELSE bstate[b]]
          /\ bgrp' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN grp[r] ELSE bgrp[b]]
          /\ UNCHANGED <<bkey, bval>>
    BY <1>2, Zenon
  <1> DEFINE t == [c \in Contexts |-> [i \in Indices |->
                     IF <<c, i>> \in need THEN f[<<c, i>>] ELSE tab[r][c][i]]]
             st == Picked(k, t)
  <1>4. /\ n[r] \in Nat /\ SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat /\ n[r] <= Upper(r)
        /\ k \in Nat /\ k >= 1 /\ Upper(r) < top /\ top <= MaxLen
        /\ Len(steps[r]) \in Nat /\ Len(steps[r]) + 1 <= MaxInFlight
    <2>1. n[r] \in Nat /\ SumBounds(steps[r]) \in Nat /\ Upper(r) \in Nat /\ n[r] <= Upper(r)
      BY UpperProps DEF TypeInv
    <2>2. k \in Nat /\ k >= 1 /\ top <= MaxLen
      BY <1>2, Assumptions DEF Sizes
    <2>3. Len(steps[r]) \in Nat /\ Len(steps[r]) + 1 <= MaxInFlight
      BY <1>1, LenProperties, Assumptions DEF TypeInv, Sizes
    <2> QED
      BY ONLY <2>1, <2>2, <2>3
  <1>5. \A b \in Blocks : (\E x \in need : f[x] = b) => bstate[b] = "free"
    BY <1>3 DEF FreeBlocks
  <1>6. \A x \in need :
          /\ f[x] \in Blocks /\ f[x] # None
          /\ bstate[f[x]] = "free"
          /\ bstate'[f[x]] = "private"
          /\ bgrp'[f[x]] = grp[r]
          /\ bkey'[f[x]] = Nothing
          /\ (x[2] - 1) * B >= Upper(r)
          /\ (x[2] - 1) * B < top
          /\ x[2] * B > n[r]
    <2> SUFFICES ASSUME NEW x \in need
                 PROVE  /\ f[x] \in Blocks /\ f[x] # None
                        /\ bstate[f[x]] = "free"
                        /\ bstate'[f[x]] = "private"
                        /\ bgrp'[f[x]] = grp[r]
                        /\ bkey'[f[x]] = Nothing
                        /\ (x[2] - 1) * B >= Upper(r)
                        /\ (x[2] - 1) * B < top
                        /\ x[2] * B > n[r]
      OBVIOUS
    <2>1. x[1] \in Appended /\ x[2] \in StepIndices(Upper(r), top) /\ tab[r][x[1]][x[2]] = None
      OBVIOUS
    <2>2. x[2] \in Indices /\ (x[2] - 1) * B < top /\ x[2] * B > Upper(r)
      BY <2>1 DEF StepIndices
    <2>3. (x[2] - 1) * B \in Nat /\ x[2] * B \in Nat /\ x[2] * B > n[r]
      <3>1. x[2] \in Nat /\ x[2] >= 1 /\ B \in Nat
        BY <2>2, Assumptions DEF Indices, Sizes
      <3>2. (x[2] - 1) * B \in Nat /\ x[2] * B \in Nat
        BY ONLY <3>1, MulSub1
      <3> QED
        BY ONLY <1>4, <2>2, <3>2
    <2>4. (x[2] - 1) * B >= Upper(r)
      <3> SUFFICES ASSUME (x[2] - 1) * B < Upper(r) PROVE FALSE
        BY <1>4, <2>3
      <3>1. x[2] \in StepIndices(n[r], Upper(r))
        BY <2>2, <2>3 DEF StepIndices
      <3>2. tab[r][x[1]][x[2]] # None
        BY <1>1, <2>1, <3>1 DEF StepInv
      <3> QED
        BY <2>1, <3>2
    <2>5. f[x] \in FreeBlocks /\ f[x] \in Blocks /\ bstate[f[x]] = "free"
      BY <1>3 DEF FreeBlocks
    <2>6. bkey[f[x]] = Nothing
      BY <2>5 DEF BlockInv
    <2> QED
      BY <1>1, <1>3, <2>2, <2>3, <2>4, <2>5, <2>6
  <1>7. \A b \in Blocks : bstate[b] # "free" =>
          bstate'[b] = bstate[b] /\ bgrp'[b] = bgrp[b]
    BY <1>3, <1>5
  <1>7a. /\ t \in [Contexts -> [Indices -> Blocks \cup {None}]]
         /\ st \in StepRec
         /\ steps'[r] = Append(steps[r], st)
         /\ steps'[r] \in Seq(StepRec)
         /\ Len(steps'[r]) = Len(steps[r]) + 1
         /\ (\A j \in 1 .. Len(steps[r]) : steps'[r][j] = steps[r][j])
         /\ steps'[r][Len(steps[r]) + 1] = st
         /\ SumBounds(steps'[r]) = SumBounds(steps[r]) + k
         /\ Upper(r)' = top
         /\ Ran(r)' = Ran(r)
         /\ LastRan(r)' = LastRan(r)
         /\ DevN(r)' = DevN(r)
         /\ DevRec(r)' = DevRec(r)
    <2>1. t \in [Contexts -> [Indices -> Blocks \cup {None}]]
      BY <1>6
    <2>2. st \in StepRec
      <3>1. [c \in Appended |-> t[c]] \in [Appended -> [Indices -> Blocks \cup {None}]]
        BY <2>1 DEF Appended
      <3>2. 0 \in 0 .. MaxLen /\ <<>> \in Seq(Vocab)
        BY EmptySeq
      <3> QED
        BY <1>2, <3>1, <3>2 DEF Picked, StepRec
    <2>3. /\ steps'[r] = Append(steps[r], st)
          /\ steps'[r] \in Seq(StepRec)
          /\ Len(steps'[r]) = Len(steps[r]) + 1
          /\ (\A j \in 1 .. Len(steps[r]) : steps'[r][j] = steps[r][j])
          /\ steps'[r][Len(steps[r]) + 1] = st
      <3>1. steps'[r] = Append(steps[r], st) /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ st \in StepRec
        BY <1>3, <1>4, <2>2
      <3>2. Append(steps[r], st) \in Seq(StepRec)
            /\ Len(Append(steps[r], st)) = Len(steps[r]) + 1
            /\ \A j \in 1 .. (Len(steps[r]) + 1) :
                 Append(steps[r], st)[j] = IF j <= Len(steps[r]) THEN steps[r][j] ELSE st
        BY ONLY <3>1, AppendProperties
      <3> QED
        BY ONLY <3>1, <3>2
    <2>4. SumBounds(steps'[r]) = SumBounds(steps[r]) + k /\ Upper(r)' = top
      <3>1. SumBounds(Append(steps[r], st)) = SumBounds(steps[r]) + st.bound
        BY <2>2, SumBoundsAppend
      <3>2. st.bound = k
        BY DEF Picked
      <3> QED
        BY <1>1, <1>4, <2>3, <3>1, <3>2 DEF Upper
    <2>5. Ran(r)' = Ran(r)
      <3>1. ~st.fwd
        BY DEF Picked
      <3>2. \A j \in 1 .. Len(steps'[r]) : j \in 1 .. Len(steps[r]) \/ j = Len(steps[r]) + 1
        BY <1>4, <2>3
      <3> QED
        BY <1>4, <2>3, <3>1, <3>2 DEF Ran
    <2>6. LastRan(r)' = LastRan(r)
      BY <2>5 DEF LastRan
    <2>7. DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
      <3>1. LastRan(r) \in 0 .. Len(steps[r])
        BY <1>1, RanPrefix
      <3>2. CASE LastRan(r) = 0
        BY <1>1, <2>6, <3>2 DEF DevN, DevRec
      <3>3. CASE LastRan(r) > 0
        <4>1. LastRan(r) \in 1 .. Len(steps[r]) /\ steps'[r][LastRan(r)] = steps[r][LastRan(r)]
          BY <1>4, <2>3, <3>1, <3>3
        <4> QED
          BY <2>6, <3>3, <4>1 DEF DevN, DevRec
      <3> QED
        BY <1>4, <3>1, <3>2, <3>3
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7
  <1>8. TypeInv'
    <2>1. tab' \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
      BY <1>3, <1>7a
    <2>2. steps' \in [Requests -> Seq(StepRec)] /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      BY <1>3, <1>4, <1>7a
    <2>3. bstate' \in [Blocks -> {"free", "private", "shared"}]
          /\ bgrp' \in [Blocks -> Groups \cup {None}]
      <3>1. bstate' \in [Blocks -> {"free", "private", "shared"}]
        BY <1>3
      <3>2. grp[r] \in Groups /\ bgrp' \in [Blocks -> Groups \cup {None}]
        BY <1>3
      <3> QED
        BY ONLY <3>1, <3>2
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3 DEF TypeInv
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
      BY <2>2, <1>1, <1>3 DEF BlockInv, ValidKey, ValidKeyAt
    <2> QED
      BY <2>1, <2>2
  <1>10. ReqInv'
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
                                    /\ \A idx \in Indices :
                                          tab'[x][c][idx] # None =>
                                              bstate'[tab'[x][c][idx]] = "shared" /\ bgrp'[tab'[x][c][idx]] = grp'[x]
                              /\ \A c \in Appended, idx \in Indices :
                                    tab'[x][c][idx] # None =>
                                        /\ bstate'[tab'[x][c][idx]] # "free"
                                        /\ bgrp'[tab'[x][c][idx]] = grp'[x]
                                        /\ (idx - 1) * B < Upper(x)'
                                        /\ idx * B > n'[x] => bstate'[tab'[x][c][idx]] = "private"
      BY DEF ReqInv
    <2>1. CASE x = r
      <3>1. \A c \in Overwritten, idx \in Indices : tab'[r][c][idx] = tab[r][c][idx]
        <4> SUFFICES ASSUME NEW c \in Overwritten, NEW idx \in Indices
                     PROVE  tab'[r][c][idx] = tab[r][c][idx]
          OBVIOUS
        <4>1. c \in Contexts /\ c \notin Appended
          BY AppendedDisjointOverwritten DEF Overwritten
        <4>2. <<c, idx>> \notin need
          BY <4>1
        <4> QED
          BY <4>1, <4>2, <1>3
      <3>2. \A c \in Appended, idx \in Indices :
              tab'[r][c][idx] # None =>
                /\ bstate'[tab'[r][c][idx]] # "free"
                /\ bgrp'[tab'[r][c][idx]] = grp[r]
                /\ (idx - 1) * B < top
                /\ idx * B > n[r] => bstate'[tab'[r][c][idx]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW idx \in Indices, tab'[r][c][idx] # None
                     PROVE  /\ bstate'[tab'[r][c][idx]] # "free"
                            /\ bgrp'[tab'[r][c][idx]] = grp[r]
                            /\ (idx - 1) * B < top
                            /\ idx * B > n[r] => bstate'[tab'[r][c][idx]] = "private"
          OBVIOUS
        <4>1. CASE <<c, idx>> \in need
          BY <4>1, <1>3, <1>6 DEF Appended
        <4>2. CASE <<c, idx>> \notin need
          <5>1. tab'[r][c][idx] = tab[r][c][idx] /\ tab[r][c][idx] \in Blocks
            BY <4>2, <1>3 DEF Appended
          <5>2. bstate[tab[r][c][idx]] # "free" /\ bgrp[tab[r][c][idx]] = grp[r]
                /\ (idx - 1) * B < Upper(r)
                /\ (idx * B > n[r] => bstate[tab[r][c][idx]] = "private")
            BY <5>1, <1>1 DEF ReqInv
          <5>3. (idx - 1) * B < top
            BY <1>4, <5>2, MulSub1 DEF Indices
          <5> QED
            BY <5>1, <5>2, <5>3, <1>7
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
        BY <2>1, <1>1, <1>4, <1>7a, <3>2, <3>3 DEF ReqInv
    <2>2. CASE x # r
      <3>1. tab'[x] = tab[x] /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
        BY <2>2, <1>1, <1>3 DEF Upper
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
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, idx \in StepIndices(n'[x], Upper(x)') :
                              tab'[x][c][idx] # None /\ bstate'[tab'[x][c][idx]] = "private"
                        /\ \A i, j \in 1 .. Len(steps'[x]) :
                              (j < i /\ steps'[x][i].fwd) => steps'[x][j].fwd
                        /\ \A j \in 1 .. Len(steps'[x]) :
                              /\ \A c \in Appended, idx \in StepIndices(n'[x], n'[x] + SumBounds(SubSeq(steps'[x], 1, j))) :
                                    steps'[x][j].blk[c][idx] = tab'[x][c][idx]
                              /\ steps'[x][j].fwd =>
                                    LET s == steps'[x][j]
                                        prevN == IF j = 1 THEN n'[x] ELSE steps'[x][j - 1].m
                                        prevRec == IF j = 1 THEN rec'[x] ELSE steps'[x][j - 1].out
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
      BY DEF StepInv
    <2>1. CASE x = r
      <3>1. \A c \in Appended, idx \in StepIndices(n[r], top) :
              tab'[r][c][idx] # None /\ bstate'[tab'[r][c][idx]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW idx \in StepIndices(n[r], top)
                     PROVE  tab'[r][c][idx] # None /\ bstate'[tab'[r][c][idx]] = "private"
          OBVIOUS
        <4>1. idx \in Indices /\ (idx - 1) * B < top /\ idx * B > n[r]
          BY DEF StepIndices
        <4>2. CASE tab[r][c][idx] = None
          <5>1. (idx - 1) * B >= Upper(r)
            <6> SUFFICES ASSUME (idx - 1) * B < Upper(r) PROVE FALSE
              BY <1>4, <4>1, MulSub1 DEF Indices
            <6>1. idx \in StepIndices(n[r], Upper(r))
              BY <4>1 DEF StepIndices
            <6> QED
              BY <1>1, <4>2, <6>1 DEF StepInv
          <5>2. idx * B > Upper(r)
            BY <1>4, <4>1, <5>1, MulSub1 DEF Indices
          <5>3. <<c, idx>> \in need
            BY <4>1, <4>2, <5>2 DEF StepIndices
          <5> QED
            BY <1>3, <1>6, <4>1, <5>3 DEF Appended
        <4>3. CASE tab[r][c][idx] # None
          <5>1. <<c, idx>> \notin need /\ tab'[r][c][idx] = tab[r][c][idx]
            BY <1>3, <4>1, <4>3 DEF Appended
          <5>2. tab[r][c][idx] \in Blocks /\ bstate[tab[r][c][idx]] = "private"
            BY <1>1, <4>1, <4>3 DEF ReqInv, Appended
          <5> QED
            BY <1>7, <4>3, <5>1, <5>2
        <4> QED
          BY <4>2, <4>3
      <3>2. \A i, j \in 1 .. Len(steps'[r]) : (j < i /\ steps'[r][i].fwd) => steps'[r][j].fwd
        <4> SUFFICES ASSUME NEW i \in 1 .. Len(steps'[r]), NEW j \in 1 .. Len(steps'[r]),
                            j < i, steps'[r][i].fwd
                     PROVE  steps'[r][j].fwd
          OBVIOUS
        <4>1. ~st.fwd /\ i # Len(steps[r]) + 1
          BY <1>7a DEF Picked
        <4>2. i \in 1 .. Len(steps[r]) /\ j \in 1 .. Len(steps[r])
          BY <1>4, <1>7a, <4>1
        <4> QED
          BY <1>1, <1>7a, <4>2 DEF StepInv
      <3>3. \A j \in 1 .. Len(steps'[r]) :
              /\ \A c \in Appended, idx \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps'[r], 1, j))) :
                    steps'[r][j].blk[c][idx] = tab'[r][c][idx]
              /\ steps'[r][j].fwd =>
                    LET s == steps'[r][j]
                        prevN == IF j = 1 THEN n[r] ELSE steps'[r][j - 1].m
                        prevRec == IF j = 1 THEN rec[r] ELSE steps'[r][j - 1].out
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
        <4> SUFFICES ASSUME NEW j \in 1 .. Len(steps'[r])
                     PROVE  /\ \A c \in Appended, idx \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps'[r], 1, j))) :
                                  steps'[r][j].blk[c][idx] = tab'[r][c][idx]
                            /\ steps'[r][j].fwd =>
                                  LET s == steps'[r][j]
                                      prevN == IF j = 1 THEN n[r] ELSE steps'[r][j - 1].m
                                      prevRec == IF j = 1 THEN rec[r] ELSE steps'[r][j - 1].out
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
          OBVIOUS
        <4>1. CASE j <= Len(steps[r])
          <5>1a. j \in 1 .. Len(steps[r]) /\ j \in 0 .. Len(steps[r])
                 /\ (j # 1 => j - 1 \in 1 .. Len(steps[r]))
            BY <1>4, <1>7a, <4>1
          <5>1. j \in 1 .. Len(steps[r]) /\ j \in 0 .. Len(steps[r])
                /\ steps'[r][j] = steps[r][j]
                /\ (j # 1 => j - 1 \in 1 .. Len(steps[r]) /\ steps'[r][j - 1] = steps[r][j - 1])
            BY <1>7a, <5>1a
          <5>2. SubSeq(steps'[r], 1, j) = SubSeq(steps[r], 1, j)
            BY <1>7a, <5>1, SubSeqAppendPrefix
          <5>3. \A c \in Appended, idx \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, j))) :
                  steps[r][j].blk[c][idx] = tab'[r][c][idx]
            <6> SUFFICES ASSUME NEW c \in Appended,
                                NEW idx \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, j)))
                         PROVE  steps[r][j].blk[c][idx] = tab'[r][c][idx]
              OBVIOUS
            <6>1. SumBounds(SubSeq(steps[r], 1, j)) \in Nat
                  /\ SumBounds(SubSeq(steps[r], 1, j)) <= SumBounds(steps[r])
              BY <5>1, SumBoundsPrefixLe
            <6>2. idx \in StepIndices(n[r], Upper(r))
              <7>1. n[r] \in Nat /\ Upper(r) \in Nat /\ n[r] <= n[r]
                    /\ n[r] + SumBounds(SubSeq(steps[r], 1, j)) \in Nat
                    /\ n[r] + SumBounds(SubSeq(steps[r], 1, j)) <= Upper(r)
                BY <1>4, <6>1 DEF Upper
              <7> QED
                BY <7>1, StepIndicesMono
            <6>3. tab[r][c][idx] # None /\ steps[r][j].blk[c][idx] = tab[r][c][idx]
              BY <1>1, <5>1, <6>2 DEF StepInv
            <6>4. <<c, idx>> \notin need /\ tab'[r][c][idx] = tab[r][c][idx]
              BY <1>3, <6>2, <6>3 DEF StepIndices, Appended
            <6> QED
              BY <6>3, <6>4
          <5> QED
            BY <1>1, <5>1, <5>2, <5>3 DEF StepInv
        <4>2. CASE j = Len(steps[r]) + 1
          <5>1. steps'[r][j] = st /\ ~st.fwd
            BY <1>7a, <4>2 DEF Picked
          <5>2. \A c \in Appended, idx \in Indices : st.blk[c][idx] = tab'[r][c][idx]
            BY <1>3 DEF Picked, Appended
          <5> QED
            BY <5>1, <5>2 DEF StepIndices
        <4> QED
          BY <1>4, <1>7a, <4>1, <4>2
      <3> QED
        BY <2>1, <1>1, <1>7a, <3>1, <3>2, <3>3
    <2>2. CASE x # r
      <3>1. x \in Running /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ tab'[x] = tab[x]
            /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
        BY <2>2, <1>1, <1>3 DEF Running, Upper
      <3>2. \A c \in Appended, idx \in StepIndices(n[x], Upper(x)) :
              tab[x][c][idx] # None /\ bstate'[tab[x][c][idx]] = "private"
        <4> SUFFICES ASSUME NEW c \in Appended, NEW idx \in StepIndices(n[x], Upper(x))
                     PROVE  tab[x][c][idx] # None /\ bstate'[tab[x][c][idx]] = "private"
          OBVIOUS
        <4>1. tab[x][c][idx] # None /\ bstate[tab[x][c][idx]] = "private"
          BY <3>1 DEF StepInv
        <4>2. tab[x][c][idx] \in Blocks
          BY <3>1, <4>1 DEF Running, Appended, StepIndices
        <4> QED
          BY <4>1, <4>2, <1>7
      <3> QED
        BY <3>1, <3>2 DEF StepInv
    <2> QED
      BY <2>1, <2>2
  <1>12. ContentInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, i \in 1 .. DevN(x)' :
                              tab'[x][c][BlockOf(i)] # None =>
                                  bval'[tab'[x][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver', c, DevRec(x)', i)
                        /\ \A c \in Overwritten :
                              bval'[live'[x][c]][1] = StateAt(ver', c, DevRec(x)', DevN(x)')
      BY DEF ContentInv
    <2>1. x \in Running /\ x \in Requests /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ ver' = ver /\ live'[x] = live[x]
      BY <1>1 DEF Running
    <2>2. CASE x = r
      <3>1. DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r) /\ DevN(r) \in 0 .. MaxLen /\ DevN(r) <= Upper(r)
        BY <1>1, <1>7a, RanStepBounds
      <3>2. \A c \in Appended, i \in 1 .. DevN(r) : tab'[r][c][BlockOf(i)] = tab[r][c][BlockOf(i)]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(r)
                     PROVE  tab'[r][c][BlockOf(i)] = tab[r][c][BlockOf(i)]
          OBVIOUS
        <4>1. i \in Nat /\ i >= 1 /\ i <= MaxLen /\ i <= Upper(r)
          BY <1>4, <3>1
        <4>2. BlockOf(i) \in Indices /\ (BlockOf(i) - 1) * B < i
          BY <4>1, BlockSlotProps
        <4>3. <<c, BlockOf(i)>> \notin need
          <5> SUFFICES ASSUME <<c, BlockOf(i)>> \in need PROVE FALSE
            OBVIOUS
          <5>1. (BlockOf(i) - 1) * B >= Upper(r)
            BY <1>6
          <5>2. (BlockOf(i) - 1) * B \in Nat
            BY <4>2, MulSub1 DEF Indices
          <5> QED
            BY ONLY <1>4, <4>1, <4>2, <5>1, <5>2
        <4> QED
          BY <1>3, <4>2, <4>3 DEF Appended
      <3> QED
        BY <1>1, <2>1, <2>2, <3>1, <3>2 DEF ContentInv
    <2>3. CASE x # r
      <3>1. tab'[x] = tab[x] /\ steps'[x] = steps[x] /\ DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
        BY <2>1, <2>3, <1>1, <1>3 DEF DevN, DevRec, LastRan, Ran
      <3> QED
        BY <1>1, <2>1, <2>3, <3>1 DEF ContentInv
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
      <3>1. IsFiniteSet(StepIndices(Upper(r), top))
        BY IndicesFinite, FS_Subset DEF StepIndices
      <3>2. IsFiniteSet(Appended \X StepIndices(Upper(r), top))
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
    BY ONLY <1>0f, <1>1 DEF FcnInv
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
  <1> DEFINE i == LastRan(r) + 1
             s == steps[r][i]
             base == DevN(r)
             top == base + s.bound
             dev == DevRec(r)
             L == Len(dev)
  <1>1. /\ phase[r] = "running" /\ r \in Running
        /\ i <= Len(steps[r])
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, bstate, bkey, bgrp, ver, faults, moves, preempts, ever>>
    <2>1. "PreemptStep" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2> QED
      BY <2>1, Forward(r) DEF Forward, Running
  <1>2. /\ Len(steps[r]) \in Nat /\ LastRan(r) \in 0 .. Len(steps[r])
        /\ i \in 1 .. Len(steps[r]) /\ s \in StepRec /\ ~s.fwd /\ s.bound \in 1 .. MaxBound /\ s.bound \in Nat
        /\ base \in 0 .. MaxLen /\ n[r] <= base /\ base < L
        /\ dev \in Seq(Vocab) /\ L \in Nat
        /\ base < top /\ top <= n[r] + SumBounds(SubSeq(steps[r], 1, i))
        /\ top <= Upper(r) /\ top <= MaxLen /\ top \in 0 .. MaxLen
        /\ \A c \in Appended, k \in StepIndices(base, top) :
              s.blk[c][k] = tab[r][c][k] /\ tab[r][c][k] # None /\ bstate[tab[r][c][k]] = "private"
        /\ \A c \in Overwritten : live[r][c] \in Blocks /\ bstate[live[r][c]] = "private"
    <2>1. Len(steps[r]) \in Nat /\ LastRan(r) \in 0 .. Len(steps[r])
          /\ (\A j \in 1 .. Len(steps[r]) : steps[r][j].fwd <=> j <= LastRan(r))
      BY <1>1, LenProperties, RanPrefix
    <2>2. i \in 1 .. Len(steps[r]) /\ s \in StepRec /\ ~s.fwd
          /\ s.bound \in 1 .. MaxBound /\ s.bound \in Nat /\ s.bound >= 1
      BY <1>1, <2>1, ElementOfSeq DEF StepRec
    <2>3. base \in 0 .. MaxLen /\ dev \in Seq(Vocab) /\ L \in Nat
          /\ n[r] <= base /\ base <= Upper(r) /\ base < L
          /\ Upper(r) \in Nat /\ Upper(r) <= MaxLen /\ SumBounds(steps[r]) \in Nat
          /\ (LastRan(r) > 0 => base <= n[r] + SumBounds(SubSeq(steps[r], 1, LastRan(r))))
      BY <1>1, RanStepBounds, UpperProps, LenProperties DEF ReqInv
    <2>4. top <= n[r] + SumBounds(SubSeq(steps[r], 1, i)) /\ top <= Upper(r) /\ top <= MaxLen
      <3>1. i - 1 = LastRan(r) /\ i \in 0 .. Len(steps[r])
        BY <2>1, <2>2
      <3>2. SumBounds(SubSeq(steps[r], 1, i)) = SumBounds(SubSeq(steps[r], 1, LastRan(r))) + s.bound
            /\ SumBounds(SubSeq(steps[r], 1, i)) \in Nat
            /\ SumBounds(SubSeq(steps[r], 1, i)) <= SumBounds(steps[r])
        BY <2>2, <3>1, SumBoundsSubSeqStep, SumBoundsPrefixLe
      <3>3. CASE LastRan(r) = 0
        <4>1. base = n[r] /\ SubSeq(steps[r], 1, 0) = <<>> /\ SumBounds(SubSeq(steps[r], 1, 0)) = 0
          BY <3>3, SubSeqEmpty, SumBoundsEmpty DEF DevN
        <4> QED
          BY <2>2, <2>3, <3>2, <3>3, <4>1 DEF Upper
      <3>4. CASE LastRan(r) > 0
        <4>1. SumBounds(SubSeq(steps[r], 1, LastRan(r))) \in Nat
          BY <2>1, SumBoundsPrefixLe
        <4> QED
          BY <2>2, <2>3, <3>2, <3>4, <4>1 DEF Upper
      <3> QED
        BY <2>1, <3>3, <3>4
    <2>5. \A c \in Appended, k \in StepIndices(base, top) :
            s.blk[c][k] = tab[r][c][k] /\ tab[r][c][k] # None /\ bstate[tab[r][c][k]] = "private"
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(base, top)
                   PROVE  s.blk[c][k] = tab[r][c][k] /\ tab[r][c][k] # None /\ bstate[tab[r][c][k]] = "private"
        OBVIOUS
      <3>1. n[r] \in Nat /\ base \in Nat /\ top \in Nat
            /\ SumBounds(SubSeq(steps[r], 1, i)) \in Nat
            /\ n[r] + SumBounds(SubSeq(steps[r], 1, i)) \in Nat
            /\ Upper(r) \in Nat
        BY <2>2, <2>3, SumBoundsPrefixLe DEF TypeInv
      <3>2. k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, i)))
            /\ k \in StepIndices(n[r], Upper(r))
        BY <2>2, <2>3, <2>4, <3>1, StepIndicesMono
      <3> QED
        BY <1>1, <2>2, <3>2 DEF StepInv
    <2>6. \A c \in Overwritten : live[r][c] \in Blocks /\ bstate[live[r][c]] = "private"
      BY <1>1 DEF ReqInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6
  <1>3. PICK ds \in [1 .. (IF top > L THEN top - L ELSE 0) -> Vocab] :
          LET inputs == IF top > L THEN dev \o ds ELSE Prefix(dev, top)
              m == IF top > L THEN L + Accepted(inputs, L, top) ELSE top
              out == IF top < L THEN dev ELSE Prefix(inputs, m) \o <<NextToken(Prefix(inputs, m))>>
              appW == {<<s.blk[x[1]][BlockOf(x[2])], SlotOf(x[2]), PosContent(ver, x[1], inputs, x[2])>> :
                         x \in Appended \X ((base + 1) .. top)}
              owW == {<<live[r][c], 1, StateAt(ver, c, inputs, m)>> :
                        c \in {c \in Overwritten : live[r][c] # None}}
              writes == appW \cup owW
              target(b, j) == {w \in writes : w[1] = b /\ w[2] = j}
          IN
          /\ bval' = [b \in Blocks |-> [j \in Slots |->
                         IF target(b, j) # {} THEN (CHOOSE w \in target(b, j) : TRUE)[3] ELSE bval[b][j]]]
          /\ steps' = [steps EXCEPT ![r] =
                         [steps[r] EXCEPT ![i] = [s EXCEPT !.fwd = TRUE, !.base = base,
                             !.top = top, !.inputs = inputs, !.m = m, !.out = out]]]
    <2>1. "KeepLive" \notin Hazards /\ phase[r] = "running"
      BY <1>1, Assumptions DEF Design
    <2>2. PICK ds \in [1 .. (IF top > L THEN top - L ELSE 0) -> Vocab] :
            LET inputs == IF top > L THEN dev \o ds ELSE Prefix(dev, top)
                m == IF top > L THEN L + Accepted(inputs, L, top) ELSE top
                out == IF top < L THEN dev ELSE Prefix(inputs, m) \o <<NextToken(Prefix(inputs, m))>>
                writes == {<<s.blk[x[1]][BlockOf(x[2])], SlotOf(x[2]), PosContent(ver, x[1], inputs, x[2])>> :
                             x \in Appended \X ((base + 1) .. top)}
                          \cup {<<live[r][c], 1,
                                  StateAt(ver, c, inputs, IF "KeepLive" \in Hazards THEN top ELSE m)>> :
                                  c \in {c \in Overwritten : live[r][c] # None}}
                target(b, j) == {w \in writes : w[1] = b /\ w[2] = j}
            IN
            /\ bval' = [b \in Blocks |-> [j \in Slots |->
                           IF target(b, j) # {} THEN (CHOOSE w \in target(b, j) : TRUE)[3] ELSE bval[b][j]]]
            /\ steps' = [steps EXCEPT ![r] =
                           IF phase[r] = "running"
                           THEN [steps[r] EXCEPT ![i] = [s EXCEPT !.fwd = TRUE, !.base = base,
                                     !.top = top, !.inputs = inputs, !.m = m, !.out = out]]
                           ELSE Tail(steps[r])]
      BY ONLY Forward(r), Zenon DEF Forward
    <2> QED
      BY <2>1, <2>2
  <1> DEFINE inputs == IF top > L THEN dev \o ds ELSE Prefix(dev, top)
             m == IF top > L THEN L + Accepted(inputs, L, top) ELSE top
             out == IF top < L THEN dev ELSE Prefix(inputs, m) \o <<NextToken(Prefix(inputs, m))>>
             appWrites == {<<s.blk[x[1]][BlockOf(x[2])], SlotOf(x[2]), PosContent(ver, x[1], inputs, x[2])>> :
                             x \in Appended \X ((base + 1) .. top)}
             owWrites == {<<live[r][c], 1, StateAt(ver, c, inputs, m)>> :
                            c \in {c \in Overwritten : live[r][c] # None}}
             writes == appWrites \cup owWrites
             target(b, j) == {w \in writes : w[1] = b /\ w[2] = j}
             s2 == [s EXCEPT !.fwd = TRUE, !.base = base, !.top = top, !.inputs = inputs, !.m = m, !.out = out]
  <1> HIDE DEF appWrites
  <1>3a. /\ bval' = [b \in Blocks |-> [j \in Slots |->
                        IF target(b, j) # {} THEN (CHOOSE w \in target(b, j) : TRUE)[3] ELSE bval[b][j]]]
         /\ steps' = [steps EXCEPT ![r] = [steps[r] EXCEPT ![i] = s2]]
    BY <1>3 DEF appWrites
  <1>3b. \A w : w \in appWrites <=>
           \E c \in Appended, pos \in (base + 1) .. top :
             w = <<s.blk[c][BlockOf(pos)], SlotOf(pos), PosContent(ver, c, inputs, pos)>>
    <2> SUFFICES ASSUME NEW w
                 PROVE  w \in appWrites <=>
                        \E c \in Appended, pos \in (base + 1) .. top :
                          w = <<s.blk[c][BlockOf(pos)], SlotOf(pos), PosContent(ver, c, inputs, pos)>>
      OBVIOUS
    <2>1. w \in appWrites =>
            \E c \in Appended, pos \in (base + 1) .. top :
              w = <<s.blk[c][BlockOf(pos)], SlotOf(pos), PosContent(ver, c, inputs, pos)>>
      <3> SUFFICES ASSUME w \in appWrites
                   PROVE  \E c \in Appended, pos \in (base + 1) .. top :
                            w = <<s.blk[c][BlockOf(pos)], SlotOf(pos), PosContent(ver, c, inputs, pos)>>
        OBVIOUS
      <3>1. PICK x \in Appended \X ((base + 1) .. top) :
              w = <<s.blk[x[1]][BlockOf(x[2])], SlotOf(x[2]), PosContent(ver, x[1], inputs, x[2])>>
        BY DEF appWrites
      <3>2. x[1] \in Appended /\ x[2] \in (base + 1) .. top
        BY <3>1
      <3> QED
        BY <3>1, <3>2
    <2>2. (\E c \in Appended, pos \in (base + 1) .. top :
             w = <<s.blk[c][BlockOf(pos)], SlotOf(pos), PosContent(ver, c, inputs, pos)>>)
          => w \in appWrites
      <3> SUFFICES ASSUME \E c \in Appended, pos \in (base + 1) .. top :
                            w = <<s.blk[c][BlockOf(pos)], SlotOf(pos), PosContent(ver, c, inputs, pos)>>
                   PROVE  w \in appWrites
        OBVIOUS
      <3>1. PICK c \in Appended, pos \in (base + 1) .. top :
              w = <<s.blk[c][BlockOf(pos)], SlotOf(pos), PosContent(ver, c, inputs, pos)>>
        OBVIOUS
      <3>2. <<c, pos>> \in Appended \X ((base + 1) .. top)
            /\ w = <<s.blk[<<c, pos>>[1]][BlockOf(<<c, pos>>[2])], SlotOf(<<c, pos>>[2]), PosContent(ver, <<c, pos>>[1], inputs, <<c, pos>>[2])>>
        BY <3>1
      <3> QED
        BY <3>2 DEF appWrites
    <2> QED
      BY <2>1, <2>2
  (* Sequence and arithmetic properties of inputs, m, out. *)
  <1>4. /\ inputs \in Seq(Vocab) /\ Len(inputs) = top
        /\ base < m /\ m <= top /\ m \in 0 .. MaxLen /\ m \in Nat
        /\ out \in Seq(Vocab) /\ Len(out) >= L /\ m < Len(out)
        /\ Prefix(out, L) = dev
        /\ Prefix(out, m) = Prefix(inputs, m)
        /\ \A p \in (L + 1) .. Len(out) : out[p] = NextToken(Prefix(out, p - 1))
    <2>1. CASE top < L
      <3>0a. top \in Nat /\ L \in Nat
        BY <1>2, Assumptions DEF Sizes
      <3>0. top \in Nat /\ L \in Nat /\ ~(top > L)
        BY ONLY <2>1, <3>0a
      <3>1. inputs = Prefix(dev, top) /\ m = top /\ out = dev
        BY <2>1, <3>0
      <3>2. inputs \in Seq(Vocab) /\ Len(inputs) = top
        BY <1>2, <2>1, <3>1, PrefixProps
      <3>3. Prefix(out, L) = dev /\ Prefix(out, m) = Prefix(inputs, m)
        BY <1>2, <2>1, <3>1, <3>2, PrefixFull
      <3> QED
        BY <1>2, <2>1, <3>1, <3>2, <3>3
    <2>2. CASE top = L
      <3>1. inputs = Prefix(dev, L) /\ inputs = dev /\ m = L
            /\ out = Prefix(inputs, L) \o <<NextToken(Prefix(inputs, L))>>
        BY <1>2, <2>2, PrefixFull
      <3> DEFINE v == NextToken(dev)
      <3>2. v \in Vocab /\ out = Append(dev, v)
        BY <1>2, <3>1, PrefixFull, AppendIsConcat
      <3>3. out \in Seq(Vocab) /\ Len(out) = L + 1
            /\ (\A p \in 1 .. L : out[p] = dev[p]) /\ out[L + 1] = v
        <4>1. dev \in Seq(Vocab) /\ L = Len(dev) /\ L \in Nat /\ v \in Vocab /\ out = Append(dev, v)
          BY <1>2, <3>2
        <4>2. Append(dev, v) \in Seq(Vocab) /\ Len(Append(dev, v)) = L + 1
              /\ \A p \in 1 .. (L + 1) : Append(dev, v)[p] = IF p <= L THEN dev[p] ELSE v
          BY ONLY <4>1, AppendProperties
        <4> QED
          BY ONLY <4>1, <4>2
      <3>4. Prefix(out, L) = dev
        <4>1. Prefix(out, L) \in Seq(Vocab) /\ Len(Prefix(out, L)) = L
              /\ \A p \in 1 .. L : Prefix(out, L)[p] = out[p]
          BY <1>2, <3>3, PrefixProps
        <4> QED
          BY <1>2, <3>3, <4>1, SeqEqual
      <3>5. \A p \in (L + 1) .. Len(out) : out[p] = NextToken(Prefix(out, p - 1))
        BY <1>2, <3>3, <3>4
      <3> QED
        BY <1>2, <2>2, <3>1, <3>3, <3>4, <3>5, PrefixFull
    <2>3. CASE top > L
      <3>1. ds \in Seq(Vocab) /\ Len(ds) = top - L
        <4>1. top - L \in Nat /\ ds \in [1 .. (top - L) -> Vocab]
          BY <1>2, <2>3
        <4>2. ds = [q \in 1 .. (top - L) |-> ds[q]] /\ \A q \in 1 .. (top - L) : ds[q] \in Vocab
          BY <4>1
        <4>3. [q \in 1 .. (top - L) |-> ds[q]] \in Seq(Vocab)
          BY ONLY <4>1, <4>2, IsASeq
        <4>4. ds \in Seq(Vocab)
          BY ONLY <4>2, <4>3
        <4>5. Len(ds) \in Nat /\ DOMAIN ds = 1 .. Len(ds) /\ DOMAIN ds = 1 .. (top - L)
          BY <4>1, <4>4, LenProperties
        <4>6. Len(ds) = top - L
          <5>1. CASE Len(ds) < top - L
            <6>1. top - L \in 1 .. (top - L) /\ top - L \notin 1 .. Len(ds)
              BY <4>1, <4>5, <5>1
            <6> QED
              BY <4>5, <6>1
          <5>2. CASE top - L < Len(ds)
            <6>1. Len(ds) \in 1 .. Len(ds) /\ Len(ds) \notin 1 .. (top - L)
              BY <4>1, <4>5, <5>2
            <6> QED
              BY <4>5, <6>1
          <5> QED
            BY <4>1, <4>5, <5>1, <5>2
        <4> QED
          BY <4>4, <4>6
      <3>2. inputs = dev \o ds /\ inputs \in Seq(Vocab) /\ Len(inputs) = top /\ Prefix(inputs, L) = dev
        BY <1>2, <2>3, <3>1, PrefixConcat
      <3> DEFINE a == Accepted(inputs, L, top)
      <3>3. a \in 0 .. (top - L) /\ \A j \in 1 .. a : inputs[L + j] = NextToken(Prefix(inputs, L + j - 1))
        <4> DEFINE A == {u \in 0 .. (top - L) :
                           \A j \in 1 .. u : inputs[L + j] = NextToken(Prefix(inputs, L + j - 1))}
        <4>1. top - L \in Nat /\ 0 \in A /\ A \subseteq 0 .. (top - L) /\ A \in SUBSET Nat /\ A # {}
          BY <1>2, <2>3
        <4>2. IsFiniteSet(A)
          <5>1. IsFiniteSet(0 .. (top - L))
            BY ONLY <4>1, FS_Interval
          <5> QED
            BY ONLY <4>1, <5>1, FS_Subset
        <4>3. a = Max(A)
          BY DEF Accepted
        <4>4. a \in A
          BY ONLY <4>1, <4>2, <4>3, FiniteMaxProp
        <4> QED
          BY <4>4
      <3>4. m = L + a /\ base < m /\ m <= top /\ m \in 0 .. MaxLen /\ m \in Nat /\ L <= m
        BY <1>2, <2>3, <3>3
      <3> DEFINE pref == Prefix(inputs, m)
                 v == NextToken(pref)
      <3>5. pref \in Seq(Vocab) /\ Len(pref) = m /\ v \in Vocab /\ out = Append(pref, v)
        <4>1. pref \in Seq(Vocab) /\ Len(pref) = m
          BY <3>2, <3>4, PrefixProps
        <4>2. v \in Vocab
          BY <4>1, Assumptions DEF Design
        <4>3. ~(top < L) /\ out = pref \o <<v>>
          BY <1>2, <2>3
        <4>4. Append(pref, v) = pref \o <<v>>
          BY ONLY <4>1, <4>2, AppendIsConcat
        <4> QED
          BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>6. out \in Seq(Vocab) /\ Len(out) = m + 1
            /\ (\A p \in 1 .. m : out[p] = pref[p]) /\ out[m + 1] = v
        BY <3>4, <3>5, AppendProperties
      <3>7. Prefix(out, m) = pref /\ Prefix(out, L) = dev
        <4>1. Prefix(out, m) \in Seq(Vocab) /\ Len(Prefix(out, m)) = m
              /\ \A p \in 1 .. m : Prefix(out, m)[p] = out[p]
          BY <3>4, <3>6, PrefixProps
        <4>1a. \A p \in 1 .. m : Prefix(out, m)[p] = pref[p]
          BY <3>6, <4>1
        <4>2. Prefix(out, m) = pref
          BY ONLY <3>5, <4>1, <4>1a, SeqEqual
        <4>3. Prefix(out, L) = Prefix(inputs, L)
          BY <1>2, <3>2, <3>4, <3>6, <4>2, PrefixAgree
        <4> QED
          BY <3>2, <4>2, <4>3
      <3>8. \A p \in (L + 1) .. Len(out) : out[p] = NextToken(Prefix(out, p - 1))
        <4> SUFFICES ASSUME NEW p \in (L + 1) .. Len(out)
                     PROVE  out[p] = NextToken(Prefix(out, p - 1))
          OBVIOUS
        <4>1. CASE p = m + 1
          BY <3>4, <3>6, <3>7, <4>1
        <4>2. CASE p <= m
          <5> DEFINE j == p - L
          <5>1. j \in 1 .. a /\ L + j = p /\ L + j - 1 = p - 1 /\ p \in 1 .. m
                /\ p - 1 \in Nat /\ p - 1 <= m
            BY <1>2, <3>3, <3>4, <4>2
          <5>2. inputs[p] = NextToken(Prefix(inputs, p - 1))
            BY <3>3, <5>1
          <5>3. out[p] = inputs[p] /\ Prefix(out, p - 1) = Prefix(inputs, p - 1)
            <6>1. Prefix(out, m) = Prefix(inputs, m) /\ m <= Len(out) /\ m <= Len(inputs)
              BY <3>2, <3>4, <3>6, <3>7
            <6> QED
              BY ONLY <3>2, <3>4, <3>6, <5>1, <6>1, PrefixAgree
          <5> QED
            BY <5>2, <5>3
        <4> QED
          BY <1>2, <3>4, <3>6, <4>1, <4>2
      <3> QED
        BY <1>2, <3>2, <3>4, <3>6, <3>7, <3>8
    <2> QED
      BY <1>2, <2>1, <2>2, <2>3
  (* Properties of s2 and steps'[r]. *)
  <1>4a. /\ s2 \in StepRec
         /\ s2.bound = s.bound /\ s2.blk = s.blk /\ s2.fwd = TRUE
         /\ s2.base = base /\ s2.top = top /\ s2.inputs = inputs /\ s2.m = m /\ s2.out = out
         /\ steps'[r] \in Seq(StepRec)
         /\ Len(steps'[r]) = Len(steps[r])
         /\ \A j \in 1 .. Len(steps[r]) : steps'[r][j] = IF j = i THEN s2 ELSE steps[r][j]
         /\ \A x \in Requests : x # r => steps'[x] = steps[x]
         /\ SumBounds(steps'[r]) = SumBounds(steps[r])
         /\ Upper(r)' = Upper(r)
         /\ \A j \in 1 .. Len(steps[r]) :
              SumBounds(SubSeq(steps'[r], 1, j)) = SumBounds(SubSeq(steps[r], 1, j))
         /\ Ran(r)' = 1 .. i /\ LastRan(r)' = i /\ DevN(r)' = m /\ DevRec(r)' = out
    <2>1. s2 \in StepRec
          /\ s2.bound = s.bound /\ s2.blk = s.blk /\ s2.fwd = TRUE
          /\ s2.base = base /\ s2.top = top /\ s2.inputs = inputs /\ s2.m = m /\ s2.out = out
      BY <1>2, <1>4 DEF StepRec
    <2>2. steps'[r] \in Seq(StepRec) /\ Len(steps'[r]) = Len(steps[r])
          /\ \A j \in 1 .. Len(steps[r]) : steps'[r][j] = IF j = i THEN s2 ELSE steps[r][j]
      <3>0. steps[r] \in Seq(StepRec) /\ i \in 1 .. Len(steps[r]) /\ s2 \in StepRec
        BY <1>2, <2>1
      <3>1. steps'[r] = [steps[r] EXCEPT ![i] = s2]
        BY <1>3a
      <3> QED
        BY ONLY <3>0, <3>1, ExceptSeq
    <2>3. \A x \in Requests : x # r => steps'[x] = steps[x]
      BY <1>3a
    <2>4. SumBounds(steps'[r]) = SumBounds(steps[r]) /\ Upper(r)' = Upper(r)
      <3>1. \A j \in 1 .. Len(steps[r]) : steps'[r][j].bound = steps[r][j].bound
        BY <2>1, <2>2
      <3>2. SumBounds(steps'[r]) = SumBounds(steps[r])
        BY <2>2, <3>1, SumBoundsExt
      <3> QED
        BY <1>1, <3>2 DEF Upper
    <2>5. \A j \in 1 .. Len(steps[r]) :
            SumBounds(SubSeq(steps'[r], 1, j)) = SumBounds(SubSeq(steps[r], 1, j))
      <3> SUFFICES ASSUME NEW j \in 1 .. Len(steps[r])
                   PROVE  SumBounds(SubSeq(steps'[r], 1, j)) = SumBounds(SubSeq(steps[r], 1, j))
        OBVIOUS
      <3>1. j \in 0 .. Len(steps[r])
        BY <1>2
      <3>2. SubSeq(steps'[r], 1, j) \in Seq(StepRec) /\ Len(SubSeq(steps'[r], 1, j)) = j
            /\ \A q \in 1 .. j : SubSeq(steps'[r], 1, j)[q] = steps'[r][q]
        BY <2>2, <3>1, SubSeqPrefixProps
      <3>3. SubSeq(steps[r], 1, j) \in Seq(StepRec) /\ Len(SubSeq(steps[r], 1, j)) = j
            /\ \A q \in 1 .. j : SubSeq(steps[r], 1, j)[q] = steps[r][q]
        BY <3>1, SubSeqPrefixProps
      <3>4. \A q \in 1 .. j : SubSeq(steps'[r], 1, j)[q].bound = SubSeq(steps[r], 1, j)[q].bound
        <4> TAKE q \in 1 .. j
        <4>1. q \in 1 .. Len(steps[r])
          BY <1>2
        <4> QED
          BY <2>1, <2>2, <3>2, <3>3, <4>1
      <3> QED
        BY <3>2, <3>3, <3>4, SumBoundsExt
    <2>6. Ran(r)' = 1 .. i /\ LastRan(r)' = i /\ DevN(r)' = m /\ DevRec(r)' = out
      <3>1. \A j \in 1 .. Len(steps[r]) : steps[r][j].fwd <=> j <= LastRan(r)
        BY <1>1, RanPrefix
      <3>2. Ran(r)' = 1 .. i
        <4>1. \A j \in 1 .. Len(steps[r]) : steps'[r][j].fwd <=> j <= i
          BY <1>2, <2>1, <2>2, <3>1
        <4> QED
          BY <1>2, <2>2, <4>1 DEF Ran
      <3>3. i \in Nat /\ i >= 1 /\ i # 0 /\ 1 \in 1 .. i /\ (1 .. i) # {}
        BY <1>2
      <3>4. LastRan(r)' = i
        BY <3>2, <3>3, MaxInterval DEF LastRan
      <3>5. steps'[r][i] = s2
        BY <1>2, <2>2
      <3> QED
        BY ONLY <2>1, <3>2, <3>3, <3>4, <3>5 DEF DevN, DevRec
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6
  (* Every write targets a private block held exclusively by r. *)
  <1>5. \A b \in Blocks, j \in Slots :
          target(b, j) # {} => bstate[b] = "private" /\ Holds(r, b)
    <2> SUFFICES ASSUME NEW b \in Blocks, NEW j \in Slots, target(b, j) # {}
                 PROVE  bstate[b] = "private" /\ Holds(r, b)
      OBVIOUS
    <2>1. PICK w \in writes : w[1] = b /\ w[2] = j
      OBVIOUS
    <2>2. CASE w \in appWrites
      <3>1. PICK c \in Appended, pos \in (base + 1) .. top : b = s.blk[c][BlockOf(pos)]
        BY <1>3b, <2>1, <2>2
      <3>2. BlockOf(pos) \in StepIndices(base, top)
        BY <1>2, StepIndicesMem
      <3>3. b = tab[r][c][BlockOf(pos)] /\ bstate[b] = "private"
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
  <1>6. \A c \in Appended, pos \in (base + 1) .. top :
          LET b == tab[r][c][BlockOf(pos)]
              j == SlotOf(pos)
          IN  /\ b \in Blocks /\ j \in Slots
              /\ target(b, j) = {<<b, j, PosContent(ver, c, inputs, pos)>>}
              /\ bval'[b][j] = PosContent(ver, c, inputs, pos)
    <2> SUFFICES ASSUME NEW c \in Appended, NEW pos \in (base + 1) .. top
                 PROVE  LET b == tab[r][c][BlockOf(pos)]
                            j == SlotOf(pos)
                        IN  /\ b \in Blocks /\ j \in Slots
                            /\ target(b, j) = {<<b, j, PosContent(ver, c, inputs, pos)>>}
                            /\ bval'[b][j] = PosContent(ver, c, inputs, pos)
      OBVIOUS
    <2> DEFINE k == BlockOf(pos)
               j == SlotOf(pos)
               b == tab[r][c][k]
    <2>1. pos \in Nat /\ pos >= 1 /\ pos <= MaxLen
      BY <1>2
    <2>2. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = pos
      BY <2>1, BlockSlotProps
    <2>3. k \in StepIndices(base, top) /\ s.blk[c][k] = b /\ b # None /\ b \in Blocks /\ bstate[b] = "private"
      BY <1>2, <2>2, StepIndicesMem DEF Appended
    <2>4. <<b, j, PosContent(ver, c, inputs, pos)>> \in target(b, j)
      BY <1>3b, <2>3
    <2>5. \A w \in target(b, j) : w = <<b, j, PosContent(ver, c, inputs, pos)>>
      <3> SUFFICES ASSUME NEW w \in target(b, j)
                   PROVE  w = <<b, j, PosContent(ver, c, inputs, pos)>>
        OBVIOUS
      <3>1. CASE w \in appWrites
        <4>1. PICK c2 \in Appended, pos2 \in (base + 1) .. top :
                w = <<s.blk[c2][BlockOf(pos2)], SlotOf(pos2), PosContent(ver, c2, inputs, pos2)>>
          BY <1>3b, <3>1
        <4>2. pos2 \in Nat /\ pos2 >= 1 /\ pos2 <= MaxLen
          BY <1>2
        <4>3. BlockOf(pos2) \in Indices /\ SlotOf(pos2) \in Slots /\ (BlockOf(pos2) - 1) * B + SlotOf(pos2) = pos2
              /\ BlockOf(pos2) \in StepIndices(base, top)
          BY <1>2, <4>2, BlockSlotProps, StepIndicesMem
        <4>4. tab[r][c2][BlockOf(pos2)] = b /\ SlotOf(pos2) = j
          BY <1>2, <4>1, <4>3
        <4>5. c2 = c /\ BlockOf(pos2) = k
          BY <2>2, <2>3, <4>3, <4>4 DEF PrivUnique
        <4>6. pos2 = pos
          BY <2>2, <4>3, <4>4, <4>5
        <4> QED
          BY <1>2, <4>1, <4>3, <4>5, <4>6
      <3>2. CASE w \in owWrites
        <4>1. PICK c2 \in Overwritten : live[r][c2] # None /\ live[r][c2] = b
          BY <3>2
        <4> QED
          BY <2>2, <4>1 DEF PrivUnique, Appended
      <3> QED
        BY <3>1, <3>2
    <2>6. target(b, j) = {<<b, j, PosContent(ver, c, inputs, pos)>>}
      BY <2>4, <2>5
    <2>7. (CHOOSE w \in target(b, j) : TRUE) = <<b, j, PosContent(ver, c, inputs, pos)>>
      BY <2>6
    <2>8. target(b, j) # {} /\ (CHOOSE w \in target(b, j) : TRUE)[3] = PosContent(ver, c, inputs, pos)
      BY <2>6, <2>7
    <2> QED
      BY <2>2, <2>3, <2>6, <2>8, <1>3a
  <1>7. \A c \in Overwritten :
          LET b == live[r][c] IN
          /\ b \in Blocks /\ 1 \in Slots
          /\ target(b, 1) = {<<b, 1, StateAt(ver, c, inputs, m)>>}
          /\ bval'[b][1] = StateAt(ver, c, inputs, m)
    <2> SUFFICES ASSUME NEW c \in Overwritten
                 PROVE  LET b == live[r][c] IN
                        /\ b \in Blocks /\ 1 \in Slots
                        /\ target(b, 1) = {<<b, 1, StateAt(ver, c, inputs, m)>>}
                        /\ bval'[b][1] = StateAt(ver, c, inputs, m)
      OBVIOUS
    <2> DEFINE b == live[r][c]
    <2>1. b \in Blocks /\ b # None /\ 1 \in Slots
      BY <1>2 DEF Slots
    <2>2. <<b, 1, StateAt(ver, c, inputs, m)>> \in target(b, 1)
      BY <2>1
    <2>3. \A w \in target(b, 1) : w = <<b, 1, StateAt(ver, c, inputs, m)>>
      <3> SUFFICES ASSUME NEW w \in target(b, 1)
                   PROVE  w = <<b, 1, StateAt(ver, c, inputs, m)>>
        OBVIOUS
      <3>1. CASE w \in appWrites
        <4>1. PICK c2 \in Appended, pos2 \in (base + 1) .. top : s.blk[c2][BlockOf(pos2)] = b
          BY <1>3b, <3>1
        <4>2. pos2 \in Nat /\ pos2 >= 1 /\ pos2 <= MaxLen
          BY <1>2
        <4>3. BlockOf(pos2) \in Indices /\ BlockOf(pos2) \in StepIndices(base, top)
              /\ tab[r][c2][BlockOf(pos2)] = b
          BY <1>2, <4>1, <4>2, BlockSlotProps, StepIndicesMem
        <4> QED
          BY <2>1, <4>3 DEF PrivUnique, Appended
      <3>2. CASE w \in owWrites
        <4>1. PICK c2 \in Overwritten :
                live[r][c2] # None /\ w = <<live[r][c2], 1, StateAt(ver, c2, inputs, m)>>
          BY <3>2
        <4>2. c2 = c
          BY <2>1, <4>1 DEF PrivUnique
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>2
    <2>4. target(b, 1) = {<<b, 1, StateAt(ver, c, inputs, m)>>}
      BY <2>2, <2>3
    <2>5. (CHOOSE w \in target(b, 1) : TRUE) = <<b, 1, StateAt(ver, c, inputs, m)>>
      BY <2>4
    <2>6. target(b, 1) # {} /\ (CHOOSE w \in target(b, 1) : TRUE)[3] = StateAt(ver, c, inputs, m)
      BY <2>4, <2>5
    <2> QED
      BY <2>1, <2>4, <2>6, <1>3a
  (* Positions 1..base of r are untouched. *)
  <1>8. \A c \in Appended, pos \in 1 .. base :
          tab[r][c][BlockOf(pos)] # None => target(tab[r][c][BlockOf(pos)], SlotOf(pos)) = {}
    <2> SUFFICES ASSUME NEW c \in Appended, NEW pos \in 1 .. base,
                        tab[r][c][BlockOf(pos)] # None,
                        NEW w \in target(tab[r][c][BlockOf(pos)], SlotOf(pos))
                 PROVE  FALSE
      OBVIOUS
    <2> DEFINE k == BlockOf(pos)
               j == SlotOf(pos)
               b == tab[r][c][k]
    <2>1. pos \in Nat /\ pos >= 1 /\ pos <= MaxLen
      BY <1>2
    <2>2. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = pos
      BY <2>1, BlockSlotProps
    <2>3. CASE w \in appWrites
      <3>1. PICK c2 \in Appended, pos2 \in (base + 1) .. top :
              s.blk[c2][BlockOf(pos2)] = b /\ SlotOf(pos2) = j
        BY <1>3b, <2>3
      <3>1a. pos2 \in Nat /\ pos2 >= 1 /\ pos2 <= MaxLen
        BY <1>2
      <3>2. BlockOf(pos2) \in StepIndices(base, top) /\ BlockOf(pos2) \in Indices
            /\ (BlockOf(pos2) - 1) * B + SlotOf(pos2) = pos2
        BY <1>2, <3>1a, BlockSlotProps, StepIndicesMem
      <3>3. tab[r][c2][BlockOf(pos2)] = b /\ bstate[b] = "private"
        BY <1>2, <3>1, <3>2
      <3>4. c2 = c /\ BlockOf(pos2) = k
        BY <2>2, <3>2, <3>3 DEF PrivUnique
      <3>5. pos2 = pos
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
  <1>9. TypeInv'
    <2>1. steps' \in [Requests -> Seq(StepRec)] /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      BY <1>3a, <1>4a
    <2>2. DOMAIN bval' = Blocks /\ \A b \in Blocks : DOMAIN bval'[b] = Slots
      BY <1>3a
    <2> QED
      BY <1>1, <2>1, <2>2 DEF TypeInv
  <1>10. BlockInv'
    <2> SUFFICES ASSUME NEW b \in Blocks
                 PROVE  /\ bstate'[b] = "free" => bgrp'[b] = None /\ bkey'[b] = Nothing /\ bval'[b] = Blank
                        /\ bstate'[b] # "free" => bgrp'[b] \in Groups
                        /\ bstate'[b] = "private" => bkey'[b] = Nothing
                        /\ bstate'[b] = "shared" => ValidKey(bkey[b])' /\ bval'[b] = KeyContent(bkey'[b])
      BY DEF BlockInv
    <2>1. bstate[b] # "private" => bval'[b] = bval[b]
      <3> SUFFICES ASSUME bstate[b] # "private" PROVE bval'[b] = bval[b]
        OBVIOUS
      <3>1. \A j \in Slots : target(b, j) = {}
        BY <1>5
      <3>2. bval'[b] = [j \in Slots |-> bval[b][j]]
        BY <1>3a, <3>1
      <3> QED
        BY <1>0f, <3>2 DEF FcnInv
    <2> QED
      BY <1>1, <2>1 DEF BlockInv, ValidKey, ValidKeyAt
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
    <2>1. CASE x = r
      BY <1>1, <1>4a, <2>1 DEF ReqInv
    <2>2. CASE x # r
      <3>1. steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
        BY <1>1, <1>4a, <2>2 DEF Upper
      <3> QED
        BY <1>1, <3>1 DEF ReqInv
    <2> QED
      BY <2>1, <2>2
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
      <3>0. \A c \in Appended, k \in StepIndices(n'[r], Upper(r)') :
              tab'[r][c][k] # None /\ bstate'[tab'[r][c][k]] = "private"
        <4>1. n'[r] = n[r] /\ Upper(r)' = Upper(r) /\ tab'[r] = tab[r] /\ bstate' = bstate /\ r \in Running
          BY <1>1, <1>4a
        <4> QED
          BY <4>1 DEF StepInv
      <3>1. \A i0, j \in 1 .. Len(steps'[r]) : (j < i0 /\ steps'[r][i0].fwd) => steps'[r][j].fwd
        <4> SUFFICES ASSUME NEW i0 \in 1 .. Len(steps'[r]), NEW j \in 1 .. Len(steps'[r]),
                            j < i0, steps'[r][i0].fwd
                     PROVE  steps'[r][j].fwd
          OBVIOUS
        <4>1. \A q \in 1 .. Len(steps'[r]) : steps'[r][q].fwd <=> q <= i
          BY <1>2, <1>4a DEF Ran
        <4>1a. i \in Nat /\ Len(steps'[r]) \in Nat
          BY <1>2, <1>4a
        <4>2. i \in Nat /\ i0 \in Nat /\ j \in Nat /\ i0 <= i /\ j <= i
          BY <4>1, <4>1a
        <4> QED
          BY <4>1, <4>2
      <3>2. \A j \in 1 .. Len(steps'[r]) :
              /\ \A c \in Appended, k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps'[r], 1, j))) :
                    steps'[r][j].blk[c][k] = tab[r][c][k]
              /\ steps'[r][j].fwd =>
                    LET st == steps'[r][j]
                        prevN == IF j = 1 THEN n[r] ELSE steps'[r][j - 1].m
                        prevRec == IF j = 1 THEN rec[r] ELSE steps'[r][j - 1].out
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
        <4> SUFFICES ASSUME NEW j \in 1 .. Len(steps'[r])
                     PROVE  /\ \A c \in Appended, k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps'[r], 1, j))) :
                                  steps'[r][j].blk[c][k] = tab[r][c][k]
                            /\ steps'[r][j].fwd =>
                                  LET st == steps'[r][j]
                                      prevN == IF j = 1 THEN n[r] ELSE steps'[r][j - 1].m
                                      prevRec == IF j = 1 THEN rec[r] ELSE steps'[r][j - 1].out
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
        <4>1. j \in 1 .. Len(steps[r]) /\ steps'[r][j].blk = steps[r][j].blk
              /\ SumBounds(SubSeq(steps'[r], 1, j)) = SumBounds(SubSeq(steps[r], 1, j))
          BY <1>4a
        <4>2. \A c \in Appended, k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps'[r], 1, j))) :
                steps'[r][j].blk[c][k] = tab[r][c][k]
          BY <1>1, <4>1 DEF StepInv
        <4>3. CASE j = i
          <5>1. steps'[r][j] = s2
            BY <1>4a, <4>1, <4>3
          <5>2. (IF j = 1 THEN n[r] ELSE steps'[r][j - 1].m) = base
                /\ (IF j = 1 THEN rec[r] ELSE steps'[r][j - 1].out) = dev
            <6>1. CASE LastRan(r) = 0
              BY <4>3, <6>1 DEF DevN, DevRec
            <6>2. CASE LastRan(r) > 0
              <7>1. j # 1 /\ j - 1 = LastRan(r) /\ LastRan(r) \in 1 .. Len(steps[r]) /\ LastRan(r) # i
                BY <1>2, <4>3, <6>2
              <7>2. steps'[r][j - 1] = steps[r][LastRan(r)]
                BY <1>4a, <7>1
              <7> QED
                BY <6>2, <7>1, <7>2 DEF DevN, DevRec
            <6> QED
              BY <1>2, <6>1, <6>2
          <5> QED
            BY <1>2, <1>4, <1>4a, <4>2, <5>1, <5>2
        <4>4. CASE j # i
          <5>1. steps'[r][j] = steps[r][j]
            BY <1>4a, <4>1, <4>4
          <5>2. steps[r][j].fwd => j < i
            <6>1. \A q \in 1 .. Len(steps[r]) : steps[r][q].fwd <=> q <= LastRan(r)
              BY <1>1, RanPrefix
            <6> QED
              BY <1>2, <4>1, <6>1
          <5>3. (steps[r][j].fwd /\ j # 1) => j - 1 \in 1 .. Len(steps[r]) /\ steps'[r][j - 1] = steps[r][j - 1]
            <6> SUFFICES ASSUME steps[r][j].fwd, j # 1
                         PROVE  j - 1 \in 1 .. Len(steps[r]) /\ steps'[r][j - 1] = steps[r][j - 1]
              OBVIOUS
            <6>1. j - 1 \in 1 .. Len(steps[r]) /\ j - 1 # i
              BY <1>2, <4>1, <5>2
            <6> QED
              BY <1>4a, <6>1
          <5> QED
            BY <1>1, <4>1, <4>2, <5>1, <5>3 DEF StepInv
        <4> QED
          BY <4>3, <4>4
      <3> QED
        BY ONLY <1>1, <2>1, <3>0, <3>1, <3>2
    <2>2. CASE x # r
      <3>1. x \in Running /\ steps'[x] = steps[x] /\ Upper(x)' = Upper(x)
        BY <1>1, <1>4a, <2>2 DEF Running, Upper
      <3> QED
        BY <1>1, <3>1 DEF StepInv
    <2> QED
      BY <2>1, <2>2
  <1>13. ContentInv'
    <2> SUFFICES ASSUME NEW x \in Running'
                 PROVE  /\ \A c \in Appended, pos \in 1 .. DevN(x)' :
                              tab'[x][c][BlockOf(pos)] # None =>
                                  bval'[tab'[x][c][BlockOf(pos)]][SlotOf(pos)] = PosContent(ver', c, DevRec(x)', pos)
                        /\ \A c \in Overwritten :
                              bval'[live'[x][c]][1] = StateAt(ver', c, DevRec(x)', DevN(x)')
      BY DEF ContentInv
    <2>1. CASE x = r
      <3>1. DevN(r)' = m /\ DevRec(r)' = out
        BY <1>4a
      <3>2. \A c \in Appended, pos \in 1 .. m :
              tab[r][c][BlockOf(pos)] # None =>
                bval'[tab[r][c][BlockOf(pos)]][SlotOf(pos)] = PosContent(ver, c, out, pos)
        <4> SUFFICES ASSUME NEW c \in Appended, NEW pos \in 1 .. m, tab[r][c][BlockOf(pos)] # None
                     PROVE  bval'[tab[r][c][BlockOf(pos)]][SlotOf(pos)] = PosContent(ver, c, out, pos)
          OBVIOUS
        <4>1. CASE pos <= base
          <5>1. pos \in 1 .. base /\ pos \in Nat /\ pos >= 1 /\ pos <= MaxLen /\ pos <= L
            BY <1>2, <1>4, <4>1
          <5>2. BlockOf(pos) \in Indices /\ SlotOf(pos) \in Slots /\ tab[r][c][BlockOf(pos)] \in Blocks
            BY <5>1, BlockSlotProps DEF Appended
          <5>3. bval'[tab[r][c][BlockOf(pos)]][SlotOf(pos)] = bval[tab[r][c][BlockOf(pos)]][SlotOf(pos)]
            BY <1>3a, <1>8, <5>1, <5>2
          <5>4. bval[tab[r][c][BlockOf(pos)]][SlotOf(pos)] = PosContent(ver, c, dev, pos)
            BY <1>1, <5>1 DEF ContentInv
          <5>5. out[pos] = dev[pos] /\ Prefix(out, pos) = Prefix(dev, pos)
            <6>1. Prefix(dev, L) = dev
              BY <1>2, PrefixFull
            <6>2. Prefix(out, L) = Prefix(dev, L) /\ pos \in 1 .. L
              BY <1>4, <5>1, <6>1
            <6> QED
              BY <1>2, <1>4, <5>1, <6>2, PrefixAgree
          <5> QED
            BY <5>3, <5>4, <5>5 DEF PosContent
        <4>2. CASE ~(pos <= base)
          <5>1. pos \in (base + 1) .. top /\ pos \in Nat /\ pos <= m
            BY <1>2, <1>4, <4>2
          <5>2. bval'[tab[r][c][BlockOf(pos)]][SlotOf(pos)] = PosContent(ver, c, inputs, pos)
            BY <1>6, <5>1
          <5>3. out[pos] = inputs[pos] /\ Prefix(out, pos) = Prefix(inputs, pos)
            BY <1>4, <5>1, PrefixAgree
          <5> QED
            BY <5>2, <5>3 DEF PosContent
        <4> QED
          BY <4>1, <4>2
      <3>3. \A c \in Overwritten : bval'[live[r][c]][1] = StateAt(ver, c, out, m)
        <4> SUFFICES ASSUME NEW c \in Overwritten PROVE bval'[live[r][c]][1] = StateAt(ver, c, out, m)
          OBVIOUS
        <4>1. bval'[live[r][c]][1] = StateAt(ver, c, inputs, m)
          BY <1>7
        <4> QED
          BY <1>4, <4>1 DEF StateAt
      <3> QED
        BY <1>1, <2>1, <3>1, <3>2, <3>3
    <2>2. CASE x # r
      <3>0. x \in Running /\ x \in Requests /\ n'[x] = n[x] /\ rec'[x] = rec[x] /\ steps'[x] = steps[x]
        BY <1>1, <1>4a, <2>2 DEF Running
      <3>1a. x \in Running /\ x \in Requests /\ steps'[x] = steps[x]
             /\ DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
        BY ONLY <3>0 DEF DevN, DevRec, LastRan, Ran
      <3>1. x \in Running /\ x \in Requests /\ steps'[x] = steps[x]
            /\ DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x) /\ DevN(x) \in 0 .. MaxLen
        BY <3>1a, RanStepBounds
      <3>2. \A b \in Blocks : Holds(x, b) => bval'[b] = bval[b]
        <4> SUFFICES ASSUME NEW b \in Blocks, Holds(x, b) PROVE bval'[b] = bval[b]
          OBVIOUS
        <4>1. \A j \in Slots : target(b, j) = {}
          <5> SUFFICES ASSUME NEW j \in Slots, target(b, j) # {} PROVE FALSE
            OBVIOUS
          <5>1. bstate[b] = "private" /\ Holds(r, b)
            BY <1>5
          <5> QED
            BY <2>2, <3>1, <5>1 DEF PrivUnique
        <4> QED
          BY <1>0f, <1>3a, <4>1 DEF FcnInv
      <3>3. \A c \in Appended, pos \in 1 .. DevN(x) :
              tab[x][c][BlockOf(pos)] # None => bval'[tab[x][c][BlockOf(pos)]] = bval[tab[x][c][BlockOf(pos)]]
        <4> SUFFICES ASSUME NEW c \in Appended, NEW pos \in 1 .. DevN(x), tab[x][c][BlockOf(pos)] # None
                     PROVE  bval'[tab[x][c][BlockOf(pos)]] = bval[tab[x][c][BlockOf(pos)]]
          OBVIOUS
        <4>0. pos \in Nat /\ pos >= 1 /\ pos <= MaxLen
          BY ONLY <3>1, Assumptions DEF Sizes
        <4>1. BlockOf(pos) \in Indices
          BY ONLY <4>0, BlockSlotProps
        <4>2. Holds(x, tab[x][c][BlockOf(pos)]) /\ tab[x][c][BlockOf(pos)] \in Blocks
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
        BY <1>1, <2>2, <3>1, <3>3, <3>4 DEF ContentInv
    <2> QED
      BY <2>1, <2>2
  <1>14. RetainedInv'
    BY <1>1 DEF RetainedInv, Running, Reads
  <1>15. PrivUnique'
    BY <1>1 DEF PrivUnique, Holds
  <1>16. Bounded'
    <2>1. \A g \in Groups : {b \in Blocks : bstate'[b] # "free" /\ bgrp'[b] = g} = {b \in Blocks : bstate[b] # "free" /\ bgrp[b] = g}
      BY <1>1
    <2> QED
      BY <2>1 DEF Bounded, Used
  <1>17. FcnInv'
    BY ONLY <1>0f, <1>1, <1>3a DEF FcnInv
  <1> QED
    BY <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17 DEF IndInv

=============================================================================
