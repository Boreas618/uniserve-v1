----------------------------- MODULE ContextStep3 -----------------------------
(***************************************************************************)
(* Inductive steps of IndInv for the actions that release, trim, move or   *)
(* reuse a request's contexts and for the catalogue: Discard, Preempt,     *)
(* Withdraw, Short, Forget, AddRequest, Move, Reclaim, Learned, KeepTail,   *)
(* Fault and Replace.                                                      *)
(***************************************************************************)
EXTENDS ContextProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* Helpers.                                                                *)

(* A request that does not run and holds nothing keeps RInv.               *)
LEMMA ReleasedRInv ==
  ASSUME NEW r \in Requests, phase'[r] # "running", n'[r] = 0, steps'[r] = <<>>,
         tab'[r] = Empty, live'[r] = NoLive, pval'[r] = BlankTab, lval'[r] = NoVal
  PROVE  RInv(r)'
  <1>1. ReqI(r)'
    BY DEF ReqI
  <1>2. IsoI(r)'
    <2>1. \A c \in Contexts, k \in Indices : tab'[r][c][k] = None /\ pval'[r][c][k] = Blank
      BY EmptyProps
    <2> QED
      BY <2>1, CellProps DEF IsoI, SaltI
  <1> QED
    BY <1>1, <1>2 DEF RInv

(* A cell that refers to a shared block is the reference to its key.       *)
LEMMA RefOfCell == \A y \in Cell : IsRef(y) => y = Ref(KeyOf(y))
  BY DEF Cell, Ref, IsRef, KeyOf, None, Own

(* RunI reads a request's own variables, the version and the published    *)
(* keys alone.                                                             *)
LEMMA RunIFrame ==
  ASSUME NEW x \in Requests, RunI(x),
         rec'[x] = rec[x], n'[x] = n[x], tab'[x] = tab[x], live'[x] = live[x],
         pval'[x] = pval[x], lval'[x] = lval[x], steps'[x] = steps[x], ver' = ver,
         pubs \subseteq pubs', skipped \subseteq skipped'
  PROVE  RunI(x)'
  <1>1. Upper(x)' = Upper(x) /\ \A c \in Contexts : UpperC(x, c)' = UpperC(x, c)
    BY DEF Upper, UpperC
  <1>2. Ran(x)' = Ran(x) /\ LastRan(x)' = LastRan(x)
    BY DEF Ran, LastRan
  <1>3. DevN(x)' = DevN(x) /\ DevRec(x)' = DevRec(x)
    BY <1>2 DEF DevN, DevRec
  <1>4. \A c \in Contexts, i \in Nat : Reads(x, c, i)' = Reads(x, c, i)
    BY DEF Reads
  <1>5. StepI(x)'
    BY DEF RunI, StepI
  <1>6. ResI(x)' /\ OwnBI(x)'
    BY <1>1 DEF RunI, ResI, OwnBI, Appended
  <1>7. RefI(x)'
    BY DEF RunI, RefI
  <1>8. OwnI(x)' /\ LiveI(x)'
    BY <1>3 DEF RunI, OwnI, LiveI
  <1>9. RetI(x)'
    <2>1. \A c \in Appended, i \in 1 .. n[x] : Reads(x, c, i)' = Reads(x, c, i)
      BY <1>4 DEF Appended
    <2> QED
      BY <2>1 DEF RunI, RetI
  <1>10. FillI(x)' /\ WinI(x)'
    BY DEF RunI, FillI, WinI, Appended
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF RunI

(* A step that changes no request's variables, nor the version, drops no  *)
(* published key, and whose next catalogue knows every key a request      *)
(* holds, keeps every RInv.                                                *)
LEMMA AllFrame ==
  ASSUME IndInv,
         UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver>>,
         pubs \subseteq pubs', skipped \subseteq skipped',
         \A x \in Requests, c \in Contexts, k \in Indices :
             IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
  PROVE  \A x \in Requests : RInv(x)'
  <1> SUFFICES ASSUME NEW x \in Requests PROVE RInv(x)'
    OBVIOUS
  <1>1. RInv(x)
    BY IndInvRInv
  <1> QED
    BY <1>1, RInvFrame

-----------------------------------------------------------------------------
(* Forget: an ended request's slot becomes reusable.                       *)

THEOREM StepForget ==
  ASSUME IndInv, NEW r \in Requests, Forget(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>R. RInv(r)
    BY IndInvRInv
  <1>1. /\ phase[r] = "done" /\ forgets < MaxForgets
        /\ phase' = [phase EXCEPT ![r] = "free"] /\ forgets' = forgets + 1
        /\ UNCHANGED <<rec, n, grp, tab, live, pval, lval, steps, shared, ver, publishing,
                       replaces, faults, moves, preempts, ever, pubs, skipped>>
    BY DEF Forget
  <1>2. phase'[r] = "free" /\ \A x \in Requests \ {r} : phase'[x] = phase[x]
    BY <1>0, <1>1 DEF TypeInv
  <1>3. TypeInv'
    <2>1. phase' \in [Requests -> {"waiting", "running", "done", "free"}]
      BY <1>0, <1>1 DEF TypeInv
    <2>2. \A x \in Requests : phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
      BY <1>0, <1>1, <1>2 DEF TypeInv
    <2>3. forgets' \in 0 .. MaxForgets
      BY <1>0, <1>1 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3 DEF TypeInv
  <1>4. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>5. RInv(r)'
    <2>1. /\ n[r] = 0 /\ steps[r] = <<>> /\ tab[r] = Empty /\ live[r] = NoLive
          /\ pval[r] = BlankTab /\ lval[r] = NoVal
      BY <1>R, <1>1 DEF RInv, ReqI
    <2> QED
      BY <1>1, <1>2, <2>1, ReleasedRInv
  <1>6. \A x \in Requests \ {r} : RInv(x)'
    BY <1>1, <1>2, OthersFrame
  <1> QED
    <2>1. \A x \in Requests : RInv(x)'
      BY <1>5, <1>6
    <2> QED
      BY <1>3, <1>4, <2>1, RInvIndInvPrime

-----------------------------------------------------------------------------
(* AddRequest: a request arrives in a reusable slot.                       *)

THEOREM StepAddRequest ==
  ASSUME IndInv, NEW r \in Requests, AddRequest(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>R. RInv(r)
    BY IndInvRInv
  <1>1. /\ phase[r] = "free"
        /\ phase' = [phase EXCEPT ![r] = "waiting"]
        /\ rec' = [rec EXCEPT ![r] = Prompt[r]]
        /\ grp' = [grp EXCEPT ![r] = Home[r]]
        /\ n' = [n EXCEPT ![r] = 0]
        /\ UNCHANGED <<tab, live, pval, lval, steps, shared, ver, publishing, replaces,
                       faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF AddRequest
  <1>2. /\ phase'[r] = "waiting" /\ rec'[r] = Prompt[r] /\ grp'[r] = Home[r] /\ n'[r] = 0
        /\ \A x \in Requests \ {r} :
             phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ grp'[x] = grp[x] /\ n'[x] = n[x]
    BY <1>0, <1>1 DEF TypeInv
  <1>3. TypeInv'
    <2>1. /\ phase' \in [Requests -> {"waiting", "running", "done", "free"}]
          /\ rec' \in [Requests -> Seq(Vocab)]
          /\ n' \in [Requests -> 0 .. MaxLen]
          /\ grp' \in [Requests -> Groups]
      BY <1>0, <1>1 DEF TypeInv
    <2>2. \A x \in Requests : Len(rec'[x]) >= 1
      BY <1>0, <1>2 DEF TypeInv
    <2>3. \A x \in Requests : phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
      BY <1>0, <1>2 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3 DEF TypeInv
  <1>4. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>5. RInv(r)'
    <2>1. /\ steps[r] = <<>> /\ tab[r] = Empty /\ live[r] = NoLive
          /\ pval[r] = BlankTab /\ lval[r] = NoVal
      BY <1>R, <1>1 DEF RInv, ReqI
    <2> QED
      BY <1>1, <1>2, <2>1, ReleasedRInv
  <1>6. \A x \in Requests \ {r} : RInv(x)'
    BY <1>1, <1>2, OthersFrame
  <1> QED
    <2>1. \A x \in Requests : RInv(x)'
      BY <1>5, <1>6
    <2> QED
      BY <1>3, <1>4, <2>1, RInvIndInvPrime

-----------------------------------------------------------------------------
(* Learned: the pool states a shared block a request published.            *)

THEOREM StepLearned ==
  ASSUME IndInv, NEW g \in Groups, NEW key, Learned(g, key)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>1. /\ key \in pubs
        /\ shared' = shared \cup {<<g, key, KeyContent(key)>>}
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF Learned
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv
  <1>3. CatalogInv'
    <2>1. Keyed'
      BY <1>0, <1>1 DEF CatalogInv, Keyed
    <2>2. Published'
      <3>1. key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever
        BY <1>0, <1>1 DEF CatalogInv
      <3> QED
        BY <1>0, <1>1, <3>1 DEF CatalogInv, Published
    <2>3. \A k2 \in pubs' : k2[3] \in {"prefix", "snapshot", "tail"} => k2[4] \in ever'
      BY <1>0, <1>1 DEF CatalogInv
    <2> QED
      BY <2>1, <2>2, <2>3 DEF CatalogInv
  <1>4. \A x \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
    <2> SUFFICES ASSUME NEW x \in Requests, NEW c \in Contexts, NEW k \in Indices,
                        IsRef(tab[x][c][k])
                 PROVE  Known(shared', grp[x], KeyOf(tab[x][c][k]))
      OBVIOUS
    <2>1. RInv(x)
      BY IndInvRInv
    <2>2. Found(grp[x], KeyOf(tab[x][c][k]))
      BY <2>1 DEF RInv, IsoI
    <2> QED
      BY <1>1, <2>2 DEF Found, Lookup, Known
  <1>5. \A x \in Requests : RInv(x)'
    BY <1>1, <1>4, AllFrame
  <1> QED
    BY <1>2, <1>3, <1>5, RInvIndInvPrime

-----------------------------------------------------------------------------
(* KeepTail: a running request keeps the partial last block of its        *)
(* committed positions as a tail of each context. Its own variables do not *)
(* change; the catalogue gains blocks that hold what their keys name and   *)
(* name committed tokens (TailEver).                                       *)

KtK(r) == n[r] \div B + 1

KtKey(r, c) == TailKey(ver, c, Salt[r], rec[r], n[r])

KtNew(r) == {c \in Contexts : tab[r][c][KtK(r)] = Own /\ ~Found(grp[r], KtKey(r, c))}

KtVal(r, c) == [j \in Slots |-> IF j <= n[r] % B THEN pval[r][c][KtK(r)][j] ELSE Nothing]

LEMMA KeepTailAction ==
  ASSUME NEW r \in Requests, KeepTail(r)
  PROVE  /\ phase[r] = "running"
         /\ r \notin NoWrite
         /\ TailContexts = Contexts
         /\ n[r] % B # 0
         /\ shared' = shared \cup {<<grp[r], KtKey(r, c), KtVal(r, c)>> : c \in KtNew(r)}
         /\ pubs' = pubs \cup {KtKey(r, c) : c \in KtNew(r)}
         /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing,
                        replaces, faults, moves, preempts, forgets, ever, skipped, tier>>
  <1>1. "TailAhead" \notin Hazards
    BY Assumptions DEF Design
  <1> QED
    BY <1>1 DEF KeepTail, KtK, KtKey, KtNew, KtVal

(* What a kept tail holds is what its key names: the committed positions   *)
(* of the partial block, each the content of its prefix.                   *)
LEMMA KeepTailKeyed ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", TailContexts = Contexts,
         n[r] % B # 0, NEW c \in Contexts, tab[r][c][KtK(r)] = Own
  PROVE  /\ KtKey(r, c) = <<ver, c, "tail", Prefix(rec[r], n[r]), Salt[r]>>
         /\ KtVal(r, c) = KeyContent(KtKey(r, c))
  <1>0. TypeInv /\ ReqInv /\ StepInv /\ OwnInv
    BY DEF IndInv
  <1>1. r \in Running
    BY DEF Running
  <1>2. /\ rec[r] \in Seq(Vocab) /\ n[r] \in Nat /\ n[r] < Len(rec[r])
        /\ B \in Nat /\ B >= 1 /\ ver \in Nat /\ MaxAhead \in Nat
        /\ n[r] <= MaxLen
    BY <1>0, ReqTypes, MaxAheadProps, Assumptions DEF ReqInv, TypeInv, Sizes
  <1>3. /\ n[r] <= DevN(r) /\ DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab)
        /\ Len(rec[r]) <= Len(DevRec(r)) /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
    BY <1>0, <1>1, RanStepBounds
  <1>4. c \in Appended /\ ~ByContent[c] /\ After[c] = 0
    BY DEF TailContexts
  <1>5. /\ KtKey(r, c) = <<ver, c, "tail", Prefix(rec[r], n[r]), Salt[r]>>
        /\ KeyContent(KtKey(r, c))
             = [j \in Slots |-> IF j <= n[r] % B
                                THEN PosContent(ver, c, rec[r], (n[r] \div B) * B + j) ELSE Nothing]
    BY <1>2, <1>4, TailKeyContent DEF KtKey
  <1> DEFINE q == n[r] \div B
             m == n[r] % B
  <1>6. q \in Nat /\ q * B \in Nat /\ n[r] = q * B + m /\ m \in 1 .. (B - 1)
    BY <1>2, DivModDef
  <1>7. KtK(r) = q + 1 /\ KtK(r) - 1 = q
    BY <1>6 DEF KtK
  <1> HIDE DEF q, m
  <1>8. KtK(r) \in Indices
    <2>1. n[r] \in Nat /\ n[r] >= 1 /\ n[r] <= MaxLen + MaxAhead
      BY <1>2, <1>6
    <2>2. BlockOf(n[r]) \in Indices /\ (BlockOf(n[r]) - 1) * B < n[r] /\ n[r] <= BlockOf(n[r]) * B
          /\ BlockOf(n[r]) \in Nat /\ BlockOf(n[r]) >= 1
      BY <2>1, BlockSlotProps DEF Indices
    <2>3. BlockOf(n[r]) - 1 <= q
      <3> SUFFICES ASSUME BlockOf(n[r]) - 1 > q PROVE FALSE
        BY <1>6, <2>2
      <3>1. (BlockOf(n[r]) - 1) * B >= q * B + B
        BY <1>2, <1>6, <2>2, MulStrictStep
      <3> QED
        BY <1>6, <2>2, <3>1
    <2>4. BlockOf(n[r]) >= q + 1
      <3> SUFFICES ASSUME BlockOf(n[r]) <= q PROVE FALSE
        BY <1>6, <2>2
      <3>1. BlockOf(n[r]) * B <= q * B
        BY <1>2, <1>6, <2>2, MulLe
      <3> QED
        BY <1>6, <2>2, <3>1
    <2> QED
      BY <1>6, <1>7, <2>2, <2>3, <2>4
  <1>9. SUFFICES ASSUME NEW j \in Slots
                 PROVE  KtVal(r, c)[j]
                          = IF j <= m THEN PosContent(ver, c, rec[r], q * B + j) ELSE Nothing
    BY <1>5 DEF KtVal, q, m
  <1>10. CASE ~(j <= m)
    BY <1>10 DEF KtVal, m
  <1>11. CASE j <= m
    <2> DEFINE i == q * B + j
    <2>1. j \in Nat /\ j >= 1 /\ i \in Nat /\ i >= 1 /\ i <= n[r]
      BY <1>6, <1>11 DEF Slots
    <2>2. i = (KtK(r) - 1) * B + j
      BY <1>7
    <2>3. BlockOf(i) = KtK(r) /\ SlotOf(i) = j
      BY <1>8, <2>2, BlockSlotUnique
    <2>4. i \in 1 .. DevN(r)
      <3>1. /\ i \in Nat /\ i >= 1 /\ i <= n[r] /\ n[r] \in Nat
            /\ n[r] <= DevN(r) /\ DevN(r) \in 0 .. MaxLen
        BY <1>2, <1>3, <2>1
      <3> HIDE DEF i
      <3> QED
        BY ONLY <3>1
    <2>5. pval[r][c][KtK(r)][j] = PosContent(ver, c, DevRec(r), i)
      BY <1>0, <1>1, <1>4, <2>3, <2>4 DEF OwnInv
    <2>6. PosContent(ver, c, DevRec(r), i) = PosContent(ver, c, rec[r], i)
      BY <1>2, <1>3, <1>4, <2>1, PosContentExtend
    <2> QED
      BY <1>11, <2>5, <2>6 DEF KtVal, m
  <1> QED
    BY <1>10, <1>11

THEOREM StepKeepTail ==
  ASSUME IndInv, TailEver, NEW r \in Requests, KeepTail(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>1. /\ phase[r] = "running"
        /\ TailContexts = Contexts
        /\ n[r] % B # 0
        /\ shared' = shared \cup {<<grp[r], KtKey(r, c), KtVal(r, c)>> : c \in KtNew(r)}
        /\ pubs' = pubs \cup {KtKey(r, c) : c \in KtNew(r)}
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, skipped, tier>>
    BY KeepTailAction
  (* Each new key names the request's committed tokens, and its block what *)
  (* the key names.                                                        *)
  <1>2. \A c \in KtNew(r) :
          /\ KtVal(r, c) = KeyContent(KtKey(r, c))
          /\ KtKey(r, c)[3] = "tail"
          /\ KtKey(r, c)[4] \in ever
    <2> SUFFICES ASSUME NEW c \in KtNew(r)
                 PROVE  /\ KtVal(r, c) = KeyContent(KtKey(r, c))
                        /\ KtKey(r, c)[3] = "tail"
                        /\ KtKey(r, c)[4] \in ever
      OBVIOUS
    <2>1. c \in Contexts /\ tab[r][c][KtK(r)] = Own
      BY DEF KtNew
    <2>2. KtKey(r, c) = <<ver, c, "tail", Prefix(rec[r], n[r]), Salt[r]>>
          /\ KtVal(r, c) = KeyContent(KtKey(r, c))
      BY <1>1, <2>1, KeepTailKeyed
    <2>3. Prefix(rec[r], n[r]) \in ever
      <3>1. n[r] \in Nat /\ B \in Nat /\ B >= 1
        BY <1>0, ReqTypes, Assumptions DEF Sizes
      <3>2. n[r] > 0
        <4> SUFFICES ASSUME n[r] = 0 PROVE FALSE
          BY <3>1
        <4>1. 0 % B = 0
          BY <3>1
        <4> QED
          BY <1>1, <4>1
      <3>3. r \in Running /\ Contexts # {}
        BY <1>1, <2>1 DEF Running
      <3> QED
        BY <1>1, <3>2, <3>3 DEF TailEver
    <2> QED
      BY <2>2, <2>3
  <1>3. TypeInv'
    BY <1>0, <1>1 DEF TypeInv
  <1>4. CatalogInv'
    <2>1. Keyed'
      <3> SUFFICES ASSUME NEW s \in shared' PROVE s[3] = KeyContent(s[2])
        BY DEF Keyed
      <3>1. CASE s \in shared
        BY <1>0, <3>1 DEF CatalogInv, Keyed
      <3>2. CASE s \notin shared
        <4>1. PICK c \in KtNew(r) : s = <<grp[r], KtKey(r, c), KtVal(r, c)>>
          BY <1>1, <3>2
        <4> QED
          BY <1>2, <4>1
      <3> QED
        BY <3>1, <3>2
    <2>2. Published'
      <3> SUFFICES ASSUME NEW s \in shared', s[2][3] \in {"prefix", "snapshot", "tail"}
                   PROVE  s[2][4] \in ever'
        BY DEF Published
      <3>1. CASE s \in shared
        BY <1>0, <1>1, <3>1 DEF CatalogInv, Published
      <3>2. CASE s \notin shared
        <4>1. PICK c \in KtNew(r) : s = <<grp[r], KtKey(r, c), KtVal(r, c)>>
          BY <1>1, <3>2
        <4> QED
          BY <1>1, <1>2, <4>1
      <3> QED
        BY <3>1, <3>2
    <2>3. \A k2 \in pubs' : k2[3] \in {"prefix", "snapshot", "tail"} => k2[4] \in ever'
      <3> SUFFICES ASSUME NEW k2 \in pubs', k2[3] \in {"prefix", "snapshot", "tail"}
                   PROVE  k2[4] \in ever'
        OBVIOUS
      <3>1. CASE k2 \in pubs
        BY <1>0, <1>1, <3>1 DEF CatalogInv
      <3>2. CASE k2 \notin pubs
        <4>1. PICK c \in KtNew(r) : k2 = KtKey(r, c)
          BY <1>1, <3>2
        <4> QED
          BY <1>1, <1>2, <4>1
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3 DEF CatalogInv
  <1>5. \A x \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
    <2> SUFFICES ASSUME NEW x \in Requests, NEW c \in Contexts, NEW k \in Indices,
                        IsRef(tab[x][c][k])
                 PROVE  Known(shared', grp[x], KeyOf(tab[x][c][k]))
      OBVIOUS
    <2>1. RInv(x)
      BY IndInvRInv
    <2>2. Found(grp[x], KeyOf(tab[x][c][k]))
      BY <2>1 DEF RInv, IsoI
    <2> QED
      BY <1>1, <2>2 DEF Found, Lookup, Known
  <1>6. \A x \in Requests : RInv(x)'
    BY <1>1, <1>5, AllFrame
  <1> QED
    BY <1>3, <1>4, <1>6, RInvIndInvPrime

-----------------------------------------------------------------------------
(* Reclaim: a shared block no request of its group holds is taken.         *)

THEOREM StepReclaim ==
  ASSUME IndInv, NEW g, NEW key, Reclaim(g, key)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>1. /\ Found(g, key) /\ HoldersOf(g, key) = {}
        /\ shared' = shared \ Lookup(g, key)
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF Reclaim
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv
  <1>3. CatalogInv'
    <2>1. shared' \subseteq shared
      BY <1>1
    <2> QED
      BY <1>0, <1>1, <2>1 DEF CatalogInv, Keyed, Published
  <1>4. \A x \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
    <2> SUFFICES ASSUME NEW x \in Requests, NEW c \in Contexts, NEW k \in Indices,
                        IsRef(tab[x][c][k])
                 PROVE  Known(shared', grp[x], KeyOf(tab[x][c][k]))
      OBVIOUS
    <2> DEFINE y == tab[x][c][k]
               kx == KeyOf(y)
    <2>1. Found(grp[x], kx)
      <3>1. RInv(x)
        BY IndInvRInv
      <3> QED
        BY <3>1 DEF RInv, IsoI
    <2>2. PICK s \in shared : s[1] = grp[x] /\ s[2] = kx
      BY <2>1 DEF Found, Lookup
    <2>3. ~(grp[x] = g /\ kx = key)
      <3> SUFFICES ASSUME grp[x] = g, kx = key PROVE FALSE
        OBVIOUS
      <3>1. y \in Cell
        BY <1>0, ReqTypes
      <3>2. y = Ref(key)
        BY <3>1, RefOfCell
      <3>3. Holds(x, key)
        BY <3>2 DEF Holds
      <3>4. x \in HoldersOf(g, key)
        BY <3>3 DEF HoldersOf
      <3> QED
        BY <1>1, <3>4
    <2>4. s \notin Lookup(g, key)
      BY <2>2, <2>3 DEF Lookup
    <2> QED
      BY <1>1, <2>2, <2>4 DEF Known
  <1>5. \A x \in Requests : RInv(x)'
    BY <1>1, <1>4, AllFrame
  <1> QED
    BY <1>2, <1>3, <1>5, RInvIndInvPrime

-----------------------------------------------------------------------------
(* Discard: a waiting or running request ends and releases everything.    *)

THEOREM StepDiscard ==
  ASSUME IndInv, NEW r \in Requests, Discard(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>1. /\ phase[r] \in {"waiting", "running"}
        /\ tab' = [x \in Requests |-> IF x \in {r} THEN Empty ELSE tab[x]]
        /\ live' = [x \in Requests |-> IF x \in {r} THEN NoLive ELSE live[x]]
        /\ pval' = [x \in Requests |-> IF x \in {r} THEN BlankTab ELSE pval[x]]
        /\ lval' = [x \in Requests |-> IF x \in {r} THEN NoVal ELSE lval[x]]
        /\ phase' = [phase EXCEPT ![r] = "done"]
        /\ n' = [n EXCEPT ![r] = 0]
        /\ steps' = [steps EXCEPT ![r] = <<>>]
        /\ UNCHANGED <<rec, grp, shared, ver, publishing, replaces, faults, moves, preempts,
                       forgets, ever, pubs, skipped>>
    BY DEF Discard, ReleaseAll
  <1>2. /\ phase'[r] = "done" /\ n'[r] = 0 /\ steps'[r] = <<>>
        /\ tab'[r] = Empty /\ live'[r] = NoLive /\ pval'[r] = BlankTab /\ lval'[r] = NoVal
        /\ \A x \in Requests \ {r} :
             /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
             /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ pval'[x] = pval[x]
             /\ lval'[x] = lval[x] /\ steps'[x] = steps[x]
    BY <1>0, <1>1 DEF TypeInv
  <1>3. TypeInv'
    <2>1. /\ tab' \in [Requests -> [Contexts -> [Indices -> Cell]]]
          /\ live' \in [Requests -> [Contexts -> BOOLEAN]]
          /\ pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
          /\ lval' \in [Requests -> [Contexts -> Val]]
      BY <1>0, <1>1, EmptyProps, ValProps DEF TypeInv
    <2>2. /\ phase' \in [Requests -> {"waiting", "running", "done", "free"}]
          /\ n' \in [Requests -> 0 .. MaxLen]
          /\ steps' \in [Requests -> Seq(StepRec)]
          /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      <3>1. phase' \in [Requests -> {"waiting", "running", "done", "free"}]
        BY <1>0, <1>1 DEF TypeInv
      <3>2. n' \in [Requests -> 0 .. MaxLen]
        BY <1>0, <1>1 DEF TypeInv
      <3>3. <<>> \in Seq(StepRec) /\ Len(<<>>) = 0
        BY EmptySeq
      <3>4. steps' \in [Requests -> Seq(StepRec)]
        BY <1>0, <1>1, <3>3 DEF TypeInv
      <3>5. \A x \in Requests : Len(steps'[x]) <= MaxInFlight
        BY <1>0, <1>2, <3>3 DEF TypeInv
      <3> QED
        BY <3>1, <3>2, <3>4, <3>5
    <2>3. \A x \in Requests : phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
      BY <1>0, <1>1, <1>2 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3 DEF TypeInv
  <1>4. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>5. RInv(r)'
    BY <1>2, ReleasedRInv
  <1>6. \A x \in Requests \ {r} : RInv(x)'
    BY <1>1, <1>2, OthersFrame
  <1> QED
    <2>1. \A x \in Requests : RInv(x)'
      BY <1>5, <1>6
    <2> QED
      BY <1>3, <1>4, <2>1, RInvIndInvPrime

-----------------------------------------------------------------------------
(* Preempt: a request at a step boundary gives up its private positions.   *)

THEOREM StepPreempt ==
  ASSUME IndInv, NEW r \in Requests, Preempt(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>1. /\ phase[r] = "running" /\ steps[r] = <<>> /\ preempts < MaxPreempts
        /\ tab' = [x \in Requests |-> IF x \in {r} THEN Empty ELSE tab[x]]
        /\ live' = [x \in Requests |-> IF x \in {r} THEN NoLive ELSE live[x]]
        /\ pval' = [x \in Requests |-> IF x \in {r} THEN BlankTab ELSE pval[x]]
        /\ lval' = [x \in Requests |-> IF x \in {r} THEN NoVal ELSE lval[x]]
        /\ phase' = [phase EXCEPT ![r] = "waiting"]
        /\ n' = [n EXCEPT ![r] = 0]
        /\ preempts' = preempts + 1
        /\ UNCHANGED <<rec, grp, steps, shared, ver, publishing, replaces, faults, moves,
                       forgets, ever, pubs, skipped>>
    BY DEF Preempt, ReleaseAll
  <1>2. /\ phase'[r] = "waiting" /\ n'[r] = 0 /\ steps'[r] = <<>>
        /\ tab'[r] = Empty /\ live'[r] = NoLive /\ pval'[r] = BlankTab /\ lval'[r] = NoVal
        /\ \A x \in Requests \ {r} :
             /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
             /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ pval'[x] = pval[x]
             /\ lval'[x] = lval[x] /\ steps'[x] = steps[x]
    BY <1>0, <1>1 DEF TypeInv
  <1>3. TypeInv'
    <2>1. /\ tab' \in [Requests -> [Contexts -> [Indices -> Cell]]]
          /\ live' \in [Requests -> [Contexts -> BOOLEAN]]
          /\ pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
          /\ lval' \in [Requests -> [Contexts -> Val]]
      BY <1>0, <1>1, EmptyProps, ValProps DEF TypeInv
    <2>2. /\ phase' \in [Requests -> {"waiting", "running", "done", "free"}]
          /\ n' \in [Requests -> 0 .. MaxLen]
          /\ preempts' \in 0 .. MaxPreempts
      BY <1>0, <1>1 DEF TypeInv
    <2>3. \A x \in Requests : phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
      BY <1>0, <1>1, <1>2 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3 DEF TypeInv
  <1>4. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>5. RInv(r)'
    BY <1>2, ReleasedRInv
  <1>6. \A x \in Requests \ {r} : RInv(x)'
    BY <1>1, <1>2, OthersFrame
  <1> QED
    <2>1. \A x \in Requests : RInv(x)'
      BY <1>5, <1>6
    <2> QED
      BY <1>3, <1>4, <2>1, RInvIndInvPrime



-----------------------------------------------------------------------------
(* Replace: the computation identity changes; every running request is     *)
(* released.                                                               *)

THEOREM StepReplace ==
  ASSUME IndInv, NEW v \in 1 .. MaxVersions, Replace(v)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1> DEFINE running == {x \in Requests : phase[x] = "running"}
  <1>h. "ReplaceInFlight" \notin Hazards
    BY Assumptions DEF Design
  <1>1. /\ replaces < MaxReplaces /\ replaces' = replaces + 1 /\ ver' = v
        /\ \A x \in Requests : steps[x] = <<>>
        /\ UNCHANGED <<rec, grp, steps, shared, publishing, faults, moves, preempts,
                       forgets, ever, pubs, skipped>>
    BY <1>h DEF Replace
  <1>2. /\ tab' = [x \in Requests |-> IF x \in running THEN Empty ELSE tab[x]]
        /\ live' = [x \in Requests |-> IF x \in running THEN NoLive ELSE live[x]]
        /\ pval' = [x \in Requests |-> IF x \in running THEN BlankTab ELSE pval[x]]
        /\ lval' = [x \in Requests |-> IF x \in running THEN NoVal ELSE lval[x]]
    BY DEF Replace, ReleaseAll
  <1>3. /\ phase' = [x \in Requests |-> IF x \in running THEN "waiting" ELSE phase[x]]
        /\ n' = [x \in Requests |-> IF x \in running THEN 0 ELSE n[x]]
    BY DEF Replace
  <1>4. \A x \in Requests : x \in running <=> phase[x] = "running"
    OBVIOUS
  <1> HIDE DEF running
  <1>5. \A x \in Requests :
          /\ phase'[x] # "running" /\ n'[x] = 0 /\ steps'[x] = <<>>
          /\ tab'[x] = Empty /\ live'[x] = NoLive /\ pval'[x] = BlankTab /\ lval'[x] = NoVal
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ phase'[x] # "running" /\ n'[x] = 0 /\ steps'[x] = <<>>
                        /\ tab'[x] = Empty /\ live'[x] = NoLive /\ pval'[x] = BlankTab
                        /\ lval'[x] = NoVal
      OBVIOUS
    <2>1. CASE phase[x] = "running"
      BY <1>1, <1>2, <1>3, <1>4, <2>1
    <2>2. CASE phase[x] # "running"
      <3>1. RInv(x)
        BY IndInvRInv
      <3>2. /\ n[x] = 0 /\ tab[x] = Empty /\ live[x] = NoLive /\ pval[x] = BlankTab
            /\ lval[x] = NoVal
        BY <2>2, <3>1 DEF RInv, ReqI
      <3> QED
        BY <1>1, <1>2, <1>3, <1>4, <2>2, <3>2
    <2> QED
      BY <2>1, <2>2
  <1>6. TypeInv'
    <2>1. /\ tab' \in [Requests -> [Contexts -> [Indices -> Cell]]]
          /\ live' \in [Requests -> [Contexts -> BOOLEAN]]
          /\ pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
          /\ lval' \in [Requests -> [Contexts -> Val]]
      <3>1. /\ tab \in [Requests -> [Contexts -> [Indices -> Cell]]]
            /\ live \in [Requests -> [Contexts -> BOOLEAN]]
            /\ pval \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
            /\ lval \in [Requests -> [Contexts -> Val]]
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>2, <3>1, EmptyProps, ValProps
    <2>2. phase' \in [Requests -> {"waiting", "running", "done", "free"}]
      <3>1. phase \in [Requests -> {"waiting", "running", "done", "free"}]
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>3, <3>1
    <2>3. n' \in [Requests -> 0 .. MaxLen]
      <3>1. n \in [Requests -> 0 .. MaxLen] /\ MaxLen \in Nat
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>3, <3>1
    <2>4. ver' \in 1 .. MaxVersions /\ replaces' \in 0 .. MaxReplaces
      <3>1. replaces \in 0 .. MaxReplaces
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>1, <3>1
    <2>5. \A x \in Requests : phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
      <3>1. \A x \in Requests : phase[x] \in {"waiting", "running"} => Len(rec[x]) <= MaxLen
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>1, <1>3, <1>4, <3>1
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4, <2>5 DEF TypeInv
  <1>7. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>8. \A x \in Requests : RInv(x)'
    BY <1>5, ReleasedRInv
  <1> QED
    BY <1>6, <1>7, <1>8, RInvIndInvPrime

-----------------------------------------------------------------------------
(* SetPublishing: publication is paused or resumed; nothing else changes.  *)

THEOREM StepSetPublishing ==
  ASSUME IndInv, NEW p \in BOOLEAN, SetPublishing(p)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>1. /\ publishing' = p
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, shared, ver,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF SetPublishing
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv
  <1>3. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>4. \A x \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
    <2> SUFFICES ASSUME NEW x \in Requests, NEW c \in Contexts, NEW k \in Indices,
                        IsRef(tab[x][c][k])
                 PROVE  Known(shared', grp[x], KeyOf(tab[x][c][k]))
      OBVIOUS
    <2>1. RInv(x)
      BY IndInvRInv
    <2> QED
      BY <1>1, <2>1 DEF RInv, IsoI, Found, Lookup, Known
  <1>5. \A x \in Requests : RInv(x)'
    BY <1>1, <1>4, AllFrame
  <1> QED
    BY <1>2, <1>3, <1>5, RInvIndInvPrime

-----------------------------------------------------------------------------
(* Trim: the steps of a prefix stay in flight, and the private positions   *)
(* past their reservation are released. Every step that ran stays, so the  *)
(* device's progress is kept.                                              *)

LEMMA TrimStep ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running",
         NEW q \in Nat, q <= Len(steps[r]), LastRan(r) <= q,
         Trim(r, SubSeq(steps[r], 1, q)),
         UNCHANGED <<phase, rec, n, grp, live, lval, shared, ver, publishing, replaces,
                     faults, moves, preempts, forgets, ever, pubs, skipped>>
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv /\ ReqInv /\ StepInv
    BY DEF IndInv
  <1>R. RInv(r) /\ RunI(r)
    BY IndInvRInv DEF RInv
  <1> DEFINE keep == SubSeq(steps[r], 1, q)
             upper(c) == n[r] + SumBounds(keep) + (IF keep # <<>> THEN Ahead[c] ELSE 0)
             gone(c, k) == c \in Appended /\ tab[r][c][k] = Own /\ (k - 1) * B >= upper(c)
             t == [c \in Contexts |-> [k \in Indices |-> IF gone(c, k) THEN None ELSE tab[r][c][k]]]
             pv == [c \in Contexts |-> [k \in Indices |-> IF gone(c, k) THEN Blank ELSE pval[r][c][k]]]
  <1>1. /\ steps' = [steps EXCEPT ![r] = keep]
        /\ tab' = [tab EXCEPT ![r] = t]
        /\ pval' = [pval EXCEPT ![r] = pv]
    BY DEF Trim
  <1>2. /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ Len(steps[r]) <= MaxInFlight
        /\ n[r] \in 0 .. MaxLen /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab)
        /\ tab[r] \in [Contexts -> [Indices -> Cell]]
        /\ pval[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
    BY <1>0, ReqTypes
  <1>3. /\ keep \in Seq(StepRec) /\ Len(keep) = q
        /\ \A j \in 1 .. q : keep[j] = steps[r][j]
    BY <1>2, SubSeqPrefixProps
  <1>4. \A c \in Contexts, k \in Indices :
          /\ t[c][k] = IF gone(c, k) THEN None ELSE tab[r][c][k]
          /\ pv[c][k] = IF gone(c, k) THEN Blank ELSE pval[r][c][k]
    OBVIOUS
  <1>5. t \in [Contexts -> [Indices -> Cell]] /\ pv \in [Contexts -> [Indices -> [Slots -> Val]]]
    BY <1>2, CellProps, ValProps
  <1>6. /\ SumBounds(keep) \in Nat /\ SumBounds(keep) <= SumBounds(steps[r])
        /\ SumBounds(steps[r]) \in Nat
    BY <1>2, SumBoundsPrefixLe, SumBoundsNat
  <1>7. keep # <<>> => steps[r] # <<>>
    <2> SUFFICES ASSUME keep # <<>> PROVE steps[r] # <<>>
      OBVIOUS
    <2>1. q # 0
      BY <1>3, EmptySeq
    <2> QED
      BY <1>2, <2>1, EmptySeq
  <1> HIDE DEF keep, t, pv
  <1>8. /\ steps'[r] = keep /\ tab'[r] = t /\ pval'[r] = pv
        /\ \A x \in Requests \ {r} :
             /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
             /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ pval'[x] = pval[x]
             /\ lval'[x] = lval[x] /\ steps'[x] = steps[x]
    <2>1. /\ steps \in [Requests -> Seq(StepRec)]
          /\ tab \in [Requests -> [Contexts -> [Indices -> Cell]]]
          /\ pval \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
      BY <1>0 DEF TypeInv
    <2> QED
      BY <1>1, <2>1
  <1>9. /\ Upper(r) \in Nat /\ Upper(r) = n[r] + SumBounds(steps[r])
        /\ Upper(r)' = n[r] + SumBounds(keep)
        /\ \A c \in Contexts : UpperC(r, c)' = upper(c)
        /\ \A c \in Contexts :
              /\ upper(c) \in Nat /\ n[r] <= upper(c)
              /\ UpperC(r, c) \in Nat /\ upper(c) <= UpperC(r, c)
    <2>1. Upper(r)' = n[r] + SumBounds(keep)
      BY <1>8 DEF Upper
    <2>2. \A c \in Contexts : UpperC(r, c)' = upper(c)
      BY <1>8, <2>1 DEF UpperC
    <2>3. \A c \in Contexts : Ahead[c] \in Nat
      BY MaxAheadProps
    <2>4. Upper(r) = n[r] + SumBounds(steps[r])
      BY DEF Upper
    <2> QED
      BY <1>2, <1>6, <1>7, <2>1, <2>2, <2>3, <2>4 DEF UpperC
  <1> HIDE DEF upper
  <1>10. /\ Ran(r)' = Ran(r) /\ LastRan(r)' = LastRan(r)
         /\ DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
    <2>1. r \in Running
      BY DEF Running
    <2>2. /\ LastRan(r) \in 0 .. Len(steps[r]) /\ Ran(r) = 1 .. LastRan(r)
          /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
      BY <1>0, <2>1, RanPrefix
    <2>3. Ran(r)' = {i \in 1 .. q : keep[i].fwd}
      BY <1>3, <1>8 DEF Ran
    <2>4. \A i \in 1 .. q : keep[i].fwd <=> i <= LastRan(r)
      BY <1>2, <1>3, <2>2
    <2>5. {i \in 1 .. q : keep[i].fwd} = 1 .. LastRan(r)
      BY <2>2, <2>4
    <2>6. Ran(r)' = Ran(r)
      BY <2>2, <2>3, <2>5
    <2>7. LastRan(r)' = LastRan(r)
      BY <2>6 DEF LastRan
    <2>8. DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
      <3>1. CASE LastRan(r) = 0
        BY <1>8, <2>7, <3>1 DEF DevN, DevRec
      <3>2. CASE LastRan(r) # 0
        <4>1. LastRan(r) \in 1 .. q
          BY <2>2, <3>2
        <4>2. keep[LastRan(r)] = steps[r][LastRan(r)]
          BY <1>3, <4>1
        <4> QED
          BY <1>8, <2>7, <3>2, <4>2 DEF DevN, DevRec
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>6, <2>7, <2>8
  <1>11. TypeInv'
    <2>1. steps' \in [Requests -> Seq(StepRec)]
      <3>1. steps \in [Requests -> Seq(StepRec)]
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>1, <1>3, <3>1
    <2>2. \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      <3>1. \A x \in Requests : Len(steps[x]) <= MaxInFlight
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>2, <1>3, <1>8, <3>1
    <2>3. /\ tab' \in [Requests -> [Contexts -> [Indices -> Cell]]]
          /\ pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
      <3>1. /\ tab \in [Requests -> [Contexts -> [Indices -> Cell]]]
            /\ pval \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>1, <1>5, <3>1
    <2> QED
      BY <1>0, <2>1, <2>2, <2>3 DEF TypeInv
  <1>12. CatalogInv'
    BY <1>0 DEF CatalogInv, Keyed, Published
  <1>13. \A c \in Contexts, k \in Indices : IsRef(t[c][k]) => t[c][k] = tab[r][c][k]
    BY <1>4, CellProps
  <1>14. \A c \in Contexts, k \in Indices :
           t[c][k] = Own => (tab[r][c][k] = Own /\ ~gone(c, k) /\ pv[c][k] = pval[r][c][k])
    BY <1>4, CellProps
  <1>15. ReqI(r)'
    <2>1. /\ n[r] < Len(rec[r]) /\ Upper(r) <= MaxLen
          /\ live[r] = [c \in Contexts |-> c \in Overwritten]
          /\ \A c \in Appended : lval[r][c] = Nothing
          /\ \A c \in Overwritten, k \in Indices : tab[r][c][k] # Own
      BY <1>R DEF RInv, ReqI
    <2>2. \A c \in Overwritten, k \in Indices : tab'[r][c][k] # Own
      <3> SUFFICES ASSUME NEW c \in Overwritten, NEW k \in Indices PROVE t[c][k] # Own
        BY <1>8
      <3>1. c \in Contexts /\ c \notin Appended
        BY AppendedDisjointOverwritten DEF Overwritten
      <3> QED
        BY <1>4, <2>1, <3>1
    <2>3. Upper(r)' <= MaxLen
      BY <1>2, <1>6, <1>9, <2>1
    <2> QED
      BY <1>8, <2>1, <2>2, <2>3 DEF ReqI
  <1>16. IsoI(r)'
    <2>1. \A c \in Contexts, k \in Indices : t[c][k] # Own => pv[c][k] = Blank
      BY <1>R, <1>4 DEF RInv, IsoI
    <2>2. \A c \in Contexts, k \in Indices :
            IsRef(t[c][k]) => Found(grp[r], KeyOf(t[c][k]))
      BY <1>R, <1>13 DEF RInv, IsoI
    <2>3. \A c \in Contexts, k \in Indices :
            IsRef(t[c][k]) => SaltOf(KeyOf(t[c][k])) = Salt[r]
      BY <1>R, <1>13 DEF RInv, IsoI, SaltI
    <2> QED
      BY <1>8, <2>1, <2>2, <2>3 DEF IsoI, SaltI, Found, Lookup
  <1>17. StepI(r)'
    <2>1. \A i, j \in 1 .. Len(steps'[r]) : (j < i /\ steps'[r][i].fwd) => steps'[r][j].fwd
      BY <1>R, <1>2, <1>3, <1>8 DEF RunI, StepI
    <2>2. \A j \in 1 .. Len(steps'[r]) : steps'[r][j].fwd => steps'[r][j].placed
      BY <1>R, <1>2, <1>3, <1>8 DEF RunI, StepI
    <2>3. \A j \in 1 .. Len(steps'[r]) :
            steps'[r][j].fwd =>
                LET s == steps'[r][j]
                    prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                    prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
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
      <3> SUFFICES ASSUME NEW j \in 1 .. Len(steps'[r]), steps'[r][j].fwd
                   PROVE  LET s == steps'[r][j]
                              prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                              prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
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
      <3>1. j \in 1 .. q /\ j \in 1 .. Len(steps[r]) /\ steps'[r][j] = steps[r][j]
            /\ steps[r][j].fwd
        BY <1>2, <1>3, <1>8
      <3>2. j # 1 => (j - 1 \in 1 .. q /\ steps'[r][j - 1] = steps[r][j - 1])
        BY <1>2, <1>3, <1>8, <3>1
      <3> QED
        BY <1>R, <3>1, <3>2 DEF RunI, StepI
    <2> QED
      BY <2>1, <2>2, <2>3 DEF StepI
  <1>18. ResI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(n[r], upper(c))
                 PROVE  t[c][k] = Own
      BY <1>8, <1>9 DEF ResI, Appended
    <2>1. c \in Contexts /\ k \in Indices /\ k \in Nat /\ (k - 1) * B < upper(c)
      BY DEF StepIndices, Appended, Indices
    <2>2. k \in StepIndices(n[r], UpperC(r, c))
      <3>1. StepIndices(n[r], upper(c)) \subseteq StepIndices(n[r], UpperC(r, c))
        BY <1>2, <1>9, <2>1, StepIndicesMono
      <3> QED
        BY <3>1
    <2>3. tab[r][c][k] = Own
      BY <1>R, <2>2 DEF RunI, ResI
    <2>4. ~gone(c, k)
      BY <1>9, <2>1
    <2> QED
      BY <1>4, <2>1, <2>3, <2>4
  <1>19. OwnBI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, t[c][k] = Own
                 PROVE  (k - 1) * B < upper(c)
      BY <1>8, <1>9 DEF OwnBI, Appended
    <2>1. c \in Contexts /\ k \in Nat
      BY DEF Appended, Indices
    <2>2. tab[r][c][k] = Own /\ ~gone(c, k)
      BY <1>14, <2>1
    <2> QED
      BY <1>9, <2>1, <2>2
  <1>20. RefI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, IsRef(t[c][k])
                 PROVE  /\ k * B <= n[r]
                        /\ KeyOf(t[c][k]) = BlockKey(ver, c, Salt[r], rec[r], k)
      BY <1>8 DEF RefI
    <2>1. c \in Contexts /\ t[c][k] = tab[r][c][k]
      BY <1>13 DEF Appended
    <2> QED
      BY <1>R, <2>1 DEF RunI, RefI
  <1>21. OwnI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(r),
                        t[c][BlockOf(i)] = Own
                 PROVE  pv[c][BlockOf(i)][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)
      BY <1>8, <1>10 DEF OwnI
    <2>1. DevN(r) \in 0 .. MaxLen
      BY <1>0, RanStepBounds DEF Running
    <2>2. BlockOf(i) \in Indices
      <3>1. MaxAhead \in Nat /\ i \in Nat /\ i >= 1 /\ i <= MaxLen + MaxAhead
        BY <2>1, MaxAheadProps
      <3> QED
        BY <3>1, BlockSlotProps
    <2>3. c \in Contexts
      BY DEF Appended
    <2>4. tab[r][c][BlockOf(i)] = Own /\ pv[c][BlockOf(i)] = pval[r][c][BlockOf(i)]
      BY <1>14, <2>2, <2>3
    <2> QED
      BY <1>R, <2>4 DEF RunI, OwnI
  <1>22. LiveI(r)'
    BY <1>R, <1>10 DEF RunI, LiveI
  <1>23. RetI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[r], Reads(r, c, i)
                 PROVE  t[c][BlockOf(i)] # None
      BY <1>8 DEF RetI, Reads
    <2>1. tab[r][c][BlockOf(i)] # None
      BY <1>R DEF RunI, RetI
    <2>2. /\ BlockOf(i) \in Indices /\ (BlockOf(i) - 1) * B < i /\ BlockOf(i) \in Nat
      <3>1. MaxAhead \in Nat /\ i \in Nat /\ i >= 1 /\ i <= MaxLen + MaxAhead
        BY <1>2, MaxAheadProps
      <3> QED
        BY <3>1, BlockSlotProps DEF Indices
    <2>3. c \in Contexts /\ ~gone(c, BlockOf(i))
      <3>1. c \in Contexts
        BY DEF Appended
      <3>2. n[r] <= upper(c) /\ upper(c) \in Nat
        BY <1>9, <3>1
      <3>3. i <= n[r] /\ i \in Nat /\ n[r] \in Nat
        BY <1>2
      <3>4. (BlockOf(i) - 1) * B < upper(c)
        BY <2>2, <3>2, <3>3
      <3> QED
        BY <2>2, <3>1, <3>2, <3>4
    <2> QED
      BY <1>4, <2>1, <2>2, <2>3
  (* Trimming only clears cells, at an unchanged committed position and    *)
  (* record.                                                               *)
  <1>23a. FillI(r)'
    <2> SUFFICES ASSUME r \notin NoWrite,
                        NEW c \in Appended, NEW k \in Indices, t[c][k] = Own
                 PROVE  \/ k * B > n[r]
                        \/ BlockKey(ver, c, Salt[r], rec[r], k) \in pubs \cup skipped
      BY <1>8 DEF FillI
    <2>1. c \in Contexts
      BY DEF Appended
    <2>2. tab[r][c][k] = Own
      BY <1>14, <2>1
    <2> QED
      BY <1>R, <2>2 DEF RunI, FillI
  <1>23b. WinI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, t[c][k] # None
                 PROVE  Window[c] = 0 \/ k * B > n[r] - Window[c]
      BY <1>8 DEF WinI
    <2>1. c \in Contexts
      BY DEF Appended
    <2>2. tab[r][c][k] # None
      BY <1>4, <2>1
    <2> QED
      BY <1>R, <2>2 DEF RunI, WinI
  <1>24. RInv(r)'
    BY <1>15, <1>16, <1>17, <1>18, <1>19, <1>20, <1>21, <1>22, <1>23, <1>23a, <1>23b
       DEF RInv, RunI
  <1>25. \A x \in Requests \ {r} : RInv(x)'
    BY <1>8, OthersFrame
  <1> QED
    <2>1. \A x \in Requests : RInv(x)'
      BY <1>24, <1>25
    <2> QED
      BY <1>11, <1>12, <2>1, RInvIndInvPrime

(* Withdraw: the newest step, which has not run, is withdrawn.             *)
THEOREM StepWithdraw ==
  ASSUME IndInv, NEW r \in Requests, Withdraw(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ StepInv
    BY DEF IndInv
  <1>1. /\ phase[r] = "running" /\ steps[r] # <<>>
        /\ ~steps[r][Len(steps[r])].fwd
        /\ Trim(r, SubSeq(steps[r], 1, Len(steps[r]) - 1))
        /\ UNCHANGED <<phase, rec, n, grp, live, lval, shared, ver, publishing, replaces,
                       faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF Withdraw
  <1>2. steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ Len(steps[r]) >= 1
    BY <1>0, <1>1, ReqTypes, EmptySeq
  <1>3. /\ LastRan(r) \in 0 .. Len(steps[r])
        /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    BY <1>0, <1>1, RanPrefix DEF Running
  <1>4. Len(steps[r]) - 1 \in Nat /\ Len(steps[r]) - 1 <= Len(steps[r])
        /\ LastRan(r) <= Len(steps[r]) - 1
    BY <1>1, <1>2, <1>3
  <1> QED
    BY <1>1, <1>4, TrimStep

(* Short: the pool cannot place a reservation; every step not placed is    *)
(* dropped.                                                                *)
THEOREM StepShort ==
  ASSUME IndInv, NEW r \in Requests, Short(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ StepInv
    BY DEF IndInv
  <1> DEFINE l == Least(Placing(r))
  <1>1. /\ phase[r] = "running" /\ Placing(r) # {}
        /\ Trim(r, SubSeq(steps[r], 1, l - 1))
        /\ UNCHANGED <<phase, rec, n, grp, live, lval, shared, ver, publishing, replaces,
                       faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF Short
  <1>2. steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
    BY <1>0, ReqTypes
  <1>3. l \in Placing(r)
    <2>1. Placing(r) \in SUBSET Nat /\ IsFiniteSet(Placing(r))
      <3>1. IsFiniteSet(1 .. Len(steps[r]))
        BY <1>2, FS_Interval
      <3> QED
        BY <1>2, <3>1, FS_Subset DEF Placing
    <2> QED
      BY <1>1, <2>1, FiniteMinProp
  <1>4. l \in 1 .. Len(steps[r]) /\ ~steps[r][l].placed
    BY <1>3 DEF Placing
  <1>5. ~steps[r][l].fwd
    BY <1>0, <1>1, <1>4 DEF StepInv, Running
  <1>6. /\ LastRan(r) \in 0 .. Len(steps[r])
        /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    BY <1>0, <1>1, RanPrefix DEF Running
  <1>7. l - 1 \in Nat /\ l - 1 <= Len(steps[r]) /\ LastRan(r) <= l - 1
    BY <1>2, <1>4, <1>5, <1>6
  <1> QED
    BY <1>1, <1>7, TrimStep

-----------------------------------------------------------------------------
(* Move: a request changes groups at a step boundary; every shared block   *)
(* it holds is known in the new group, mapped or copied there.             *)

THEOREM StepMove ==
  ASSUME IndInv, NEW r \in Requests, NEW g \in Groups, Move(r, g)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>R. RInv(r)
    BY IndInvRInv
  <1> DEFINE held == {KeyOf(tab[r][x[1]][x[2]]) :
                          x \in {x \in Contexts \X Indices : IsRef(tab[r][x[1]][x[2]])}}
             missing == {key \in held : ~Found(g, key)}
  <1>1. /\ steps[r] = <<>> /\ phase[r] \in {"waiting", "running"} /\ moves < MaxMoves
        /\ grp' = [grp EXCEPT ![r] = g] /\ moves' = moves + 1
        /\ UNCHANGED <<phase, rec, n, tab, live, pval, lval, steps, ver, publishing,
                       replaces, faults, preempts, forgets, ever, pubs, skipped>>
        /\ phase[r] = "waiting" => shared' = shared
        /\ phase[r] = "running" =>
              shared' = shared \cup {<<g, key, ValOf(grp[r], key)>> : key \in missing}
    BY DEF Move
  <1>2. grp'[r] = g /\ \A x \in Requests \ {r} : grp'[x] = grp[x]
    BY <1>0, <1>1 DEF TypeInv
  <1>3. TypeInv'
    <2>1. grp' \in [Requests -> Groups]
      BY <1>0, <1>1 DEF TypeInv
    <2>2. moves' \in 0 .. MaxMoves
      BY <1>0, <1>1 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TypeInv
  <1>4. shared \subseteq shared'
    BY <1>1
  <1>5. \A x \in Requests \ {r} : RInv(x)'
    BY <1>1, <1>2, <1>4, OthersFrame
  <1>6. CASE phase[r] = "waiting"
    <2>1. CatalogInv'
      BY <1>0, <1>1, <1>6 DEF CatalogInv, Keyed, Published
    <2>2. RInv(r)'
      <3>1. /\ n[r] = 0 /\ tab[r] = Empty /\ live[r] = NoLive /\ pval[r] = BlankTab
            /\ lval[r] = NoVal
        BY <1>R, <1>6 DEF RInv, ReqI
      <3> QED
        BY <1>1, <1>6, <3>1, ReleasedRInv
    <2>3. \A x \in Requests : RInv(x)'
      BY <1>5, <2>2
    <2> QED
      BY <1>3, <2>1, <2>3, RInvIndInvPrime
  <1>7. CASE phase[r] = "running"
    <2>0. shared' = shared \cup {<<g, key, ValOf(grp[r], key)>> : key \in missing}
      BY <1>1, <1>7
    <2>1. \A key \in held : Found(grp[r], key)
      <3> SUFFICES ASSUME NEW key \in held PROVE Found(grp[r], key)
        OBVIOUS
      <3>1. PICK x \in {x \in Contexts \X Indices : IsRef(tab[r][x[1]][x[2]])} :
              key = KeyOf(tab[r][x[1]][x[2]])
        OBVIOUS
      <3>2. x[1] \in Contexts /\ x[2] \in Indices /\ IsRef(tab[r][x[1]][x[2]])
        BY <3>1
      <3> QED
        BY <1>R, <3>1, <3>2 DEF RInv, IsoI
    <2>2. \A key \in held : ValOf(grp[r], key) = KeyContent(key)
      BY <1>0, <2>1, ValOfKeyed DEF CatalogInv
    <2>3. \A key \in held : key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever
      <3> SUFFICES ASSUME NEW key \in held, key[3] \in {"prefix", "snapshot", "tail"}
                   PROVE  key[4] \in ever
        OBVIOUS
      <3>1. PICK s \in shared : s[1] = grp[r] /\ s[2] = key
        BY <2>1 DEF Found, Lookup
      <3> QED
        BY <1>0, <3>1 DEF CatalogInv, Published
    <2>4. \A s \in shared' : s \notin shared =>
            \E key \in missing : s = <<g, key, ValOf(grp[r], key)>>
      BY <2>0
    <2>5. CatalogInv'
      <3>1. Keyed'
        <4> SUFFICES ASSUME NEW s \in shared' PROVE s[3] = KeyContent(s[2])
          BY DEF Keyed
        <4>1. CASE s \in shared
          BY <1>0, <4>1 DEF CatalogInv, Keyed
        <4>2. CASE s \notin shared
          <5>1. PICK key \in missing : s = <<g, key, ValOf(grp[r], key)>>
            BY <2>4, <4>2
          <5> QED
            BY <2>2, <5>1
        <4> QED
          BY <4>1, <4>2
      <3>2. Published'
        <4> SUFFICES ASSUME NEW s \in shared', s[2][3] \in {"prefix", "snapshot", "tail"}
                     PROVE  s[2][4] \in ever
          BY <1>1 DEF Published
        <4>1. CASE s \in shared
          BY <1>0, <4>1 DEF CatalogInv, Published
        <4>2. CASE s \notin shared
          <5>1. PICK key \in missing : s = <<g, key, ValOf(grp[r], key)>>
            BY <2>4, <4>2
          <5> QED
            BY <2>3, <5>1
        <4> QED
          BY <4>1, <4>2
      <3>3. \A k2 \in pubs' : k2[3] \in {"prefix", "snapshot", "tail"} => k2[4] \in ever'
        BY <1>0, <1>1 DEF CatalogInv
      <3> QED
        BY <3>1, <3>2, <3>3 DEF CatalogInv
    <2>6. RInv(r)'
      <3>1. ReqI(r)'
        <4>1. Upper(r)' = Upper(r)
          BY <1>1 DEF Upper
        <4> QED
          BY <1>R, <1>1, <4>1 DEF RInv, ReqI
      <3>2. IsoI(r)'
        <4>1. \A c \in Contexts, k \in Indices : tab'[r][c][k] # Own => pval'[r][c][k] = Blank
          BY <1>R, <1>1 DEF RInv, IsoI
        <4>2. \A c \in Contexts, k \in Indices :
                IsRef(tab[r][c][k]) => Known(shared', g, KeyOf(tab[r][c][k]))
          <5> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, IsRef(tab[r][c][k])
                       PROVE  Known(shared', g, KeyOf(tab[r][c][k]))
            OBVIOUS
          <5> DEFINE kx == KeyOf(tab[r][c][k])
          <5>1. kx \in held
            <6>1. <<c, k>> \in {x \in Contexts \X Indices : IsRef(tab[r][x[1]][x[2]])}
              OBVIOUS
            <6>2. kx = KeyOf(tab[r][<<c, k>>[1]][<<c, k>>[2]])
              OBVIOUS
            <6> QED
              BY <6>1, <6>2
          <5>2. CASE Found(g, kx)
            BY <1>4, <5>2 DEF Found, Lookup, Known
          <5>3. CASE ~Found(g, kx)
            <6>1. kx \in missing
              BY <5>1, <5>3
            <6>2. <<g, kx, ValOf(grp[r], kx)>> \in shared'
              BY <2>0, <6>1
            <6> QED
              BY <6>2 DEF Known
          <5> QED
            BY <5>2, <5>3
        <4>3. SaltI(r)'
          BY <1>R, <1>1 DEF RInv, IsoI, SaltI
        <4> QED
          BY <1>1, <1>2, <4>1, <4>2, <4>3 DEF IsoI, Found, Lookup, Known
      <3>3. RunI(r)'
        <4>1. RunI(r)
          BY <1>R, <1>7 DEF RInv
        <4> QED
          BY <1>1, <4>1, RunIFrame
      <3> QED
        BY <3>1, <3>2, <3>3 DEF RInv
    <2>7. \A x \in Requests : RInv(x)'
      BY <1>5, <2>6
    <2> QED
      BY <1>3, <2>5, <2>7, RInvIndInvPrime
  <1> QED
    BY <1>1, <1>6, <1>7



-----------------------------------------------------------------------------
(* Fault(g): the steps in flight on group g are lost. A request of the    *)
(* group whose overwritten value a lost step settled starts again; every   *)
(* other one of it keeps its committed positions: its positions past them  *)
(* are dropped (FaultTabOK) and so is what its private positions hold past *)
(* them (FaultPvalOK). A request of another group is untouched.           *)

FaultTabOK(r) ==
    \A c \in Contexts, k \in Indices :
        tab'[r][c][k] = IF c \in Appended /\ (k - 1) * B >= n[r] THEN None ELSE tab[r][c][k]

FaultPvalOK(r) ==
    \A c \in Contexts, k \in Indices :
        pval'[r][c][k] =
            IF c \in Appended /\ (k - 1) * B >= n[r] THEN Blank
            ELSE [j \in Slots |-> IF (k - 1) * B + j > n[r] THEN Nothing ELSE pval[r][c][k][j]]

LEMMA FaultKept ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>,
         Ran(r) = {} \/ Overwritten = {},
         phase'[r] = "running", n'[r] = n[r], steps'[r] = <<>>, rec'[r] = rec[r],
         grp'[r] = grp[r], live'[r] = live[r], lval'[r] = lval[r], ver' = ver,
         pubs' = pubs, skipped' = skipped, shared' = shared, FaultTabOK(r), FaultPvalOK(r)
  PROVE  RInv(r)'
  <1>0. TypeInv /\ ReqInv /\ StepInv
    BY DEF IndInv
  <1>R. RInv(r) /\ RunI(r)
    BY IndInvRInv DEF RInv
  <1> DEFINE past(c, k) == c \in Appended /\ (k - 1) * B >= n[r]
  <1>T. \A c \in Contexts, k \in Indices :
          tab'[r][c][k] = IF past(c, k) THEN None ELSE tab[r][c][k]
    BY DEF FaultTabOK
  <1>P. \A c \in Contexts, k \in Indices :
          pval'[r][c][k] =
              IF past(c, k) THEN Blank
              ELSE [j \in Slots |-> IF (k - 1) * B + j > n[r] THEN Nothing ELSE pval[r][c][k][j]]
    BY DEF FaultPvalOK
  <1>1. /\ n[r] \in 0 .. MaxLen /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat
        /\ steps[r] \in Seq(StepRec)
        /\ tab[r] \in [Contexts -> [Indices -> Cell]]
        /\ pval[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
    BY <1>0, ReqTypes
  <1>2. /\ n[r] < Len(rec[r]) /\ live[r] = [c \in Contexts |-> c \in Overwritten]
        /\ \A c \in Appended : lval[r][c] = Nothing
        /\ \A c \in Overwritten, k \in Indices : tab[r][c][k] # Own
    BY <1>R DEF RInv, ReqI
  <1>3. /\ Upper(r)' = n[r] /\ \A c \in Contexts : UpperC(r, c)' = n[r]
    <2>1. SumBounds(steps'[r]) = 0
      BY SumBoundsEmpty
    <2> QED
      BY <1>1, <2>1 DEF Upper, UpperC
  <1>4. Ran(r)' = {} /\ LastRan(r)' = 0 /\ DevN(r)' = n[r] /\ DevRec(r)' = rec[r]
    <2>1. Ran(r)' = {}
      BY EmptySeq DEF Ran
    <2>2. LastRan(r)' = 0
      BY <2>1 DEF LastRan
    <2> QED
      BY <2>1, <2>2 DEF DevN, DevRec
  <1>5. /\ DevN(r) \in 0 .. MaxLen /\ n[r] <= DevN(r)
        /\ DevRec(r) \in Seq(Vocab)
        /\ Len(rec[r]) <= Len(DevRec(r)) /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
    BY <1>0, RanStepBounds DEF Running
  <1>6. \A c \in Contexts : UpperC(r, c) \in Nat /\ n[r] <= UpperC(r, c)
    <2>1. Upper(r) \in Nat /\ n[r] <= Upper(r)
      BY <1>0, UpperProps
    <2>2. \A c \in Contexts : Ahead[c] \in Nat
      BY MaxAheadProps
    <2> QED
      BY <1>1, <2>1, <2>2 DEF UpperC
  <1>7. \A c \in Contexts, k \in Indices : IsRef(tab'[r][c][k]) => tab'[r][c][k] = tab[r][c][k]
    BY <1>T, CellProps
  <1>8. ReqI(r)'
    <2>1. \A c \in Overwritten, k \in Indices : tab'[r][c][k] = tab[r][c][k]
      BY <1>T, AppendedDisjointOverwritten DEF Overwritten
    <2>2. Upper(r)' <= MaxLen
      BY <1>1, <1>3
    <2> QED
      BY <1>2, <2>1, <2>2 DEF ReqI
  <1>9. IsoI(r)'
    <2>1. \A c \in Contexts, k \in Indices : tab'[r][c][k] # Own => pval'[r][c][k] = Blank
      <3> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, tab'[r][c][k] # Own
                   PROVE  pval'[r][c][k] = Blank
        OBVIOUS
      <3>1. CASE past(c, k)
        BY <1>P, <3>1
      <3>2. CASE ~past(c, k)
        <4>1. tab[r][c][k] # Own
          BY <1>T, <3>2
        <4>2. pval[r][c][k] = Blank
          BY <1>R, <4>1 DEF RInv, IsoI
        <4>3. pval'[r][c][k] = [j \in Slots |-> IF (k - 1) * B + j > n[r] THEN Nothing ELSE Blank[j]]
          BY <1>P, <3>2, <4>2
        <4> QED
          BY <4>3 DEF Blank
      <3> QED
        BY <3>1, <3>2
    <2>2. \A c \in Contexts, k \in Indices :
            IsRef(tab'[r][c][k]) => Found(grp[r], KeyOf(tab[r][c][k]))
      BY <1>R, <1>7 DEF RInv, IsoI
    <2>3. SaltI(r)'
      BY <1>R, <1>7 DEF RInv, IsoI, SaltI
    <2> QED
      BY <1>7, <2>1, <2>2, <2>3 DEF IsoI, Found, Lookup
  <1>10. StepI(r)'
    <2>1. Len(steps'[r]) = 0
      BY EmptySeq
    <2> QED
      BY <2>1 DEF StepI
  <1>11. ResI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(n[r], n[r])
                 PROVE  tab'[r][c][k] = Own
      BY <1>3 DEF ResI, Appended
    <2>1. c \in Contexts /\ k \in Indices /\ k \in Nat /\ (k - 1) * B < n[r]
      BY DEF StepIndices, Appended, Indices
    <2>2. k \in StepIndices(n[r], UpperC(r, c))
      <3>1. StepIndices(n[r], n[r]) \subseteq StepIndices(n[r], UpperC(r, c))
        BY <1>1, <1>6, <2>1, StepIndicesMono
      <3> QED
        BY <3>1
    <2>3. tab[r][c][k] = Own
      BY <1>R, <2>2 DEF RunI, ResI
    <2>4. ~past(c, k)
      BY <1>1, <2>1
    <2> QED
      BY <1>T, <2>1, <2>3, <2>4
  <1>12. OwnBI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] = Own
                 PROVE  (k - 1) * B < n[r]
      BY <1>3 DEF OwnBI, Appended
    <2>1. c \in Contexts /\ k \in Nat
      BY DEF Appended, Indices
    <2>2. ~past(c, k)
      BY <1>T, <2>1, CellProps
    <2> QED
      BY <1>1, <2>1, <2>2
  <1>13. RefI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, IsRef(tab'[r][c][k])
                 PROVE  /\ k * B <= n[r]
                        /\ KeyOf(tab'[r][c][k]) = BlockKey(ver, c, Salt[r], rec[r], k)
      BY DEF RefI
    <2>1. c \in Contexts /\ tab'[r][c][k] = tab[r][c][k]
      BY <1>7 DEF Appended
    <2> QED
      BY <1>R, <2>1 DEF RunI, RefI
  <1>14. OwnI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[r],
                        tab'[r][c][BlockOf(i)] = Own
                 PROVE  pval'[r][c][BlockOf(i)][SlotOf(i)] = PosContent(ver, c, rec[r], i)
      BY <1>4 DEF OwnI
    <2> DEFINE k == BlockOf(i)
               j == SlotOf(i)
    <2>1. /\ k \in Indices /\ j \in Slots /\ (k - 1) * B + j = i /\ (k - 1) * B < i
          /\ k \in Nat /\ i \in Nat /\ i >= 1
      <3>1. MaxAhead \in Nat /\ i \in Nat /\ i >= 1 /\ i <= MaxLen + MaxAhead
        BY <1>1, MaxAheadProps
      <3> QED
        BY <3>1, BlockSlotProps DEF Indices
    <2>2. c \in Contexts /\ ~past(c, k)
      <3>1. c \in Contexts
        BY ONLY DEF Appended
      <3>2. n[r] \in Nat
        BY ONLY <1>1, Zenon
      <3>3. B \in Nat
        BY Assumptions DEF Sizes
      <3>4. (k - 1) * B < i /\ k \in Nat /\ i \in Nat
        BY ONLY <2>1, Zenon
      <3>5. (k - 1) * B \in Int /\ i <= n[r]
        BY ONLY <3>2, <3>3, <3>4
      <3>6. ~((k - 1) * B >= n[r])
        BY ONLY <3>2, <3>4, <3>5
      <3> QED
        BY ONLY <3>1, <3>6, Zenon DEF past
    <2>3. tab[r][c][k] = Own
      BY <1>T, <2>1, <2>2
    <2>4. pval'[r][c][k][j] = pval[r][c][k][j]
      <3>1. pval'[r][c][k] = [q \in Slots |-> IF (k - 1) * B + q > n[r] THEN Nothing ELSE pval[r][c][k][q]]
        BY <1>P, <2>1, <2>2
      <3> QED
        BY <1>1, <2>1, <3>1
    <2>5. pval[r][c][k][j] = PosContent(ver, c, DevRec(r), i)
      <3>1. i \in 1 .. DevN(r)
        BY <1>1, <1>5, <2>1
      <3> QED
        BY <1>R, <2>3, <3>1 DEF RunI, OwnI
    <2>6. PosContent(ver, c, rec[r], i) = PosContent(ver, c, DevRec(r), i)
      <3>1. After[c] \in Nat /\ After[c] <= 1
        BY <2>2, AfterProps
      <3>2. i + After[c] <= Len(rec[r])
        BY <1>1, <1>2, <2>1, <3>1
      <3> QED
        BY <1>1, <1>5, <2>1, <2>2, <3>2, PosContentExtend
    <2> QED
      BY <2>4, <2>5, <2>6
  <1>15. LiveI(r)'
    <2> SUFFICES ASSUME NEW c \in Overwritten
                 PROVE  lval[r][c] = StateAt(ver, c, rec[r], n[r])
      BY <1>4 DEF LiveI
    <2>1. Ran(r) = {}
      OBVIOUS
    <2>2. LastRan(r) = 0 /\ DevN(r) = n[r] /\ DevRec(r) = rec[r]
      BY <2>1 DEF LastRan, DevN, DevRec
    <2> QED
      BY <1>R, <2>2 DEF RunI, LiveI
  <1>16. RetI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n[r], Reads(r, c, i)
                 PROVE  tab'[r][c][BlockOf(i)] # None
      BY DEF RetI, Reads
    <2>1. tab[r][c][BlockOf(i)] # None
      BY <1>R DEF RunI, RetI
    <2>2. /\ BlockOf(i) \in Indices /\ (BlockOf(i) - 1) * B < i /\ BlockOf(i) \in Nat
      <3>1. MaxAhead \in Nat /\ i \in Nat /\ i >= 1 /\ i <= MaxLen + MaxAhead
        BY <1>1, MaxAheadProps
      <3> QED
        BY <3>1, BlockSlotProps DEF Indices
    <2>3. c \in Contexts /\ ~past(c, BlockOf(i))
      BY <1>1, <2>2 DEF Appended
    <2> QED
      BY <1>T, <2>1, <2>2, <2>3
  (* A lost step only clears cells, at an unchanged committed position and *)
  (* record.                                                                *)
  <1>17. FillI(r)'
    <2> SUFFICES ASSUME r \notin NoWrite,
                        NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] = Own
                 PROVE  \/ k * B > n[r]
                        \/ BlockKey(ver, c, Salt[r], rec[r], k) \in pubs \cup skipped
      BY DEF FillI
    <2>1. c \in Contexts /\ tab[r][c][k] = Own
      <3>1. c \in Contexts
        BY DEF Appended
      <3>2. Own # None
        BY CellProps
      <3> QED
        BY <1>T, <3>1, <3>2
    <2> QED
      BY <1>R, <2>1 DEF RunI, FillI
  <1>18. WinI(r)'
    <2> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] # None
                 PROVE  Window[c] = 0 \/ k * B > n[r] - Window[c]
      BY DEF WinI
    <2>1. c \in Contexts /\ tab[r][c][k] # None
      <3>1. c \in Contexts
        BY DEF Appended
      <3> QED
        BY <1>T, <3>1
    <2> QED
      BY <1>R, <2>1 DEF RunI, WinI
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18
       DEF RInv, RunI

THEOREM StepFault ==
  ASSUME IndInv, NEW g \in Groups, Fault(g)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1> DEFINE lost == {x \in Requests : steps[x] # <<>> /\ phase[x] = "running" /\ grp[x] = g}
             invalid == {x \in lost : Ran(x) # {} /\ Overwritten # {}}
             kept == lost \ invalid
             past(x, c, k) == x \in kept /\ c \in Appended /\ (k - 1) * B >= n[x]
             clear(x, c, k, j) == x \in kept /\ (k - 1) * B + j > n[x]
             tnew(x) == [c \in Contexts |-> [k \in Indices |->
                           IF past(x, c, k) THEN None ELSE tab[x][c][k]]]
             pnew(x) == [c \in Contexts |-> [k \in Indices |->
                           IF past(x, c, k) THEN Blank
                           ELSE [j \in Slots |-> IF clear(x, c, k, j) THEN Nothing
                                                  ELSE pval[x][c][k][j]]]]
  <1>a. {x \in lost : IF "FaultReleases" \in Hazards THEN TRUE
                      ELSE Ran(x) # {} /\ Overwritten # {} /\ "FaultKeep" \notin Hazards}
          = invalid
    OBVIOUS
  <1>1. /\ faults < MaxFaults /\ faults' = faults + 1
        /\ UNCHANGED <<rec, grp, shared, ver, publishing, replaces, moves, preempts,
                       forgets, ever, pubs, skipped>>
    BY DEF Fault
  <1>2. /\ tab' = [x \in Requests |-> IF x \in invalid THEN Empty ELSE tnew(x)]
        /\ pval' = [x \in Requests |-> IF x \in invalid THEN BlankTab ELSE pnew(x)]
    BY <1>a DEF Fault
  <1>3. /\ live' = [x \in Requests |-> IF x \in invalid THEN NoLive ELSE live[x]]
        /\ lval' = [x \in Requests |-> IF x \in invalid THEN NoVal ELSE lval[x]]
        /\ phase' = [x \in Requests |-> IF x \in invalid THEN "waiting" ELSE phase[x]]
        /\ n' = [x \in Requests |-> IF x \in invalid THEN 0 ELSE n[x]]
        /\ steps' = [x \in Requests |-> IF x \in lost THEN <<>> ELSE steps[x]]
    BY <1>a DEF Fault
  <1>4. \A x \in Requests :
          /\ x \in lost <=> (steps[x] # <<>> /\ phase[x] = "running" /\ grp[x] = g)
          /\ x \in invalid <=> (x \in lost /\ Ran(x) # {} /\ Overwritten # {})
          /\ x \in kept <=> (x \in lost /\ x \notin invalid)
    OBVIOUS
  <1>5. \A x \in Requests, c \in Contexts, k \in Indices :
          /\ tnew(x)[c][k] = IF past(x, c, k) THEN None ELSE tab[x][c][k]
          /\ pnew(x)[c][k] =
                IF past(x, c, k) THEN Blank
                ELSE [j \in Slots |-> IF clear(x, c, k, j) THEN Nothing ELSE pval[x][c][k][j]]
    OBVIOUS
  <1>6. \A x \in Requests, c \in Contexts, k \in Indices :
          /\ past(x, c, k) <=> (x \in kept /\ c \in Appended /\ (k - 1) * B >= n[x])
          /\ \A j \in Slots : clear(x, c, k, j) <=> (x \in kept /\ (k - 1) * B + j > n[x])
    OBVIOUS
  <1>7. \A x \in Requests :
          /\ tnew(x) \in [Contexts -> [Indices -> Cell]]
          /\ pnew(x) \in [Contexts -> [Indices -> [Slots -> Val]]]
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ tnew(x) \in [Contexts -> [Indices -> Cell]]
                        /\ pnew(x) \in [Contexts -> [Indices -> [Slots -> Val]]]
      OBVIOUS
    <2>1. /\ tab[x] \in [Contexts -> [Indices -> Cell]]
          /\ pval[x] \in [Contexts -> [Indices -> [Slots -> Val]]]
      BY <1>0, ReqTypes
    <2> HIDE DEF past, clear
    <2>2. tnew(x) \in [Contexts -> [Indices -> Cell]]
      BY <2>1, CellProps
    <2>3. pnew(x) \in [Contexts -> [Indices -> [Slots -> Val]]]
      <3>1. \A c \in Contexts, k \in Indices, j \in Slots : pval[x][c][k][j] \in Val
        BY <2>1
      <3>2. \A c \in Contexts, k \in Indices :
              [j \in Slots |-> IF clear(x, c, k, j) THEN Nothing ELSE pval[x][c][k][j]]
                \in [Slots -> Val]
        BY <3>1, ValProps
      <3>3. \A c \in Contexts, k \in Indices :
              (IF past(x, c, k) THEN Blank
               ELSE [j \in Slots |-> IF clear(x, c, k, j) THEN Nothing ELSE pval[x][c][k][j]])
                \in [Slots -> Val]
        BY <3>2, ValProps
      <3> QED
        BY <3>3
    <2> QED
      BY <2>2, <2>3
  <1> HIDE DEF lost, invalid, kept, past, clear, tnew, pnew
  <1>8. TypeInv'
    <2>1. /\ tab' \in [Requests -> [Contexts -> [Indices -> Cell]]]
          /\ pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
      BY <1>2, <1>7, EmptyProps, ValProps
    <2>2. /\ live' \in [Requests -> [Contexts -> BOOLEAN]]
          /\ lval' \in [Requests -> [Contexts -> Val]]
      <3>1. live \in [Requests -> [Contexts -> BOOLEAN]] /\ lval \in [Requests -> [Contexts -> Val]]
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>3, <3>1, EmptyProps, ValProps
    <2>3. phase' \in [Requests -> {"waiting", "running", "done", "free"}]
      <3>1. phase \in [Requests -> {"waiting", "running", "done", "free"}]
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>3, <3>1
    <2>4. n' \in [Requests -> 0 .. MaxLen]
      <3>1. n \in [Requests -> 0 .. MaxLen] /\ MaxLen \in Nat
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>3, <3>1
    <2>5. /\ steps' \in [Requests -> Seq(StepRec)]
          /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      <3>1. <<>> \in Seq(StepRec) /\ Len(<<>>) = 0 /\ MaxInFlight \in Nat
        BY EmptySeq
      <3>2. steps \in [Requests -> Seq(StepRec)] /\ \A x \in Requests : Len(steps[x]) <= MaxInFlight
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>3, <3>1, <3>2
    <2>6. \A x \in Requests : phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
      <3>1. \A x \in Requests : phase[x] \in {"waiting", "running"} => Len(rec[x]) <= MaxLen
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>1, <1>3, <1>4, <3>1
    <2>7. faults' \in 0 .. MaxFaults
      <3>1. faults \in 0 .. MaxFaults
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF TypeInv
  <1>9. CatalogInv'
    BY <1>0, <1>1 DEF CatalogInv, Keyed, Published
  <1>10. \A x \in Requests : RInv(x)'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RInv(x)'
      OBVIOUS
    <2>1. CASE x \in invalid
      <3>1. /\ phase'[x] = "waiting" /\ n'[x] = 0 /\ steps'[x] = <<>>
            /\ tab'[x] = Empty /\ live'[x] = NoLive /\ pval'[x] = BlankTab /\ lval'[x] = NoVal
        BY <1>2, <1>3, <1>4, <2>1
      <3> QED
        BY <3>1, ReleasedRInv
    <2>2. CASE x \in kept
      <3>1. /\ phase[x] = "running" /\ steps[x] # <<>>
            /\ (Ran(x) = {} \/ Overwritten = {})
            /\ phase'[x] = "running" /\ n'[x] = n[x] /\ steps'[x] = <<>> /\ rec'[x] = rec[x]
            /\ grp'[x] = grp[x] /\ live'[x] = live[x] /\ lval'[x] = lval[x]
        BY <1>1, <1>3, <1>4, <2>2
      <3>2. FaultTabOK(x)
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices
                     PROVE  tab'[x][c][k] = IF c \in Appended /\ (k - 1) * B >= n[x]
                                            THEN None ELSE tab[x][c][k]
          BY DEF FaultTabOK
        <4>1. tab'[x] = tnew(x)
          BY <1>2, <1>4, <2>2
        <4> QED
          BY <1>5, <1>6, <2>2, <4>1
      <3>3. FaultPvalOK(x)
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices
                     PROVE  pval'[x][c][k] =
                              IF c \in Appended /\ (k - 1) * B >= n[x] THEN Blank
                              ELSE [j \in Slots |-> IF (k - 1) * B + j > n[x] THEN Nothing
                                                     ELSE pval[x][c][k][j]]
          BY DEF FaultPvalOK
        <4>1. pval'[x] = pnew(x)
          BY <1>2, <1>4, <2>2
        <4> QED
          BY <1>5, <1>6, <2>2, <4>1
      <3> QED
        BY <1>1, <3>1, <3>2, <3>3, FaultKept
    <2>3. CASE x \notin lost
      <3>1. /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
            /\ live'[x] = live[x] /\ lval'[x] = lval[x] /\ steps'[x] = steps[x]
            /\ x \notin invalid /\ x \notin kept
        BY <1>1, <1>3, <1>4, <2>3
      <3>2. /\ tab[x] \in [Contexts -> [Indices -> Cell]]
            /\ pval[x] \in [Contexts -> [Indices -> [Slots -> Val]]]
        BY <1>0, ReqTypes
      <3>3. tab'[x] = tab[x]
        <4>1. tab'[x] = tnew(x)
          BY <1>2, <3>1
        <4>2. \A c \in Contexts, k \in Indices : tnew(x)[c][k] = tab[x][c][k]
          BY <1>5, <1>6, <3>1
        <4>3. tnew(x) \in [Contexts -> [Indices -> Cell]]
          BY <1>7
        <4>4. \A c \in Contexts : tnew(x)[c] = tab[x][c]
          BY <3>2, <4>2, <4>3
        <4> QED
          BY <3>2, <4>1, <4>3, <4>4
      <3>4. pval'[x] = pval[x]
        <4>1. pval'[x] = pnew(x)
          BY <1>2, <3>1
        <4>2. \A c \in Contexts, k \in Indices : pnew(x)[c][k] = pval[x][c][k]
          <5> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices
                       PROVE  pnew(x)[c][k] = pval[x][c][k]
            OBVIOUS
          <5>1. pnew(x)[c][k] = [j \in Slots |-> pval[x][c][k][j]]
            BY <1>5, <1>6, <3>1
          <5>2. pval[x][c][k] \in [Slots -> Val]
            BY <3>2
          <5> QED
            BY <5>1, <5>2
        <4>3. pnew(x) \in [Contexts -> [Indices -> [Slots -> Val]]]
          BY <1>7
        <4>4. \A c \in Contexts : pnew(x)[c] = pval[x][c]
          BY <3>2, <4>2, <4>3
        <4> QED
          BY <3>2, <4>1, <4>3, <4>4
      <3>5. RInv(x)
        BY IndInvRInv
      <3>6. \A c \in Contexts, k \in Indices :
              IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
        BY <1>1, <3>5 DEF RInv, IsoI, Found, Lookup, Known
      <3> QED
        BY <1>1, <3>1, <3>3, <3>4, <3>5, <3>6, RInvFrame
    <2> QED
      BY <1>4, <2>1, <2>2, <2>3
  <1> QED
    BY <1>8, <1>9, <1>10, RInvIndInvPrime

-----------------------------------------------------------------------------
(* The host tier: Store, Load, Demote and TierLearned change the catalogue *)
(* and the tier alone; Load and Store read the tier's TierKeyed (C16).     *)

(* A block the tier holds under a key holds what the key names.            *)
LEMMA TierValKeyed ==
  ASSUME TierKeyed, NEW key, InTier(key)
  PROVE  TierVal(key) = KeyContent(key)
         /\ (key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever)
  <1>1. PICK t \in tier : t[1] = key
    BY DEF InTier
  <1>2. (CHOOSE u \in tier : u[1] = key) \in tier /\ (CHOOSE u \in tier : u[1] = key)[1] = key
    BY <1>1
  <1> QED
    BY <1>2 DEF TierVal, TierKeyed

(* A shared block a group knows is keyed and, of a prefix or snapshot,      *)
(* published.                                                              *)
LEMMA FoundKeyed ==
  ASSUME CatalogInv, NEW g, NEW key, Found(g, key)
  PROVE  ValOf(g, key) = KeyContent(key)
         /\ (key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever)
  <1>1. ValOf(g, key) = KeyContent(key)
    BY ValOfKeyed DEF CatalogInv
  <1>2. PICK s \in shared : s[1] = g /\ s[2] = key
    BY DEF Found, Lookup
  <1> QED
    BY <1>1, <1>2 DEF CatalogInv, Published

(* A step that changes neither a request's variables, nor the catalogue,   *)
(* the version, the counters or the histories keeps IndInv.                *)
LEMMA CatalogKept ==
  ASSUME IndInv,
         UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, shared, ver, publishing,
                     replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
  PROVE  IndInv'
  <1>1. TypeInv' /\ CatalogInv'
    BY DEF IndInv, TypeInv, CatalogInv, Keyed, Published
  <1>2. \A x \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
    <2> SUFFICES ASSUME NEW x \in Requests, NEW c \in Contexts, NEW k \in Indices,
                        IsRef(tab[x][c][k])
                 PROVE  Known(shared', grp[x], KeyOf(tab[x][c][k]))
      OBVIOUS
    <2>1. RInv(x)
      BY IndInvRInv
    <2> QED
      BY <2>1 DEF RInv, IsoI, Found, Lookup, Known
  <1>3. \A x \in Requests : RInv(x)'
    BY <1>2, AllFrame
  <1> QED
    BY <1>1, <1>3, RInvIndInvPrime

(* Store: the pool's copy of a shared block to the tier completed.         *)
THEOREM StepStore ==
  ASSUME IndInv, TierKeyed, NEW g, NEW key, Store(g, key)
  PROVE  IndInv' /\ TierKeyed'
  <1>1. /\ Found(g, key)
        /\ tier' = tier \cup {<<key, ValOf(g, key)>>}
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, shared, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF Store
  <1>2. IndInv'
    BY <1>1, CatalogKept
  <1>3. ValOf(g, key) = KeyContent(key) /\ (key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever)
    BY <1>1, FoundKeyed DEF IndInv
  <1>4. TierKeyed'
    BY <1>1, <1>3 DEF TierKeyed
  <1> QED
    BY <1>2, <1>4

(* Load: a block of the tier is loaded into a group and stated there.      *)
THEOREM StepLoad ==
  ASSUME IndInv, TierKeyed, NEW g, NEW key, Load(g, key)
  PROVE  IndInv' /\ TierKeyed'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>1. /\ InTier(key)
        /\ shared' = shared \cup {<<g, key, TierVal(key)>>}
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>
    BY DEF Load
  <1>T. TierVal(key) = KeyContent(key) /\ (key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever)
    BY <1>1, TierValKeyed
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv
  <1>3. CatalogInv'
    <2>1. Keyed'
      BY <1>0, <1>1, <1>T DEF CatalogInv, Keyed
    <2>2. Published'
      BY <1>0, <1>1, <1>T DEF CatalogInv, Published
    <2>3. \A k2 \in pubs' : k2[3] \in {"prefix", "snapshot", "tail"} => k2[4] \in ever'
      BY <1>0, <1>1 DEF CatalogInv
    <2> QED
      BY <2>1, <2>2, <2>3 DEF CatalogInv
  <1>4. \A x \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
    <2> SUFFICES ASSUME NEW x \in Requests, NEW c \in Contexts, NEW k \in Indices,
                        IsRef(tab[x][c][k])
                 PROVE  Known(shared', grp[x], KeyOf(tab[x][c][k]))
      OBVIOUS
    <2>1. RInv(x)
      BY IndInvRInv
    <2>2. Found(grp[x], KeyOf(tab[x][c][k]))
      BY <2>1 DEF RInv, IsoI
    <2> QED
      BY <1>1, <2>2 DEF Found, Lookup, Known
  <1>5. \A x \in Requests : RInv(x)'
    BY <1>1, <1>4, AllFrame
  <1>6. TierKeyed'
    BY <1>1 DEF TierKeyed
  <1> QED
    BY <1>2, <1>3, <1>5, <1>6, RInvIndInvPrime

(* Demote: a shared block no request of its group holds leaves the group,  *)
(* its copy kept in the tier.                                              *)
THEOREM StepDemote ==
  ASSUME IndInv, TierKeyed, NEW g, NEW key, Demote(g, key)
  PROVE  IndInv' /\ TierKeyed'
  <1>0. TypeInv /\ CatalogInv
    BY DEF IndInv
  <1>1. /\ Found(g, key) /\ HoldersOf(g, key) = {}
        /\ shared' = shared \ Lookup(g, key)
        /\ tier' = IF InTier(key) THEN tier ELSE tier \cup {<<key, ValOf(g, key)>>}
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF Demote
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv
  <1>3. CatalogInv'
    <2>1. shared' \subseteq shared
      BY <1>1
    <2> QED
      BY <1>0, <1>1, <2>1 DEF CatalogInv, Keyed, Published
  <1>4. \A x \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
    <2> SUFFICES ASSUME NEW x \in Requests, NEW c \in Contexts, NEW k \in Indices,
                        IsRef(tab[x][c][k])
                 PROVE  Known(shared', grp[x], KeyOf(tab[x][c][k]))
      OBVIOUS
    <2> DEFINE y == tab[x][c][k]
               kx == KeyOf(y)
    <2>1. Found(grp[x], kx)
      <3>1. RInv(x)
        BY IndInvRInv
      <3> QED
        BY <3>1 DEF RInv, IsoI
    <2>2. PICK s \in shared : s[1] = grp[x] /\ s[2] = kx
      BY <2>1 DEF Found, Lookup
    <2>3. ~(grp[x] = g /\ kx = key)
      <3> SUFFICES ASSUME grp[x] = g, kx = key PROVE FALSE
        OBVIOUS
      <3>1. y \in Cell
        BY <1>0, ReqTypes
      <3>2. y = Ref(key)
        BY <3>1, RefOfCell
      <3>3. Holds(x, key)
        BY <3>2 DEF Holds
      <3>4. x \in HoldersOf(g, key)
        BY <3>3 DEF HoldersOf
      <3> QED
        BY <1>1, <3>4
    <2>4. s \notin Lookup(g, key)
      BY <2>2, <2>3 DEF Lookup
    <2> QED
      BY <1>1, <2>2, <2>4 DEF Known
  <1>5. \A x \in Requests : RInv(x)'
    BY <1>1, <1>4, AllFrame
  <1>6. TierKeyed'
    <2>1. ValOf(g, key) = KeyContent(key) /\ (key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever)
      BY <1>0, <1>1, FoundKeyed
    <2> QED
      BY <1>1, <2>1 DEF TierKeyed
  <1> QED
    BY <1>2, <1>3, <1>5, <1>6, RInvIndInvPrime

(* TierLearned: the pool states its tier holds a block under a key some   *)
(* request published; the tier gains the content the key names.           *)
THEOREM StepTierLearned ==
  ASSUME IndInv, TierKeyed, NEW key, TierLearned(key)
  PROVE  IndInv' /\ TierKeyed'
  <1>1. /\ key \in pubs
        /\ tier' = tier \cup {<<key, KeyContent(key)>>}
        /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, shared, ver, publishing,
                       replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>
    BY DEF TierLearned
  <1>2. IndInv'
    BY <1>1, CatalogKept
  <1>3. key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever
    BY <1>1 DEF IndInv, CatalogInv
  <1>4. TierKeyed'
    BY <1>1, <1>3 DEF TierKeyed
  <1> QED
    BY <1>2, <1>4

(* Under the design no hazard's admission runs.                            *)
LEMMA NoAdmitHit ==
  ASSUME NEW r, AdmitHit(r)
  PROVE  FALSE
  BY DEF AdmitHit, Design

(* `ImportStated` is a hazard's action alone.                              *)
LEMMA NoImportStated ==
  ASSUME NEW r, NEW d, ImportStated(r, d)
  PROVE  FALSE
  BY DEF ImportStated, Design

(* A step that keeps the tier and only grows the committed prefixes keeps  *)
(* TierKeyed.                                                              *)
LEMMA TierKept ==
  ASSUME TierKeyed, tier' = tier, ever \subseteq ever'
  PROVE  TierKeyed'
  BY DEF TierKeyed

=============================================================================
