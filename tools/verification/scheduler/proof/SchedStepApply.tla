--------------------------- MODULE SchedStepApply ---------------------------
(***************************************************************************)
(* Stages 1 and 2 of `Step`: `ApplyOutputs` (batch outputs) and            *)
(* `ApplyAnswers` (buffer pool completions, draining `cq` to `<<>>`),      *)
(* together with shared helpers `DropAllProp`, `JoinOrderProp`,            *)
(* `PrependKeysProp`, `ForgetDetachPres`, and `PreemptPres` (also reused   *)
(* by `AheadAll` in `SchedStepChoose`).                                    *)
(***************************************************************************)
EXTENDS SchedBase

-----------------------------------------------------------------------------
(* Intra-step stale invariant: identical to `StaleInvAt` except that while *)
(* `ApplyOutputs` / `ApplyAnswers` / `AheadAll` run before `Install`,      *)
(* keys of `H \cap Evictable(pp)` for a fresh `Alloc` in `ss.held` either  *)
(* remain in `ss.vOrd` or have a pending `committed` answer in `cqq` whose *)
(* owner already left `run`/`drop` (which will re-append them to `vOrd`).  *)

StaleMidAt(ss, pp, sqq, cqq, hh) ==
    LET pipe == sqq \o ss.held IN
    /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
    /\ LastVictims(pp.inst, pipe) = ss.vInst
    /\ \A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys)
    /\ \A i \in 2..Len(ss.held) : ss.held[i].t # "victims"
    /\ \A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys)
    /\ Elems(ss.vOrd) \subseteq ss.vC
    /\ \A k \in Keys : k \notin pp.cached => pp.pins[k] = {}
    /\ \A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k]
    /\ \A q \in Elems(pipe) :
          q.t = "pin" => \A j \in 0..(q.n - 1) :
             q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd)
    /\ \A c \in Elems(cqq) :
          c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
             c.q.r \in ss.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(ss.vOrd)
    /\ \A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k]
    /\ \A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]]
    /\ \A c \in Elems(cqq) :
          c.t = "committed" /\ ss.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k]
    /\ \A r \in Req : hh.fullAt[r] <= hh.env + 1
    /\ (\E r \in Req : hh.fullAt[r] > 0) => ss.stale
    /\ \A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0
    /\ \A c \in Elems(cqq) : c.t = "full" => ~FreshAt(ss, hh, c.q.r)
    /\ \A idx \in 1..Len(pipe) :
          pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
             LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
             /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
             /\ \A j \in 1..(idx - 1) :
                   pipe[j].t = "pin" =>
                      \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
             /\ (idx > Len(sqq) =>
                    /\ \A k \in Elems(H) \cap Evictable(pp) :
                          /\ ss.vPin[k] = {}
                          /\ (k \in Elems(ss.vOrd)
                              \/ \E j2 \in 1..Len(cqq) :
                                    /\ cqq[j2].t = "committed"
                                    /\ cqq[j2].q.k = k
                                    /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                    /\ \A j \in 1..Len(cqq), k \in pp.cached :
                          AnsDropsKey(cqq[j], k) =>
                             \E j2 \in (j + 1)..Len(cqq) :
                                /\ cqq[j2].t = "committed"
                                /\ cqq[j2].q.k = k
                                /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))

ObsMidAt(ss, hh) ==
    /\ (hh.ready /\ hh.answered => hh.formed)
    /\ (ss.sched = "custom" => \A r \in Req : ss.idle[r] <= Stall)
    /\ (hh.fulls > 0 => ss.stale)
    /\ ~hh.defect
    /\ ~hh.loop
    /\ ~hh.storeLoop

SchedMidInvAt(ss, pp, xx, sqq, cqq, hh) ==
    /\ SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh)
    /\ StampInvAt(ss, pp, xx, sqq)
    /\ ObsMidAt(ss, hh)
    /\ OutInvAt(ss, pp, sqq, cqq)
    /\ StoreInvAt(ss, pp, sqq, cqq, hh)
    /\ OwnerInvAt(ss, pp, xx, sqq, cqq)
    /\ StaleMidAt(ss, pp, sqq, cqq, hh)

LEMMA IndToMid ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh,
         SchedIndInvAt(ss, pp, xx, sqq, cqq, hh)
  PROVE  SchedMidInvAt(ss, pp, xx, sqq, cqq, hh)
  <1>0. ObsMidAt(ss, hh) BY DEF SchedIndInvAt, ObsInvAt, ObsMidAt
  <1>1. StaleInvAt(ss, pp, sqq, cqq, hh) BY DEF SchedIndInvAt
  <1>2. StaleMidAt(ss, pp, sqq, cqq, hh)
    <2> DEFINE pipe == sqq \o ss.held
    <2>1. /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
          /\ LastVictims(pp.inst, pipe) = ss.vInst
          /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
          /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
          /\ Elems(ss.vOrd) \subseteq ss.vC
          /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
          /\ (\A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k])
          /\ (\A q \in Elems(pipe) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd))
          /\ (\A c \in Elems(cqq) :
                c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                   c.q.r \in ss.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(ss.vOrd))
          /\ (\A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k])
          /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
          /\ (\A c \in Elems(cqq) : c.t = "committed" /\ ss.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
          /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
          /\ ((\E r \in Req : hh.fullAt[r] > 0) => ss.stale)
          /\ (\A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0)
          /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(ss, hh, c.q.r))
      BY ONLY <1>1, Zenon DEF StaleInvAt, pipe
    <2>2. \A idx \in 1..Len(pipe) :
            pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
               LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
               /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                  <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
               /\ \A j \in 1..(idx - 1) :
                     pipe[j].t = "pin" =>
                        \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
               /\ (idx > Len(sqq) =>
                      /\ \A k \in Elems(H) \cap Evictable(pp) :
                            /\ ss.vPin[k] = {}
                            /\ (k \in Elems(ss.vOrd)
                                \/ \E j2 \in 1..Len(cqq) :
                                      /\ cqq[j2].t = "committed"
                                      /\ cqq[j2].q.k = k
                                      /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                      /\ \A j \in 1..Len(cqq), k \in pp.cached :
                            AnsDropsKey(cqq[j], k) =>
                               \E j2 \in (j + 1)..Len(cqq) :
                                  /\ cqq[j2].t = "committed"
                                  /\ cqq[j2].q.k = k
                                  /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
      <3>0. \A idx \in 1..Len(pipe) :
              pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                 LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ \A j \in 1..(idx - 1) :
                       pipe[j].t = "pin" =>
                          \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sqq) =>
                        /\ H = ss.vOrd
                        /\ \A j \in 1..Len(cqq), k \in pp.cached :
                              AnsDropsKey(cqq[j], k) =>
                                 \E j2 \in (j + 1)..Len(cqq) :
                                    /\ cqq[j2].t = "committed"
                                    /\ cqq[j2].q.k = k
                                    /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
        BY ONLY <1>1, Zenon DEF StaleInvAt, pipe
      <3>1. \A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k]
        BY ONLY <2>1, Zenon
      <3> SUFFICES ASSUME NEW idx \in 1..Len(pipe), pipe[idx].t = "alloc",
                          FreshAt(ss, hh, pipe[idx].r)
                   PROVE  LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                          /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                             <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                          /\ \A j \in 1..(idx - 1) :
                                pipe[j].t = "pin" =>
                                   \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                          /\ (idx > Len(sqq) =>
                                 /\ \A k \in Elems(H) \cap Evictable(pp) :
                                       /\ ss.vPin[k] = {}
                                       /\ (k \in Elems(ss.vOrd)
                                           \/ \E j2 \in 1..Len(cqq) :
                                                 /\ cqq[j2].t = "committed"
                                                 /\ cqq[j2].q.k = k
                                                 /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                                 /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                       AnsDropsKey(cqq[j], k) =>
                                          \E j2 \in (j + 1)..Len(cqq) :
                                             /\ cqq[j2].t = "committed"
                                             /\ cqq[j2].q.k = k
                                             /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
        OBVIOUS
      <3> DEFINE H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))
      <3>2. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
            /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
            /\ (idx > Len(sqq) =>
                   /\ H = ss.vOrd
                   /\ \A j \in 1..Len(cqq), k \in pp.cached :
                         AnsDropsKey(cqq[j], k) =>
                            \E j2 \in (j + 1)..Len(cqq) :
                               /\ cqq[j2].t = "committed"
                               /\ cqq[j2].q.k = k
                               /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
        BY ONLY <3>0, idx \in 1..Len(pipe), pipe[idx].t = "alloc", FreshAt(ss, hh, pipe[idx].r)
      <3>3. idx > Len(sqq) => \A k \in Elems(H) \cap Evictable(pp) : ss.vPin[k] = {} /\ k \in Elems(ss.vOrd)
        <4> SUFFICES ASSUME idx > Len(sqq), NEW k \in Elems(H) \cap Evictable(pp)
                     PROVE  ss.vPin[k] = {} /\ k \in Elems(ss.vOrd) OBVIOUS
        <4>1. H = ss.vOrd BY ONLY <3>2, idx > Len(sqq)
        <4>2. k \in Elems(ss.vOrd) /\ pp.pins[k] = {} BY ONLY <4>1, k \in Elems(H) \cap Evictable(pp) DEF Evictable
        <4> QED BY ONLY <3>1, <4>2
      <3> QED BY ONLY <3>2, <3>3
    <2> QED BY ONLY <2>1, <2>2, Zenon DEF StaleMidAt, pipe
  <1> QED BY <1>0, <1>2 DEF SchedIndInvAt, SchedMidInvAt

-----------------------------------------------------------------------------
(* Sequence helpers: Drop, DropAll, JoinOrder, PrependKeys.                *)

LEMMA DropAllProp ==
  ASSUME NEW S, NEW q \in Seq(S), NEW set
  PROVE  /\ DropAll(q, set) \in Seq(S)
         /\ Elems(DropAll(q, set)) = Elems(q) \ set
         /\ (DistinctSeq(q) => DistinctSeq(DropAll(q, set)))
  <1> DEFINE T(y) == y \notin set
  <1>1. /\ FilterSeq(q, T) \in Seq(S)
        /\ Elems(FilterSeq(q, T)) = {xx \in Elems(q) : T(xx)}
        /\ (DistinctSeq(q) => DistinctSeq(FilterSeq(q, T)))
    <2>1. HIDE DEF T
    <2> QED BY ONLY q \in Seq(S), FilterSeqProp, Isa
  <1>2. {xx \in Elems(q) : T(xx)} = Elems(q) \ set BY DEF T
  <1> QED BY <1>1, <1>2 DEF DropAll, T

LEMMA DropProp ==
  ASSUME NEW S, NEW q \in Seq(S), NEW xx
  PROVE  /\ Drop(q, xx) \in Seq(S)
         /\ Elems(Drop(q, xx)) = Elems(q) \ {xx}
         /\ (DistinctSeq(q) => DistinctSeq(Drop(q, xx)))
  <1> DEFINE T(y) == y # xx
  <1>1. /\ FilterSeq(q, T) \in Seq(S)
        /\ Elems(FilterSeq(q, T)) = {z \in Elems(q) : T(z)}
        /\ (DistinctSeq(q) => DistinctSeq(FilterSeq(q, T)))
    <2>1. HIDE DEF T
    <2> QED BY ONLY q \in Seq(S), FilterSeqProp, Isa
  <1>2. {z \in Elems(q) : T(z)} = Elems(q) \ {xx} BY DEF T
  <1> QED BY <1>1, <1>2 DEF Drop, T

LEMMA JoinOrderProp ==
  ASSUME NEW q \in Seq(Keys), DistinctSeq(q), NEW r \in Req, NEW freed, freed \subseteq Keys
  PROVE  /\ JoinOrder(q, r, freed) \in Seq(Keys)
         /\ DistinctSeq(JoinOrder(q, r, freed))
         /\ Elems(q) \subseteq Elems(JoinOrder(q, r, freed))
         /\ Elems(JoinOrder(q, r, freed)) \subseteq Elems(q) \cup freed
  <1> DEFINE StepF(acc, i) ==
               IF KeyAt(r, i - 1) \in freed /\ KeyAt(r, i - 1) \notin Elems(acc)
               THEN Append(acc, KeyAt(r, i - 1))
               ELSE acc
             Q(k) == k <= Prompt[r] =>
               LET v == Fold(k, q, StepF) IN
               /\ v \in Seq(Keys)
               /\ DistinctSeq(v)
               /\ Elems(q) \subseteq Elems(v)
               /\ Elems(v) \subseteq Elems(q) \cup freed
  <1>1. Prompt[r] \in Nat BY ReqProp
  <1>2. Q(0)
    <2>1. Fold(0, q, StepF) = q BY ONLY FoldZero, Isa
    <2> QED BY ONLY <2>1, q \in Seq(Keys), DistinctSeq(q), Isa DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Prompt[r]
                 PROVE  LET v1 == Fold(k + 1, q, StepF) IN
                        /\ v1 \in Seq(Keys)
                        /\ DistinctSeq(v1)
                        /\ Elems(q) \subseteq Elems(v1)
                        /\ Elems(v1) \subseteq Elems(q) \cup freed
      BY Zenon DEF Q
    <2> DEFINE v == Fold(k, q, StepF)
               v1 == Fold(k + 1, q, StepF)
    <2>0. k <= Prompt[r] /\ k \in 0..(Prompt[r] - 1) BY ONLY <1>1, k \in Nat, k + 1 <= Prompt[r]
    <2>a. v1 = StepF(v, k + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY k \in Nat, FoldStep, Isa
    <2>1. v \in Seq(Keys) /\ DistinctSeq(v) /\ Elems(q) \subseteq Elems(v)
          /\ Elems(v) \subseteq Elems(q) \cup freed
      BY ONLY <2>0, Q(k), Isa DEF Q
    <2>2. KeyAt(r, k) \in Keys BY <2>0, KeyAtProp
    <2>b. HIDE DEF StepF, v, v1, Q
    <2>3. CASE KeyAt(r, k) \in freed /\ KeyAt(r, k) \notin Elems(v)
      <3>1. v1 = Append(v, KeyAt(r, k)) BY ONLY <2>a, <2>3 DEF StepF
      <3>2. Append(v, KeyAt(r, k)) \in Seq(Keys) /\ Len(v) \in Nat
            /\ Len(Append(v, KeyAt(r, k))) = Len(v) + 1
            /\ (\A j \in 1..Len(v) : Append(v, KeyAt(r, k))[j] = v[j])
            /\ Append(v, KeyAt(r, k))[Len(v) + 1] = KeyAt(r, k)
        BY <2>1, <2>2, LenProperties, AppendProperties
      <3>3. Elems(Append(v, KeyAt(r, k))) = Elems(v) \cup {KeyAt(r, k)}
        BY <2>1, <2>2, ElemsAppend
      <3>4. DistinctSeq(Append(v, KeyAt(r, k)))
        <4> SUFFICES ASSUME NEW a \in 1..Len(Append(v, KeyAt(r, k))),
                            NEW b \in 1..Len(Append(v, KeyAt(r, k))), a # b
                     PROVE  Append(v, KeyAt(r, k))[a] # Append(v, KeyAt(r, k))[b]
          BY DEF DistinctSeq
        <4>1. CASE a <= Len(v) /\ b <= Len(v) BY <4>1, <2>1, <3>2 DEF DistinctSeq
        <4>2. CASE a <= Len(v) /\ b = Len(v) + 1
          <5>1. v[a] \in Elems(v) BY <4>2, <3>2 DEF Elems
          <5> QED BY <4>2, <3>2, <2>3, <5>1
        <4>3. CASE b <= Len(v) /\ a = Len(v) + 1
          <5>1. v[b] \in Elems(v) BY <4>3, <3>2 DEF Elems
          <5> QED BY <4>3, <3>2, <2>3, <5>1
        <4> QED BY <4>1, <4>2, <4>3, <3>2
      <3> QED BY <2>1, <2>3, <3>1, <3>2, <3>3, <3>4 DEF v1
    <2>4. CASE ~(KeyAt(r, k) \in freed /\ KeyAt(r, k) \notin Elems(v))
      <3>1. v1 = v BY ONLY <2>a, <2>4 DEF StepF
      <3> QED BY <2>1, <3>1 DEF v1
    <2> QED BY <2>3, <2>4
  <1>4. HIDE DEF Q
  <1>5. \A k \in Nat : Q(k) BY ONLY <1>2, <1>3, NatInduction, Isa
  <1>6. Fold(Prompt[r], q, StepF) = JoinOrder(q, r, freed)
    <2>1. \A i \in 1..Prompt[r] : \A v :
             StepF(v, i) = IF KeyAt(r, i - 1) \in freed /\ KeyAt(r, i - 1) \notin Elems(v)
                           THEN Append(v, KeyAt(r, i - 1)) ELSE v
      BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt, Isa DEF JoinOrder
  <1>7. HIDE DEF StepF
  <1>8. Q(Prompt[r]) BY ONLY <1>1, <1>5
  <1> QED BY ONLY <1>1, <1>6, <1>8 DEF Q

LEMMA PrependKeysProp ==
  ASSUME NEW acc \in Seq(Keys), DistinctSeq(acc), NEW ks, ks \subseteq Keys, Elems(acc) \cap ks = {}
  PROVE  /\ PrependKeys(acc, ks) \in Seq(Keys)
         /\ DistinctSeq(PrependKeys(acc, ks))
         /\ Elems(PrependKeys(acc, ks)) = Elems(acc) \cup ks
  <1>1. IsFiniteSet(ks) /\ Cardinality(ks) \in Nat
    BY SchedAssumptions, FS_Subset, FS_CardinalityType DEF Sizes
  <1> DEFINE StepF(st, i) ==
               LET k == CHOOSE y \in st[2] : TRUE
               IN << <<k>> \o st[1], st[2] \ {k} >>
             Q(m) == m <= Cardinality(ks) =>
               LET st == Fold(m, <<acc, ks>>, StepF) IN
               /\ st[1] \in Seq(Keys)
               /\ DistinctSeq(st[1])
               /\ st[2] \subseteq ks
               /\ IsFiniteSet(st[2])
               /\ Cardinality(st[2]) = Cardinality(ks) - m
               /\ Elems(st[1]) \cap st[2] = {}
               /\ Elems(st[1]) \cup st[2] = Elems(acc) \cup ks
  <1>2. Q(0)
    <2>1. Fold(0, <<acc, ks>>, StepF) = <<acc, ks>> BY ONLY FoldZero, Isa
    <2> QED BY ONLY <1>1, <2>1, acc \in Seq(Keys), DistinctSeq(acc), Elems(acc) \cap ks = {}, Isa DEF Q
  <1>3. \A m \in Nat : Q(m) => Q(m + 1)
    <2> SUFFICES ASSUME NEW m \in Nat, Q(m), m + 1 <= Cardinality(ks)
                 PROVE  LET st1 == Fold(m + 1, <<acc, ks>>, StepF) IN
                        /\ st1[1] \in Seq(Keys)
                        /\ DistinctSeq(st1[1])
                        /\ st1[2] \subseteq ks
                        /\ IsFiniteSet(st1[2])
                        /\ Cardinality(st1[2]) = Cardinality(ks) - (m + 1)
                        /\ Elems(st1[1]) \cap st1[2] = {}
                        /\ Elems(st1[1]) \cup st1[2] = Elems(acc) \cup ks
      BY Zenon DEF Q
    <2> DEFINE st == Fold(m, <<acc, ks>>, StepF)
               st1 == Fold(m + 1, <<acc, ks>>, StepF)
    <2>0. m <= Cardinality(ks) BY ONLY <1>1, m \in Nat, m + 1 <= Cardinality(ks)
    <2>a. st1 = StepF(st, m + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY m \in Nat, FoldStep, Isa
    <2>1. /\ st[1] \in Seq(Keys) /\ DistinctSeq(st[1])
          /\ st[2] \subseteq ks /\ IsFiniteSet(st[2])
          /\ Cardinality(st[2]) = Cardinality(ks) - m
          /\ Elems(st[1]) \cap st[2] = {}
          /\ Elems(st[1]) \cup st[2] = Elems(acc) \cup ks
      BY ONLY <2>0, Q(m), Isa DEF Q
    <2>b. HIDE DEF StepF, st, st1, Q
    <2>2. st[2] # {}
      BY <1>1, <2>1, FS_EmptySet
    <2> DEFINE k == CHOOSE y \in st[2] : TRUE
    <2>3. k \in st[2] /\ k \in Keys /\ k \notin Elems(st[1])
      BY <2>1, <2>2
    <2>4. st1 = << <<k>> \o st[1], st[2] \ {k} >>
      BY ONLY <2>a DEF StepF, k
    <2>5. <<k>> \in Seq(Keys) /\ Len(<<k>>) = 1 /\ <<k>>[1] = k /\ Elems(<<k>>) = {k}
      BY ONLY <2>3 DEF Elems
    <2>6. <<k>> \o st[1] \in Seq(Keys) /\ Elems(<<k>> \o st[1]) = {k} \cup Elems(st[1])
      BY <2>1, <2>5, ConcatProperties, ElemsConcat
    <2>7. DistinctSeq(<<k>> \o st[1])
      <3>1. Len(st[1]) \in Nat /\ Len(<<k>> \o st[1]) = 1 + Len(st[1])
            /\ (<<k>> \o st[1])[1] = k
            /\ \A j \in 2..(1 + Len(st[1])) : (<<k>> \o st[1])[j] = st[1][j - 1]
        BY <2>1, <2>5, LenProperties, ConcatProperties
      <3> SUFFICES ASSUME NEW a \in 1..Len(<<k>> \o st[1]), NEW b \in 1..Len(<<k>> \o st[1]), a # b
                   PROVE  (<<k>> \o st[1])[a] # (<<k>> \o st[1])[b]
        BY DEF DistinctSeq
      <3>2. CASE a = 1 /\ b > 1
        <4>1. b - 1 \in 1..Len(st[1]) /\ st[1][b - 1] \in Elems(st[1]) BY <3>1, <3>2 DEF Elems
        <4> QED BY <2>3, <3>1, <3>2, <4>1
      <3>3. CASE b = 1 /\ a > 1
        <4>1. a - 1 \in 1..Len(st[1]) /\ st[1][a - 1] \in Elems(st[1]) BY <3>1, <3>3 DEF Elems
        <4> QED BY <2>3, <3>1, <3>3, <4>1
      <3>4. CASE a > 1 /\ b > 1
        <4>1. a - 1 \in 1..Len(st[1]) /\ b - 1 \in 1..Len(st[1]) /\ a - 1 # b - 1 BY <3>1, <3>4
        <4> QED BY <2>1, <3>1, <3>4, <4>1 DEF DistinctSeq
      <3> QED BY <3>1, <3>2, <3>3, <3>4
    <2>8. IsFiniteSet(st[2] \ {k}) /\ Cardinality(st[2] \ {k}) = Cardinality(ks) - (m + 1)
      BY <1>1, <2>1, <2>3, FS_RemoveElement
    <2> QED BY <2>1, <2>3, <2>4, <2>6, <2>7, <2>8 DEF st1
  <1>4. HIDE DEF Q
  <1>5. \A m \in Nat : Q(m) BY ONLY <1>2, <1>3, NatInduction, Isa
  <1>6. Fold(Cardinality(ks), <<acc, ks>>, StepF)[1] = PrependKeys(acc, ks)
    <2>1. \A i \in 1..Cardinality(ks) : \A st :
             StepF(st, i) = LET k == CHOOSE y \in st[2] : TRUE
                            IN << <<k>> \o st[1], st[2] \ {k} >>
      BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt, Isa DEF PrependKeys
  <1>7. HIDE DEF StepF
  <1>8. LET st == Fold(Cardinality(ks), <<acc, ks>>, StepF) IN
        st[1] \in Seq(Keys) /\ DistinctSeq(st[1]) /\ st[2] = {}
        /\ Elems(st[1]) \cup st[2] = Elems(acc) \cup ks
    <2>1. LET st == Fold(Cardinality(ks), <<acc, ks>>, StepF) IN
          /\ st[1] \in Seq(Keys) /\ DistinctSeq(st[1])
          /\ IsFiniteSet(st[2]) /\ Cardinality(st[2]) = 0
          /\ Elems(st[1]) \cup st[2] = Elems(acc) \cup ks
      BY ONLY <1>1, <1>5, Isa DEF Q
    <2> QED BY <2>1, FS_EmptySet
  <1> QED BY <1>6, <1>8

-----------------------------------------------------------------------------
(* Shared helper: `HandDetach([Forget(ss, r) EXCEPT !.st[r] = newSt], xx, r)` *)
(* preserves `SchedMidInvAt` when `r` is active (`adm`/`run`/`drop`), not  *)
(* in `xx.batch`, and (if `adm`) has no `Pin` in `pipe`.                   *)

LEMMA ForgetDetachPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh,
         NEW r \in Req, NEW newSt \in {"wait", "done"},
         SchedMidInvAt(ss, pp, xx, sqq, cqq, hh),
         ss.st[r] \in {"adm", "run", "drop"},
         r \notin xx.batch,
         ~\E q \in Elems(sqq \o ss.held) : q.t = "pin" /\ q.r = r,
         ~\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r
  PROVE  LET res == HandDetach([Forget(ss, r) EXCEPT !.st[r] = newSt], xx, r)
         IN  /\ SchedMidInvAt(res[1], pp, res[2], sqq, cqq, hh)
             /\ res[1].avail = ss.avail /\ res[1].seen = ss.seen /\ res[1].stale = ss.stale
             /\ res[1].wA = ss.wA /\ res[1].wE = ss.wE /\ res[1].wH = ss.wH
             /\ res[1].stores = ss.stores /\ res[1].refused = ss.refused
             /\ res[1].sched = ss.sched /\ res[1].held = ss.held /\ res[1].out = ss.out
             /\ res[1].vLive = ss.vLive /\ res[1].vInst = ss.vInst
             /\ Elems(ss.vOrd) \subseteq Elems(res[1].vOrd)
             /\ res[2].batch = xx.batch /\ res[2].finished = xx.finished
             /\ res[2].done = xx.done /\ res[2].launched = xx.launched
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE pipe == sqq \o ss.held
             mine == {k \in Keys : r \in ss.vPin[k]}
             freed == {k \in mine : ss.vPin[k] = {r} /\ k \in ss.vC}
             sU == Unpin(ss, r)
             sF0 == Forget(ss, r)
             sF == [sF0 EXCEPT !.st[r] = newSt]
             sD == [sF EXCEPT !.det[r] = TRUE]
             xD == [xx EXCEPT !.table[r] = {}]
             detQ == [Detach(r) EXCEPT !.min = xx.launched]
             res == HandDetach(sF, xx, r)
             s2 == res[1]
             x2 == res[2]
  <1>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh)
        /\ StampInvAt(ss, pp, xx, sqq)
        /\ ObsMidAt(ss, hh)
        /\ OutInvAt(ss, pp, sqq, cqq)
        /\ StoreInvAt(ss, pp, sqq, cqq, hh)
        /\ OwnerInvAt(ss, pp, xx, sqq, cqq)
        /\ StaleMidAt(ss, pp, sqq, cqq, hh)
    BY DEF SchedMidInvAt
  <1>a. s2 = sD /\ x2 = [xD EXCEPT !.stamping = Append(@, detQ)] /\ res = <<s2, x2>>
        /\ detQ \in DetachReqs /\ detQ \in StampedReqSet /\ detQ.t = "detach" /\ detQ.r = r
        /\ detQ.min = xx.launched /\ detQ.t # "release"
    BY ONLY <1>0, r \in Req, SchedAssumptions
       DEF Design, HandDetach, Hand, Detach, DetachReqs, StampedReqSet,
           SchedTypeInvAt, ExecType, ExecShape, s2, x2, res, sD, xD, detQ
  <1>eq_res. HandDetach([Forget(ss, r) EXCEPT !.st[r] = newSt], xx, r) = res
    BY ONLY DEF sF0, sF, res
  <1>f0. freed \subseteq Keys /\ (\A k \in freed : k \in ss.vC /\ ss.vPin[k] = {r})
    BY DEF mine, freed
  <1>us1. sU.st = ss.st /\ sU.comp = ss.comp /\ sU.asked = ss.asked /\ sU.exp = ss.exp
          /\ sU.hit = ss.hit /\ sU.shr = ss.shr /\ sU.know = ss.know /\ SchedPosShape(sU)
    BY ONLY <1>0 DEF sU, Unpin, SchedTypeInvAt, SchedPosType, SchedPosShape
  <1>us2. sU.infl = ss.infl /\ sU.short = ss.short /\ sU.pend = ss.pend
          /\ sU.adm = ss.adm /\ sU.det = ss.det /\ SchedRunShape(sU)
    BY ONLY <1>0 DEF sU, Unpin, SchedTypeInvAt, SchedRunType, SchedRunShape
  <1>us3. sU.vC = ss.vC /\ sU.vPin = [k \in Keys |-> ss.vPin[k] \ {r}]
          /\ sU.vOrd = JoinOrder(ss.vOrd, r, freed) /\ sU.vInst = ss.vInst /\ sU.vLive = ss.vLive
          /\ sU.vH = ss.vH /\ sU.refused = ss.refused /\ sU.stores = ss.stores /\ SchedCacheShape(sU)
    BY ONLY <1>0 DEF sU, Unpin, mine, freed, SchedTypeInvAt, SchedCacheType, SchedCacheShape
  <1>us4. sU.wA = ss.wA /\ sU.wE = ss.wE /\ sU.wH = ss.wH
          /\ sU.avail = ss.avail /\ sU.seen = ss.seen /\ sU.stale = ss.stale /\ SchedCapShape(sU)
    BY ONLY <1>0 DEF sU, Unpin, SchedTypeInvAt, SchedCapType, SchedCapShape
  <1>us5. sU.held = ss.held /\ sU.out = ss.out /\ sU.preempts = ss.preempts
          /\ sU.sched = ss.sched /\ sU.idle = ss.idle /\ SchedCtrlShape(sU)
    BY ONLY <1>0 DEF sU, Unpin, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1>sfeq. sF0 = ForgetFields(sU, r) BY ONLY DEF sF0, sU, Forget
  <1>h_su. HIDE DEF sU, mine, freed
  <1>fs1. sF0.st = ss.st /\ sF0.comp = [ss.comp EXCEPT ![r] = 0] /\ sF0.asked = [ss.asked EXCEPT ![r] = 0]
          /\ sF0.exp = [ss.exp EXCEPT ![r] = 0] /\ sF0.hit = [ss.hit EXCEPT ![r] = 0]
          /\ sF0.shr = [ss.shr EXCEPT ![r] = 0] /\ sF0.know = [ss.know EXCEPT ![r] = {}] /\ SchedPosShape(sF0)
    BY ONLY <1>sfeq, <1>us1 DEF ForgetFields, SchedPosShape
  <1>fs2. sF0.infl = [ss.infl EXCEPT ![r] = FALSE] /\ sF0.short = [ss.short EXCEPT ![r] = 0]
          /\ sF0.pend = [ss.pend EXCEPT ![r] = 0] /\ sF0.adm = Drop(ss.adm, r)
          /\ sF0.det = ss.det /\ SchedRunShape(sF0)
    BY ONLY <1>sfeq, <1>us2 DEF ForgetFields, SchedRunShape
  <1>fs3. sF0.vC = ss.vC /\ sF0.vPin = [k \in Keys |-> ss.vPin[k] \ {r}]
          /\ sF0.vOrd = JoinOrder(ss.vOrd, r, freed) /\ sF0.vInst = ss.vInst /\ sF0.vLive = ss.vLive
          /\ sF0.vH = ss.vH /\ sF0.refused = ss.refused /\ sF0.stores = ss.stores /\ SchedCacheShape(sF0)
    BY ONLY <1>sfeq, <1>us3 DEF ForgetFields, SchedCacheShape
  <1>fs4. sF0.wA = ss.wA /\ sF0.wE = ss.wE /\ sF0.wH = ss.wH
          /\ sF0.avail = ss.avail /\ sF0.seen = ss.seen /\ sF0.stale = ss.stale /\ SchedCapShape(sF0)
    BY ONLY <1>sfeq, <1>us4 DEF ForgetFields, SchedCapShape
  <1>fs5. sF0.held = ss.held /\ sF0.out = ss.out /\ sF0.preempts = ss.preempts
          /\ sF0.sched = ss.sched /\ sF0.idle = [ss.idle EXCEPT ![r] = 0] /\ SchedCtrlShape(sF0)
    BY ONLY <1>sfeq, <1>us5 DEF ForgetFields, SchedCtrlShape
  <1>h_sf0. HIDE DEF sF0
  <1>s1. s2.st = [ss.st EXCEPT ![r] = newSt]
         /\ s2.comp = [ss.comp EXCEPT ![r] = 0]
         /\ s2.asked = [ss.asked EXCEPT ![r] = 0]
         /\ s2.exp = [ss.exp EXCEPT ![r] = 0]
         /\ s2.hit = [ss.hit EXCEPT ![r] = 0]
         /\ s2.shr = [ss.shr EXCEPT ![r] = 0]
         /\ s2.know = [ss.know EXCEPT ![r] = {}] /\ SchedPosShape(s2)
    BY ONLY <1>a, <1>fs1 DEF SchedPosShape
  <1>s2. s2.infl = [ss.infl EXCEPT ![r] = FALSE]
         /\ s2.short = [ss.short EXCEPT ![r] = 0]
         /\ s2.pend = [ss.pend EXCEPT ![r] = 0]
         /\ s2.adm = Drop(ss.adm, r)
         /\ s2.det = [ss.det EXCEPT ![r] = TRUE] /\ SchedRunShape(s2)
    BY ONLY <1>a, <1>fs2 DEF SchedRunShape
  <1>s3. s2.vC = ss.vC
         /\ s2.vPin = [k \in Keys |-> ss.vPin[k] \ {r}]
         /\ s2.vOrd = JoinOrder(ss.vOrd, r, freed)
         /\ s2.vInst = ss.vInst /\ s2.vLive = ss.vLive /\ s2.vH = ss.vH
         /\ s2.refused = ss.refused /\ s2.stores = ss.stores /\ SchedCacheShape(s2)
    BY ONLY <1>a, <1>fs3 DEF SchedCacheShape
  <1>s4. s2.wA = ss.wA /\ s2.wE = ss.wE /\ s2.wH = ss.wH
         /\ s2.avail = ss.avail /\ s2.seen = ss.seen /\ s2.stale = ss.stale /\ SchedCapShape(s2)
    BY ONLY <1>a, <1>fs4 DEF SchedCapShape
  <1>s5. s2.held = ss.held /\ s2.out = ss.out /\ s2.preempts = ss.preempts
         /\ s2.sched = ss.sched /\ s2.idle = [ss.idle EXCEPT ![r] = 0] /\ SchedCtrlShape(s2)
    BY ONLY <1>a, <1>fs5 DEF SchedCtrlShape
  <1>x. x2.launched = xx.launched /\ x2.done = xx.done /\ x2.batch = xx.batch
        /\ x2.finished = xx.finished /\ x2.table = [xx.table EXCEPT ![r] = {}]
        /\ x2.stamping = Append(xx.stamping, detQ) /\ ExecShape(x2)
    BY ONLY <1>0, <1>a DEF SchedTypeInvAt, ExecType, ExecShape
  <1>h_s2. HIDE DEF sF, sD, xD, detQ, res, s2, x2
  <1>pt. /\ s2.st[r] = newSt /\ s2.comp[r] = 0 /\ s2.asked[r] = 0 /\ s2.exp[r] = 0
         /\ s2.hit[r] = 0 /\ s2.shr[r] = 0 /\ s2.know[r] = {} /\ ~s2.infl[r] /\ s2.pend[r] = 0 /\ s2.det[r] = TRUE
         /\ \A r2 \in Req : r2 # r =>
               /\ s2.st[r2] = ss.st[r2] /\ s2.comp[r2] = ss.comp[r2] /\ s2.asked[r2] = ss.asked[r2]
               /\ s2.exp[r2] = ss.exp[r2] /\ s2.hit[r2] = ss.hit[r2] /\ s2.shr[r2] = ss.shr[r2]
               /\ s2.know[r2] = ss.know[r2] /\ s2.infl[r2] = ss.infl[r2] /\ s2.pend[r2] = ss.pend[r2]
               /\ s2.det[r2] = ss.det[r2]
    BY ONLY <1>0, <1>s1, <1>s2, r \in Req DEF SchedTypeInvAt, SchedPosType, SchedRunType
  <1>b. /\ s2.vOrd \in Seq(Keys) /\ DistinctSeq(s2.vOrd)
        /\ Elems(ss.vOrd) \subseteq Elems(s2.vOrd)
        /\ Elems(s2.vOrd) \subseteq Elems(ss.vOrd) \cup freed
        /\ s2.vPin = [k \in Keys |-> ss.vPin[k] \ {r}]
        /\ \A k \in freed : s2.vPin[k] = {}
        /\ Drop(ss.adm, r) \in Seq(Req)
    <2>1. ss.vOrd \in Seq(Keys) /\ DistinctSeq(ss.vOrd) /\ ss.adm \in Seq(Req)
          /\ freed \subseteq Keys
      BY ONLY <1>0, <1>f0 DEF SchedTypeInvAt, SchedRunType, SchedCacheType
    <2>2. JoinOrder(ss.vOrd, r, freed) \in Seq(Keys) /\ DistinctSeq(JoinOrder(ss.vOrd, r, freed))
          /\ Elems(ss.vOrd) \subseteq Elems(JoinOrder(ss.vOrd, r, freed))
          /\ Elems(JoinOrder(ss.vOrd, r, freed)) \subseteq Elems(ss.vOrd) \cup freed
      BY ONLY <2>1, r \in Req, JoinOrderProp
    <2>3. Drop(ss.adm, r) \in Seq(Req) BY ONLY <2>1, DropProp
    <2> QED BY ONLY <1>s3, <1>f0, <2>1, <2>2, <2>3
  <1>c. /\ xx.stamping \in Seq(StampedReqSet) /\ x2.stamping \in Seq(StampedReqSet)
        /\ Len(xx.stamping) \in Nat /\ Len(x2.stamping) = Len(xx.stamping) + 1
        /\ (\A i \in 1..Len(xx.stamping) : x2.stamping[i] = xx.stamping[i])
        /\ x2.stamping[Len(xx.stamping) + 1] = detQ
        /\ Elems(x2.stamping) = Elems(xx.stamping) \cup {detQ}
    BY ONLY <1>0, <1>a, <1>x, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, ExecType
  <1>1. SchedTypeInvAt(s2, pp, x2, sqq, cqq, hh)
    <2>1. SchedPosType(s2) BY ONLY <1>0, <1>s1, r \in Req, newSt \in {"wait", "done"}, MaxTProp DEF SchedTypeInvAt, SchedPosType
    <2>2. SchedRunType(s2) BY ONLY <1>0, <1>s2, <1>b, r \in Req DEF SchedTypeInvAt, SchedRunType
    <2>3. SchedCacheType(s2) BY ONLY <1>0, <1>s3, <1>b DEF SchedTypeInvAt, SchedCacheType
    <2>4. SchedCapType(s2) BY ONLY <1>0, <1>s4 DEF SchedTypeInvAt, SchedCapType
    <2>5. SchedCtrlType(s2) BY ONLY <1>0, <1>s5, r \in Req, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCtrlType
    <2>6. ExecType(x2) BY ONLY <1>0, <1>x, <1>c, r \in Req DEF SchedTypeInvAt, ExecType
    <2>7. QueueType(s2, pp, x2, sqq, cqq) BY ONLY <1>0, <1>a, <1>s5, <1>c DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <1>0, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF SchedTypeInvAt
  <1>2. StampInvAt(s2, pp, x2, sqq) /\ ObsMidAt(s2, hh) /\ OutInvAt(s2, pp, sqq, cqq) /\ StoreInvAt(s2, pp, sqq, cqq, hh)
    <2>1. StampInvAt(s2, pp, x2, sqq)
      <3>1. xx.launched \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, ExecType
      <3> QED BY ONLY <1>0, <1>a, <1>s5, <1>x, <1>c, <3>1 DEF StampInvAt, Stamped
    <2>2a. ObsMidAt(s2, hh)
      BY ONLY <1>0, <1>s4, <1>s5, r \in Req, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCtrlType, ObsMidAt
    <2>2b. OutInvAt(s2, pp, sqq, cqq) /\ StoreInvAt(s2, pp, sqq, cqq, hh)
      BY ONLY <1>0, <1>s3, <1>s5 DEF OutInvAt, StoreInvAt
    <2> QED BY ONLY <2>1, <2>2a, <2>2b
  <1>6. OwnerInvAt(s2, pp, x2, sqq, cqq)
    <2>0. x2.table = s2.know /\ (\A r2 \in Req : s2.infl[r2] <=> r2 \in x2.batch) /\ s2.held = ss.held
      <3>0. xx.table = ss.know /\ (\A r2 \in Req : ss.infl[r2] <=> r2 \in xx.batch)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3>1. ss.know \in [Req -> SUBSET Pos] /\ xx.table \in [Req -> SUBSET Pos] /\ ss.infl \in [Req -> BOOLEAN]
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedRunType, ExecType
      <3>2. x2.table = s2.know BY ONLY <3>0, <3>1, <1>s1, <1>x, r \in Req
      <3>3. \A r2 \in Req : s2.infl[r2] <=> r2 \in x2.batch BY ONLY <3>0, <3>1, <1>s2, <1>x, r \in Req, r \notin xx.batch
      <3> QED BY ONLY <1>s5, <3>2, <3>3
    <2>2. \A r2 \in Req : r2 # r => End(s2, r2) = End(ss, r2) /\ ~HasReq(detQ, r2)
      <3>1. \A r2 \in Req : r2 # r => s2.know[r2] = ss.know[r2] BY ONLY <1>0, <1>s1, r \in Req DEF SchedTypeInvAt, SchedPosType
      <3> QED BY ONLY <3>1, <1>a, EndCong DEF HasReq
    <2>3. (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r)
          /\ (~\E c \in Elems(cqq) : c.q.t = "detach" /\ c.q.r = r)
      <3>1. (ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r))
            /\ (ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r))
        BY ONLY <1>0, r \in Req, Zenon DEF OwnerInvAt
      <3>2. CASE ss.st[r] = "adm"
        <4>1. (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
              /\ (~\E c \in Elems(cqq) : c.q.t \in {"detach", "commit"} /\ c.q.r = r)
          BY ONLY <3>1, <3>2, Zenon DEF ReqAdmInv
        <4> QED BY ONLY <4>1
      <3>3. CASE ss.st[r] \in {"run", "drop"}
        BY ONLY <3>1, <3>3, Zenon DEF ReqRunInv
      <3> QED BY ONLY <3>2, <3>3, ss.st[r] \in {"adm", "run", "drop"}
    <2>4. DetachLoc(pp, x2, pipe, cqq, r)
      <3>1. LET d == Len(x2.stamping) IN
            /\ d \in 1..Len(x2.stamping)
            /\ x2.stamping[d].t = "detach" /\ x2.stamping[d].r = r
            /\ ~\E j \in 1..Len(x2.stamping) : j # d /\ x2.stamping[j].t = "detach" /\ x2.stamping[j].r = r
            /\ ~\E j \in (d + 1)..Len(x2.stamping) : HasReq(x2.stamping[j], r)
            /\ ~\E q \in Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r
            /\ ~\E c \in Elems(cqq) : c.q.t = "detach" /\ c.q.r = r
        BY ONLY <1>a, <1>c, <2>3 DEF Elems
      <3> QED BY ONLY <3>1 DEF DetachLoc
    <2>5. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, x2, pipe, r2)
      <3>0. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, xx, pipe, r2)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>0, <1>a, <1>c DEF CommitUnique
    <2>6. \A r2 \in Req : s2.st[r2] \in {"wait", "done"} => ReqIdleInv(s2, pp, x2, pipe, cqq, r2)
      <3>0. \A r2 \in Req : ss.st[r2] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r2)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3>1. ReqIdleInv(s2, pp, x2, pipe, cqq, r)
        BY ONLY <1>pt, <2>4,
                (~\E q \in Elems(sqq \o ss.held) : q.t = "pin" /\ q.r = r),
                (~\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r) DEF ReqIdleInv, pipe
      <3>2. \A r2 \in Req : r2 # r /\ s2.st[r2] \in {"wait", "done"} => ReqIdleInv(s2, pp, x2, pipe, cqq, r2)
        <4> SUFFICES ASSUME NEW r2 \in Req, r2 # r, s2.st[r2] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s2, pp, x2, pipe, cqq, r2) OBVIOUS
        <4>1. ReqIdleInv(ss, pp, xx, pipe, cqq, r2) BY ONLY <3>0, <1>pt, r2 \in Req, r2 # r, s2.st[r2] \in {"wait", "done"}
        <4>2. CASE ~ss.det[r2]
          <5>0. (\A i \in Pos : pp.pos[r2][i] = None)
                /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r2))
                /\ (~\E c \in Elems(cqq) : HasReq(c.q, r2))
            BY ONLY <4>1, <4>2, Zenon DEF ReqIdleInv
          <5>1. ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r2)
            BY ONLY <5>0, <1>c, <2>2, r2 \in Req, r2 # r
          <5> QED BY ONLY <4>1, <4>2, <5>0, <5>1, <1>pt, r2 \in Req, r2 # r DEF ReqIdleInv
        <4>3. CASE ss.det[r2]
          <5>0. DetachLoc(pp, xx, pipe, cqq, r2)
                /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2)
                /\ (~\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r2)
            BY ONLY <4>1, <4>3, Zenon DEF ReqIdleInv
          <5>1. DetachLoc(pp, x2, pipe, cqq, r2)
            BY ONLY <5>0, <1>a, <1>c, <2>2, r2 \in Req, r2 # r DEF DetachLoc
          <5> QED BY ONLY <4>1, <4>3, <5>0, <5>1, <1>pt, r2 \in Req, r2 # r DEF ReqIdleInv
        <4> QED BY ONLY <4>2, <4>3
      <3> QED BY ONLY <3>1, <3>2
    <2>7. \A r2 \in Req : s2.st[r2] = "adm" => ReqAdmInv(s2, pp, x2, pipe, cqq, r2)
      <3>0. \A r2 \in Req : ss.st[r2] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r2)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> SUFFICES ASSUME NEW r2 \in Req, s2.st[r2] = "adm"
                   PROVE  ReqAdmInv(s2, pp, x2, pipe, cqq, r2) OBVIOUS
      <3>1. r2 # r /\ ss.st[r2] = "adm" BY ONLY <1>pt, r2 \in Req, s2.st[r2] = "adm", newSt \in {"wait", "done"}
      <3>2. ReqAdmInv(ss, pp, xx, pipe, cqq, r2) BY ONLY <3>0, <3>1, r2 \in Req
      <3>3. ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2
        <4>0. ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2
          BY ONLY <3>2, Zenon DEF ReqAdmInv
        <4> QED BY ONLY <4>0, <1>a, <1>c, <3>1
      <3>4. s2.det[r2] = ss.det[r2] /\ s2.comp[r2] = ss.comp[r2] /\ s2.shr[r2] = ss.shr[r2]
            /\ s2.infl[r2] = ss.infl[r2] /\ s2.exp[r2] = ss.exp[r2] /\ s2.hit[r2] = ss.hit[r2]
            /\ s2.asked[r2] = ss.asked[r2] /\ s2.pend[r2] = ss.pend[r2] /\ s2.know[r2] = ss.know[r2]
        BY ONLY <1>pt, <3>1, r2 \in Req
      <3> QED BY ONLY <3>2, <3>3, <3>4, Zenon DEF ReqAdmInv
    <2>8. \A r2 \in Req : s2.st[r2] \in {"run", "drop"} => ReqRunInv(s2, pp, x2, pipe, cqq, r2)
      <3>0. \A r2 \in Req : ss.st[r2] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r2)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> SUFFICES ASSUME NEW r2 \in Req, s2.st[r2] \in {"run", "drop"}
                   PROVE  ReqRunInv(s2, pp, x2, pipe, cqq, r2) OBVIOUS
      <3>1. r2 # r /\ ss.st[r2] \in {"run", "drop"} BY ONLY <1>pt, r2 \in Req, s2.st[r2] \in {"run", "drop"}, newSt \in {"wait", "done"}
      <3>2. ReqRunInv(ss, pp, xx, pipe, cqq, r2) BY ONLY <3>0, <3>1, r2 \in Req
      <3>3. (~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r2)
            /\ (\A q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < s2.shr[r2])
        <4>0. (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r2)
              /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
          BY ONLY <3>2, Zenon DEF ReqRunInv
        <4> QED BY ONLY <4>0, <1>a, <1>c, <1>pt, <3>1, r2 \in Req
      <3>4. s2.det[r2] = ss.det[r2] /\ s2.shr[r2] = ss.shr[r2] /\ s2.comp[r2] = ss.comp[r2]
            /\ s2.asked[r2] = ss.asked[r2] /\ s2.know[r2] = ss.know[r2] /\ End(s2, r2) = End(ss, r2)
        BY ONLY <1>pt, <2>2, <3>1, r2 \in Req
      <3> QED BY ONLY <3>2, <3>3, <3>4, Zenon DEF ReqRunInv
    <2>9. \A r2 \in x2.batch :
            s2.st[r2] \in {"run", "drop"} /\ s2.comp[r2] >= 1
            /\ (s2.comp[r2] - 1) \in s2.know[r2] /\ (s2.comp[r2] - 1) >= s2.shr[r2]
      <3>0. \A r2 \in xx.batch : ss.st[r2] \in {"run", "drop"} /\ ss.comp[r2] >= 1
                                 /\ (ss.comp[r2] - 1) \in ss.know[r2] /\ (ss.comp[r2] - 1) >= ss.shr[r2]
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3>1. xx.batch \subseteq Req BY ONLY <1>0 DEF SchedTypeInvAt, ExecType
      <3> QED BY ONLY <3>0, <3>1, <1>pt, <1>x, r \notin xx.batch
    <2> QED BY ONLY <1>0, <1>x, <2>0, <2>5, <2>6, <2>7, <2>8, <2>9, Zenon DEF OwnerInvAt
  <1>7. StaleMidAt(s2, pp, sqq, cqq, hh)
    <2>1. /\ Elems(s2.vOrd) \subseteq s2.vC
          /\ \A k \in Elems(s2.vOrd) : \A r2 \in s2.vPin[k] : r2 \in pp.pins[k]
      <3>0. /\ Elems(ss.vOrd) \subseteq ss.vC
            /\ \A k \in Elems(ss.vOrd) : \A r2 \in ss.vPin[k] : r2 \in pp.pins[k]
        BY ONLY <1>0, Zenon DEF StaleMidAt
      <3>1. Elems(ss.vOrd) \subseteq Keys BY ONLY <1>0, ElemsSubset DEF SchedTypeInvAt, SchedCacheType
      <3> QED BY ONLY <3>0, <3>1, <1>f0, <1>s3, <1>b
    <2>2. \A q \in Elems(sqq \o s2.held) :
            q.t = "pin" => \A j \in 0..(q.n - 1) :
               q.r \in s2.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s2.vOrd)
      <3> SUFFICES ASSUME NEW q \in Elems(sqq \o s2.held), q.t = "pin", NEW j \in 0..(q.n - 1)
                   PROVE  q.r \in s2.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s2.vOrd) OBVIOUS
      <3>0. q \in Elems(pipe) BY ONLY <1>s5, q \in Elems(sqq \o s2.held) DEF pipe
      <3>1. q.r # r BY ONLY <3>0, q.t = "pin", (~\E q0 \in Elems(sqq \o ss.held) : q0.t = "pin" /\ q0.r = r) DEF pipe
      <3>2. q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd)
        <4>0. \A q0 \in Elems(pipe) : q0.t = "pin" => \A m \in 0..(q0.n - 1) :
                 q0.r \in ss.vPin[KeyAt(q0.r, m)] /\ KeyAt(q0.r, m) \notin Elems(ss.vOrd)
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4> QED BY ONLY <4>0, <3>0, q.t = "pin", j \in 0..(q.n - 1)
      <3>3. KeyAt(q.r, j) \in Keys
        <4>0. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>1. q \in PinReqs /\ q.r \in Req /\ q.n \in Nat BY ONLY <4>0, <3>0, q.t = "pin", ElemsSubset, AllReqsTag DEF PinReqs
        <4>2. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>3. q.n <= Prompt[q.r] - 1 BY ONLY <4>1, <4>2, <3>0, q.t = "pin" DEF PipeAllocValid, Elems
        <4>4. j \in 0..(Prompt[q.r] - 1) BY ONLY <4>1, <4>3, j \in 0..(q.n - 1), ReqProp
        <4> QED BY ONLY <4>1, <4>4, KeyAtProp
      <3>4. KeyAt(q.r, j) \notin freed BY ONLY <1>f0, <3>1, <3>2
      <3> QED BY ONLY <1>s3, <1>b, <3>1, <3>2, <3>3, <3>4
    <2>2b. \A c \in Elems(cqq) :
             c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                c.q.r \in s2.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s2.vOrd)
      <3> SUFFICES ASSUME NEW c \in Elems(cqq), c.t = "pinned", NEW j \in 0..(c.q.n - 1)
                   PROVE  c.q.r \in s2.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s2.vOrd) OBVIOUS
      <3>1. c.q.r # r BY ONLY c \in Elems(cqq), c.t = "pinned", (~\E c0 \in Elems(cqq) : c0.t = "pinned" /\ c0.q.r = r)
      <3>2. c.q.r \in ss.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(ss.vOrd)
        <4>0. \A c0 \in Elems(cqq) : c0.t = "pinned" => \A m \in 0..(c0.q.n - 1) :
                 c0.q.r \in ss.vPin[KeyAt(c0.q.r, m)] /\ KeyAt(c0.q.r, m) \notin Elems(ss.vOrd)
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4> QED BY ONLY <4>0, c \in Elems(cqq), c.t = "pinned", j \in 0..(c.q.n - 1)
      <3>3. KeyAt(c.q.r, j) \in Keys
        <4>0. cqq \in Seq(AllAns) BY ONLY <1>0 DEF SchedTypeInvAt, QueueType
        <4>1a. c \in [t : {"pinned"}, q : PinReqs, m : Nat] BY ONLY <4>0, c \in Elems(cqq), c.t = "pinned", ElemsSubset, AllAnsTag
        <4>1b. c.q \in PinReqs BY ONLY <4>1a
        <4>1. c.q \in PinReqs /\ c.q.r \in Req /\ c.q.n \in Nat BY ONLY <4>1b DEF PinReqs
        <4>2. ss.st[c.q.r] = "adm"
          <5>1. ss.st[c.q.r] \in {"wait", "adm", "run", "drop", "done"} BY ONLY <1>0, <4>1 DEF SchedTypeInvAt, SchedPosType
          <5>2. ss.st[c.q.r] \notin {"wait", "done"}
            <6>0. ss.st[c.q.r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, c.q.r) BY ONLY <1>0, <4>1, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <4>1, c \in Elems(cqq), c.t = "pinned" DEF ReqIdleInv, HasReq, PinReqs
          <5>3. ss.st[c.q.r] \notin {"run", "drop"}
            <6>0. ss.st[c.q.r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, c.q.r) BY ONLY <1>0, <4>1, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <4>1, c \in Elems(cqq), c.t = "pinned" DEF ReqRunInv
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4>3. c.q.n <= Prompt[c.q.r] - 1
          <5>0. ReqAdmInv(ss, pp, xx, pipe, cqq, c.q.r) BY ONLY <1>0, <4>1, <4>2, Zenon DEF OwnerInvAt
          <5>1. ss.exp[c.q.r] <= Prompt[c.q.r] - 1
                /\ \A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = c.q.r => cqq[i].q.n = ss.exp[c.q.r]
            BY ONLY <5>0, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <5>1, c \in Elems(cqq), c.t = "pinned" DEF Elems
        <4>4. j \in 0..(Prompt[c.q.r] - 1) BY ONLY <4>1, <4>3, j \in 0..(c.q.n - 1), ReqProp
        <4> QED BY ONLY <4>1, <4>4, KeyAtProp
      <3>4. KeyAt(c.q.r, j) \notin freed BY ONLY <1>f0, <3>1, <3>2
      <3> QED BY ONLY <1>s3, <1>b, <3>1, <3>2, <3>3, <3>4
    <2>3. /\ (\A r2 \in Req : FreshAt(s2, hh, r2) => FreshAt(ss, hh, r2))
          /\ (\A r2 \in Req : ss.st[r2] \in {"wait", "done"} => s2.st[r2] \in {"wait", "done"})
          /\ (\A r2 \in Req : s2.st[r2] \in {"run", "drop"} => r2 # r /\ ss.st[r2] = s2.st[r2])
          /\ (\A r2 \in Req : s2.st[r2] = "adm" => r2 # r /\ ss.st[r2] = "adm" /\ s2.exp[r2] = ss.exp[r2] /\ s2.know[r2] = ss.know[r2])
      BY ONLY <1>pt, newSt \in {"wait", "done"} DEF FreshAt
    <2>4. /\ LastDoneVictims(s2.vLive, cqq) = pp.inst
          /\ LastVictims(pp.inst, sqq \o s2.held) = s2.vInst
          /\ (\A q \in Elems(sqq \o s2.held) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A i \in 2..Len(s2.held) : s2.held[i].t # "victims")
          /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
          /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
          /\ (\A r2 \in Req : s2.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s2.vPin[k])
          /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
          /\ (\A c \in Elems(cqq) : c.t = "committed" /\ s2.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
          /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
          /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s2.stale)
          /\ (\A r2 \in Req : s2.st[r2] = "adm" /\ s2.exp[r2] \in s2.know[r2] => hh.fullAt[r2] = 0)
          /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s2, hh, c.q.r))
      <3>0. /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
            /\ LastVictims(pp.inst, sqq \o ss.held) = ss.vInst
            /\ (\A q \in Elems(sqq \o ss.held) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
            /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            /\ (\A r2 \in Req : ss.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin ss.vPin[k])
            /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
            /\ (\A c \in Elems(cqq) : c.t = "committed" /\ ss.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
            /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
            /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale)
            /\ (\A r2 \in Req : ss.st[r2] = "adm" /\ ss.exp[r2] \in ss.know[r2] => hh.fullAt[r2] = 0)
            /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(ss, hh, c.q.r))
        BY ONLY <1>0, Zenon DEF StaleMidAt
      <3>1. \A c \in Elems(cqq) : (c.t = "committed" \/ c.t = "full") => c.q.r \in Req
        <4>0. cqq \in Seq(AllAns) BY ONLY <1>0 DEF SchedTypeInvAt, QueueType
        <4>1. \A c \in Elems(cqq) : c \in AllAns BY ONLY <4>0, ElemsSubset
        <4> QED BY ONLY <4>1, AllAnsTag DEF CommitReqs, AllocReqs
      <3>2a. \A r2 \in Req : s2.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s2.vPin[k]
        <4>0. \A r2 \in Req : ss.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin ss.vPin[k] BY ONLY <3>0, Zenon
        <4> QED BY ONLY <4>0, <1>pt, <1>s3
      <3>2b. \A c \in Elems(cqq) : c.t = "committed" /\ s2.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k]
        <4>0. \A c \in Elems(cqq) : c.t = "committed" /\ ss.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k] BY ONLY <3>0, Zenon
        <4> QED BY ONLY <4>0, <3>1, <2>3
      <3>2c. \A r2 \in Req : s2.st[r2] = "adm" /\ s2.exp[r2] \in s2.know[r2] => hh.fullAt[r2] = 0
        <4>0. \A r2 \in Req : ss.st[r2] = "adm" /\ ss.exp[r2] \in ss.know[r2] => hh.fullAt[r2] = 0 BY ONLY <3>0, Zenon
        <4> QED BY ONLY <4>0, <2>3
      <3>2d. \A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s2, hh, c.q.r)
        <4>0. \A c \in Elems(cqq) : c.t = "full" => ~FreshAt(ss, hh, c.q.r) BY ONLY <3>0, Zenon
        <4> QED BY ONLY <4>0, <3>1, <2>3
      <3>3. s2.vLive = ss.vLive /\ s2.vInst = ss.vInst /\ s2.held = ss.held /\ s2.stale = ss.stale
        BY ONLY <1>s3, <1>s4, <1>s5, Zenon
      <3> QED BY ONLY <3>0, <3>2a, <3>2b, <3>2c, <3>2d, <3>3, Zenon
    <2>5. \A idx \in 1..Len(sqq \o s2.held) :
            (sqq \o s2.held)[idx].t = "alloc" /\ FreshAt(s2, hh, (sqq \o s2.held)[idx].r) =>
               LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
               /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                  <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
               /\ \A j \in 1..(idx - 1) :
                     (sqq \o s2.held)[j].t = "pin" =>
                        \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
               /\ (idx > Len(sqq) =>
                      /\ \A k \in Elems(H) \cap Evictable(pp) :
                            /\ s2.vPin[k] = {}
                            /\ (k \in Elems(s2.vOrd)
                                \/ \E j2 \in 1..Len(cqq) :
                                      /\ cqq[j2].t = "committed"
                                      /\ cqq[j2].q.k = k
                                      /\ s2.st[cqq[j2].q.r] \in {"wait", "done"})
                      /\ \A j \in 1..Len(cqq), k \in pp.cached :
                            AnsDropsKey(cqq[j], k) =>
                               \E j2 \in (j + 1)..Len(cqq) :
                                  /\ cqq[j2].t = "committed"
                                  /\ cqq[j2].q.k = k
                                  /\ (k \in Evictable(pp) => s2.st[cqq[j2].q.r] \in {"wait", "done"}))
      <3>0. \A idx \in 1..Len(pipe) :
              pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                 LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ \A j \in 1..(idx - 1) :
                       pipe[j].t = "pin" =>
                          \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sqq) =>
                        /\ \A k \in Elems(H) \cap Evictable(pp) :
                              /\ ss.vPin[k] = {}
                              /\ (k \in Elems(ss.vOrd)
                                  \/ \E j2 \in 1..Len(cqq) :
                                        /\ cqq[j2].t = "committed"
                                        /\ cqq[j2].q.k = k
                                        /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                        /\ \A j \in 1..Len(cqq), k \in pp.cached :
                              AnsDropsKey(cqq[j], k) =>
                                 \E j2 \in (j + 1)..Len(cqq) :
                                    /\ cqq[j2].t = "committed"
                                    /\ cqq[j2].q.k = k
                                    /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
        BY ONLY <1>0, Zenon DEF StaleMidAt
      <3>1. \A idx \in 1..Len(pipe) : pipe[idx].t = "alloc" => pipe[idx].r \in Req
        <4>0. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>1. \A idx \in 1..Len(pipe) : pipe[idx] \in AllReqs BY ONLY <4>0, ElementOfSeq
        <4> QED BY ONLY <4>1, AllReqsTag DEF AllocReqs
      <3>2. \A j2 \in 1..Len(cqq) : cqq[j2].t = "committed" => cqq[j2].q.r \in Req
        <4>0. cqq \in Seq(AllAns) BY ONLY <1>0 DEF SchedTypeInvAt, QueueType
        <4>1. \A j2 \in 1..Len(cqq) : cqq[j2] \in AllAns BY ONLY <4>0, ElementOfSeq
        <4> QED BY ONLY <4>1, AllAnsTag DEF CommitReqs
      <3>3. Evictable(pp) \subseteq Keys BY ONLY <1>0 DEF SchedTypeInvAt, PoolType, Evictable
      <3> SUFFICES ASSUME NEW idx \in 1..Len(sqq \o s2.held),
                          (sqq \o s2.held)[idx].t = "alloc",
                          FreshAt(s2, hh, (sqq \o s2.held)[idx].r)
                   PROVE  LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
                          /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                             <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                          /\ \A j \in 1..(idx - 1) :
                                (sqq \o s2.held)[j].t = "pin" =>
                                   \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
                          /\ (idx > Len(sqq) =>
                                 /\ \A k \in Elems(H) \cap Evictable(pp) :
                                       /\ s2.vPin[k] = {}
                                       /\ (k \in Elems(s2.vOrd)
                                           \/ \E j2 \in 1..Len(cqq) :
                                                 /\ cqq[j2].t = "committed"
                                                 /\ cqq[j2].q.k = k
                                                 /\ s2.st[cqq[j2].q.r] \in {"wait", "done"})
                                 /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                       AnsDropsKey(cqq[j], k) =>
                                          \E j2 \in (j + 1)..Len(cqq) :
                                             /\ cqq[j2].t = "committed"
                                             /\ cqq[j2].q.k = k
                                             /\ (k \in Evictable(pp) => s2.st[cqq[j2].q.r] \in {"wait", "done"}))
        OBVIOUS
      <3> DEFINE H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))
      <3>4. idx \in 1..Len(pipe) /\ pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r)
            /\ sqq \o s2.held = pipe
        BY ONLY <1>s5, <3>1, <2>3, idx \in 1..Len(sqq \o s2.held),
                (sqq \o s2.held)[idx].t = "alloc", FreshAt(s2, hh, (sqq \o s2.held)[idx].r) DEF pipe
      <3>5. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
            /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
            /\ (idx > Len(sqq) =>
                   /\ \A k \in Elems(H) \cap Evictable(pp) :
                         /\ ss.vPin[k] = {}
                         /\ (k \in Elems(ss.vOrd)
                             \/ \E j2 \in 1..Len(cqq) :
                                   /\ cqq[j2].t = "committed"
                                   /\ cqq[j2].q.k = k
                                   /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                   /\ \A j \in 1..Len(cqq), k \in pp.cached :
                         AnsDropsKey(cqq[j], k) =>
                            \E j2 \in (j + 1)..Len(cqq) :
                               /\ cqq[j2].t = "committed"
                               /\ cqq[j2].q.k = k
                               /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
        BY ONLY <3>0, <3>4
      <3> QED BY ONLY <3>2, <3>3, <3>4, <3>5, <1>s3, <1>b, <2>3
    <2> QED BY ONLY <2>1, <2>2, <2>2b, <2>4, <2>5, Zenon DEF StaleMidAt
  <1>m. SchedMidInvAt(s2, pp, x2, sqq, cqq, hh)
    BY ONLY <1>1, <1>2, <1>6, <1>7, Zenon DEF SchedMidInvAt
  <1> QED BY ONLY <1>eq_res, <1>a, <1>m, <1>s3, <1>s4, <1>s5, <1>x, <1>b

-----------------------------------------------------------------------------
(* Shared helper: `Preempt(ss, xx, r)` preserves `SchedMidInvAt`.          *)

LEMMA StoreInvCong ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW sqq, NEW cqq, NEW h1, NEW h2,
         StoreInvAt(s1, pp, sqq, cqq, h1),
         s2.stores = s1.stores, s2.refused = s1.refused,
         s2.held = s1.held, h2.storeAt = h1.storeAt
  PROVE  StoreInvAt(s2, pp, sqq, cqq, h2)
  BY ONLY StoreInvAt(s1, pp, sqq, cqq, h1), s2.stores = s1.stores,
          s2.refused = s1.refused, s2.held = s1.held, h2.storeAt = h1.storeAt DEF StoreInvAt

LEMMA ReqIdleCong ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW x1, NEW x2, NEW pipe, NEW cqq, NEW r,
         ReqIdleInv(s1, pp, x1, pipe, cqq, r),
         s2.comp[r] = s1.comp[r], s2.asked[r] = s1.asked[r], s2.exp[r] = s1.exp[r],
         s2.hit[r] = s1.hit[r], s2.shr[r] = s1.shr[r], s2.know[r] = s1.know[r],
         s2.infl[r] = s1.infl[r], s2.pend[r] = s1.pend[r], s2.det[r] = s1.det[r],
         x2.stamping = x1.stamping
  PROVE  ReqIdleInv(s2, pp, x2, pipe, cqq, r)
  <1>1. DetachLoc(pp, x1, pipe, cqq, r) => DetachLoc(pp, x2, pipe, cqq, r)
    BY ONLY x2.stamping = x1.stamping DEF DetachLoc
  <1> QED BY ONLY ReqIdleInv(s1, pp, x1, pipe, cqq, r), <1>1,
                  s2.comp[r] = s1.comp[r], s2.asked[r] = s1.asked[r], s2.exp[r] = s1.exp[r],
                  s2.hit[r] = s1.hit[r], s2.shr[r] = s1.shr[r], s2.know[r] = s1.know[r],
                  s2.infl[r] = s1.infl[r], s2.pend[r] = s1.pend[r], s2.det[r] = s1.det[r],
                  x2.stamping = x1.stamping DEF ReqIdleInv

LEMMA ReqAdmCong ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW x1, NEW x2, NEW pipe, NEW cqq, NEW r,
         ReqAdmInv(s1, pp, x1, pipe, cqq, r),
         s2.det[r] = s1.det[r], s2.comp[r] = s1.comp[r], s2.shr[r] = s1.shr[r],
         s2.infl[r] = s1.infl[r], s2.exp[r] = s1.exp[r], s2.hit[r] = s1.hit[r],
         s2.asked[r] = s1.asked[r], s2.know[r] = s1.know[r], s2.pend[r] = s1.pend[r],
         x2.stamping = x1.stamping
           \/ ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer :
                 q.t \in {"detach", "commit"} /\ q.r = r
  PROVE  ReqAdmInv(s2, pp, x2, pipe, cqq, r)
  <1>1. /\ ~s2.det[r] /\ s2.comp[r] = 0 /\ s2.shr[r] = 0 /\ ~s2.infl[r]
        /\ s2.exp[r] <= Prompt[r] - 1 /\ s2.hit[r] <= s2.exp[r]
        /\ s2.asked[r] >= s2.exp[r] + 1 /\ s2.asked[r] <= Total[r]
        /\ s2.pend[r] = CountAllocPinReq(pipe, r) + CountAllocPinAns(cqq, r)
        /\ ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer :
              q.t \in {"detach", "commit"} /\ q.r = r
        /\ ~\E c \in Elems(cqq) : c.q.t \in {"detach", "commit"} /\ c.q.r = r
        /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s2.exp[r])
        /\ (\A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r =>
              cqq[i].q.n = s2.exp[r] /\ cqq[i].m <= cqq[i].q.n)
        /\ ~\E i, j \in 1..Len(cqq) : i # j /\ cqq[i].t = "pinned" /\ cqq[j].t = "pinned"
                                       /\ cqq[i].q.r = r /\ cqq[j].q.r = r
        /\ ~(\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
           \/ ~(\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r)
        /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
              /\ ~\E c \in Elems(cqq) : c.t \in {"allocated", "full"} /\ c.q.r = r
              /\ \A i, j \in 1..Len(pipe) :
                    pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
        /\ (\A i, j \in 1..Len(cqq) :
              cqq[i].t = "pinned" /\ cqq[i].q.r = r /\ cqq[j].t \in {"allocated", "full"} /\ cqq[j].q.r = r => i < j)
    <2>0. /\ ~s1.det[r] /\ s1.comp[r] = 0 /\ s1.shr[r] = 0 /\ ~s1.infl[r]
          /\ s1.exp[r] <= Prompt[r] - 1 /\ s1.hit[r] <= s1.exp[r]
          /\ s1.asked[r] >= s1.exp[r] + 1 /\ s1.asked[r] <= Total[r]
          /\ s1.pend[r] = CountAllocPinReq(pipe, r) + CountAllocPinAns(cqq, r)
          /\ ~\E q \in Elems(x1.stamping) \cup Elems(pipe) \cup pp.defer :
                q.t \in {"detach", "commit"} /\ q.r = r
          /\ ~\E c \in Elems(cqq) : c.q.t \in {"detach", "commit"} /\ c.q.r = r
          /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s1.exp[r])
          /\ (\A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r =>
                cqq[i].q.n = s1.exp[r] /\ cqq[i].m <= cqq[i].q.n)
          /\ ~\E i, j \in 1..Len(cqq) : i # j /\ cqq[i].t = "pinned" /\ cqq[j].t = "pinned"
                                         /\ cqq[i].q.r = r /\ cqq[j].q.r = r
          /\ ~(\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
             \/ ~(\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r)
          /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                /\ ~\E c \in Elems(cqq) : c.t \in {"allocated", "full"} /\ c.q.r = r
                /\ \A i, j \in 1..Len(pipe) :
                      pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
          /\ (\A i, j \in 1..Len(cqq) :
                cqq[i].t = "pinned" /\ cqq[i].q.r = r /\ cqq[j].t \in {"allocated", "full"} /\ cqq[j].q.r = r => i < j)
      BY ONLY ReqAdmInv(s1, pp, x1, pipe, cqq, r), Zenon DEF ReqAdmInv
    <2> QED BY ONLY <2>0, s2.det[r] = s1.det[r], s2.comp[r] = s1.comp[r], s2.shr[r] = s1.shr[r],
                    s2.infl[r] = s1.infl[r], s2.exp[r] = s1.exp[r], s2.hit[r] = s1.hit[r],
                    s2.asked[r] = s1.asked[r], s2.pend[r] = s1.pend[r],
                    x2.stamping = x1.stamping
                      \/ ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer :
                            q.t \in {"detach", "commit"} /\ q.r = r
  <1>2. /\ s2.know[r] \subseteq 0..(s2.asked[r] - 1)
        /\ AllocPipePos(pipe, r) \subseteq 0..(s2.asked[r] - 1)
        /\ PinPipePos(pipe, r) \subseteq 0..(s2.asked[r] - 1)
        /\ AllocAnsPos(cqq, r) \subseteq 0..(s2.asked[r] - 1)
        /\ PinAnsFullPos(cqq, r) \subseteq 0..(s2.asked[r] - 1)
        /\ FullAnsPos(cqq, r) \subseteq 0..(s2.asked[r] - 1)
        /\ s2.know[r] \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                            \cup AllocAnsPos(cqq, r) \cup PinAnsFullPos(cqq, r)) = {}
        /\ AllocAnsPos(cqq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                    \cup PinAnsFullPos(cqq, r)) = {}
        /\ PinAnsFullPos(cqq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)) = {}
        /\ (\A i, j \in 1..Len(cqq) :
              i # j /\ cqq[i].t = "allocated" /\ cqq[j].t = "allocated"
              /\ cqq[i].q.r = r /\ cqq[j].q.r = r =>
                 Positions(cqq[i].q.at, cqq[i].q.n) \cap Positions(cqq[j].q.at, cqq[j].q.n) = {})
        /\ (\A i \in 0..(s2.hit[r] - 1) : i \in s2.know[r])
        /\ (((\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
             \/ (\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r)) => s2.hit[r] = 0)
        /\ ((~\E c \in Elems(cqq) : c.t = "full" /\ c.q.r = r) =>
              \A i \in s2.exp[r]..(s2.asked[r] - 1) :
                 i \in s2.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(cqq, r))
        /\ (\A i \in s2.hit[r]..(s2.exp[r] - 1) : i \notin s2.know[r])
        /\ (s2.hit[r]..(s2.exp[r] - 1)) \cap (AllocPipePos(pipe, r) \cup AllocAnsPos(cqq, r)) = {}
        /\ (\A i \in Pos :
              CASE i \in s2.know[r] ->
                     IF i < s2.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                [] i \in AllocAnsPos(cqq, r) -> pp.pos[r][i] = Priv
                [] i \in PinAnsPos(cqq, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                [] OTHER -> pp.pos[r][i] = None)
    <2>0. /\ s1.know[r] \subseteq 0..(s1.asked[r] - 1)
          /\ AllocPipePos(pipe, r) \subseteq 0..(s1.asked[r] - 1)
          /\ PinPipePos(pipe, r) \subseteq 0..(s1.asked[r] - 1)
          /\ AllocAnsPos(cqq, r) \subseteq 0..(s1.asked[r] - 1)
          /\ PinAnsFullPos(cqq, r) \subseteq 0..(s1.asked[r] - 1)
          /\ FullAnsPos(cqq, r) \subseteq 0..(s1.asked[r] - 1)
          /\ s1.know[r] \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                              \cup AllocAnsPos(cqq, r) \cup PinAnsFullPos(cqq, r)) = {}
          /\ AllocAnsPos(cqq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                      \cup PinAnsFullPos(cqq, r)) = {}
          /\ PinAnsFullPos(cqq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)) = {}
          /\ (\A i, j \in 1..Len(cqq) :
                i # j /\ cqq[i].t = "allocated" /\ cqq[j].t = "allocated"
                /\ cqq[i].q.r = r /\ cqq[j].q.r = r =>
                   Positions(cqq[i].q.at, cqq[i].q.n) \cap Positions(cqq[j].q.at, cqq[j].q.n) = {})
          /\ (\A i \in 0..(s1.hit[r] - 1) : i \in s1.know[r])
          /\ (((\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
               \/ (\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r)) => s1.hit[r] = 0)
          /\ ((~\E c \in Elems(cqq) : c.t = "full" /\ c.q.r = r) =>
                \A i \in s1.exp[r]..(s1.asked[r] - 1) :
                   i \in s1.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(cqq, r))
          /\ (\A i \in s1.hit[r]..(s1.exp[r] - 1) : i \notin s1.know[r])
          /\ (s1.hit[r]..(s1.exp[r] - 1)) \cap (AllocPipePos(pipe, r) \cup AllocAnsPos(cqq, r)) = {}
          /\ (\A i \in Pos :
                CASE i \in s1.know[r] ->
                       IF i < s1.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                  [] i \in AllocAnsPos(cqq, r) -> pp.pos[r][i] = Priv
                  [] i \in PinAnsPos(cqq, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                  [] OTHER -> pp.pos[r][i] = None)
      BY ONLY ReqAdmInv(s1, pp, x1, pipe, cqq, r), Zenon DEF ReqAdmInv
    <2> QED BY ONLY <2>0, s2.exp[r] = s1.exp[r], s2.hit[r] = s1.hit[r],
                    s2.asked[r] = s1.asked[r], s2.know[r] = s1.know[r]
  <1> QED BY ONLY <1>1, <1>2, Zenon DEF ReqAdmInv

LEMMA ReqRunCong ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW x1, NEW x2, NEW pipe, NEW cqq, NEW r,
         ReqRunInv(s1, pp, x1, pipe, cqq, r),
         s2.det[r] = s1.det[r], s2.shr[r] = s1.shr[r], s2.comp[r] = s1.comp[r],
         s2.asked[r] = s1.asked[r], s2.know[r] = s1.know[r],
         End(s2, r) = End(s1, r),
         x2.stamping = x1.stamping
  PROVE  ReqRunInv(s2, pp, x2, pipe, cqq, r)
  BY ONLY ReqRunInv(s1, pp, x1, pipe, cqq, r),
          s2.det[r] = s1.det[r], s2.shr[r] = s1.shr[r], s2.comp[r] = s1.comp[r],
          s2.asked[r] = s1.asked[r], s2.know[r] = s1.know[r],
          End(s2, r) = End(s1, r), x2.stamping = x1.stamping DEF ReqRunInv

LEMMA StaleMidCong ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW sqq, NEW cqq, NEW h1, NEW h2,
         StaleMidAt(s1, pp, sqq, cqq, h1),
         s2.vLive = s1.vLive, s2.vInst = s1.vInst, s2.vOrd = s1.vOrd,
         s2.vC = s1.vC, s2.vPin = s1.vPin, s2.st = s1.st, s2.exp = s1.exp,
         s2.know = s1.know, s1.stale => s2.stale, s2.held = s1.held,
         h2.env = h1.env, h2.fullAt = h1.fullAt
  PROVE  StaleMidAt(s2, pp, sqq, cqq, h2)
  <1>0. \A r : FreshAt(s2, h2, r) <=> FreshAt(s1, h1, r)
    BY ONLY s2.st = s1.st, s2.exp = s1.exp, s2.know = s1.know, h2.env = h1.env, h2.fullAt = h1.fullAt DEF FreshAt
  <1>1. /\ LastDoneVictims(s2.vLive, cqq) = pp.inst
        /\ LastVictims(pp.inst, sqq \o s2.held) = s2.vInst
        /\ (\A q \in Elems(sqq \o s2.held) : q.t = "victims" => DistinctSeq(q.keys))
        /\ (\A i \in 2..Len(s2.held) : s2.held[i].t # "victims")
        /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
        /\ Elems(s2.vOrd) \subseteq s2.vC
        /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
        /\ (\A k \in Elems(s2.vOrd) : \A r \in s2.vPin[k] : r \in pp.pins[k])
        /\ (\A q \in Elems(sqq \o s2.held) :
              q.t = "pin" => \A j \in 0..(q.n - 1) :
                 q.r \in s2.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s2.vOrd))
        /\ (\A c \in Elems(cqq) :
              c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                 c.q.r \in s2.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s2.vOrd))
    <2>0. /\ LastDoneVictims(s1.vLive, cqq) = pp.inst
          /\ LastVictims(pp.inst, sqq \o s1.held) = s1.vInst
          /\ (\A q \in Elems(sqq \o s1.held) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
          /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
          /\ Elems(s1.vOrd) \subseteq s1.vC
          /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
          /\ (\A k \in Elems(s1.vOrd) : \A r \in s1.vPin[k] : r \in pp.pins[k])
          /\ (\A q \in Elems(sqq \o s1.held) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
          /\ (\A c \in Elems(cqq) :
                c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                   c.q.r \in s1.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s1.vOrd))
      BY ONLY StaleMidAt(s1, pp, sqq, cqq, h1), Zenon DEF StaleMidAt
    <2> QED BY ONLY <2>0, s2.vLive = s1.vLive, s2.vInst = s1.vInst, s2.vOrd = s1.vOrd,
                    s2.vC = s1.vC, s2.vPin = s1.vPin, s2.held = s1.held
  <1>2. /\ (\A r \in Req : s2.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s2.vPin[k])
        /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
        /\ (\A c \in Elems(cqq) : c.t = "committed" /\ s2.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
        /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
        /\ ((\E r \in Req : h2.fullAt[r] > 0) => s2.stale)
        /\ (\A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => h2.fullAt[r] = 0)
        /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s2, h2, c.q.r))
    <2>0. /\ (\A r \in Req : s1.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s1.vPin[k])
          /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
          /\ (\A c \in Elems(cqq) : c.t = "committed" /\ s1.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
          /\ (\A r \in Req : h1.fullAt[r] <= h1.env + 1)
          /\ ((\E r \in Req : h1.fullAt[r] > 0) => s1.stale)
          /\ (\A r \in Req : s1.st[r] = "adm" /\ s1.exp[r] \in s1.know[r] => h1.fullAt[r] = 0)
          /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s1, h1, c.q.r))
      BY ONLY StaleMidAt(s1, pp, sqq, cqq, h1), Zenon DEF StaleMidAt
    <2> QED BY ONLY <2>0, <1>0, s2.vPin = s1.vPin, s2.st = s1.st, s2.exp = s1.exp,
                    s2.know = s1.know, s1.stale => s2.stale, h2.env = h1.env, h2.fullAt = h1.fullAt
  <1>3. \A idx \in 1..Len(sqq \o s2.held) :
          (sqq \o s2.held)[idx].t = "alloc" /\ FreshAt(s2, h2, (sqq \o s2.held)[idx].r) =>
             LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
             /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
             /\ \A j \in 1..(idx - 1) :
                   (sqq \o s2.held)[j].t = "pin" =>
                      \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
             /\ (idx > Len(sqq) =>
                    /\ \A k \in Elems(H) \cap Evictable(pp) :
                          /\ s2.vPin[k] = {}
                          /\ (k \in Elems(s2.vOrd)
                              \/ \E j2 \in 1..Len(cqq) :
                                    /\ cqq[j2].t = "committed"
                                    /\ cqq[j2].q.k = k
                                    /\ s2.st[cqq[j2].q.r] \in {"wait", "done"})
                    /\ \A j \in 1..Len(cqq), k \in pp.cached :
                          AnsDropsKey(cqq[j], k) =>
                             \E j2 \in (j + 1)..Len(cqq) :
                                /\ cqq[j2].t = "committed"
                                /\ cqq[j2].q.k = k
                                /\ (k \in Evictable(pp) => s2.st[cqq[j2].q.r] \in {"wait", "done"}))
    <2>0. \A idx \in 1..Len(sqq \o s1.held) :
            (sqq \o s1.held)[idx].t = "alloc" /\ FreshAt(s1, h1, (sqq \o s1.held)[idx].r) =>
               LET H == LastVictims(pp.inst, SubSeq(sqq \o s1.held, 1, idx - 1)) IN
               /\ SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN)
                  <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
               /\ \A j \in 1..(idx - 1) :
                     (sqq \o s1.held)[j].t = "pin" =>
                        \A m \in 0..((sqq \o s1.held)[j].n - 1) : KeyAt((sqq \o s1.held)[j].r, m) \notin Elems(H)
               /\ (idx > Len(sqq) =>
                      /\ \A k \in Elems(H) \cap Evictable(pp) :
                            /\ s1.vPin[k] = {}
                            /\ (k \in Elems(s1.vOrd)
                                \/ \E j2 \in 1..Len(cqq) :
                                      /\ cqq[j2].t = "committed"
                                      /\ cqq[j2].q.k = k
                                      /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
                      /\ \A j \in 1..Len(cqq), k \in pp.cached :
                            AnsDropsKey(cqq[j], k) =>
                               \E j2 \in (j + 1)..Len(cqq) :
                                  /\ cqq[j2].t = "committed"
                                  /\ cqq[j2].q.k = k
                                  /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"}))
      BY ONLY StaleMidAt(s1, pp, sqq, cqq, h1), Zenon DEF StaleMidAt
    <2> QED BY ONLY <2>0, <1>0, s2.vOrd = s1.vOrd, s2.vPin = s1.vPin, s2.st = s1.st, s2.held = s1.held
  <1> QED BY ONLY <1>1, <1>2, <1>3, Zenon DEF StaleMidAt

LEMMA PreemptPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh,
         NEW r \in Req,
         SchedMidInvAt(ss, pp, xx, sqq, cqq, hh)
  PROVE  LET res == Preempt(ss, xx, r)
         IN  /\ SchedMidInvAt(res[1], pp, res[2], sqq, cqq, hh)
             /\ res[1].avail = ss.avail /\ res[1].seen = ss.seen /\ res[1].stale = ss.stale
             /\ res[1].wA = ss.wA /\ res[1].wE = ss.wE /\ res[1].wH = ss.wH
             /\ res[1].stores = ss.stores /\ res[1].refused = ss.refused
             /\ res[1].sched = ss.sched /\ res[1].out = ss.out
             /\ res[1].vLive = ss.vLive /\ res[1].vInst = ss.vInst
             /\ Elems(ss.vOrd) \subseteq Elems(res[1].vOrd)
             /\ SumSeq(sqq \o res[1].held, AllocN) = SumSeq(sqq \o ss.held, AllocN)
             /\ res[2].batch = xx.batch /\ res[2].finished = xx.finished
             /\ res[2].done = xx.done /\ res[2].launched = xx.launched
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE need == Needed(ss, r) - ss.avail
             pages == SubSeq(ss.vOrd, 1, Min(Max(need, 0), Len(ss.vOrd)))
             evQ == EvictReq(Elems(pages))
             s1 == IF need > 0 /\ pages # <<>> THEN [ss EXCEPT !.held = Append(@, evQ)] ELSE ss
             rest == need - Len(pages)
             cands == {i \in 1..Len(s1.adm) : s1.st[s1.adm[i]] = "run"}
             v == IF cands = {} THEN r ELSE s1.adm[CHOOSE i \in cands : \A j \in cands : j <= i]
             ends == rest > 0 /\ cands # {} /\ s1.preempts < MaxPreempt
                     /\ ~(v = r /\ Running(s1) = {r})
             s2 == IF ~ends THEN s1
                   ELSE IF s1.infl[v]
                   THEN [s1 EXCEPT !.st[v] = "drop", !.preempts = @ + 1, !.adm = Drop(@, v)]
                   ELSE [Forget(s1, v) EXCEPT !.st[v] = "wait", !.preempts = @ + 1]
             d == IF ends /\ ~s1.infl[v] THEN HandDetach(s2, xx, v) ELSE <<s2, xx>>
             s3 == d[1]
             x2 == d[2]
             s4 == IF s3.st[r] = "run" THEN [s3 EXCEPT !.short[r] = Max(1, Needed(s3, r))] ELSE s3
  <1>0. SchedMidInvAt(ss, pp, xx, sqq, cqq, hh) OBVIOUS
  <1>eq1. PreemptEvict(ss, r) = s1 /\ PreemptNeed(ss, r) = need /\ PreemptPages(ss, r) = pages
    BY ONLY DEF PreemptEvict, PreemptNeed, PreemptPages, need, pages, evQ, s1
  <1>eq2. PreemptDropAt(s1, xx, r, rest, PreemptVictim(s1, r)) = <<s3, x2>>
    <2>0. HIDE DEF need, pages, evQ, s1, s4
    <2>1a. PreemptCands(s1) = cands BY ONLY DEF PreemptCands, cands
    <2>1b. PreemptVictim(s1, r) = v
      <3>0. HIDE DEF rest, cands, ends, s2, d, s3, x2
      <3>1a. \A i : (i \in PreemptCands(s1) /\ (\A j \in PreemptCands(s1) : j <= i))
                    <=> (i \in cands /\ (\A j \in cands : j <= i))
        BY ONLY <2>1a, Zenon
      <3>1. (CHOOSE i \in PreemptCands(s1) : \A j \in PreemptCands(s1) : j <= i)
            = (CHOOSE i \in cands : \A j \in cands : j <= i)
        BY ONLY <3>1a, Zenon
      <3>2. CASE cands = {} BY ONLY <2>1a, <3>2, Zenon DEF PreemptVictim, v
      <3>3. CASE cands # {}
        <4>1. PreemptVictim(s1, r) = s1.adm[CHOOSE i \in PreemptCands(s1) : \A j \in PreemptCands(s1) : j <= i]
          BY ONLY <2>1a, <3>3, Zenon DEF PreemptVictim
        <4>2. v = s1.adm[CHOOSE i \in cands : \A j \in cands : j <= i]
          BY ONLY <3>3, Zenon DEF v
        <4> QED BY ONLY <3>1, <4>1, <4>2, Zenon
      <3> QED BY ONLY <3>2, <3>3, Zenon
    <2>2. HIDE DEF cands, v
    <2>3. PreemptDropAt(s1, xx, r, rest, v) = <<s3, x2>>
      <3>1. CASE ~ends BY ONLY <2>1a, <3>1 DEF PreemptDropAt, ends, s2, d, s3, x2
      <3>2. CASE ends /\ s1.infl[v] BY ONLY <2>1a, <3>2 DEF PreemptDropAt, ends, s2, d, s3, x2
      <3>3. CASE ends /\ ~s1.infl[v]
        <4>1. s2 = [Forget(s1, v) EXCEPT !.st[v] = "wait", !.preempts = @ + 1] BY ONLY <3>3 DEF s2
        <4>2. d = HandDetach(s2, xx, v) BY ONLY <3>3 DEF d
        <4>3. <<s3, x2>> = HandDetach(s2, xx, v) BY ONLY <4>2 DEF s3, x2, HandDetach, Hand
        <4> QED BY ONLY <2>1a, <3>3, <4>1, <4>3 DEF PreemptDropAt, ends
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2> QED BY ONLY <2>1b, <2>3
  <1>eq3. PreemptMark(s3, x2, r) = <<s4, x2>>
    <2>0. HIDE DEF need, pages, evQ, s1, rest, cands, v, ends, s2, d, s3, x2
    <2> QED BY ONLY DEF PreemptMark, s4
  <1>eq. Preempt(ss, xx, r) = <<s4, x2>>
    <2>0. HIDE DEF need, pages, evQ, s1, cands, v, ends, s2, d, s3, x2, s4
    <2> QED BY ONLY <1>eq1, <1>eq2, <1>eq3 DEF Preempt, rest
  <1>1. \* Step 1: appending `evQ` to `ss.held` preserves `SchedMidInvAt` and all frame fields.
        /\ SchedMidInvAt(s1, pp, xx, sqq, cqq, hh)
        /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale
        /\ s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
        /\ s1.stores = ss.stores /\ s1.refused = ss.refused
        /\ s1.sched = ss.sched /\ s1.out = ss.out
        /\ s1.vLive = ss.vLive /\ s1.vInst = ss.vInst /\ s1.vOrd = ss.vOrd
        /\ SumSeq(sqq \o s1.held, AllocN) = SumSeq(sqq \o ss.held, AllocN)
    <2>0. HIDE DEF rest, cands, v, ends, s2, d, s3, x2, s4
    <2>1. CASE ~(need > 0 /\ pages # <<>>)
      BY ONLY <1>0, <2>1 DEF s1
    <2>2. CASE need > 0 /\ pages # <<>>
      <3> DEFINE pipe == sqq \o ss.held
                 pipe2 == sqq \o s1.held
      <3>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh)
            /\ StampInvAt(ss, pp, xx, sqq)
            /\ ObsMidAt(ss, hh)
            /\ OutInvAt(ss, pp, sqq, cqq)
            /\ StoreInvAt(ss, pp, sqq, cqq, hh)
            /\ OwnerInvAt(ss, pp, xx, sqq, cqq)
            /\ StaleMidAt(ss, pp, sqq, cqq, hh)
        BY <1>0 DEF SchedMidInvAt
      <3>s0. s1 = [ss EXCEPT !.held = Append(@, evQ)] BY ONLY <2>2 DEF s1
      <3>h_s1. HIDE DEF s1
      <3>s1. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
             /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
             /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s3. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
             /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s4. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
             /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s5. s1.held = Append(ss.held, evQ) /\ s1.out = ss.out /\ s1.preempts = ss.preempts
             /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>a. Elems(pages) \subseteq Keys /\ evQ \in EvictReqs /\ evQ \in AllReqs /\ evQ.t = "evict"
            /\ AllocN(evQ) = 0
        <4>1. ss.vOrd \in Seq(Keys) /\ Len(ss.vOrd) \in Nat /\ ss.asked[r] \in Nat
              /\ ss.comp[r] \in Nat /\ ss.avail \in Nat
          BY ONLY <3>0, r \in Req, LenProperties DEF SchedTypeInvAt, SchedPosType, SchedCacheType, SchedCapType
        <4>2. Min(Max(need, 0), Len(ss.vOrd)) \in 0..Len(ss.vOrd)
          BY ONLY <4>1 DEF Needed, Max, Min
        <4>3. pages \in Seq(Keys) BY ONLY <4>1, <4>2, SubSeqProp
        <4>4. Elems(pages) \subseteq Keys BY ONLY <4>3, ElemsSubset
        <4> QED BY ONLY <4>4 DEF EvictReq, EvictReqs, AllReqs, AllocN
      <3>h_ev. HIDE DEF need, pages, evQ
      <3>b. /\ s1 = [ss EXCEPT !.held = Append(@, evQ)]
            /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe2 = Append(pipe, evQ)
            /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
            /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = evQ
            /\ Elems(pipe2) = Elems(pipe) \cup {evQ} /\ Elems(s1.held) = Elems(ss.held) \cup {evQ}
        <4>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) BY ONLY <3>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>2. s1 = [ss EXCEPT !.held = Append(@, evQ)] BY ONLY <3>s0
        <4>3. s1.held = Append(ss.held, evQ) BY ONLY <3>s5
        <4>4a. s1.held \in Seq(AllReqs) BY ONLY <3>a, <4>1, <4>3, AppendProperties
        <4>4b. pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) BY ONLY <4>1, <4>4a, ConcatProperties
        <4>4c. Append(pipe, evQ) \in Seq(AllReqs) BY ONLY <3>a, <4>4b, AppendProperties
        <4>4. pipe \in Seq(AllReqs) /\ s1.held \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
              /\ Append(pipe, evQ) \in Seq(AllReqs)
          BY ONLY <4>4a, <4>4b, <4>4c
        <4>5. pipe2 = Append(pipe, evQ)
          <5>1. Len(sqq) \in Nat /\ Len(ss.held) \in Nat BY ONLY <4>1, LenProperties
          <5>2. Len(pipe2) = Len(sqq) + Len(ss.held) + 1 /\ Len(Append(pipe, evQ)) = Len(sqq) + Len(ss.held) + 1
            BY ONLY <3>a, <4>1, <4>3, <4>4, <5>1, ConcatProperties, AppendProperties
          <5>3. \A i \in 1..(Len(sqq) + Len(ss.held) + 1) : pipe2[i] = Append(pipe, evQ)[i]
            <6> SUFFICES ASSUME NEW i \in 1..(Len(sqq) + Len(ss.held) + 1)
                         PROVE  pipe2[i] = Append(pipe, evQ)[i] OBVIOUS
            <6>1. CASE i <= Len(sqq) BY ONLY <6>1, <3>a, <4>1, <4>3, <4>4, <5>1, i \in 1..(Len(sqq) + Len(ss.held) + 1), ConcatProperties, AppendProperties
            <6>2. CASE i > Len(sqq) /\ i <= Len(sqq) + Len(ss.held)
              <7>1. i - Len(sqq) \in 1..Len(ss.held) BY ONLY <6>2, <5>1
              <7>2. pipe2[i] = Append(ss.held, evQ)[i - Len(sqq)]
                BY ONLY <6>2, <3>a, <4>1, <4>3, <4>4, <5>1, <7>1, ConcatProperties, AppendProperties
              <7>3. Append(ss.held, evQ)[i - Len(sqq)] = ss.held[i - Len(sqq)] BY ONLY <7>1, <3>a, <4>1, AppendProperties
              <7>4. Append(pipe, evQ)[i] = pipe[i]
                BY ONLY <6>2, <3>a, <4>1, <4>4, <5>1, ConcatProperties, AppendProperties
              <7>5. pipe[i] = ss.held[i - Len(sqq)] BY ONLY <6>2, <4>1, <5>1, ConcatProperties
              <7> QED BY ONLY <7>2, <7>3, <7>4, <7>5
            <6>3. CASE i = Len(sqq) + Len(ss.held) + 1
              <7>1. pipe2[i] = Append(ss.held, evQ)[Len(ss.held) + 1]
                BY ONLY <6>3, <3>a, <4>1, <4>3, <4>4, <5>1, <5>2, ConcatProperties, AppendProperties
              <7>2. Append(ss.held, evQ)[Len(ss.held) + 1] = evQ BY ONLY <3>a, <4>1, AppendProperties
              <7>3. Append(pipe, evQ)[i] = evQ BY ONLY <6>3, <3>a, <4>1, <4>4, <5>1, <5>2, ConcatProperties, AppendProperties
              <7> QED BY ONLY <7>1, <7>2, <7>3
            <6> QED BY ONLY <6>1, <6>2, <6>3, <5>1, i \in 1..(Len(sqq) + Len(ss.held) + 1)
          <5> QED BY ONLY <4>4, <5>2, <5>3, SeqEqual
        <4> QED BY ONLY <3>a, <4>1, <4>2, <4>3, <4>4, <4>5, LenProperties, AppendProperties, ElemsAppend
      <3>c. SumSeq(pipe2, AllocN) = SumSeq(pipe, AllocN)
        <4>1. SumSeq(Append(pipe, evQ), AllocN) = SumSeq(pipe, AllocN) + AllocN(evQ)
          <5>0a. pipe \in Seq(AllReqs) BY ONLY <3>b
          <5>0b. evQ \in AllReqs BY ONLY <3>a
          <5>1. HIDE DEF AllocN, pipe, evQ
          <5> QED BY ONLY <5>0a, <5>0b, SumSeqAppend, Isa
        <4>2. SumSeq(pipe, AllocN) \in Nat
          <5>0. pipe \in Seq(AllReqs) BY ONLY <3>b
          <5>1. \A y \in AllReqs : AllocN(y) \in Nat
            BY ONLY AllReqsTag DEF AllocReqs, AllocN
          <5>2. HIDE DEF AllocN, pipe
          <5> QED BY ONLY <5>0, <5>1, SumSeqNat, Isa
        <4> QED BY ONLY <3>a, <3>b, <4>1, <4>2, Isa
      <3>d. \A r2 \in Req :
              /\ ~HasReq(evQ, r2) /\ End(s1, r2) = End(ss, r2)
              /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
              /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
              /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2)
        <4> SUFFICES ASSUME NEW r2 \in Req PROVE
              /\ ~HasReq(evQ, r2) /\ End(s1, r2) = End(ss, r2)
              /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
              /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
              /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2) OBVIOUS
        <4>0. ~HasReq(evQ, r2) /\ End(s1, r2) = End(ss, r2)
          BY ONLY <3>s1, <3>a, EndCong, r2 \in Req DEF HasReq
        <4>1. AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2) /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
          <5>1. {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r2}
                = {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r2}
                /\ {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r2}
                = {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r2}
            BY ONLY <3>a, <3>b
          <5> QED BY ONLY <3>b, <5>1 DEF AllocPipePos, PinPipePos
        <4>2. CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2)
          <5> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r2 THEN 1 ELSE 0
          <5>1. SumSeq(Append(pipe, evQ), F) = SumSeq(pipe, F) + F(evQ)
            <6>0a. pipe \in Seq(AllReqs) BY ONLY <3>b
            <6>0b. evQ \in AllReqs BY ONLY <3>a
            <6>1. HIDE DEF F, pipe, evQ
            <6> QED BY ONLY <6>0a, <6>0b, SumSeqAppend, Isa
          <5>2. F(evQ) = 0 BY ONLY <3>a DEF F
          <5>3. SumSeq(pipe, F) \in Nat
            <6>0. pipe \in Seq(AllReqs) BY ONLY <3>b
            <6>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
            <6>2. HIDE DEF F, pipe
            <6> QED BY ONLY <6>0, <6>1, SumSeqNat, Isa
          <5>4. CountAllocPinReq(pipe2, r2) = SumSeq(pipe2, F) /\ CountAllocPinReq(pipe, r2) = SumSeq(pipe, F)
            BY ONLY Isa DEF CountAllocPinReq, F
          <5>5. SumSeq(pipe2, F) = SumSeq(pipe, F) BY ONLY <3>b, <5>1, <5>2, <5>3, Isa
          <5> QED BY ONLY <5>4, <5>5, Isa
        <4> QED BY ONLY <4>0, <4>1, <4>2
      <3>e. \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m)
        <4> SUFFICES ASSUME NEW m \in 0..Len(pipe) PROVE SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m) OBVIOUS
        <4>1. CASE m = 0 BY ONLY <4>1, SubSeqEmpty
        <4>2. CASE m >= 1
          <5>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(pipe) /\ m <= Len(pipe2)
                /\ 1 <= m /\ m - 1 + 1 = m /\ \A k \in 1..m : 1 + k - 1 = k
            BY ONLY <3>b, <4>2, m \in 0..Len(pipe)
          <5>2a. SubSeq(pipe, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(pipe, 1, m)) = m - 1 + 1
                 /\ (\A k \in 1..(m - 1 + 1) : SubSeq(pipe, 1, m)[k] = pipe[1 + k - 1])
            BY ONLY <3>b, <5>1, SubSeqProp
          <5>2b. SubSeq(pipe2, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(pipe2, 1, m)) = m - 1 + 1
                 /\ (\A k \in 1..(m - 1 + 1) : SubSeq(pipe2, 1, m)[k] = pipe2[1 + k - 1])
            BY ONLY <3>b, <5>1, SubSeqProp
          <5>2. SubSeq(pipe2, 1, m) \in Seq(AllReqs) /\ SubSeq(pipe, 1, m) \in Seq(AllReqs)
                /\ Len(SubSeq(pipe2, 1, m)) = m /\ Len(SubSeq(pipe, 1, m)) = m
                /\ (\A k \in 1..m : SubSeq(pipe2, 1, m)[k] = pipe2[k])
                /\ (\A k \in 1..m : SubSeq(pipe, 1, m)[k] = pipe[k])
            BY ONLY <5>1, <5>2a, <5>2b
          <5> QED BY ONLY <3>b, <5>2, SeqEqual
        <4> QED BY ONLY <4>1, <4>2, <3>b, m \in 0..Len(pipe)
      <3>f. LastVictims(pp.inst, pipe2) = s1.vInst
        <4>0. LastVictims(pp.inst, pipe) = ss.vInst BY ONLY <3>0, Zenon DEF StaleMidAt
        <4> QED BY ONLY <4>0, <3>s3, <3>a, <3>b, LastVictimsAppend
      <3>1. SchedTypeInvAt(s1, pp, xx, sqq, cqq, hh)
        <4>1. SchedPosType(s1) BY <3>0, <2>2, <3>s1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
        <4>2. SchedRunType(s1) BY <3>0, <2>2, <3>s2 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
        <4>3. SchedCacheType(s1) BY <3>0, <2>2, <3>s3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
        <4>4. SchedCapType(s1) BY <3>0, <2>2, <3>s4 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
        <4>5. SchedCtrlType(s1) BY <3>0, <2>2, <3>s5, <3>a, AppendProperties DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
        <4>6. QueueType(s1, pp, xx, sqq, cqq) BY ONLY <3>0, <3>s5, <3>a, <3>b DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <3>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6 DEF SchedTypeInvAt
      <3>2. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, hh) /\ OutInvAt(s1, pp, sqq, cqq)
            /\ StoreInvAt(s1, pp, sqq, cqq, hh)
        <4>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <3>0, <3>s5, <3>a, <3>b DEF StampInvAt, Stamped
        <4>2. ObsMidAt(s1, hh) /\ OutInvAt(s1, pp, sqq, cqq) BY ONLY <3>0, <3>s4, <3>s5 DEF ObsMidAt, OutInvAt
        <4>3. StoreInvAt(s1, pp, sqq, cqq, hh) BY ONLY <3>0, <3>s3, <3>a, <3>b DEF StoreInvAt
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>3. OwnerInvAt(s1, pp, xx, sqq, cqq)
        <4>0. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"alloc", "pin", "commit", "detach"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
          BY ONLY <3>a, <3>b
        <4>1. \A r2 \in Req : PipeAllocValid(pp, pipe2, r2) /\ CommitUnique(pp, xx, pipe2, r2)
          <5>0. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, xx, pipe, r2)
            BY ONLY <3>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <4>0, <3>a, <3>b DEF PipeAllocValid, CommitUnique, HasReq
        <4>2. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, pipe2, cqq, r2)
          <5>0. \A r2 \in Req : ss.st[r2] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r2)
            BY ONLY <3>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"wait", "done"}
                       PROVE  ReqIdleInv(s1, pp, xx, pipe2, cqq, r2) OBVIOUS
          <5>1. ReqIdleInv(ss, pp, xx, pipe, cqq, r2) BY ONLY <5>0, <3>s1, r2 \in Req, s1.st[r2] \in {"wait", "done"}
          <5>2. CASE ~ss.det[r2]
            <6>0. (\A i \in Pos : pp.pos[r2][i] = None)
                  /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r2))
                  /\ (~\E c \in Elems(cqq) : HasReq(c.q, r2))
              BY ONLY <5>1, <5>2, Zenon DEF ReqIdleInv
            <6>1. ~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : HasReq(q, r2)
              BY ONLY <6>0, <3>b, <3>d, r2 \in Req
            <6> QED BY ONLY <5>1, <5>2, <6>0, <6>1, <3>s1, <3>s2 DEF ReqIdleInv
          <5>3. CASE ss.det[r2]
            <6>0. DetachLoc(pp, xx, pipe, cqq, r2)
                  /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2)
                  /\ (~\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r2)
              BY ONLY <5>1, <5>3, Zenon DEF ReqIdleInv
            <6>1. DetachLoc(pp, xx, pipe2, cqq, r2) /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2)
              BY ONLY <6>0, <3>a, <3>b, <3>d, r2 \in Req DEF DetachLoc
            <6> QED BY ONLY <5>1, <5>3, <6>0, <6>1, <3>s1, <3>s2 DEF ReqIdleInv
          <5> QED BY ONLY <5>2, <5>3
        <4>3. \A r2 \in Req : s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xx, pipe2, cqq, r2)
          <5>0. \A r2 \in Req : ss.st[r2] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r2)
            BY ONLY <3>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] = "adm"
                       PROVE  ReqAdmInv(s1, pp, xx, pipe2, cqq, r2) OBVIOUS
          <5>1. ReqAdmInv(ss, pp, xx, pipe, cqq, r2) BY ONLY <5>0, <3>s1, r2 \in Req, s1.st[r2] = "adm"
          <5>2. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
                /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 => pipe2[i].n = s1.exp[r2])
                /\ ((\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2) <=> (\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2))
                /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2) =>
                      /\ ~\E c \in Elems(cqq) : c.t \in {"allocated", "full"} /\ c.q.r = r2
                      /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r2 => i < j)
            <6>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
                  /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 => pipe[i].n = ss.exp[r2])
                  /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2) =>
                        /\ ~\E c \in Elems(cqq) : c.t \in {"allocated", "full"} /\ c.q.r = r2
                        /\ \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 /\ pipe[j].t = "alloc" /\ pipe[j].r = r2 => i < j)
              BY ONLY <5>1, Zenon DEF ReqAdmInv
            <6> QED BY ONLY <6>0, <3>s1, <3>a, <3>b
          <5>3. AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2) /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
                /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2)
            BY ONLY <3>d, r2 \in Req
          <5> QED BY ONLY <5>1, <5>2, <5>3, <3>s1, <3>s2, Zenon DEF ReqAdmInv
        <4>4. \A r2 \in Req : s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, pipe2, cqq, r2)
          <5>0. \A r2 \in Req : ss.st[r2] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r2)
            BY ONLY <3>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"run", "drop"}
                       PROVE  ReqRunInv(s1, pp, xx, pipe2, cqq, r2) OBVIOUS
          <5>1. ReqRunInv(ss, pp, xx, pipe, cqq, r2) BY ONLY <5>0, <3>s1, r2 \in Req, s1.st[r2] \in {"run", "drop"}
          <5>2. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2)
                /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < s1.shr[r2])
                /\ (\A q \in Elems(pipe2) : q.t = "alloc" /\ q.r = r2 => q.at = End(s1, r2) /\ q.n >= 1 /\ q.at + q.n = s1.asked[r2])
            <6>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                  /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2)
                  /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
                  /\ (\A q \in Elems(pipe) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
              BY ONLY <5>1, Zenon DEF ReqRunInv
            <6> QED BY ONLY <6>0, <3>s1, <3>a, <3>b, <3>d, r2 \in Req
          <5>3. End(s1, r2) = End(ss, r2) /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2)
            BY ONLY <3>d, r2 \in Req
          <5> QED BY ONLY <5>1, <5>2, <5>3, <3>s1, <3>s2, Zenon DEF ReqRunInv
        <4> QED BY ONLY <3>0, <3>s1, <3>s2, <4>1, <4>2, <4>3, <4>4, Zenon DEF OwnerInvAt
      <3>4. StaleMidAt(s1, pp, sqq, cqq, hh)
        <4>1. \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
          <5>0. \A i \in 2..Len(ss.held) : ss.held[i].t # "victims" BY ONLY <3>0, Zenon DEF StaleMidAt
          <5>1. ss.held \in Seq(AllReqs) BY ONLY <3>0 DEF SchedTypeInvAt, SchedCtrlType
          <5> QED BY ONLY <5>0, <5>1, <3>s5, <3>a, AppendProperties, LenProperties
        <4>2. /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
              /\ (\A q \in Elems(pipe2) :
                    q.t = "pin" => \A j \in 0..(q.n - 1) :
                       q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
          <5>0. /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
                /\ (\A q \in Elems(pipe) :
                      q.t = "pin" => \A j \in 0..(q.n - 1) :
                         q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd))
            BY ONLY <3>0, Zenon DEF StaleMidAt
          <5> QED BY ONLY <5>0, <3>s3, <3>a, <3>b
        <4>3. /\ LastDoneVictims(s1.vLive, cqq) = pp.inst
              /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
              /\ Elems(s1.vOrd) \subseteq s1.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
              /\ (\A c \in Elems(cqq) :
                    c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                       c.q.r \in s1.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s1.vOrd))
              /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
              /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
              /\ (\A c \in Elems(cqq) : c.t = "committed" /\ s1.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
              /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
              /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
              /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
              /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s1, hh, c.q.r))
          <5>0. /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
                /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
                /\ Elems(ss.vOrd) \subseteq ss.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(ss.vOrd) : \A r2 \in ss.vPin[k] : r2 \in pp.pins[k])
                /\ (\A c \in Elems(cqq) :
                      c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                         c.q.r \in ss.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(ss.vOrd))
                /\ (\A r2 \in Req : ss.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin ss.vPin[k])
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A c \in Elems(cqq) : c.t = "committed" /\ ss.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale)
                /\ (\A r2 \in Req : ss.st[r2] = "adm" /\ ss.exp[r2] \in ss.know[r2] => hh.fullAt[r2] = 0)
                /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(ss, hh, c.q.r))
            BY ONLY <3>0, Zenon DEF StaleMidAt
          <5>1. s1.vLive = ss.vLive /\ s1.vOrd = ss.vOrd /\ s1.vC = ss.vC /\ s1.vPin = ss.vPin
                /\ s1.st = ss.st /\ s1.exp = ss.exp /\ s1.know = ss.know /\ s1.stale = ss.stale
            BY ONLY <3>s1, <3>s3, <3>s4, Zenon
          <5> QED BY ONLY <5>0, <5>1, Zenon DEF FreshAt
        <4>4. \A idx \in 1..Len(pipe2) :
                pipe2[idx].t = "alloc" /\ FreshAt(s1, hh, pipe2[idx].r) =>
                   LET H == LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ \A j \in 1..(idx - 1) :
                         pipe2[j].t = "pin" =>
                            \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sqq) =>
                          /\ \A k \in Elems(H) \cap Evictable(pp) :
                                /\ s1.vPin[k] = {}
                                /\ (k \in Elems(s1.vOrd)
                                    \/ \E j2 \in 1..Len(cqq) :
                                          /\ cqq[j2].t = "committed"
                                          /\ cqq[j2].q.k = k
                                          /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
                          /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                AnsDropsKey(cqq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cqq) :
                                      /\ cqq[j2].t = "committed"
                                      /\ cqq[j2].q.k = k
                                      /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"}))
          <5>0. \A idx \in 1..Len(pipe) :
                  pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           pipe[j].t = "pin" =>
                              \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                     /\ (idx > Len(sqq) =>
                            /\ \A k \in Elems(H) \cap Evictable(pp) :
                                  /\ ss.vPin[k] = {}
                                  /\ (k \in Elems(ss.vOrd)
                                      \/ \E j2 \in 1..Len(cqq) :
                                            /\ cqq[j2].t = "committed"
                                            /\ cqq[j2].q.k = k
                                            /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                            /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                  AnsDropsKey(cqq[j], k) =>
                                     \E j2 \in (j + 1)..Len(cqq) :
                                        /\ cqq[j2].t = "committed"
                                        /\ cqq[j2].q.k = k
                                        /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <3>0, Zenon DEF StaleMidAt
          <5> SUFFICES ASSUME NEW idx \in 1..Len(pipe2), pipe2[idx].t = "alloc", FreshAt(s1, hh, pipe2[idx].r)
                       PROVE  LET H == LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1)) IN
                              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                                 <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                              /\ \A j \in 1..(idx - 1) :
                                    pipe2[j].t = "pin" =>
                                       \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                              /\ (idx > Len(sqq) =>
                                     /\ \A k \in Elems(H) \cap Evictable(pp) :
                                           /\ s1.vPin[k] = {}
                                           /\ (k \in Elems(s1.vOrd)
                                               \/ \E j2 \in 1..Len(cqq) :
                                                     /\ cqq[j2].t = "committed"
                                                     /\ cqq[j2].q.k = k
                                                     /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
                                     /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                           AnsDropsKey(cqq[j], k) =>
                                              \E j2 \in (j + 1)..Len(cqq) :
                                                 /\ cqq[j2].t = "committed"
                                                 /\ cqq[j2].q.k = k
                                                 /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"}))
            OBVIOUS
          <5>1. idx \in 1..Len(pipe) /\ idx - 1 \in 0..Len(pipe) /\ pipe[idx] = pipe2[idx]
                /\ (\A j \in 1..(idx - 1) : pipe2[j] = pipe[j])
            BY ONLY <3>a, <3>b, idx \in 1..Len(pipe2), pipe2[idx].t = "alloc"
          <5>2. SubSeq(pipe2, 1, idx - 1) = SubSeq(pipe, 1, idx - 1) /\ SubSeq(pipe2, 1, idx) = SubSeq(pipe, 1, idx)
            BY ONLY <3>e, <5>1
          <5>3. FreshAt(ss, hh, pipe[idx].r) BY ONLY <3>s1, <5>1, FreshAt(s1, hh, pipe2[idx].r) DEF FreshAt
          <5> DEFINE H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))
          <5>4. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
                /\ (idx > Len(sqq) =>
                       /\ \A k \in Elems(H) \cap Evictable(pp) :
                             /\ ss.vPin[k] = {}
                             /\ (k \in Elems(ss.vOrd)
                                 \/ \E j2 \in 1..Len(cqq) :
                                       /\ cqq[j2].t = "committed"
                                       /\ cqq[j2].q.k = k
                                       /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                       /\ \A j \in 1..Len(cqq), k \in pp.cached :
                             AnsDropsKey(cqq[j], k) =>
                                \E j2 \in (j + 1)..Len(cqq) :
                                   /\ cqq[j2].t = "committed"
                                   /\ cqq[j2].q.k = k
                                   /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <5>0, <5>1, <5>3, pipe2[idx].t = "alloc"
          <5> QED BY ONLY <5>4, <3>s1, <3>s3, <5>1, <5>2
        <4> QED BY ONLY <3>f, <4>1, <4>2, <4>3, <4>4, Zenon DEF StaleMidAt
      <3>m. SchedMidInvAt(s1, pp, xx, sqq, cqq, hh) BY ONLY <3>1, <3>2, <3>3, <3>4, Zenon DEF SchedMidInvAt
      <3> QED BY ONLY <3>m, <3>s3, <3>s4, <3>s5, <3>c
    <2> QED BY <2>1, <2>2
  <1>h1. HIDE DEF need, pages, evQ, s1
  <1>2. \* Step 2: optional victim preemption (`ends`) preserves `SchedMidInvAt` and frame fields.
        /\ SchedMidInvAt(s3, pp, x2, sqq, cqq, hh)
        /\ s3.avail = ss.avail /\ s3.seen = ss.seen /\ s3.stale = ss.stale
        /\ s3.wA = ss.wA /\ s3.wE = ss.wE /\ s3.wH = ss.wH
        /\ s3.stores = ss.stores /\ s3.refused = ss.refused
        /\ s3.sched = ss.sched /\ s3.out = ss.out
        /\ s3.vLive = ss.vLive /\ s3.vInst = ss.vInst
        /\ Elems(ss.vOrd) \subseteq Elems(s3.vOrd)
        /\ SumSeq(sqq \o s3.held, AllocN) = SumSeq(sqq \o ss.held, AllocN)
        /\ x2.batch = xx.batch /\ x2.finished = xx.finished
        /\ x2.done = xx.done /\ x2.launched = xx.launched
    <2>0. HIDE DEF s4
    <2>1. CASE ~ends
      <3>0. HIDE DEF rest, cands, v, ends
      <3>1a. s2 = s1 BY ONLY <2>1 DEF s2
      <3>1b. d = <<s1, xx>> BY ONLY <2>1, <3>1a DEF d
      <3>1. s3 = s1 /\ x2 = xx BY ONLY <3>1b DEF s3, x2
      <3>2. HIDE DEF s2, d, s3, x2
      <3> QED BY ONLY <1>1, <3>1
    <2>2. CASE ends
      <3>1. v \in Req /\ s1.st[v] = "run"
        <4>0. HIDE DEF rest, s2, d, s3, x2
        <4>1. cands # {} /\ s1.adm \in Seq(Req) /\ Len(s1.adm) \in Nat
          BY ONLY <1>1, <2>2, LenProperties DEF SchedMidInvAt, SchedTypeInvAt, SchedRunType, ends
        <4>2. \E i \in cands : \A j \in cands : j <= i
          <5>1. IsFiniteSet(cands) /\ cands \subseteq Nat
            BY ONLY <4>1, FS_Interval, FS_Subset DEF cands
          <5> DEFINE P(T) == T \subseteq Nat => (T = {} \/ \E m \in T : \A j \in T : j <= m)
          <5>2. P({}) OBVIOUS
          <5>3. ASSUME NEW T \in SUBSET cands, IsFiniteSet(T), P(T), NEW y \in cands \ T PROVE P(T \cup {y})
            <6> SUFFICES ASSUME T \cup {y} \subseteq Nat PROVE T \cup {y} = {} \/ \E m \in T \cup {y} : \A j \in T \cup {y} : j <= m
              BY DEF P
            <6>1. T \subseteq Nat /\ y \in Nat OBVIOUS
            <6>2. CASE T = {} BY <6>1, <6>2
            <6>3. CASE T # {}
              <7>1. PICK m \in T : \A j \in T : j <= m BY <5>3, <6>1, <6>3 DEF P
              <7>2. m \in Nat BY <6>1, <7>1
              <7> QED BY <6>1, <7>1, <7>2
            <6> QED BY <6>2, <6>3
          <5>4. HIDE DEF P, cands
          <5>5. P(cands) BY ONLY <5>1, <5>2, <5>3, FS_Induction, Isa
          <5> QED BY ONLY <4>1, <5>1, <5>5 DEF P
        <4>4. \A idx \in cands : idx \in 1..Len(s1.adm) /\ s1.st[s1.adm[idx]] = "run"
          BY DEF cands
        <4>5. \A idx \in cands : s1.adm[idx] \in Req /\ s1.st[s1.adm[idx]] = "run"
          BY ONLY <4>1, <4>4, ElementOfSeq
        <4>h_c. HIDE DEF cands
        <4>3. (CHOOSE i \in cands : \A j \in cands : j <= i) \in cands
          BY ONLY <4>2
        <4> QED BY ONLY <4>1, <4>3, <4>5, Zenon DEF v
      <3>p. s1.preempts < MaxPreempt BY ONLY <2>2 DEF ends
      <3>h_v. HIDE DEF rest, cands, v
      <3>2. CASE s1.infl[v]
        \* Only changes s1.st[v] from "run" to "drop", increments preempts, drops v from adm.
        <4>0. /\ SchedTypeInvAt(s1, pp, xx, sqq, cqq, hh)
              /\ StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, hh)
              /\ OutInvAt(s1, pp, sqq, cqq) /\ StoreInvAt(s1, pp, sqq, cqq, hh)
              /\ OwnerInvAt(s1, pp, xx, sqq, cqq) /\ StaleMidAt(s1, pp, sqq, cqq, hh)
          BY ONLY <1>1 DEF SchedMidInvAt
        <4>1. s3 = [s1 EXCEPT !.st[v] = "drop", !.preempts = @ + 1, !.adm = Drop(@, v)] /\ x2 = xx
          BY ONLY <2>2, <3>2 DEF s3, x2, d, s2
        <4>h0. HIDE DEF ends, s2, d, s3, x2
        <4>s1. s3.st = [s1.st EXCEPT ![v] = "drop"] /\ s3.comp = s1.comp /\ s3.asked = s1.asked
               /\ s3.exp = s1.exp /\ s3.hit = s1.hit /\ s3.shr = s1.shr /\ s3.know = s1.know /\ SchedPosShape(s3)
          BY ONLY <4>0, <4>1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
        <4>s2. s3.infl = s1.infl /\ s3.short = s1.short /\ s3.pend = s1.pend
               /\ s3.adm = Drop(s1.adm, v) /\ s3.det = s1.det /\ SchedRunShape(s3)
          BY ONLY <4>0, <4>1 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
        <4>s3. s3.vC = s1.vC /\ s3.vPin = s1.vPin /\ s3.vOrd = s1.vOrd /\ s3.vInst = s1.vInst
               /\ s3.vLive = s1.vLive /\ s3.vH = s1.vH /\ s3.refused = s1.refused /\ s3.stores = s1.stores /\ SchedCacheShape(s3)
          BY ONLY <4>0, <4>1 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
        <4>s4. s3.wA = s1.wA /\ s3.wE = s1.wE /\ s3.wH = s1.wH
               /\ s3.avail = s1.avail /\ s3.seen = s1.seen /\ s3.stale = s1.stale /\ SchedCapShape(s3)
          BY ONLY <4>0, <4>1 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
        <4>s5. s3.held = s1.held /\ s3.out = s1.out /\ s3.preempts = s1.preempts + 1
               /\ s3.sched = s1.sched /\ s3.idle = s1.idle /\ SchedCtrlShape(s3)
          BY ONLY <4>0, <4>1 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
        <4>pt. s3.st[v] = "drop" /\ \A r2 \in Req : r2 # v => s3.st[r2] = s1.st[r2]
          BY ONLY <4>0, <3>1, <4>s1 DEF SchedTypeInvAt, SchedPosType
        <4>2. Drop(s1.adm, v) \in Seq(Req) BY ONLY <4>0, DropProp DEF SchedTypeInvAt, SchedRunType
        <4>3. \A r2 \in Req : End(s3, r2) = End(s1, r2) /\ (FreshAt(s3, hh, r2) <=> FreshAt(s1, hh, r2))
          BY ONLY <3>1, <4>s1, <4>pt, EndCong DEF FreshAt
        <4>4. SchedTypeInvAt(s3, pp, x2, sqq, cqq, hh)
          <5>1. SchedPosType(s3) BY <4>0, <3>1, <4>1, <4>s1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
          <5>2. SchedRunType(s3) BY <4>0, <4>1, <4>s2, <4>2 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
          <5>3. SchedCacheType(s3) BY <4>0, <4>1, <4>s3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
          <5>4. SchedCapType(s3) BY <4>0, <4>1, <4>s4 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
          <5>5. SchedCtrlType(s3) BY ONLY <4>0, <3>p, <4>s5, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
          <5>6. QueueType(s3, pp, x2, sqq, cqq) BY ONLY <4>0, <4>1, <4>s5 DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <4>0, <4>1, <5>1, <5>2, <5>3, <5>4, <5>5, <5>6 DEF SchedTypeInvAt
        <4>5. StampInvAt(s3, pp, x2, sqq) /\ ObsMidAt(s3, hh) /\ OutInvAt(s3, pp, sqq, cqq) /\ StoreInvAt(s3, pp, sqq, cqq, hh)
          <5>1. StampInvAt(s3, pp, x2, sqq) BY ONLY <4>0, <4>1, <4>s5, Zenon DEF StampInvAt
          <5>2. ObsMidAt(s3, hh) BY ONLY <4>0, <4>s4, <4>s5, Zenon DEF ObsMidAt
          <5>3. OutInvAt(s3, pp, sqq, cqq) BY ONLY <4>0, <4>s5, Zenon DEF OutInvAt
          <5>4. StoreInvAt(s3, pp, sqq, cqq, hh) BY ONLY <4>0, <4>s3, <4>s5, StoreInvCong
          <5> QED BY ONLY <5>1, <5>2, <5>3, <5>4
        <4>6. OwnerInvAt(s3, pp, x2, sqq, cqq)
          <5>0. s3.held = s1.held /\ x2 = xx BY ONLY <4>1, <4>s5
          <5>1. \A r2 \in Req : s3.st[r2] \in {"wait", "done"} => ReqIdleInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            <6>0. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6> SUFFICES ASSUME NEW r2 \in Req, s3.st[r2] \in {"wait", "done"}
                         PROVE  ReqIdleInv(s3, pp, x2, sqq \o s3.held, cqq, r2) OBVIOUS
            <6>1. s1.st[r2] \in {"wait", "done"} BY ONLY <3>1, <4>pt, r2 \in Req, s3.st[r2] \in {"wait", "done"}
            <6> QED BY ONLY <6>0, <6>1, <4>s1, <4>s2, <5>0, r2 \in Req, ReqIdleCong
          <5>2. \A r2 \in Req : s3.st[r2] = "adm" => ReqAdmInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            <6>0. \A r2 \in Req : s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6> SUFFICES ASSUME NEW r2 \in Req, s3.st[r2] = "adm"
                         PROVE  ReqAdmInv(s3, pp, x2, sqq \o s3.held, cqq, r2) OBVIOUS
            <6>1. s1.st[r2] = "adm" BY ONLY <3>1, <4>pt, r2 \in Req, s3.st[r2] = "adm"
            <6> QED BY ONLY <6>0, <6>1, <4>s1, <4>s2, <5>0, r2 \in Req, ReqAdmCong
          <5>3. \A r2 \in Req : s3.st[r2] \in {"run", "drop"} => ReqRunInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            <6>0. \A r2 \in Req : s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6> SUFFICES ASSUME NEW r2 \in Req, s3.st[r2] \in {"run", "drop"}
                         PROVE  ReqRunInv(s3, pp, x2, sqq \o s3.held, cqq, r2) OBVIOUS
            <6>1. s1.st[r2] \in {"run", "drop"} BY ONLY <3>1, <4>pt, r2 \in Req, s3.st[r2] \in {"run", "drop"}
            <6>2. End(s3, r2) = End(s1, r2) BY ONLY <4>3, r2 \in Req
            <6> QED BY ONLY <6>0, <6>1, <6>2, <4>s1, <4>s2, <5>0, r2 \in Req, ReqRunCong
          <5>4. \A r2 \in x2.batch :
                  s3.st[r2] \in {"run", "drop"} /\ s3.comp[r2] >= 1
                  /\ (s3.comp[r2] - 1) \in s3.know[r2] /\ (s3.comp[r2] - 1) >= s3.shr[r2]
            <6>0. \A r2 \in xx.batch : s1.st[r2] \in {"run", "drop"} /\ s1.comp[r2] >= 1
                                       /\ (s1.comp[r2] - 1) \in s1.know[r2] /\ (s1.comp[r2] - 1) >= s1.shr[r2]
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6>1. xx.batch \subseteq Req BY ONLY <4>0 DEF SchedTypeInvAt, ExecType
            <6> QED BY ONLY <6>0, <6>1, <3>1, <4>s1, <4>pt, <5>0
          <5> QED BY ONLY <4>0, <4>s1, <4>s2, <5>0, <5>1, <5>2, <5>3, <5>4, Zenon DEF OwnerInvAt
        <4>7. StaleMidAt(s3, pp, sqq, cqq, hh)
          <5>0. \A r2 \in Req : (s3.st[r2] \in {"wait", "done"} <=> s1.st[r2] \in {"wait", "done"})
                                /\ (s3.st[r2] \in {"run", "drop"} <=> s1.st[r2] \in {"run", "drop"})
                                /\ (s3.st[r2] = "adm" <=> s1.st[r2] = "adm")
            BY ONLY <3>1, <4>pt
          <5>1. /\ LastDoneVictims(s3.vLive, cqq) = pp.inst
                /\ LastVictims(pp.inst, sqq \o s3.held) = s3.vInst
                /\ (\A q \in Elems(sqq \o s3.held) : q.t = "victims" => DistinctSeq(q.keys))
                /\ (\A i \in 2..Len(s3.held) : s3.held[i].t # "victims")
                /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
                /\ Elems(s3.vOrd) \subseteq s3.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(s3.vOrd) : \A r2 \in s3.vPin[k] : r2 \in pp.pins[k])
                /\ (\A q \in Elems(sqq \o s3.held) :
                      q.t = "pin" => \A j \in 0..(q.n - 1) :
                         q.r \in s3.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s3.vOrd))
                /\ (\A c \in Elems(cqq) :
                      c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                         c.q.r \in s3.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s3.vOrd))
                /\ (\A r2 \in Req : s3.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s3.vPin[k])
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A c \in Elems(cqq) : c.t = "committed" /\ s3.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s3.stale)
                /\ (\A r2 \in Req : s3.st[r2] = "adm" /\ s3.exp[r2] \in s3.know[r2] => hh.fullAt[r2] = 0)
                /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s3, hh, c.q.r))
            <6>0. /\ LastDoneVictims(s1.vLive, cqq) = pp.inst
                  /\ LastVictims(pp.inst, sqq \o s1.held) = s1.vInst
                  /\ (\A q \in Elems(sqq \o s1.held) : q.t = "victims" => DistinctSeq(q.keys))
                  /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
                  /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
                  /\ Elems(s1.vOrd) \subseteq s1.vC
                  /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                  /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
                  /\ (\A q \in Elems(sqq \o s1.held) :
                        q.t = "pin" => \A j \in 0..(q.n - 1) :
                           q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
                  /\ (\A c \in Elems(cqq) :
                        c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                           c.q.r \in s1.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s1.vOrd))
                  /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
                  /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                  /\ (\A c \in Elems(cqq) : c.t = "committed" /\ s1.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
                  /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                  /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
                  /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
                  /\ (\A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s1, hh, c.q.r))
              BY ONLY <4>0, Zenon DEF StaleMidAt
            <6>1. \A c \in Elems(cqq) : (c.t = "committed" \/ c.t = "full") => c.q.r \in Req
              <7>0. cqq \in Seq(AllAns) BY ONLY <4>0 DEF SchedTypeInvAt, QueueType
              <7>1. \A c \in Elems(cqq) : c \in AllAns BY ONLY <7>0, ElemsSubset
              <7> QED BY ONLY <7>1, AllAnsTag DEF CommitReqs, AllocReqs
            <6>2. s3.vLive = s1.vLive /\ s3.vInst = s1.vInst /\ s3.vOrd = s1.vOrd /\ s3.vC = s1.vC
                  /\ s3.vPin = s1.vPin /\ s3.exp = s1.exp /\ s3.know = s1.know /\ s3.stale = s1.stale
                  /\ s3.held = s1.held
              BY ONLY <4>s1, <4>s3, <4>s4, <4>s5, Zenon
            <6>a. \A r2 \in Req : s3.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s3.vPin[k]
              <7>0. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k] BY ONLY <6>0, Zenon
              <7> QED BY ONLY <7>0, <5>0, <6>2
            <6>b. \A c \in Elems(cqq) : c.t = "committed" /\ s3.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k]
              <7>0. \A c \in Elems(cqq) : c.t = "committed" /\ s1.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k] BY ONLY <6>0, Zenon
              <7> QED BY ONLY <7>0, <6>1, <5>0
            <6>c. \A r2 \in Req : s3.st[r2] = "adm" /\ s3.exp[r2] \in s3.know[r2] => hh.fullAt[r2] = 0
              <7>0. \A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0 BY ONLY <6>0, Zenon
              <7> QED BY ONLY <7>0, <5>0, <6>2
            <6>d. \A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s3, hh, c.q.r)
              <7>0. \A c \in Elems(cqq) : c.t = "full" => ~FreshAt(s1, hh, c.q.r) BY ONLY <6>0, Zenon
              <7> QED BY ONLY <7>0, <6>1, <4>3
            <6>e1. /\ LastDoneVictims(s3.vLive, cqq) = pp.inst
                   /\ LastVictims(pp.inst, sqq \o s3.held) = s3.vInst
                   /\ (\A q \in Elems(sqq \o s3.held) : q.t = "victims" => DistinctSeq(q.keys))
                   /\ (\A i \in 2..Len(s3.held) : s3.held[i].t # "victims")
                   /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
                   /\ Elems(s3.vOrd) \subseteq s3.vC
                   /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              <7>0. /\ LastDoneVictims(s1.vLive, cqq) = pp.inst
                    /\ LastVictims(pp.inst, sqq \o s1.held) = s1.vInst
                    /\ (\A q \in Elems(sqq \o s1.held) : q.t = "victims" => DistinctSeq(q.keys))
                    /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
                    /\ (\A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
                    /\ Elems(s1.vOrd) \subseteq s1.vC
                    /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                BY ONLY <6>0, Zenon
              <7> QED BY ONLY <7>0, <6>2
            <6>e2. /\ (\A k \in Elems(s3.vOrd) : \A r2 \in s3.vPin[k] : r2 \in pp.pins[k])
                   /\ (\A q \in Elems(sqq \o s3.held) :
                         q.t = "pin" => \A j \in 0..(q.n - 1) :
                            q.r \in s3.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s3.vOrd))
                   /\ (\A c \in Elems(cqq) :
                         c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                            c.q.r \in s3.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s3.vOrd))
                   /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                   /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                   /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s3.stale)
              <7>0. /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
                    /\ (\A q \in Elems(sqq \o s1.held) :
                          q.t = "pin" => \A j \in 0..(q.n - 1) :
                             q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
                    /\ (\A c \in Elems(cqq) :
                          c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                             c.q.r \in s1.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s1.vOrd))
                    /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                    /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                    /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
                BY ONLY <6>0, Zenon
              <7> QED BY ONLY <7>0, <6>2
            <6> QED BY ONLY <6>e1, <6>e2, <6>a, <6>b, <6>c, <6>d, Zenon
          <5>2. \A idx \in 1..Len(sqq \o s3.held) :
                  (sqq \o s3.held)[idx].t = "alloc" /\ FreshAt(s3, hh, (sqq \o s3.held)[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(sqq \o s3.held, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(sqq \o s3.held, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           (sqq \o s3.held)[j].t = "pin" =>
                              \A m \in 0..((sqq \o s3.held)[j].n - 1) : KeyAt((sqq \o s3.held)[j].r, m) \notin Elems(H)
                     /\ (idx > Len(sqq) =>
                            /\ \A k \in Elems(H) \cap Evictable(pp) :
                                  /\ s3.vPin[k] = {}
                                  /\ (k \in Elems(s3.vOrd)
                                      \/ \E j2 \in 1..Len(cqq) :
                                            /\ cqq[j2].t = "committed"
                                            /\ cqq[j2].q.k = k
                                            /\ s3.st[cqq[j2].q.r] \in {"wait", "done"})
                            /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                  AnsDropsKey(cqq[j], k) =>
                                     \E j2 \in (j + 1)..Len(cqq) :
                                        /\ cqq[j2].t = "committed"
                                        /\ cqq[j2].q.k = k
                                        /\ (k \in Evictable(pp) => s3.st[cqq[j2].q.r] \in {"wait", "done"}))
            <6>0. \A idx \in 1..Len(sqq \o s1.held) :
                    (sqq \o s1.held)[idx].t = "alloc" /\ FreshAt(s1, hh, (sqq \o s1.held)[idx].r) =>
                       LET H == LastVictims(pp.inst, SubSeq(sqq \o s1.held, 1, idx - 1)) IN
                       /\ SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                       /\ \A j \in 1..(idx - 1) :
                             (sqq \o s1.held)[j].t = "pin" =>
                                \A m \in 0..((sqq \o s1.held)[j].n - 1) : KeyAt((sqq \o s1.held)[j].r, m) \notin Elems(H)
                       /\ (idx > Len(sqq) =>
                              /\ \A k \in Elems(H) \cap Evictable(pp) :
                                    /\ s1.vPin[k] = {}
                                    /\ (k \in Elems(s1.vOrd)
                                        \/ \E j2 \in 1..Len(cqq) :
                                              /\ cqq[j2].t = "committed"
                                              /\ cqq[j2].q.k = k
                                              /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
                              /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                    AnsDropsKey(cqq[j], k) =>
                                       \E j2 \in (j + 1)..Len(cqq) :
                                          /\ cqq[j2].t = "committed"
                                          /\ cqq[j2].q.k = k
                                          /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"}))
              BY ONLY <4>0, Zenon DEF StaleMidAt
            <6>1. \A idx \in 1..Len(sqq \o s1.held) : (sqq \o s1.held)[idx].t = "alloc" => (sqq \o s1.held)[idx].r \in Req
              <7>0. sqq \o s1.held \in Seq(AllReqs)
                BY ONLY <4>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
              <7>1. \A idx \in 1..Len(sqq \o s1.held) : (sqq \o s1.held)[idx] \in AllReqs BY ONLY <7>0, ElementOfSeq
              <7> QED BY ONLY <7>1, AllReqsTag DEF AllocReqs
            <6>2. \A j2 \in 1..Len(cqq) : cqq[j2].t = "committed" => cqq[j2].q.r \in Req
              <7>0. cqq \in Seq(AllAns) BY ONLY <4>0 DEF SchedTypeInvAt, QueueType
              <7>1. \A j2 \in 1..Len(cqq) : cqq[j2] \in AllAns BY ONLY <7>0, ElementOfSeq
              <7> QED BY ONLY <7>1, AllAnsTag DEF CommitReqs
            <6> SUFFICES ASSUME NEW idx \in 1..Len(sqq \o s3.held),
                                (sqq \o s3.held)[idx].t = "alloc",
                                FreshAt(s3, hh, (sqq \o s3.held)[idx].r)
                         PROVE  LET H == LastVictims(pp.inst, SubSeq(sqq \o s3.held, 1, idx - 1)) IN
                                /\ SumSeq(SubSeq(sqq \o s3.held, 1, idx), AllocN)
                                   <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                                /\ \A j \in 1..(idx - 1) :
                                      (sqq \o s3.held)[j].t = "pin" =>
                                         \A m \in 0..((sqq \o s3.held)[j].n - 1) : KeyAt((sqq \o s3.held)[j].r, m) \notin Elems(H)
                                /\ (idx > Len(sqq) =>
                                       /\ \A k \in Elems(H) \cap Evictable(pp) :
                                             /\ s3.vPin[k] = {}
                                             /\ (k \in Elems(s3.vOrd)
                                                 \/ \E j2 \in 1..Len(cqq) :
                                                       /\ cqq[j2].t = "committed"
                                                       /\ cqq[j2].q.k = k
                                                       /\ s3.st[cqq[j2].q.r] \in {"wait", "done"})
                                       /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                             AnsDropsKey(cqq[j], k) =>
                                                \E j2 \in (j + 1)..Len(cqq) :
                                                   /\ cqq[j2].t = "committed"
                                                   /\ cqq[j2].q.k = k
                                                   /\ (k \in Evictable(pp) => s3.st[cqq[j2].q.r] \in {"wait", "done"}))
              OBVIOUS
            <6> DEFINE H == LastVictims(pp.inst, SubSeq(sqq \o s1.held, 1, idx - 1))
            <6>3. idx \in 1..Len(sqq \o s1.held) /\ (sqq \o s1.held)[idx].t = "alloc"
                  /\ FreshAt(s1, hh, (sqq \o s1.held)[idx].r)
              BY ONLY <4>s5, <6>1, <4>3, idx \in 1..Len(sqq \o s3.held),
                      (sqq \o s3.held)[idx].t = "alloc", FreshAt(s3, hh, (sqq \o s3.held)[idx].r)
            <6>4. /\ SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                  /\ (\A j \in 1..(idx - 1) : (sqq \o s1.held)[j].t = "pin" => \A m \in 0..((sqq \o s1.held)[j].n - 1) : KeyAt((sqq \o s1.held)[j].r, m) \notin Elems(H))
                  /\ (idx > Len(sqq) =>
                         /\ \A k \in Elems(H) \cap Evictable(pp) :
                               /\ s1.vPin[k] = {}
                               /\ (k \in Elems(s1.vOrd)
                                   \/ \E j2 \in 1..Len(cqq) :
                                         /\ cqq[j2].t = "committed"
                                         /\ cqq[j2].q.k = k
                                         /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
                         /\ \A j \in 1..Len(cqq), k \in pp.cached :
                               AnsDropsKey(cqq[j], k) =>
                                  \E j2 \in (j + 1)..Len(cqq) :
                                     /\ cqq[j2].t = "committed"
                                     /\ cqq[j2].q.k = k
                                     /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"}))
              BY ONLY <6>0, <6>3
            <6>5. s3.held = s1.held /\ s3.vPin = s1.vPin /\ s3.vOrd = s1.vOrd BY ONLY <4>s3, <4>s5, Zenon
            <6>hH. HIDE DEF H
            <6>6a. idx > Len(sqq) =>
                     \A k \in Elems(H) \cap Evictable(pp) :
                        /\ s3.vPin[k] = {}
                        /\ (k \in Elems(s3.vOrd)
                            \/ \E j2 \in 1..Len(cqq) :
                                  /\ cqq[j2].t = "committed"
                                  /\ cqq[j2].q.k = k
                                  /\ s3.st[cqq[j2].q.r] \in {"wait", "done"})
              <7>0. idx > Len(sqq) =>
                      \A k \in Elems(H) \cap Evictable(pp) :
                         /\ s1.vPin[k] = {}
                         /\ (k \in Elems(s1.vOrd)
                             \/ \E j2 \in 1..Len(cqq) :
                                   /\ cqq[j2].t = "committed"
                                   /\ cqq[j2].q.k = k
                                   /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
                BY ONLY <6>4, Zenon
              <7> QED BY ONLY <7>0, <6>2, <6>5, <5>0
            <6>6b. idx > Len(sqq) =>
                     \A j \in 1..Len(cqq), k \in pp.cached :
                        AnsDropsKey(cqq[j], k) =>
                           \E j2 \in (j + 1)..Len(cqq) :
                              /\ cqq[j2].t = "committed"
                              /\ cqq[j2].q.k = k
                              /\ (k \in Evictable(pp) => s3.st[cqq[j2].q.r] \in {"wait", "done"})
              <7>0. idx > Len(sqq) =>
                      \A j \in 1..Len(cqq), k \in pp.cached :
                         AnsDropsKey(cqq[j], k) =>
                            \E j2 \in (j + 1)..Len(cqq) :
                               /\ cqq[j2].t = "committed"
                               /\ cqq[j2].q.k = k
                               /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"})
                BY ONLY <6>4, Zenon
              <7> QED BY ONLY <7>0, <6>2, <5>0
            <6>6c. /\ SumSeq(SubSeq(sqq \o s3.held, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ (\A j \in 1..(idx - 1) : (sqq \o s3.held)[j].t = "pin" => \A m \in 0..((sqq \o s3.held)[j].n - 1) : KeyAt((sqq \o s3.held)[j].r, m) \notin Elems(H))
              <7>0. /\ SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                    /\ (\A j \in 1..(idx - 1) : (sqq \o s1.held)[j].t = "pin" => \A m \in 0..((sqq \o s1.held)[j].n - 1) : KeyAt((sqq \o s1.held)[j].r, m) \notin Elems(H))
                BY ONLY <6>4, Zenon
              <7> QED BY ONLY <7>0, <6>5
            <6> QED BY ONLY <6>5, <6>6a, <6>6b, <6>6c, Zenon DEF H
          <5> QED BY ONLY <5>1, <5>2, Zenon DEF StaleMidAt
        <4>m. SchedMidInvAt(s3, pp, x2, sqq, cqq, hh) BY ONLY <4>4, <4>5, <4>6, <4>7, Zenon DEF SchedMidInvAt
        <4> QED BY ONLY <1>1, <4>1, <4>m, <4>s3, <4>s4, <4>s5
      <3>3. CASE ~s1.infl[v]
        \* Applies ForgetDetachPres (plus incrementing preempts by 1).
        <4>1. v \notin xx.batch /\ (~\E q \in Elems(sqq \o s1.held) : q.t = "pin" /\ q.r = v)
              /\ (~\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = v)
          <5>0. ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq, v) /\ (s1.infl[v] <=> v \in xx.batch)
            BY ONLY <1>1, <3>1, Zenon DEF SchedMidInvAt, OwnerInvAt
          <5> QED BY ONLY <5>0, <3>3 DEF ReqRunInv
        <4> DEFINE fd == HandDetach([Forget(s1, v) EXCEPT !.st[v] = "wait"], xx, v)
        <4>2. /\ SchedMidInvAt(fd[1], pp, fd[2], sqq, cqq, hh)
              /\ fd[1].avail = s1.avail /\ fd[1].seen = s1.seen /\ fd[1].stale = s1.stale
              /\ fd[1].wA = s1.wA /\ fd[1].wE = s1.wE /\ fd[1].wH = s1.wH
              /\ fd[1].stores = s1.stores /\ fd[1].refused = s1.refused
              /\ fd[1].sched = s1.sched /\ fd[1].held = s1.held /\ fd[1].out = s1.out
              /\ fd[1].vLive = s1.vLive /\ fd[1].vInst = s1.vInst
              /\ Elems(s1.vOrd) \subseteq Elems(fd[1].vOrd)
              /\ fd[2].batch = xx.batch /\ fd[2].finished = xx.finished
              /\ fd[2].done = xx.done /\ fd[2].launched = xx.launched
          <5>0. HIDE DEF rest, cands, v, ends, s2, d, s3, x2
          <5>0a. SchedMidInvAt(s1, pp, xx, sqq, cqq, hh)
                 /\ s1.st[v] \in {"adm", "run", "drop"} /\ "wait" \in {"wait", "done"}
            BY ONLY <1>1, <3>1
          <5>1. LET res == HandDetach([Forget(s1, v) EXCEPT !.st[v] = "wait"], xx, v)
                IN  /\ SchedMidInvAt(res[1], pp, res[2], sqq, cqq, hh)
                    /\ res[1].avail = s1.avail /\ res[1].seen = s1.seen /\ res[1].stale = s1.stale
                    /\ res[1].wA = s1.wA /\ res[1].wE = s1.wE /\ res[1].wH = s1.wH
                    /\ res[1].stores = s1.stores /\ res[1].refused = s1.refused
                    /\ res[1].sched = s1.sched /\ res[1].held = s1.held /\ res[1].out = s1.out
                    /\ res[1].vLive = s1.vLive /\ res[1].vInst = s1.vInst
                    /\ Elems(s1.vOrd) \subseteq Elems(res[1].vOrd)
                    /\ res[2].batch = xx.batch /\ res[2].finished = xx.finished
                    /\ res[2].done = xx.done /\ res[2].launched = xx.launched
            BY ONLY <5>0a, <3>1, <4>1, ForgetDetachPres
          <5> QED BY ONLY <5>1, Zenon DEF fd
        <4>0. /\ SchedTypeInvAt(fd[1], pp, fd[2], sqq, cqq, hh)
              /\ StampInvAt(fd[1], pp, fd[2], sqq) /\ ObsMidAt(fd[1], hh)
              /\ OutInvAt(fd[1], pp, sqq, cqq) /\ StoreInvAt(fd[1], pp, sqq, cqq, hh)
              /\ OwnerInvAt(fd[1], pp, fd[2], sqq, cqq) /\ StaleMidAt(fd[1], pp, sqq, cqq, hh)
          BY ONLY <4>2 DEF SchedMidInvAt
        <4>3. s3 = [fd[1] EXCEPT !.preempts = s1.preempts + 1] /\ x2 = fd[2]
          <5> DEFINE u0 == Unpin(s1, v)
                     f0 == Forget(s1, v)
                     f1 == [f0 EXCEPT !.st[v] = "wait"]
          <5>1a. f0.preempts = s1.preempts /\ SchedPosShape(f0) /\ SchedRunShape(f0) /\ SchedCtrlShape(f0)
            <6>0. HIDE DEF rest, cands, v, ends, s2, d, s3, x2, fd
            <6>00. SchedTypeInvAt(s1, pp, xx, sqq, cqq, hh) BY ONLY <1>1 DEF SchedMidInvAt
            <6>0a. SchedPosShape(s1) BY ONLY <6>00 DEF SchedTypeInvAt, SchedPosType
            <6>0b. SchedRunShape(s1) BY ONLY <6>00 DEF SchedTypeInvAt, SchedRunType
            <6>0c. SchedCtrlShape(s1) BY ONLY <6>00 DEF SchedTypeInvAt, SchedCtrlType
            <6>1. u0.preempts = s1.preempts /\ SchedPosShape(u0) /\ SchedRunShape(u0) /\ SchedCtrlShape(u0)
              BY ONLY <6>0a, <6>0b, <6>0c DEF u0, Unpin, SchedPosShape, SchedRunShape, SchedCtrlShape
            <6>2. f0 = ForgetFields(u0, v) BY ONLY DEF f0, u0, Forget
            <6>3. HIDE DEF u0
            <6> QED BY ONLY <6>1, <6>2 DEF ForgetFields, SchedPosShape, SchedRunShape, SchedCtrlShape
          <5>1b. s2 = [f1 EXCEPT !.preempts = s1.preempts + 1] /\ SchedRunShape(f1) /\ SchedCtrlShape(f1)
            BY ONLY <2>2, <3>3, <5>1a DEF s2, f0, f1, SchedPosShape, SchedRunShape, SchedCtrlShape
          <5>1c. [s2 EXCEPT !.det[v] = TRUE] = [[f1 EXCEPT !.det[v] = TRUE] EXCEPT !.preempts = s1.preempts + 1]
            BY ONLY <5>1b DEF SchedRunShape, SchedCtrlShape
          <5>1d. fd[1] = [f1 EXCEPT !.det[v] = TRUE] /\ fd[2] = Hand(f1, [xx EXCEPT !.table[v] = {}], Detach(v))[2]
                 /\ d = <<[s2 EXCEPT !.det[v] = TRUE], Hand(s2, [xx EXCEPT !.table[v] = {}], Detach(v))[2]>>
            BY ONLY <2>2, <3>3, <5>1b, SchedAssumptions
               DEF d, fd, f0, f1, Design, HandDetach, Hand
          <5>1e. Hand(s2, [xx EXCEPT !.table[v] = {}], Detach(v))[2] = Hand(f1, [xx EXCEPT !.table[v] = {}], Detach(v))[2]
            BY ONLY SchedAssumptions DEF Design, Hand
          <5> QED BY ONLY <5>1c, <5>1d, <5>1e DEF s3, x2
        <4>h0. HIDE DEF rest, cands, v, ends, s2, d, s3, x2, fd
        <4>s1. s3.st = fd[1].st /\ s3.comp = fd[1].comp /\ s3.asked = fd[1].asked /\ s3.exp = fd[1].exp
               /\ s3.hit = fd[1].hit /\ s3.shr = fd[1].shr /\ s3.know = fd[1].know /\ SchedPosShape(s3)
          BY ONLY <4>0, <4>3 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
        <4>s2. s3.infl = fd[1].infl /\ s3.short = fd[1].short /\ s3.pend = fd[1].pend
               /\ s3.adm = fd[1].adm /\ s3.det = fd[1].det /\ SchedRunShape(s3)
          BY ONLY <4>0, <4>3 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
        <4>s3. s3.vC = fd[1].vC /\ s3.vPin = fd[1].vPin /\ s3.vOrd = fd[1].vOrd /\ s3.vInst = fd[1].vInst
               /\ s3.vLive = fd[1].vLive /\ s3.vH = fd[1].vH /\ s3.refused = fd[1].refused /\ s3.stores = fd[1].stores /\ SchedCacheShape(s3)
          BY ONLY <4>0, <4>3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
        <4>s4. s3.wA = fd[1].wA /\ s3.wE = fd[1].wE /\ s3.wH = fd[1].wH
               /\ s3.avail = fd[1].avail /\ s3.seen = fd[1].seen /\ s3.stale = fd[1].stale /\ SchedCapShape(s3)
          BY ONLY <4>0, <4>3 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
        <4>s5. s3.held = fd[1].held /\ s3.out = fd[1].out /\ s3.preempts = s1.preempts + 1
               /\ s3.sched = fd[1].sched /\ s3.idle = fd[1].idle /\ SchedCtrlShape(s3)
          BY ONLY <4>0, <4>3 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
        <4>4. SchedTypeInvAt(s3, pp, x2, sqq, cqq, hh)
          <5>1. SchedPosType(s3) BY <4>0, <4>3, <4>s1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
          <5>2. SchedRunType(s3) BY <4>0, <4>3, <4>s2 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
          <5>3. SchedCacheType(s3) BY <4>0, <4>3, <4>s3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
          <5>4. SchedCapType(s3) BY <4>0, <4>3, <4>s4 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
          <5>5. SchedCtrlType(s3) BY ONLY <1>1, <3>p, <4>0, <4>s5, SchedAssumptions DEF Sizes, SchedMidInvAt, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
          <5>6. QueueType(s3, pp, x2, sqq, cqq) BY ONLY <4>0, <4>3, <4>s5 DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <4>0, <4>3, <5>1, <5>2, <5>3, <5>4, <5>5, <5>6 DEF SchedTypeInvAt
        <4>5. StampInvAt(s3, pp, x2, sqq) /\ ObsMidAt(s3, hh) /\ OutInvAt(s3, pp, sqq, cqq) /\ StoreInvAt(s3, pp, sqq, cqq, hh)
          <5>1. StampInvAt(s3, pp, x2, sqq) BY ONLY <4>0, <4>3, <4>s5, Zenon DEF StampInvAt
          <5>2. ObsMidAt(s3, hh) BY ONLY <4>0, <4>s4, <4>s5, Zenon DEF ObsMidAt
          <5>3. OutInvAt(s3, pp, sqq, cqq) BY ONLY <4>0, <4>s5, Zenon DEF OutInvAt
          <5>4. StoreInvAt(s3, pp, sqq, cqq, hh) BY ONLY <4>0, <4>s3, <4>s5, StoreInvCong
          <5> QED BY ONLY <5>1, <5>2, <5>3, <5>4
        <4>6. OwnerInvAt(s3, pp, x2, sqq, cqq)
          <5>0. s3.held = fd[1].held /\ x2 = fd[2] /\ (\A r2 \in Req : End(s3, r2) = End(fd[1], r2))
            BY ONLY <4>3, <4>s1, <4>s5, EndCong
          <5>1. \A r2 \in Req : s3.st[r2] \in {"wait", "done"} => ReqIdleInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            <6>0. \A r2 \in Req : fd[1].st[r2] \in {"wait", "done"} => ReqIdleInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <4>s1, <4>s2, <5>0, ReqIdleCong
          <5>2. \A r2 \in Req : s3.st[r2] = "adm" => ReqAdmInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            <6>0. \A r2 \in Req : fd[1].st[r2] = "adm" => ReqAdmInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <4>s1, <4>s2, <5>0, ReqAdmCong
          <5>3. \A r2 \in Req : s3.st[r2] \in {"run", "drop"} => ReqRunInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            <6>0. \A r2 \in Req : fd[1].st[r2] \in {"run", "drop"} => ReqRunInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <4>s1, <4>s2, <5>0, ReqRunCong
          <5> QED BY ONLY <4>0, <4>s1, <4>s2, <5>0, <5>1, <5>2, <5>3, Zenon DEF OwnerInvAt
        <4>7. StaleMidAt(s3, pp, sqq, cqq, hh)
          BY ONLY <4>0, <4>s1, <4>s3, <4>s4, <4>s5, StaleMidCong
        <4>m. SchedMidInvAt(s3, pp, x2, sqq, cqq, hh) BY ONLY <4>4, <4>5, <4>6, <4>7, Zenon DEF SchedMidInvAt
        <4> QED BY ONLY <1>1, <4>2, <4>3, <4>m, <4>s3, <4>s4, <4>s5
      <3>h. HIDE DEF rest, cands, v, ends, s2, d, s3, x2
      <3> QED BY ONLY <3>2, <3>3
    <2>h. HIDE DEF rest, cands, v, ends, s2, d, s3, x2
    <2> QED BY ONLY <2>1, <2>2
  <1>h2. HIDE DEF rest, cands, v, ends, s2, d, s3, x2
  <1>3. \* Step 3: setting `short[r]` only touches `short[r] \in Nat`.
        /\ SchedMidInvAt(s4, pp, x2, sqq, cqq, hh)
        /\ s4.avail = ss.avail /\ s4.seen = ss.seen /\ s4.stale = ss.stale
        /\ s4.wA = ss.wA /\ s4.wE = ss.wE /\ s4.wH = ss.wH
        /\ s4.stores = ss.stores /\ s4.refused = ss.refused
        /\ s4.sched = ss.sched /\ s4.out = ss.out
        /\ s4.vLive = ss.vLive /\ s4.vInst = ss.vInst
        /\ Elems(ss.vOrd) \subseteq Elems(s4.vOrd)
        /\ SumSeq(sqq \o s4.held, AllocN) = SumSeq(sqq \o ss.held, AllocN)
    <2>1. CASE s3.st[r] = "run"
      <3>0. /\ SchedTypeInvAt(s3, pp, x2, sqq, cqq, hh)
            /\ StampInvAt(s3, pp, x2, sqq) /\ ObsMidAt(s3, hh)
            /\ OutInvAt(s3, pp, sqq, cqq) /\ StoreInvAt(s3, pp, sqq, cqq, hh)
            /\ OwnerInvAt(s3, pp, x2, sqq, cqq) /\ StaleMidAt(s3, pp, sqq, cqq, hh)
        BY ONLY <1>2 DEF SchedMidInvAt
      <3>s0. s4 = [s3 EXCEPT !.short[r] = Max(1, Needed(s3, r))] BY ONLY <2>1 DEF s4
      <3>h0. HIDE DEF s4
      <3>s1. s4.st = s3.st /\ s4.comp = s3.comp /\ s4.asked = s3.asked /\ s4.exp = s3.exp
             /\ s4.hit = s3.hit /\ s4.shr = s3.shr /\ s4.know = s3.know /\ SchedPosShape(s4)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2. s4.infl = s3.infl /\ s4.short = [s3.short EXCEPT ![r] = Max(1, Needed(s3, r))]
             /\ s4.pend = s3.pend /\ s4.adm = s3.adm /\ s4.det = s3.det /\ SchedRunShape(s4)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s3. s4.vC = s3.vC /\ s4.vPin = s3.vPin /\ s4.vOrd = s3.vOrd /\ s4.vInst = s3.vInst
             /\ s4.vLive = s3.vLive /\ s4.vH = s3.vH /\ s4.refused = s3.refused /\ s4.stores = s3.stores /\ SchedCacheShape(s4)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s4. s4.wA = s3.wA /\ s4.wE = s3.wE /\ s4.wH = s3.wH
             /\ s4.avail = s3.avail /\ s4.seen = s3.seen /\ s4.stale = s3.stale /\ SchedCapShape(s4)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s5. s4.held = s3.held /\ s4.out = s3.out /\ s4.preempts = s3.preempts
             /\ s4.sched = s3.sched /\ s4.idle = s3.idle /\ SchedCtrlShape(s4)
        BY ONLY <3>0, <3>s0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>1. Max(1, Needed(s3, r)) \in Nat
        BY ONLY <3>0, r \in Req, ReqProp, MaxTProp DEF SchedTypeInvAt, SchedPosType, Needed, Max
      <3>2. SchedTypeInvAt(s4, pp, x2, sqq, cqq, hh)
        <4>1. SchedPosType(s4) BY <3>0, <2>1, <3>s1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
        <4>2. SchedRunType(s4) BY <3>0, <2>1, <3>s2, <3>1 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
        <4>3. SchedCacheType(s4) BY <3>0, <2>1, <3>s3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
        <4>4. SchedCapType(s4) BY <3>0, <2>1, <3>s4 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
        <4>5. SchedCtrlType(s4) BY <3>0, <2>1, <3>s5 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
        <4>6. QueueType(s4, pp, x2, sqq, cqq) BY ONLY <3>0, <3>s5 DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <3>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6 DEF SchedTypeInvAt
      <3>3. StampInvAt(s4, pp, x2, sqq) /\ ObsMidAt(s4, hh) /\ OutInvAt(s4, pp, sqq, cqq) /\ StoreInvAt(s4, pp, sqq, cqq, hh)
        <4>1. StampInvAt(s4, pp, x2, sqq) BY ONLY <3>0, <3>s5, Zenon DEF StampInvAt
        <4>2. ObsMidAt(s4, hh) BY ONLY <3>0, <3>s4, <3>s5, Zenon DEF ObsMidAt
        <4>3. OutInvAt(s4, pp, sqq, cqq) BY ONLY <3>0, <3>s5, Zenon DEF OutInvAt
        <4>4. StoreInvAt(s4, pp, sqq, cqq, hh) BY ONLY <3>0, <3>s3, <3>s5, StoreInvCong
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>4. OwnerInvAt(s4, pp, x2, sqq, cqq)
        <4>0. s4.held = s3.held /\ (\A r2 \in Req : End(s4, r2) = End(s3, r2))
          BY ONLY <3>s1, <3>s5, EndCong
        <4>1. \A r2 \in Req : s4.st[r2] \in {"wait", "done"} => ReqIdleInv(s4, pp, x2, sqq \o s4.held, cqq, r2)
          <5>0. \A r2 \in Req : s3.st[r2] \in {"wait", "done"} => ReqIdleInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            BY ONLY <3>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <3>s1, <3>s2, <4>0, ReqIdleCong
        <4>2. \A r2 \in Req : s4.st[r2] = "adm" => ReqAdmInv(s4, pp, x2, sqq \o s4.held, cqq, r2)
          <5>0. \A r2 \in Req : s3.st[r2] = "adm" => ReqAdmInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            BY ONLY <3>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <3>s1, <3>s2, <4>0, ReqAdmCong
        <4>3. \A r2 \in Req : s4.st[r2] \in {"run", "drop"} => ReqRunInv(s4, pp, x2, sqq \o s4.held, cqq, r2)
          <5>0. \A r2 \in Req : s3.st[r2] \in {"run", "drop"} => ReqRunInv(s3, pp, x2, sqq \o s3.held, cqq, r2)
            BY ONLY <3>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <3>s1, <3>s2, <4>0, ReqRunCong
        <4> QED BY ONLY <3>0, <3>s1, <3>s2, <4>0, <4>1, <4>2, <4>3, Zenon DEF OwnerInvAt
      <3>5. StaleMidAt(s4, pp, sqq, cqq, hh)
        BY ONLY <3>0, <3>s1, <3>s3, <3>s4, <3>s5, StaleMidCong
      <3>m. SchedMidInvAt(s4, pp, x2, sqq, cqq, hh) BY ONLY <3>2, <3>3, <3>4, <3>5, Zenon DEF SchedMidInvAt
      <3> QED BY ONLY <1>2, <3>m, <3>s3, <3>s4, <3>s5
    <2>2. CASE s3.st[r] # "run"
      <3>1. s4 = s3 BY ONLY <2>2 DEF s4
      <3> QED BY ONLY <1>2, <3>1
    <2> QED BY <2>1, <2>2
  <1> QED BY ONLY <1>eq, <1>2, <1>3

-----------------------------------------------------------------------------
(* Stage 1: `ApplyOutputs` preserves `SchedMidInvAt` and clears `finished`. *)

LEMMA ApplyRowPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh, NEW r \in Req,
         SchedMidInvAt(ss, pp, xx, sqq, cqq, hh),
         r \in xx.batch, xx.finished, xx.done = xx.launched
  PROVE  LET ar == ApplyRow(ss, xx, r)
             rem == xx.batch \ {r}
             xx2 == [ar[2] EXCEPT !.batch = rem, !.finished = (rem # {})]
         IN  /\ SchedMidInvAt(ar[1], pp, xx2, sqq, cqq, hh)
             /\ ar[2].batch = xx.batch /\ ar[2].finished = xx.finished
             /\ ar[2].done = xx.done /\ ar[2].launched = xx.launched
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE b == ss.comp[r] - 1
             s1 == [ss EXCEPT !.infl[r] = FALSE]
             rem == xx.batch \ {r}
             xRem == [xx EXCEPT !.batch = rem, !.finished = (rem # {})]
             ar == ApplyRow(ss, xx, r)
             xx2 == [ar[2] EXCEPT !.batch = rem, !.finished = (rem # {})]
  <1>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh)
        /\ StampInvAt(ss, pp, xx, sqq)
        /\ ObsMidAt(ss, hh)
        /\ OutInvAt(ss, pp, sqq, cqq)
        /\ StoreInvAt(ss, pp, sqq, cqq, hh)
        /\ OwnerInvAt(ss, pp, xx, sqq, cqq)
        /\ StaleMidAt(ss, pp, sqq, cqq, hh)
    BY DEF SchedMidInvAt
  <1>a. /\ ss.st[r] \in {"run", "drop"}
        /\ ss.comp[r] \in 0..MaxT /\ ss.comp[r] >= 1 /\ ss.comp[r] <= Total[r]
        /\ b \in Nat /\ b \in ss.know[r] /\ b >= ss.shr[r]
        /\ ss.infl[r]
    <2>1. ss.st[r] \in {"run", "drop"} /\ ss.comp[r] >= 1 /\ b \in ss.know[r] /\ b >= ss.shr[r] /\ ss.infl[r]
      BY ONLY <1>0, r \in Req, r \in xx.batch DEF OwnerInvAt, b
    <2>2. ss.comp[r] \in 0..MaxT /\ b \in Nat
      BY ONLY <1>0, <2>1, r \in Req, MaxTProp DEF SchedTypeInvAt, SchedPosType, b
    <2>3. ss.comp[r] <= Total[r]
      <3>0. ReqRunInv(ss, pp, xx, sqq \o ss.held, cqq, r) BY ONLY <1>0, <2>1, r \in Req, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>0, Zenon DEF ReqRunInv
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1>b. SchedMidInvAt(s1, pp, xRem, sqq, cqq, hh)
        /\ r \notin xRem.batch /\ s1.st[r] = ss.st[r] /\ s1.comp[r] = ss.comp[r]
        /\ s1.shr[r] = ss.shr[r] /\ s1.know[r] = ss.know[r]
        /\ xRem.launched = xx.launched /\ xRem.done = xx.done
    <2>s1. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
           /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s2. s1.infl = [ss.infl EXCEPT ![r] = FALSE] /\ s1.short = ss.short /\ s1.pend = ss.pend
           /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s3. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
           /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s4. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
           /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s5. s1.held = ss.held /\ s1.out = ss.out /\ s1.preempts = ss.preempts
           /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>x. xRem.launched = xx.launched /\ xRem.done = xx.done /\ xRem.batch = rem
          /\ xRem.finished = (rem # {}) /\ xRem.table = xx.table /\ xRem.stamping = xx.stamping /\ ExecShape(xRem)
      BY ONLY <1>0 DEF SchedTypeInvAt, ExecType, ExecShape
    <2>h0. HIDE DEF s1, xRem, ar, xx2
    <2>pt. ~s1.infl[r] /\ \A r2 \in Req : r2 # r => s1.infl[r2] = ss.infl[r2]
      BY ONLY <1>0, <2>s2, r \in Req DEF SchedTypeInvAt, SchedRunType
    <2>1. SchedTypeInvAt(s1, pp, xRem, sqq, cqq, hh)
      <3>1. SchedPosType(s1) BY <1>0, <2>s1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>2. SchedRunType(s1) BY <1>0, <2>s2 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>3. SchedCacheType(s1) BY <1>0, <2>s3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>4. SchedCapType(s1) BY <1>0, <2>s4 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>5. SchedCtrlType(s1) BY <1>0, <2>s5 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>6. ExecType(xRem) BY <1>0, <2>x DEF SchedTypeInvAt, ExecType, ExecShape
      <3>7. QueueType(s1, pp, xRem, sqq, cqq) BY ONLY <1>0, <2>s5, <2>x DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <3>7 DEF SchedTypeInvAt
    <2>2. StampInvAt(s1, pp, xRem, sqq) /\ ObsMidAt(s1, hh) /\ OutInvAt(s1, pp, sqq, cqq) /\ StoreInvAt(s1, pp, sqq, cqq, hh)
      <3>1. StampInvAt(s1, pp, xRem, sqq) BY ONLY <1>0, <2>s5, <2>x, Zenon DEF StampInvAt
      <3>2. ObsMidAt(s1, hh) BY ONLY <1>0, <2>s4, <2>s5, Zenon DEF ObsMidAt
      <3>3. OutInvAt(s1, pp, sqq, cqq) BY ONLY <1>0, <2>s5, Zenon DEF OutInvAt
      <3>4. StoreInvAt(s1, pp, sqq, cqq, hh) BY ONLY <1>0, <2>s3, <2>s5, StoreInvCong
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>3. OwnerInvAt(s1, pp, xRem, sqq, cqq)
      <3>0. s1.held = ss.held /\ xRem.stamping = xx.stamping /\ (\A r2 \in Req : End(s1, r2) = End(ss, r2))
        BY ONLY <2>s1, <2>s5, <2>x, EndCong
      <3>1. \A r2 \in Req : s1.infl[r2] <=> r2 \in xRem.batch
        <4>0. \A r2 \in Req : ss.infl[r2] <=> r2 \in xx.batch BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <2>pt, <2>x, r \in Req
      <3>2. \A r2 \in Req : CommitUnique(pp, xRem, sqq \o s1.held, r2)
        <4>0. \A r2 \in Req : CommitUnique(pp, xx, sqq \o ss.held, r2) BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <3>0, <2>x DEF CommitUnique
      <3>3. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
        <4>0. \A r2 \in Req : ss.st[r2] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, sqq \o ss.held, cqq, r2)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s1, pp, xRem, sqq \o s1.held, cqq, r2) OBVIOUS
        <4>1. r2 # r /\ s1.infl[r2] = ss.infl[r2] BY ONLY <1>a, <2>s1, <2>pt, r2 \in Req, s1.st[r2] \in {"wait", "done"}
        <4>2. ReqIdleInv(ss, pp, xx, sqq \o ss.held, cqq, r2) BY ONLY <4>0, <2>s1, r2 \in Req, s1.st[r2] \in {"wait", "done"}
        <4> QED BY ONLY <4>1, <4>2, <2>s1, <2>s2, <3>0, ReqIdleCong
      <3>4. \A r2 \in Req : s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
        <4>0. \A r2 \in Req : ss.st[r2] = "adm" => ReqAdmInv(ss, pp, xx, sqq \o ss.held, cqq, r2)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] = "adm"
                     PROVE  ReqAdmInv(s1, pp, xRem, sqq \o s1.held, cqq, r2) OBVIOUS
        <4>1. r2 # r /\ s1.infl[r2] = ss.infl[r2] BY ONLY <1>a, <2>s1, <2>pt, r2 \in Req, s1.st[r2] = "adm"
        <4>2. ReqAdmInv(ss, pp, xx, sqq \o ss.held, cqq, r2) BY ONLY <4>0, <2>s1, r2 \in Req, s1.st[r2] = "adm"
        <4> QED BY ONLY <4>1, <4>2, <2>s1, <2>s2, <3>0, ReqAdmCong
      <3>5. \A r2 \in Req : s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
        <4>0. \A r2 \in Req : ss.st[r2] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, sqq \o ss.held, cqq, r2)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"run", "drop"}
                     PROVE  ReqRunInv(s1, pp, xRem, sqq \o s1.held, cqq, r2) OBVIOUS
        <4>1. End(s1, r2) = End(ss, r2) /\ ReqRunInv(ss, pp, xx, sqq \o ss.held, cqq, r2)
          BY ONLY <4>0, <2>s1, <3>0, r2 \in Req, s1.st[r2] \in {"run", "drop"}
        <4> QED BY ONLY <4>1, <2>s1, <2>s2, <3>0, ReqRunCong
      <3>6. /\ (\A r2 \in xRem.batch : s1.st[r2] \in {"run", "drop"} /\ s1.comp[r2] >= 1
                                       /\ (s1.comp[r2] - 1) \in s1.know[r2] /\ (s1.comp[r2] - 1) >= s1.shr[r2])
            /\ (xRem.finished => xRem.batch # {} /\ xRem.done = xRem.launched)
            /\ (~xRem.finished /\ xRem.batch # {} => xRem.done < xRem.launched)
        <4>0. \A r2 \in xx.batch : ss.st[r2] \in {"run", "drop"} /\ ss.comp[r2] >= 1
                                   /\ (ss.comp[r2] - 1) \in ss.know[r2] /\ (ss.comp[r2] - 1) >= ss.shr[r2]
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <2>s1, <2>x, xx.done = xx.launched
      <3> QED BY ONLY <1>0, <2>s1, <2>x, <3>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, Zenon DEF OwnerInvAt
    <2>4. StaleMidAt(s1, pp, sqq, cqq, hh)
      BY ONLY <1>0, <2>s1, <2>s3, <2>s4, <2>s5, StaleMidCong
    <2>m. SchedMidInvAt(s1, pp, xRem, sqq, cqq, hh) BY ONLY <2>1, <2>2, <2>3, <2>4, Zenon DEF SchedMidInvAt
    <2> QED BY ONLY <2>m, <2>s1, <2>x
  <1>1. CASE ss.st[r] = "drop"
    \* ApplyRow detaches `r` and returns it to `"wait"`.
    <2>1. (~\E q \in Elems(sqq \o s1.held) : q.t = "pin" /\ q.r = r)
          /\ (~\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r)
      <3>0. ReqRunInv(s1, pp, xRem, sqq \o s1.held, cqq, r) BY ONLY <1>b, <1>1, r \in Req, Zenon DEF SchedMidInvAt, OwnerInvAt
      <3> QED BY ONLY <3>0 DEF ReqRunInv
    <2> DEFINE fd == HandDetach([Forget(s1, r) EXCEPT !.st[r] = "wait"], xRem, r)
    <2>2. SchedMidInvAt(fd[1], pp, fd[2], sqq, cqq, hh)
      <3>0. HIDE DEF b, s1, rem, xRem, ar, xx2
      <3> QED BY ONLY <1>b, <1>1, <2>1, r \in Req, ForgetDetachPres DEF fd
    <2>3. ar[1] = fd[1] /\ xx2 = fd[2]
          /\ ar[2].batch = xx.batch /\ ar[2].finished = xx.finished
          /\ ar[2].done = xx.done /\ ar[2].launched = xx.launched
      <3>1. s1.st[r] = "drop" BY ONLY <1>b, <1>1
      <3>2. ar = HandDetach([Forget(s1, r) EXCEPT !.st[r] = "wait"], xx, r)
        BY ONLY <3>1 DEF ar, ApplyRow, s1
      <3>3. ar[1] = fd[1]
        BY ONLY <3>2, SchedAssumptions DEF fd, Design, HandDetach, Hand
      <3>4. xx2 = fd[2] /\ ar[2].batch = xx.batch /\ ar[2].finished = xx.finished
            /\ ar[2].done = xx.done /\ ar[2].launched = xx.launched
        BY ONLY <1>0, <3>2, SchedAssumptions DEF fd, xx2, xRem, Design, HandDetach, Hand, SchedTypeInvAt, ExecType, ExecShape
      <3> QED BY ONLY <3>3, <3>4
    <2> QED BY ONLY <2>2, <2>3
  <1>2. CASE ss.st[r] = "run"
    <2> DEFINE committing == b < Prompt[r]
               c == IF committing
                    THEN Hand([s1 EXCEPT !.shr[r] = b + 1], xRem, Commit(r, b, KeyAt(r, b)))
                    ELSE <<s1, xRem>>
    <2>1. \* Committing (if `b < Prompt[r]`) preserves `SchedMidInvAt`.
          /\ SchedMidInvAt(c[1], pp, c[2], sqq, cqq, hh)
          /\ c[1].st[r] = "run" /\ c[1].comp[r] = ss.comp[r] /\ r \notin c[2].batch
          /\ c[2].batch = xRem.batch /\ c[2].finished = xRem.finished
          /\ c[2].done = xx.done /\ c[2].launched = xx.launched
      <3>1. CASE ~committing BY ONLY <1>b, <1>2, <3>1
      <3>2. CASE committing
        <4> DEFINE comQ == [Commit(r, b, KeyAt(r, b)) EXCEPT !.min = xx.launched]
                   sC == [s1 EXCEPT !.shr[r] = b + 1]
                   xC == [xRem EXCEPT !.stamping = Append(@, comQ)]
        <4>0. /\ SchedTypeInvAt(s1, pp, xRem, sqq, cqq, hh)
              /\ StampInvAt(s1, pp, xRem, sqq) /\ ObsMidAt(s1, hh)
              /\ OutInvAt(s1, pp, sqq, cqq) /\ StoreInvAt(s1, pp, sqq, cqq, hh)
              /\ OwnerInvAt(s1, pp, xRem, sqq, cqq) /\ StaleMidAt(s1, pp, sqq, cqq, hh)
          BY ONLY <1>b DEF SchedMidInvAt
        <4>a. c[1] = sC /\ c[2] = xC
              /\ comQ \in CommitReqs /\ comQ \in StampedReqSet /\ comQ.t = "commit" /\ comQ.r = r
              /\ comQ.at = b /\ comQ.k = KeyAt(r, b) /\ comQ.min = xx.launched /\ comQ.t # "release"
          <5>1. b \in 0..(Prompt[r] - 1) /\ KeyAt(r, b) \in Keys
            BY ONLY <1>a, <3>2, r \in Req, ReqProp, KeyAtProp DEF committing
          <5> QED BY ONLY <1>b, <4>0, <1>a, <3>2, <5>1, r \in Req, ReqProp, MaxTProp, SchedAssumptions
                  DEF c, sC, xC, comQ, Design, Hand, Commit, CommitReqs, StampedReqSet, SchedTypeInvAt, ExecType, ExecShape, Pos
        <4>s1. sC.st = s1.st /\ sC.comp = s1.comp /\ sC.asked = s1.asked /\ sC.exp = s1.exp
               /\ sC.hit = s1.hit /\ sC.shr = [s1.shr EXCEPT ![r] = b + 1] /\ sC.know = s1.know /\ SchedPosShape(sC)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
        <4>s2. sC.infl = s1.infl /\ sC.short = s1.short /\ sC.pend = s1.pend
               /\ sC.adm = s1.adm /\ sC.det = s1.det /\ SchedRunShape(sC)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
        <4>s3. sC.vC = s1.vC /\ sC.vPin = s1.vPin /\ sC.vOrd = s1.vOrd /\ sC.vInst = s1.vInst
               /\ sC.vLive = s1.vLive /\ sC.vH = s1.vH /\ sC.refused = s1.refused /\ sC.stores = s1.stores /\ SchedCacheShape(sC)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
        <4>s4. sC.wA = s1.wA /\ sC.wE = s1.wE /\ sC.wH = s1.wH
               /\ sC.avail = s1.avail /\ sC.seen = s1.seen /\ sC.stale = s1.stale /\ SchedCapShape(sC)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
        <4>s5. sC.held = s1.held /\ sC.out = s1.out /\ sC.preempts = s1.preempts
               /\ sC.sched = s1.sched /\ sC.idle = s1.idle /\ SchedCtrlShape(sC)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
        <4>x. xC.launched = xRem.launched /\ xC.done = xRem.done /\ xC.batch = xRem.batch
              /\ xC.finished = xRem.finished /\ xC.table = xRem.table /\ xC.stamping = Append(xRem.stamping, comQ) /\ ExecShape(xC)
          BY ONLY <4>0 DEF SchedTypeInvAt, ExecType, ExecShape
        <4>h0. HIDE DEF comQ, sC, xC, c, s1, xRem, ar, xx2
        <4>b. xC.stamping \in Seq(StampedReqSet) /\ Len(xRem.stamping) \in Nat
              /\ Len(xC.stamping) = Len(xRem.stamping) + 1
              /\ (\A i \in 1..Len(xRem.stamping) : xC.stamping[i] = xRem.stamping[i])
              /\ xC.stamping[Len(xRem.stamping) + 1] = comQ
              /\ Elems(xC.stamping) = Elems(xRem.stamping) \cup {comQ}
          BY ONLY <4>0, <4>a, <4>x, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, ExecType
        <4>1. SchedTypeInvAt(sC, pp, xC, sqq, cqq, hh)
          <5>1. b + 1 \in 0..MaxT BY ONLY <1>a, r \in Req, ReqProp, MaxTProp DEF b
          <5>2. SchedPosType(sC) BY <4>0, <4>s1, <5>1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
          <5>3. SchedRunType(sC) BY <4>0, <4>s2 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
          <5>4. SchedCacheType(sC) BY <4>0, <4>s3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
          <5>5. SchedCapType(sC) BY <4>0, <4>s4 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
          <5>6. SchedCtrlType(sC) BY <4>0, <4>s5 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
          <5>7. ExecType(xC) BY <4>0, <4>x, <4>b DEF SchedTypeInvAt, ExecType, ExecShape
          <5>8. QueueType(sC, pp, xC, sqq, cqq) BY ONLY <4>0, <4>a, <4>s5, <4>b DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <4>0, <5>2, <5>3, <5>4, <5>5, <5>6, <5>7, <5>8 DEF SchedTypeInvAt
        <4>2. StampInvAt(sC, pp, xC, sqq) /\ ObsMidAt(sC, hh) /\ OutInvAt(sC, pp, sqq, cqq)
              /\ StoreInvAt(sC, pp, sqq, cqq, hh)
          <5>1. StampInvAt(sC, pp, xC, sqq)
            <6>1. xx.launched \in Nat BY ONLY <1>b, <4>0 DEF SchedTypeInvAt, ExecType
            <6> QED BY ONLY <1>b, <4>0, <4>a, <4>s5, <4>x, <4>b, <6>1 DEF StampInvAt, Stamped
          <5>2a. ObsMidAt(sC, hh) BY ONLY <4>0, <4>s4, <4>s5, Zenon DEF ObsMidAt
          <5>2b. OutInvAt(sC, pp, sqq, cqq) BY ONLY <4>0, <4>s5, Zenon DEF OutInvAt
          <5>2c. StoreInvAt(sC, pp, sqq, cqq, hh) BY ONLY <4>0, <4>s3, <4>s5, StoreInvCong
          <5> QED BY ONLY <5>1, <5>2a, <5>2b, <5>2c
        <4>3. OwnerInvAt(sC, pp, xC, sqq, cqq)
          <5>0. sC.held = s1.held /\ (\A r2 \in Req : End(sC, r2) = End(s1, r2))
            BY ONLY <4>s1, <4>s5, EndCong
          <5>pt. sC.shr[r] = b + 1 /\ \A r2 \in Req : r2 # r => sC.shr[r2] = s1.shr[r2]
            BY ONLY <4>0, <4>s1, r \in Req DEF SchedTypeInvAt, SchedPosType
          <5>1. \A q \in Elems(xRem.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer :
                  q.t = "commit" /\ q.r = r => q.at \in Nat /\ q.at < b
            <6>0. ReqRunInv(s1, pp, xRem, sqq \o s1.held, cqq, r) BY ONLY <1>b, <4>0, <1>2, r \in Req, Zenon DEF OwnerInvAt
            <6>1. \A q \in Elems(xRem.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer :
                    q.t = "commit" /\ q.r = r => q.at < s1.shr[r]
              BY ONLY <6>0, Zenon DEF ReqRunInv
            <6>2. s1.shr[r] \in Nat /\ \A q \in Elems(xRem.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer :
                    q.t = "commit" => q.at \in Nat
              <7>1. s1.shr[r] \in Nat BY ONLY <4>0, r \in Req, MaxTProp DEF SchedTypeInvAt, SchedPosType
              <7>2. Elems(xRem.stamping) \subseteq StampedReqSet /\ Elems(sqq \o s1.held) \subseteq AllReqs /\ pp.defer \subseteq StampedReqSet
                BY ONLY <4>0, ConcatProperties, ElemsSubset DEF SchedTypeInvAt, SchedCtrlType, PoolType, ExecType, QueueType
              <7> QED BY ONLY <7>1, <7>2, AllReqsTag DEF StampedReqSet, CommitReqs, ReleaseReqs, DetachReqs
            <6> QED BY ONLY <6>1, <6>2, <1>a, <1>b
          <5>2. \A r2 \in Req : CommitUnique(pp, xC, sqq \o sC.held, r2)
            <6>0. \A r2 \in Req : CommitUnique(pp, xRem, sqq \o s1.held, r2) BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6>1. CommitUnique(pp, xC, sqq \o sC.held, r)
              BY ONLY <6>0, <5>0, <5>1, <1>a, <3>2, <4>a, <4>b, r \in Req DEF CommitUnique, Elems
            <6>2. \A r2 \in Req : r2 # r => CommitUnique(pp, xC, sqq \o sC.held, r2)
              BY ONLY <6>0, <5>0, <4>a, <4>b DEF CommitUnique
            <6> QED BY ONLY <6>1, <6>2
          <5>3. \A r2 \in Req : r2 # r => ~HasReq(comQ, r2)
            BY ONLY <4>a DEF HasReq
          <5>4. \A r2 \in Req : sC.st[r2] \in {"wait", "done"} => ReqIdleInv(sC, pp, xC, sqq \o sC.held, cqq, r2)
            <6>0. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6> SUFFICES ASSUME NEW r2 \in Req, sC.st[r2] \in {"wait", "done"}
                         PROVE  ReqIdleInv(sC, pp, xC, sqq \o sC.held, cqq, r2) OBVIOUS
            <6>1. r2 # r /\ sC.shr[r2] = s1.shr[r2] /\ ReqIdleInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
              BY ONLY <6>0, <1>b, <1>2, <4>s1, <5>pt, r2 \in Req, sC.st[r2] \in {"wait", "done"}
            <6>2. CASE ~s1.det[r2]
              <7>0. (\A i \in Pos : pp.pos[r2][i] = None)
                    /\ (~\E q \in Elems(xRem.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer : HasReq(q, r2))
                    /\ (~\E c0 \in Elems(cqq) : HasReq(c0.q, r2))
                BY ONLY <6>1, <6>2, Zenon DEF ReqIdleInv
              <7>1. ~\E q \in Elems(xC.stamping) \cup Elems(sqq \o sC.held) \cup pp.defer : HasReq(q, r2)
                BY ONLY <7>0, <4>b, <5>0, <5>3, <6>1, r2 \in Req
              <7> QED BY ONLY <6>1, <6>2, <7>0, <7>1, <4>s1, <4>s2, <5>0 DEF ReqIdleInv
            <6>3. CASE s1.det[r2]
              <7>0. DetachLoc(pp, xRem, sqq \o s1.held, cqq, r2)
                    /\ (~\E q \in Elems(sqq \o s1.held) : q.t = "pin" /\ q.r = r2)
                    /\ (~\E c0 \in Elems(cqq) : c0.t = "pinned" /\ c0.q.r = r2)
                BY ONLY <6>1, <6>3, Zenon DEF ReqIdleInv
              <7>1. DetachLoc(pp, xC, sqq \o sC.held, cqq, r2)
                BY ONLY <7>0, <4>a, <4>b, <5>0, <5>3, <6>1, r2 \in Req DEF DetachLoc
              <7> QED BY ONLY <6>1, <6>3, <7>0, <7>1, <4>s1, <4>s2, <5>0 DEF ReqIdleInv
            <6> QED BY ONLY <6>2, <6>3
          <5>5. \A r2 \in Req : sC.st[r2] = "adm" => ReqAdmInv(sC, pp, xC, sqq \o sC.held, cqq, r2)
            <6>0. \A r2 \in Req : s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6> SUFFICES ASSUME NEW r2 \in Req, sC.st[r2] = "adm"
                         PROVE  ReqAdmInv(sC, pp, xC, sqq \o sC.held, cqq, r2) OBVIOUS
            <6>1. r2 # r /\ sC.shr[r2] = s1.shr[r2] /\ ReqAdmInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
              BY ONLY <6>0, <1>b, <1>2, <4>s1, <5>pt, r2 \in Req, sC.st[r2] = "adm"
            <6>2. ~\E q \in Elems(xC.stamping) \cup Elems(sqq \o sC.held) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2
              <7>0. ~\E q \in Elems(xRem.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2
                BY ONLY <6>1, Zenon DEF ReqAdmInv
              <7> QED BY ONLY <7>0, <4>a, <4>b, <5>0, <6>1
            <6> QED BY ONLY <6>1, <6>2, <4>s1, <4>s2, <5>0, ReqAdmCong
          <5>6. \A r2 \in Req : sC.st[r2] \in {"run", "drop"} => ReqRunInv(sC, pp, xC, sqq \o sC.held, cqq, r2)
            <6>0. \A r2 \in Req : s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6>1. ReqRunInv(sC, pp, xC, sqq \o sC.held, cqq, r)
              <7>1. ReqRunInv(s1, pp, xRem, sqq \o s1.held, cqq, r) BY ONLY <6>0, <1>b, <1>2, r \in Req
              <7>2. sC.shr[r] = b + 1 /\ b + 1 <= s1.comp[r] /\ b + 1 <= Prompt[r]
                BY ONLY <1>a, <1>b, <3>2, <5>pt, r \in Req, ReqProp DEF b, committing
              <7>3. /\ (~\E q \in Elems(xC.stamping) \cup Elems(sqq \o sC.held) \cup pp.defer : q.t = "detach" /\ q.r = r)
                    /\ (\A q \in Elems(xC.stamping) \cup Elems(sqq \o sC.held) \cup pp.defer : q.t = "commit" /\ q.r = r => q.at < sC.shr[r])
                <8>0. ~\E q \in Elems(xRem.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer : q.t = "detach" /\ q.r = r
                  BY ONLY <7>1, Zenon DEF ReqRunInv
                <8> QED BY ONLY <8>0, <5>1, <7>2, <1>a, <4>a, <4>b, <5>0, MaxTProp DEF b
              <7>4. \A i \in Pos :
                      CASE i \in sC.know[r] ->
                             IF i < sC.shr[r]
                             THEN pp.pos[r][i] \in {Priv} \cup (IF i < Prompt[r] THEN {KeyAt(r, i)} ELSE {})
                             ELSE pp.pos[r][i] = Priv
                        [] i \in AllocAnsPos(cqq, r) -> pp.pos[r][i] = Priv
                        [] OTHER -> pp.pos[r][i] = None
                <8>0. \A i \in Pos :
                        CASE i \in s1.know[r] ->
                               IF i < s1.shr[r]
                               THEN pp.pos[r][i] \in {Priv} \cup (IF i < Prompt[r] THEN {KeyAt(r, i)} ELSE {})
                               ELSE pp.pos[r][i] = Priv
                          [] i \in AllocAnsPos(cqq, r) -> pp.pos[r][i] = Priv
                          [] OTHER -> pp.pos[r][i] = None
                  BY ONLY <7>1, Zenon DEF ReqRunInv
                <8> SUFFICES ASSUME NEW i \in Pos PROVE
                      CASE i \in sC.know[r] ->
                             IF i < sC.shr[r]
                             THEN pp.pos[r][i] \in {Priv} \cup (IF i < Prompt[r] THEN {KeyAt(r, i)} ELSE {})
                             ELSE pp.pos[r][i] = Priv
                        [] i \in AllocAnsPos(cqq, r) -> pp.pos[r][i] = Priv
                        [] OTHER -> pp.pos[r][i] = None OBVIOUS
                <8>1. i \in Nat /\ s1.shr[r] \in Nat
                  BY ONLY <4>0, i \in Pos, r \in Req, MaxTProp DEF SchedTypeInvAt, SchedPosType, Pos
                <8>2. CASE i < s1.shr[r] BY ONLY <8>0, <8>1, <8>2, <1>a, <1>b, <4>s1, <7>2, i \in Pos
                <8>3. CASE ~(i < s1.shr[r]) BY ONLY <8>0, <8>1, <8>3, <1>a, <1>b, <4>s1, <7>2, i \in Pos
                <8> QED BY ONLY <8>2, <8>3
              <7>5. End(sC, r) = End(s1, r) BY ONLY <5>0, r \in Req
              <7> QED BY ONLY <7>1, <7>2, <7>3, <7>4, <7>5, <4>s1, <4>s2, <5>0, Zenon DEF ReqRunInv
            <6>2. \A r2 \in Req : r2 # r /\ sC.st[r2] \in {"run", "drop"} => ReqRunInv(sC, pp, xC, sqq \o sC.held, cqq, r2)
              <7> SUFFICES ASSUME NEW r2 \in Req, r2 # r, sC.st[r2] \in {"run", "drop"}
                           PROVE  ReqRunInv(sC, pp, xC, sqq \o sC.held, cqq, r2) OBVIOUS
              <7>1. sC.shr[r2] = s1.shr[r2] /\ End(sC, r2) = End(s1, r2) /\ ReqRunInv(s1, pp, xRem, sqq \o s1.held, cqq, r2)
                BY ONLY <6>0, <4>s1, <5>0, <5>pt, r2 \in Req, r2 # r, sC.st[r2] \in {"run", "drop"}
              <7>2. (~\E q \in Elems(xC.stamping) \cup Elems(sqq \o sC.held) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                    /\ (\A q \in Elems(xC.stamping) \cup Elems(sqq \o sC.held) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < sC.shr[r2])
                <8>0. (~\E q \in Elems(xRem.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                      /\ (\A q \in Elems(xRem.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < s1.shr[r2])
                  BY ONLY <7>1, Zenon DEF ReqRunInv
                <8> QED BY ONLY <8>0, <4>a, <4>b, <5>0, <7>1, r2 # r
              <7> QED BY ONLY <7>1, <7>2, <4>s1, <4>s2, <5>0, Zenon DEF ReqRunInv
            <6> QED BY ONLY <6>1, <6>2
          <5>7. \A r2 \in xC.batch :
                  sC.st[r2] \in {"run", "drop"} /\ sC.comp[r2] >= 1
                  /\ (sC.comp[r2] - 1) \in sC.know[r2] /\ (sC.comp[r2] - 1) >= sC.shr[r2]
            <6>0. \A r2 \in xRem.batch : s1.st[r2] \in {"run", "drop"} /\ s1.comp[r2] >= 1
                                         /\ (s1.comp[r2] - 1) \in s1.know[r2] /\ (s1.comp[r2] - 1) >= s1.shr[r2]
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6>1. xRem.batch \subseteq Req BY ONLY <4>0 DEF SchedTypeInvAt, ExecType
            <6> QED BY ONLY <6>0, <6>1, <1>b, <4>s1, <4>x, <5>pt
          <5> QED BY ONLY <4>0, <4>s1, <4>s2, <4>x, <5>0, <5>2, <5>4, <5>5, <5>6, <5>7, Zenon DEF OwnerInvAt
        <4>4. StaleMidAt(sC, pp, sqq, cqq, hh)
          BY ONLY <4>0, <4>s1, <4>s3, <4>s4, <4>s5, StaleMidCong
        <4>m. SchedMidInvAt(sC, pp, xC, sqq, cqq, hh) BY ONLY <4>1, <4>2, <4>3, <4>4, Zenon DEF SchedMidInvAt
        <4> QED BY ONLY <1>b, <1>2, <4>a, <4>s1, <4>x, <4>m
      <3> QED BY <3>1, <3>2
    <2>2. CASE c[1].comp[r] = Total[r]
      <3>1. (~\E q \in Elems(sqq \o c[1].held) : q.t = "pin" /\ q.r = r)
            /\ (~\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r)
        <4>0. ReqRunInv(c[1], pp, c[2], sqq \o c[1].held, cqq, r) BY ONLY <2>1, r \in Req, Zenon DEF SchedMidInvAt, OwnerInvAt
        <4> QED BY ONLY <4>0 DEF ReqRunInv
      <3> DEFINE fd == HandDetach([Forget(c[1], r) EXCEPT !.st[r] = "done"], c[2], r)
      <3>2. SchedMidInvAt(fd[1], pp, fd[2], sqq, cqq, hh)
        <4>0. HIDE DEF b, s1, rem, xRem, ar, xx2, committing, c
        <4> QED BY ONLY <2>1, <3>1, r \in Req, ForgetDetachPres DEF fd
      <3>3. ar[1] = fd[1] /\ xx2 = fd[2]
            /\ ar[2].batch = xx.batch /\ ar[2].finished = xx.finished
            /\ ar[2].done = xx.done /\ ar[2].launched = xx.launched
        <4>1. s1.st[r] = "run" /\ s1.comp[r] = ss.comp[r] BY ONLY <1>b, <1>2
        <4> DEFINE c0 == IF committing THEN Hand([s1 EXCEPT !.shr[r] = b + 1], xx, Commit(r, b, KeyAt(r, b))) ELSE <<s1, xx>>
        <4>2. /\ c0[1] = c[1]
              /\ [c0[2] EXCEPT !.batch = rem, !.finished = (rem # {})] = c[2]
              /\ c0[2].batch = xx.batch /\ c0[2].finished = xx.finished
              /\ c0[2].done = xx.done /\ c0[2].launched = xx.launched
              /\ c0[2].table = c[2].table /\ c0[2].stamping = c[2].stamping
              /\ ExecShape(c0[2]) /\ ExecShape(c[2])
          <5>0. HIDE DEF ar, xx2, fd
          <5> QED BY ONLY <1>0, <1>b, SchedAssumptions DEF c0, c, xRem, Design, Hand, SchedTypeInvAt, ExecType, ExecShape
        <4>3. ar = HandDetach([Forget(c[1], r) EXCEPT !.st[r] = "done"], c0[2], r)
          <5>0. HIDE DEF xRem, xx2, c, fd
          <5> QED BY ONLY <4>1, <4>2, <2>2 DEF ar, c0, ApplyRow, s1, b, committing
        <4>h. HIDE DEF b, s1, rem, xRem, committing, c, c0
        <4>4. ar[1] = fd[1]
          BY ONLY <4>3, SchedAssumptions DEF fd, Design, HandDetach, Hand
        <4>5. xx2 = fd[2] /\ ar[2].batch = xx.batch /\ ar[2].finished = xx.finished
              /\ ar[2].done = xx.done /\ ar[2].launched = xx.launched
          BY ONLY <4>2, <4>3, SchedAssumptions DEF fd, xx2, Design, HandDetach, Hand, ExecShape
        <4> QED BY ONLY <4>4, <4>5
      <3> QED BY ONLY <3>2, <3>3
    <2>3. CASE c[1].comp[r] # Total[r]
      <3>1. s1.st[r] = "run" /\ s1.comp[r] = ss.comp[r] BY ONLY <1>b, <1>2
      <3>2. LET c0 == IF committing THEN Hand([s1 EXCEPT !.shr[r] = b + 1], xx, Commit(r, b, KeyAt(r, b))) ELSE <<s1, xx>>
            IN /\ ar = c0
               /\ c0[1] = c[1]
               /\ [c0[2] EXCEPT !.batch = rem, !.finished = (rem # {})] = c[2]
               /\ c0[2].batch = xx.batch /\ c0[2].finished = xx.finished
               /\ c0[2].done = xx.done /\ c0[2].launched = xx.launched
        BY ONLY <1>0, <1>b, <3>1, <2>3, SchedAssumptions DEF ar, c, xRem, Design, ApplyRow, Hand, SchedTypeInvAt, ExecType, ExecShape, s1, b, committing
      <3> QED BY ONLY <2>1, <3>2 DEF xx2
    <2> QED BY <2>2, <2>3
  <1> QED BY <1>1, <1>2, <1>a

LEMMA ApplyRowExecIndep ==
  ASSUME NEW ss, NEW x1, NEW x2, NEW r, NEW rem1,
         SchedPosShape(ss), SchedRunShape(ss),
         ExecShape(x1), ExecShape(x2),
         DOMAIN x2 = DOMAIN x1,
         \A k \in DOMAIN x1 \ {"batch", "finished"} : x2[k] = x1[k],
         x2.table = x1.table, x2.stamping = x1.stamping,
         x2.launched = x1.launched, x2.done = x1.done
  PROVE  LET a1 == ApplyRow(ss, x1, r)
             a2 == ApplyRow(ss, x2, r)
         IN  /\ a1[1] = a2[1]
             /\ [a1[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                = [a2[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
             /\ ExecShape(a1[2])
             /\ a1[2].batch = x1.batch /\ a1[2].finished = x1.finished
             /\ a1[2].done = x1.done /\ a1[2].launched = x1.launched
  <1>1. \A s0, q0 :
          LET h1 == Hand(s0, x1, q0)
              h2 == Hand(s0, x2, q0)
          IN  /\ h1[1] = h2[1]
              /\ DOMAIN h2[2] = DOMAIN h1[2]
              /\ (\A k \in DOMAIN h1[2] \ {"batch", "finished"} : h2[2][k] = h1[2][k])
              /\ h1[2].table = h2[2].table /\ h1[2].stamping = h2[2].stamping
              /\ h1[2].launched = h2[2].launched /\ h1[2].done = h2[2].done
              /\ ExecShape(h1[2]) /\ ExecShape(h2[2])
              /\ h1[2].batch = x1.batch /\ h1[2].finished = x1.finished
              /\ h1[2].done = x1.done /\ h1[2].launched = x1.launched
    BY ONLY ExecShape(x1), ExecShape(x2), DOMAIN x2 = DOMAIN x1,
            \A k \in DOMAIN x1 \ {"batch", "finished"} : x2[k] = x1[k],
            x2.table = x1.table, x2.stamping = x1.stamping,
            x2.launched = x1.launched, x2.done = x1.done, SchedAssumptions
       DEF Design, Hand, ExecShape
  <1>2. \A s0, y1, y2 :
          ExecShape(y1) /\ ExecShape(y2)
          /\ DOMAIN y2 = DOMAIN y1
          /\ (\A k \in DOMAIN y1 \ {"batch", "finished"} : y2[k] = y1[k])
          /\ y2.table = y1.table /\ y2.stamping = y1.stamping
          /\ y2.launched = y1.launched /\ y2.done = y1.done =>
             LET h1 == HandDetach(s0, y1, r)
                 h2 == HandDetach(s0, y2, r)
             IN  /\ h1[1] = h2[1]
                 /\ [h1[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                    = [h2[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                 /\ ExecShape(h1[2])
                 /\ h1[2].batch = y1.batch /\ h1[2].finished = y1.finished
                 /\ h1[2].done = y1.done /\ h1[2].launched = y1.launched
    <2> SUFFICES ASSUME NEW s0, NEW y1, NEW y2, ExecShape(y1), ExecShape(y2),
                        DOMAIN y2 = DOMAIN y1,
                        \A k \in DOMAIN y1 \ {"batch", "finished"} : y2[k] = y1[k],
                        y2.table = y1.table, y2.stamping = y1.stamping,
                        y2.launched = y1.launched, y2.done = y1.done
                 PROVE  LET h1 == HandDetach(s0, y1, r)
                            h2 == HandDetach(s0, y2, r)
                        IN  /\ h1[1] = h2[1]
                            /\ [h1[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                               = [h2[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                            /\ ExecShape(h1[2])
                            /\ h1[2].batch = y1.batch /\ h1[2].finished = y1.finished
                            /\ h1[2].done = y1.done /\ h1[2].launched = y1.launched
      OBVIOUS
    <2> DEFINE h1 == HandDetach(s0, y1, r)
               h2 == HandDetach(s0, y2, r)
    <2>1. h1[1] = [s0 EXCEPT !.det[r] = TRUE] /\ h2[1] = [s0 EXCEPT !.det[r] = TRUE]
          /\ h1[2] = [[y1 EXCEPT !.table[r] = {}] EXCEPT !.stamping = Append(@, [Detach(r) EXCEPT !.min = y1.launched])]
          /\ h2[2] = [[y2 EXCEPT !.table[r] = {}] EXCEPT !.stamping = Append(@, [Detach(r) EXCEPT !.min = y2.launched])]
      BY ONLY ExecShape(y1), ExecShape(y2), SchedAssumptions DEF h1, h2, Design, HandDetach, Hand, ExecShape
    <2>2. /\ ExecShape(h1[2]) /\ ExecShape(h2[2])
          /\ DOMAIN h2[2] = DOMAIN h1[2]
          /\ (\A k \in DOMAIN h1[2] \ {"batch", "finished"} : h2[2][k] = h1[2][k])
          /\ h1[2].batch = y1.batch /\ h1[2].finished = y1.finished
          /\ h1[2].done = y1.done /\ h1[2].launched = y1.launched
      BY ONLY <2>1, ExecShape(y1), ExecShape(y2), DOMAIN y2 = DOMAIN y1,
              \A k \in DOMAIN y1 \ {"batch", "finished"} : y2[k] = y1[k],
              y2.table = y1.table, y2.stamping = y1.stamping,
              y2.launched = y1.launched, y2.done = y1.done DEF ExecShape
    <2>3. [h1[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
          = [h2[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
      <3> DEFINE z1 == [h1[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                 z2 == [h2[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
      <3>1. DOMAIN z1 = DOMAIN h1[2] /\ DOMAIN z2 = DOMAIN h2[2]
            /\ z1 = [k \in DOMAIN z1 |-> z1[k]] /\ z2 = [k \in DOMAIN z2 |-> z2[k]]
        BY ONLY <2>2 DEF z1, z2, ExecShape
      <3>2. DOMAIN z1 = DOMAIN z2 /\ \A k \in DOMAIN z1 : z1[k] = z2[k]
        BY ONLY <2>2, <3>1 DEF z1, z2, ExecShape
      <3> QED BY ONLY <3>1, <3>2
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1> DEFINE b == ss.comp[r] - 1
             s1 == [ss EXCEPT !.infl[r] = FALSE]
             c1 == IF b < Prompt[r] THEN Hand([s1 EXCEPT !.shr[r] = b + 1], x1, Commit(r, b, KeyAt(r, b))) ELSE <<s1, x1>>
             c2 == IF b < Prompt[r] THEN Hand([s1 EXCEPT !.shr[r] = b + 1], x2, Commit(r, b, KeyAt(r, b))) ELSE <<s1, x2>>
  <1>ss. s1.st = ss.st BY ONLY SchedPosShape(ss), SchedRunShape(ss) DEF s1, SchedPosShape, SchedRunShape
  <1>3. CASE ss.st[r] = "drop"
    <2>1. ApplyRow(ss, x1, r) = HandDetach([Forget(s1, r) EXCEPT !.st[r] = "wait"], x1, r)
          /\ ApplyRow(ss, x2, r) = HandDetach([Forget(s1, r) EXCEPT !.st[r] = "wait"], x2, r)
      BY ONLY <1>3, <1>ss DEF ApplyRow, s1
    <2>2. HIDE DEF b, s1, c1, c2
    <2> QED BY ONLY <1>2, <2>1, ExecShape(x1), ExecShape(x2), DOMAIN x2 = DOMAIN x1,
                    \A k \in DOMAIN x1 \ {"batch", "finished"} : x2[k] = x1[k],
                    x2.table = x1.table, x2.stamping = x1.stamping,
                    x2.launched = x1.launched, x2.done = x1.done
  <1>4. CASE ss.st[r] # "drop"
    <2>1. /\ c1[1] = c2[1]
          /\ DOMAIN c2[2] = DOMAIN c1[2]
          /\ (\A k \in DOMAIN c1[2] \ {"batch", "finished"} : c2[2][k] = c1[2][k])
          /\ c1[2].table = c2[2].table /\ c1[2].stamping = c2[2].stamping
          /\ c1[2].launched = c2[2].launched /\ c1[2].done = c2[2].done
          /\ ExecShape(c1[2]) /\ ExecShape(c2[2])
          /\ c1[2].batch = x1.batch /\ c1[2].finished = x1.finished
          /\ c1[2].done = x1.done /\ c1[2].launched = x1.launched
      BY ONLY <1>1, ExecShape(x1), ExecShape(x2), DOMAIN x2 = DOMAIN x1,
              \A k \in DOMAIN x1 \ {"batch", "finished"} : x2[k] = x1[k],
              x2.table = x1.table, x2.stamping = x1.stamping,
              x2.launched = x1.launched, x2.done = x1.done DEF c1, c2
    <2>2. ApplyRow(ss, x1, r) = (IF c1[1].comp[r] = Total[r] THEN HandDetach([Forget(c1[1], r) EXCEPT !.st[r] = "done"], c1[2], r) ELSE c1)
          /\ ApplyRow(ss, x2, r) = (IF c2[1].comp[r] = Total[r] THEN HandDetach([Forget(c2[1], r) EXCEPT !.st[r] = "done"], c2[2], r) ELSE c2)
      BY ONLY <1>4, <1>ss DEF ApplyRow, b, s1, c1, c2
    <2>3. HIDE DEF b, s1, c1, c2
    <2>4. CASE c1[1].comp[r] = Total[r]
      BY ONLY <1>2, <2>1, <2>2, <2>4
    <2>5. CASE c1[1].comp[r] # Total[r]
      <3>1. ApplyRow(ss, x1, r) = c1 /\ ApplyRow(ss, x2, r) = c2 BY ONLY <2>1, <2>2, <2>5
      <3> DEFINE z1 == [c1[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                 z2 == [c2[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
      <3>2. DOMAIN z1 = DOMAIN c1[2] /\ DOMAIN z2 = DOMAIN c2[2]
            /\ z1 = [k \in DOMAIN z1 |-> z1[k]] /\ z2 = [k \in DOMAIN z2 |-> z2[k]]
        BY ONLY <2>1 DEF z1, z2, ExecShape
      <3>3. z1 = z2 BY ONLY <2>1, <3>2 DEF z1, z2, ExecShape
      <3> QED BY ONLY <2>1, <3>1, <3>3
    <2> QED BY ONLY <2>4, <2>5
  <1> QED BY ONLY <1>3, <1>4

THEOREM ApplyOutputsPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh,
         SchedIndInvAt(ss, pp, xx, sqq, cqq, hh)
  PROVE  LET o == ApplyOutputs(ss, xx)
         IN  /\ SchedMidInvAt(o[1], pp, o[2], sqq, cqq, hh)
             /\ ~o[2].finished
             /\ o[2].done = xx.done /\ o[2].launched = xx.launched
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1>1. CASE ~xx.finished
    BY <1>1, IndToMid DEF ApplyOutputs
  <1>2. CASE xx.finished
    <2>1. Len(Order) \in Nat /\ xx.batch \subseteq Req /\ xx.batch # {} /\ xx.done = xx.launched
      <3>1. Len(Order) \in Nat /\ xx.batch \subseteq Req
        BY ONLY SchedAssumptions, SchedIndInvAt(ss, pp, xx, sqq, cqq, hh), LenProperties
        DEF Sizes, SchedIndInvAt, SchedTypeInvAt, ExecType
      <3>2. xx.batch # {} /\ xx.done = xx.launched
        BY ONLY SchedIndInvAt(ss, pp, xx, sqq, cqq, hh), <1>2 DEF SchedIndInvAt, OwnerInvAt
      <3> QED BY ONLY <3>1, <3>2
    <2> DEFINE StepF(acc, i) == IF Order[i] \in xx.batch THEN ApplyRow(acc[1], acc[2], Order[i]) ELSE acc
               Done(k) == {Order[j] : j \in 1..k} \cap xx.batch
               Q(k) == k <= Len(Order) =>
                 LET res == Fold(k, <<ss, xx>>, StepF)
                     rem == xx.batch \ Done(k)
                     xx2 == [res[2] EXCEPT !.batch = rem, !.finished = (rem # {})]
                 IN  /\ SchedMidInvAt(res[1], pp, xx2, sqq, cqq, hh)
                     /\ ExecShape(res[2])
                     /\ res[2].batch = xx.batch /\ res[2].finished = xx.finished
                     /\ res[2].done = xx.done /\ res[2].launched = xx.launched
    <2>2. Q(0)
      <3>1. Fold(0, <<ss, xx>>, StepF) = <<ss, xx>> BY ONLY FoldZero, Isa
      <3>2. Done(0) = {} /\ xx.batch \ {} = xx.batch /\ (xx.batch # {}) = xx.finished BY ONLY <1>2, <2>1
      <3>3. [xx EXCEPT !.batch = xx.batch, !.finished = xx.finished] = xx /\ ExecShape(xx)
        BY ONLY SchedIndInvAt(ss, pp, xx, sqq, cqq, hh) DEF SchedIndInvAt, SchedTypeInvAt, ExecType, ExecShape
      <3>4. SchedMidInvAt(ss, pp, xx, sqq, cqq, hh) BY ONLY SchedIndInvAt(ss, pp, xx, sqq, cqq, hh), IndToMid
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4, Isa DEF Q
    <2>3. \A k \in Nat : Q(k) => Q(k + 1)
      <3> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(Order)
                   PROVE  LET res1 == Fold(k + 1, <<ss, xx>>, StepF)
                              rem1 == xx.batch \ Done(k + 1)
                              xx1 == [res1[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                          IN  /\ SchedMidInvAt(res1[1], pp, xx1, sqq, cqq, hh)
                              /\ ExecShape(res1[2])
                              /\ res1[2].batch = xx.batch /\ res1[2].finished = xx.finished
                              /\ res1[2].done = xx.done /\ res1[2].launched = xx.launched
        BY Zenon DEF Q
      <3> DEFINE res == Fold(k, <<ss, xx>>, StepF)
                 res1 == Fold(k + 1, <<ss, xx>>, StepF)
                 rem == xx.batch \ Done(k)
                 rem1 == xx.batch \ Done(k + 1)
                 xx0 == [res[2] EXCEPT !.batch = rem, !.finished = (rem # {})]
                 r == Order[k + 1]
      <3>0. k <= Len(Order) /\ k + 1 \in 1..Len(Order) /\ r \in Req
        BY ONLY <2>1, SchedAssumptions, k \in Nat, k + 1 <= Len(Order), ElementOfSeq DEF Sizes, Req
      <3>a. res1 = StepF(res, k + 1)
        <4>1. HIDE DEF StepF
        <4> QED BY ONLY k \in Nat, FoldStep, Isa
      <3>1. SchedMidInvAt(res[1], pp, xx0, sqq, cqq, hh) /\ ExecShape(res[2])
            /\ res[2].batch = xx.batch /\ res[2].finished = xx.finished
            /\ res[2].done = xx.done /\ res[2].launched = xx.launched
        BY ONLY <3>0, Q(k), Isa DEF Q
      <3>2. r \notin {Order[j] : j \in 1..k}
        BY ONLY <2>1, <3>0, SchedAssumptions, k \in Nat DEF Sizes, DistinctSeq
      <3>3. Done(k + 1) = Done(k) \cup (IF r \in xx.batch THEN {r} ELSE {})
        BY ONLY k \in Nat
      <3>b. HIDE DEF StepF, res, res1, Q
      <3>4. CASE r \in xx.batch
        <4>1. res1 = ApplyRow(res[1], res[2], r) BY ONLY <3>a, <3>4 DEF StepF
        <4>2. r \in rem /\ rem # {} /\ rem1 = rem \ {r} /\ xx0.batch = rem
              /\ xx0.finished /\ xx0.done = xx0.launched
          BY ONLY <2>1, <3>1, <3>2, <3>3, <3>4 DEF SchedMidInvAt, SchedTypeInvAt, ExecType, ExecShape
        <4>3. ApplyRow(res[1], res[2], r)[1] = ApplyRow(res[1], xx0, r)[1]
              /\ [ApplyRow(res[1], res[2], r)[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
                 = [ApplyRow(res[1], xx0, r)[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})]
              /\ ExecShape(ApplyRow(res[1], res[2], r)[2])
              /\ ApplyRow(res[1], res[2], r)[2].batch = res[2].batch
              /\ ApplyRow(res[1], res[2], r)[2].finished = res[2].finished
              /\ ApplyRow(res[1], res[2], r)[2].done = res[2].done
              /\ ApplyRow(res[1], res[2], r)[2].launched = res[2].launched
          <5>1. SchedPosShape(res[1]) /\ SchedRunShape(res[1]) /\ ExecShape(res[2]) /\ ExecShape(xx0)
            BY ONLY <3>1 DEF SchedMidInvAt, SchedTypeInvAt, SchedPosType, SchedRunType, ExecType, ExecShape
          <5>2. DOMAIN xx0 = DOMAIN res[2]
                /\ (\A kk \in DOMAIN res[2] \ {"batch", "finished"} : xx0[kk] = res[2][kk])
                /\ xx0.table = res[2].table /\ xx0.stamping = res[2].stamping
                /\ xx0.launched = res[2].launched /\ xx0.done = res[2].done /\ ExecShape(xx0)
            BY ONLY <5>1 DEF ExecShape
          <5> QED BY ONLY <5>1, <5>2, ApplyRowExecIndep
        <4>4. SchedMidInvAt(ApplyRow(res[1], xx0, r)[1], pp,
                            [ApplyRow(res[1], xx0, r)[2] EXCEPT !.batch = rem1, !.finished = (rem1 # {})],
                            sqq, cqq, hh)
          BY ONLY <3>0, <3>1, <4>2, ApplyRowPres
        <4> QED BY ONLY <3>1, <4>1, <4>3, <4>4 DEF res1
      <3>5. CASE r \notin xx.batch
        <4>1. res1 = res /\ rem1 = rem BY ONLY <3>a, <3>3, <3>5 DEF StepF
        <4> QED BY ONLY <3>1, <4>1 DEF res1
      <3> QED BY ONLY <3>4, <3>5
    <2>4. HIDE DEF Q
    <2>5. \A k \in Nat : Q(k) BY ONLY <2>2, <2>3, NatInduction, Isa
    <2>6. Fold(Len(Order), <<ss, xx>>, StepF) = ApplyRows(ss, xx, xx.batch)
      <3>1. \A i \in 1..Len(Order) : \A acc :
               StepF(acc, i) = IF Order[i] \in xx.batch THEN ApplyRow(acc[1], acc[2], Order[i]) ELSE acc
        BY DEF StepF
      <3>2. HIDE DEF StepF
      <3> QED BY <2>1, <3>1, FoldExt, Isa DEF ApplyRows
    <2>7. Done(Len(Order)) = xx.batch /\ xx.batch \ Done(Len(Order)) = {}
      BY ONLY <2>1 DEF Req
    <2>8. HIDE DEF StepF
    <2>9. Q(Len(Order)) BY ONLY <2>1, <2>5
    <2>10. LET o == ApplyRows(ss, xx, xx.batch)
               xx2 == [o[2] EXCEPT !.batch = {}, !.finished = FALSE]
           IN  /\ SchedMidInvAt(o[1], pp, xx2, sqq, cqq, hh)
               /\ ExecShape(o[2])
               /\ o[2].done = xx.done /\ o[2].launched = xx.launched
      BY ONLY <2>1, <2>6, <2>7, <2>9 DEF Q
    <2> QED BY ONLY <1>2, <2>10 DEF ApplyOutputs, ExecShape
  <1> QED BY ONLY <1>1, <1>2

-----------------------------------------------------------------------------
(* Stage 2 helpers: tail-preservation lemmas for `ApplyAnswer`.            *)

LEMMA StoreInvTailNoOp ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW sqq, NEW cqq, NEW h1, NEW h2,
         StoreInvAt(s1, pp, sqq, cqq, h1),
         cqq \in Seq(AllAns), cqq # <<>>, Head(cqq).t # "stored",
         s1.stores \in Nat,
         s2.stores = s1.stores, s2.refused = s1.refused,
         s2.held = s1.held, h2.storeAt = h1.storeAt
  PROVE  StoreInvAt(s2, pp, sqq, Tail(cqq), h2)
  <1> DEFINE c == Head(cqq)
             cq2 == Tail(cqq)
             pipe == sqq \o s1.held
  <1>1. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cq2) = Len(cqq) - 1
        /\ c = cqq[1] /\ (\A i \in 1..Len(cq2) : cq2[i] = cqq[i + 1])
    BY ONLY cqq \in Seq(AllAns), cqq # <<>>, HeadTailProperties, LenProperties
  <1>2. OkStore(c) = 0 /\ (\A a \in AllAns : OkStore(a) \in Nat)
    BY ONLY Head(cqq).t # "stored" DEF OkStore
  <1>3. SumSeq(cqq, OkStore) = SumSeq(cq2, OkStore)
    <2>1. SumSeq(cqq, OkStore) = OkStore(c) + SumSeq(cq2, OkStore)
      <3>0. cqq \in Seq(AllAns) /\ cqq # <<>> BY ONLY cqq \in Seq(AllAns), cqq # <<>>
      <3>1. HIDE DEF OkStore
      <3> QED BY ONLY <3>0, <1>2, SumSeqTail, Isa
    <2>2. SumSeq(cq2, OkStore) \in Nat
      <3>0. cq2 \in Seq(AllAns) BY ONLY <1>1
      <3>1. HIDE DEF OkStore, cq2
      <3> QED BY ONLY <3>0, <1>2, SumSeqNat, Isa
    <2> QED BY ONLY <1>2, <2>1, <2>2
  <1>4. \A i \in 1..Len(cq2) : SumSeq(SubSeq(cqq, 1, i), OkStore) = SumSeq(SubSeq(cq2, 1, i - 1), OkStore)
    <2> SUFFICES ASSUME NEW i \in 1..Len(cq2)
                 PROVE  SumSeq(SubSeq(cqq, 1, i), OkStore) = SumSeq(SubSeq(cq2, 1, i - 1), OkStore)
      OBVIOUS
    <2>1. SubSeq(cqq, 1, i) \in Seq(AllAns) /\ SubSeq(cqq, 1, i) # <<>>
          /\ Head(SubSeq(cqq, 1, i)) = c /\ Tail(SubSeq(cqq, 1, i)) = SubSeq(cq2, 1, i - 1)
          /\ SubSeq(cq2, 1, i - 1) \in Seq(AllAns)
      <3>1. 1 \in Int /\ i \in Int /\ 1 >= 1 /\ i <= Len(cqq) /\ 1 <= i /\ i - 1 + 1 = i /\ \A j \in 1..i : 1 + j - 1 = j
        BY ONLY <1>1, i \in 1..Len(cq2)
      <3>2. SubSeq(cqq, 1, i) \in Seq(AllAns) /\ Len(SubSeq(cqq, 1, i)) = i /\ \A j \in 1..i : SubSeq(cqq, 1, i)[j] = cqq[j]
        BY ONLY cqq \in Seq(AllAns), <3>1, SubSeqProp
      <3>3. SubSeq(cq2, 1, i - 1) \in Seq(AllAns) /\ Len(SubSeq(cq2, 1, i - 1)) = i - 1
            /\ \A j \in 1..(i - 1) : SubSeq(cq2, 1, i - 1)[j] = cq2[j]
        <4>1. CASE i = 1 BY ONLY <1>1, <4>1, SubSeqEmpty, EmptySeq
        <4>2. CASE i > 1
          <5>1. 1 \in Int /\ i - 1 \in Int /\ 1 >= 1 /\ i - 1 <= Len(cq2) /\ 1 <= i - 1
                /\ (i - 1) - 1 + 1 = i - 1 /\ \A j \in 1..(i - 1) : 1 + j - 1 = j
            BY ONLY <1>1, i \in 1..Len(cq2), <4>2
          <5> QED BY ONLY <1>1, <5>1, SubSeqProp
        <4> QED BY ONLY <1>1, i \in 1..Len(cq2), <4>1, <4>2
      <3>4. SubSeq(cqq, 1, i) # <<>> BY ONLY <1>1, i \in 1..Len(cq2), <3>2, EmptySeq
      <3>5. Head(SubSeq(cqq, 1, i)) = c /\ Tail(SubSeq(cqq, 1, i)) = SubSeq(cq2, 1, i - 1)
        BY ONLY <1>1, i \in 1..Len(cq2), <3>2, <3>3, <3>4, HeadTailProperties, SeqEqual
      <3> QED BY ONLY <3>2, <3>3, <3>4, <3>5
    <2>2. SumSeq(SubSeq(cqq, 1, i), OkStore) = OkStore(c) + SumSeq(SubSeq(cq2, 1, i - 1), OkStore)
      <3>0. SubSeq(cqq, 1, i) \in Seq(AllAns) /\ SubSeq(cqq, 1, i) # <<>> BY ONLY <2>1
      <3>1. HIDE DEF OkStore
      <3> QED BY ONLY <3>0, <1>2, <2>1, SumSeqTail, Isa
    <2>3. SumSeq(SubSeq(cq2, 1, i - 1), OkStore) \in Nat
      <3>0. SubSeq(cq2, 1, i - 1) \in Seq(AllAns) BY ONLY <2>1
      <3>1. HIDE DEF OkStore
      <3> QED BY ONLY <3>0, <1>2, SumSeqNat, Isa
    <2> QED BY ONLY <1>2, <2>2, <2>3
  <1> QED BY ONLY StoreInvAt(s1, pp, sqq, cqq, h1), <1>1, <1>3, <1>4,
                  s2.stores = s1.stores, s2.refused = s1.refused,
                  s2.held = s1.held, h2.storeAt = h1.storeAt DEF StoreInvAt

LEMMA AnsPosTailSame ==
  ASSUME NEW cqq \in Seq(AllAns), cqq # <<>>, NEW r \in Req,
         ~(Head(cqq).t \in {"allocated", "full", "pinned"} /\ Head(cqq).q.r = r)
  PROVE  /\ AllocAnsPos(Tail(cqq), r) = AllocAnsPos(cqq, r)
         /\ PinAnsPos(Tail(cqq), r) = PinAnsPos(cqq, r)
         /\ PinAnsFullPos(Tail(cqq), r) = PinAnsFullPos(cqq, r)
         /\ FullAnsPos(Tail(cqq), r) = FullAnsPos(cqq, r)
         /\ CountAllocPinAns(Tail(cqq), r) = CountAllocPinAns(cqq, r)
  <1> DEFINE c == Head(cqq)
             cq2 == Tail(cqq)
  <1>0. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cq2) = Len(cqq) - 1
        /\ c = cqq[1] /\ (\A i \in 1..Len(cq2) : cq2[i] = cqq[i + 1])
        /\ Elems(cqq) = {c} \cup Elems(cq2)
    <2>1. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cq2) = Len(cqq) - 1
          /\ c = cqq[1] /\ (\A i \in 1..Len(cq2) : cq2[i] = cqq[i + 1])
      BY ONLY cqq \in Seq(AllAns), cqq # <<>>, HeadTailProperties, LenProperties
    <2>2. \A xx : xx \in Elems(cqq) <=> xx \in ({c} \cup Elems(cq2))
      <3> SUFFICES ASSUME NEW xx PROVE xx \in Elems(cqq) <=> xx \in ({c} \cup Elems(cq2)) OBVIOUS
      <3>1. xx \in Elems(cqq) => xx \in ({c} \cup Elems(cq2))
        <4> SUFFICES ASSUME xx \in Elems(cqq) PROVE xx = c \/ xx \in Elems(cq2) OBVIOUS
        <4>1. PICK i \in 1..Len(cqq) : cqq[i] = xx BY ONLY xx \in Elems(cqq) DEF Elems
        <4>2. CASE i = 1 BY ONLY <2>1, <4>1, <4>2
        <4>3. CASE i > 1
          <5>1. i - 1 \in 1..Len(cq2) /\ cq2[i - 1] = xx BY ONLY <2>1, <4>1, <4>3
          <5> QED BY ONLY <5>1 DEF Elems
        <4> QED BY ONLY <2>1, <4>1, <4>2, <4>3
      <3>2. xx \in ({c} \cup Elems(cq2)) => xx \in Elems(cqq)
        BY ONLY <2>1 DEF Elems
      <3> QED BY ONLY <3>1, <3>2
    <2>3. Elems(cqq) = {c} \cup Elems(cq2) BY ONLY <2>2, Zenon
    <2> QED BY ONLY <2>1, <2>3
  <1>1. AllocAnsPos(cq2, r) = AllocAnsPos(cqq, r)
    <2>1. \A xx : xx \in AllocAnsPos(cq2, r) <=> xx \in AllocAnsPos(cqq, r)
      <3> SUFFICES ASSUME NEW xx PROVE xx \in AllocAnsPos(cq2, r) <=> xx \in AllocAnsPos(cqq, r) OBVIOUS
      <3>1. xx \in AllocAnsPos(cq2, r) => xx \in AllocAnsPos(cqq, r)
        <4> SUFFICES ASSUME xx \in AllocAnsPos(cq2, r) PROVE xx \in AllocAnsPos(cqq, r) OBVIOUS
        <4>1. PICK i \in 1..Len(cq2) : cq2[i].t = "allocated" /\ cq2[i].q.r = r /\ xx \in Positions(cq2[i].q.at, cq2[i].q.n)
          BY ONLY xx \in AllocAnsPos(cq2, r) DEF AllocAnsPos
        <4>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cq2[i] BY ONLY <1>0, <4>1
        <4> QED BY ONLY <4>1, <4>2 DEF AllocAnsPos
      <3>2. xx \in AllocAnsPos(cqq, r) => xx \in AllocAnsPos(cq2, r)
        <4> SUFFICES ASSUME xx \in AllocAnsPos(cqq, r) PROVE xx \in AllocAnsPos(cq2, r) OBVIOUS
        <4>1. PICK i \in 1..Len(cqq) : cqq[i].t = "allocated" /\ cqq[i].q.r = r /\ xx \in Positions(cqq[i].q.at, cqq[i].q.n)
          BY ONLY xx \in AllocAnsPos(cqq, r) DEF AllocAnsPos
        <4>2. i # 1 BY ONLY <1>0, <4>1, ~(c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r)
        <4>3. i - 1 \in 1..Len(cq2) /\ cq2[i - 1] = cqq[i] BY ONLY <1>0, <4>1, <4>2
        <4> QED BY ONLY <4>1, <4>3 DEF AllocAnsPos
      <3> QED BY ONLY <3>1, <3>2
    <2> QED BY ONLY <2>1, Zenon
  <1>2. PinAnsPos(cq2, r) = PinAnsPos(cqq, r)
    <2>1. \A xx : xx \in PinAnsPos(cq2, r) <=> xx \in PinAnsPos(cqq, r)
      <3> SUFFICES ASSUME NEW xx PROVE xx \in PinAnsPos(cq2, r) <=> xx \in PinAnsPos(cqq, r) OBVIOUS
      <3>1. xx \in PinAnsPos(cq2, r) => xx \in PinAnsPos(cqq, r)
        <4> SUFFICES ASSUME xx \in PinAnsPos(cq2, r) PROVE xx \in PinAnsPos(cqq, r) OBVIOUS
        <4>1. PICK i \in 1..Len(cq2) : cq2[i].t = "pinned" /\ cq2[i].q.r = r /\ xx \in Positions(0, cq2[i].m)
          BY ONLY xx \in PinAnsPos(cq2, r) DEF PinAnsPos
        <4>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cq2[i] BY ONLY <1>0, <4>1
        <4> QED BY ONLY <4>1, <4>2 DEF PinAnsPos
      <3>2. xx \in PinAnsPos(cqq, r) => xx \in PinAnsPos(cq2, r)
        <4> SUFFICES ASSUME xx \in PinAnsPos(cqq, r) PROVE xx \in PinAnsPos(cq2, r) OBVIOUS
        <4>1. PICK i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r /\ xx \in Positions(0, cqq[i].m)
          BY ONLY xx \in PinAnsPos(cqq, r) DEF PinAnsPos
        <4>2. i # 1 BY ONLY <1>0, <4>1, ~(c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r)
        <4>3. i - 1 \in 1..Len(cq2) /\ cq2[i - 1] = cqq[i] BY ONLY <1>0, <4>1, <4>2
        <4> QED BY ONLY <4>1, <4>3 DEF PinAnsPos
      <3> QED BY ONLY <3>1, <3>2
    <2> QED BY ONLY <2>1, Zenon
  <1>3. PinAnsFullPos(cq2, r) = PinAnsFullPos(cqq, r)
    <2>1. \A xx : xx \in PinAnsFullPos(cq2, r) <=> xx \in PinAnsFullPos(cqq, r)
      <3> SUFFICES ASSUME NEW xx PROVE xx \in PinAnsFullPos(cq2, r) <=> xx \in PinAnsFullPos(cqq, r) OBVIOUS
      <3>1. xx \in PinAnsFullPos(cq2, r) => xx \in PinAnsFullPos(cqq, r)
        <4> SUFFICES ASSUME xx \in PinAnsFullPos(cq2, r) PROVE xx \in PinAnsFullPos(cqq, r) OBVIOUS
        <4>1. PICK i \in 1..Len(cq2) : cq2[i].t = "pinned" /\ cq2[i].q.r = r /\ xx \in Positions(0, cq2[i].q.n)
          BY ONLY xx \in PinAnsFullPos(cq2, r) DEF PinAnsFullPos
        <4>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cq2[i] BY ONLY <1>0, <4>1
        <4> QED BY ONLY <4>1, <4>2 DEF PinAnsFullPos
      <3>2. xx \in PinAnsFullPos(cqq, r) => xx \in PinAnsFullPos(cq2, r)
        <4> SUFFICES ASSUME xx \in PinAnsFullPos(cqq, r) PROVE xx \in PinAnsFullPos(cq2, r) OBVIOUS
        <4>1. PICK i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r /\ xx \in Positions(0, cqq[i].q.n)
          BY ONLY xx \in PinAnsFullPos(cqq, r) DEF PinAnsFullPos
        <4>2. i # 1 BY ONLY <1>0, <4>1, ~(c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r)
        <4>3. i - 1 \in 1..Len(cq2) /\ cq2[i - 1] = cqq[i] BY ONLY <1>0, <4>1, <4>2
        <4> QED BY ONLY <4>1, <4>3 DEF PinAnsFullPos
      <3> QED BY ONLY <3>1, <3>2
    <2> QED BY ONLY <2>1, Zenon
  <1>4. FullAnsPos(cq2, r) = FullAnsPos(cqq, r)
    <2>1. \A xx : xx \in FullAnsPos(cq2, r) <=> xx \in FullAnsPos(cqq, r)
      <3> SUFFICES ASSUME NEW xx PROVE xx \in FullAnsPos(cq2, r) <=> xx \in FullAnsPos(cqq, r) OBVIOUS
      <3>1. xx \in FullAnsPos(cq2, r) => xx \in FullAnsPos(cqq, r)
        <4> SUFFICES ASSUME xx \in FullAnsPos(cq2, r) PROVE xx \in FullAnsPos(cqq, r) OBVIOUS
        <4>1. PICK i \in 1..Len(cq2) : cq2[i].t = "full" /\ cq2[i].q.r = r /\ xx \in Positions(cq2[i].q.at, cq2[i].q.n)
          BY ONLY xx \in FullAnsPos(cq2, r) DEF FullAnsPos
        <4>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cq2[i] BY ONLY <1>0, <4>1
        <4> QED BY ONLY <4>1, <4>2 DEF FullAnsPos
      <3>2. xx \in FullAnsPos(cqq, r) => xx \in FullAnsPos(cq2, r)
        <4> SUFFICES ASSUME xx \in FullAnsPos(cqq, r) PROVE xx \in FullAnsPos(cq2, r) OBVIOUS
        <4>1. PICK i \in 1..Len(cqq) : cqq[i].t = "full" /\ cqq[i].q.r = r /\ xx \in Positions(cqq[i].q.at, cqq[i].q.n)
          BY ONLY xx \in FullAnsPos(cqq, r) DEF FullAnsPos
        <4>2. i # 1 BY ONLY <1>0, <4>1, ~(c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r)
        <4>3. i - 1 \in 1..Len(cq2) /\ cq2[i - 1] = cqq[i] BY ONLY <1>0, <4>1, <4>2
        <4> QED BY ONLY <4>1, <4>3 DEF FullAnsPos
      <3> QED BY ONLY <3>1, <3>2
    <2> QED BY ONLY <2>1, Zenon
  <1>5. CountAllocPinAns(cq2, r) = CountAllocPinAns(cqq, r)
    <2> DEFINE F(a) == IF a.t \in {"allocated", "full", "pinned"} /\ a.q.r = r THEN 1 ELSE 0
    <2>1. \A a \in AllAns : F(a) \in Nat BY DEF F
    <2>2. F(c) = 0 BY ONLY ~(c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r) DEF F
    <2>3. SumSeq(cqq, F) = F(c) + SumSeq(cq2, F)
      <3>0. cqq \in Seq(AllAns) /\ cqq # <<>> BY ONLY cqq \in Seq(AllAns), cqq # <<>>
      <3>1. HIDE DEF F
      <3> QED BY ONLY <3>0, <2>1, SumSeqTail, Isa
    <2>4. SumSeq(cq2, F) \in Nat
      <3>0. cq2 \in Seq(AllAns) BY ONLY <1>0
      <3>1. HIDE DEF F, cq2
      <3> QED BY ONLY <3>0, <2>1, SumSeqNat, Isa
    <2>5. SumSeq(cq2, F) = SumSeq(cqq, F)
      <3>1. HIDE DEF F
      <3> QED BY ONLY <2>2, <2>3, <2>4
    <2>6. SumSeq(cq2, F) = CountAllocPinAns(cq2, r) /\ SumSeq(cqq, F) = CountAllocPinAns(cqq, r)
      BY ONLY Isa DEF CountAllocPinAns, F
    <2> QED BY ONLY <2>5, <2>6, Zenon
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA AllAnsQ ==
  \A a \in AllAns : a.q \in AllReqs
  BY Zenon DEF AllAns, AllReqs, StampedReqSet

LEMMA CountAllocPinReqNat ==
  ASSUME NEW pipe \in Seq(AllReqs), NEW r
  PROVE  CountAllocPinReq(pipe, r) \in Nat
  <1> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
  <1>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
  <1>2. SumSeq(pipe, F) \in Nat
    <2>1. HIDE DEF F
    <2> QED BY ONLY pipe \in Seq(AllReqs), <1>1, SumSeqNat, Isa
  <1>3. SumSeq(pipe, F) = CountAllocPinReq(pipe, r) BY ONLY Isa DEF CountAllocPinReq, F
  <1> QED BY ONLY <1>2, <1>3, Zenon

LEMMA CountAllocPinAnsNat ==
  ASSUME NEW cqq \in Seq(AllAns), NEW r
  PROVE  CountAllocPinAns(cqq, r) \in Nat
  <1> DEFINE F(a) == IF a.t \in {"allocated", "full", "pinned"} /\ a.q.r = r THEN 1 ELSE 0
  <1>1. \A a \in AllAns : F(a) \in Nat BY DEF F
  <1>2. SumSeq(cqq, F) \in Nat
    <2>1. HIDE DEF F
    <2> QED BY ONLY cqq \in Seq(AllAns), <1>1, SumSeqNat, Isa
  <1>3. SumSeq(cqq, F) = CountAllocPinAns(cqq, r) BY ONLY Isa DEF CountAllocPinAns, F
  <1> QED BY ONLY <1>2, <1>3, Zenon

LEMMA CountAllocPinReqElemsZero ==
  ASSUME NEW pipe \in Seq(AllReqs), NEW r, CountAllocPinReq(pipe, r) = 0
  PROVE  ~\E q \in Elems(pipe) : q.t \in {"alloc", "pin"} /\ q.r = r
  <1> SUFFICES ASSUME NEW q \in Elems(pipe), q.t \in {"alloc", "pin"}, q.r = r PROVE FALSE OBVIOUS
  <1>1. PICK j \in 1..Len(pipe) : pipe[j] = q BY ONLY q \in Elems(pipe) DEF Elems
  <1> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
  <1>2. \A y \in AllReqs : F(y) \in Nat BY DEF F
  <1>3. SumSeq(pipe, F) = SumSeq(SubSeq(pipe, 1, j - 1), F) + SumSeq(SubSeq(pipe, j, Len(pipe)), F)
    <2> DEFINE k == j - 1
    <2>0. k \in 0..Len(pipe) /\ k + 1 = j BY ONLY pipe \in Seq(AllReqs), <1>1, LenProperties DEF k
    <2>1. SumSeq(pipe, F) = SumSeq(SubSeq(pipe, 1, k), F) + SumSeq(SubSeq(pipe, k + 1, Len(pipe)), F)
      <3>1. HIDE DEF F, k
      <3> QED BY ONLY pipe \in Seq(AllReqs), <2>0, <1>2, SumSeqSubSeqSplit, Isa
    <2>2. HIDE DEF F
    <2> QED BY ONLY <2>0, <2>1 DEF k
  <1>4. SubSeq(pipe, j, Len(pipe)) \in Seq(AllReqs) /\ SubSeq(pipe, j, Len(pipe)) # <<>>
        /\ Head(SubSeq(pipe, j, Len(pipe))) = q
    <2>1. j \in Int /\ Len(pipe) \in Int /\ j >= 1 /\ j <= Len(pipe) BY ONLY pipe \in Seq(AllReqs), <1>1, LenProperties
    <2>2. SubSeq(pipe, j, Len(pipe)) \in Seq(AllReqs) /\ Len(SubSeq(pipe, j, Len(pipe))) = Len(pipe) - j + 1
          /\ SubSeq(pipe, j, Len(pipe))[1] = q
      BY ONLY pipe \in Seq(AllReqs), <1>1, <2>1, SubSeqProp
    <2> QED BY ONLY <2>1, <2>2, EmptySeq, HeadTailProperties
  <1>5. SumSeq(SubSeq(pipe, j, Len(pipe)), F) \in Nat /\ SumSeq(SubSeq(pipe, j, Len(pipe)), F) >= 1
    <2>1. SumSeq(SubSeq(pipe, j, Len(pipe)), F) = F(q) + SumSeq(Tail(SubSeq(pipe, j, Len(pipe))), F)
      <3>0. SubSeq(pipe, j, Len(pipe)) \in Seq(AllReqs) /\ SubSeq(pipe, j, Len(pipe)) # <<>> BY ONLY <1>4
      <3>1. HIDE DEF F
      <3> QED BY ONLY <3>0, <1>2, <1>4, SumSeqTail, Isa
    <2>2. SumSeq(Tail(SubSeq(pipe, j, Len(pipe))), F) \in Nat
      <3>0. Tail(SubSeq(pipe, j, Len(pipe))) \in Seq(AllReqs) BY ONLY <1>4, HeadTailProperties
      <3>1. HIDE DEF F
      <3> QED BY ONLY <3>0, <1>2, SumSeqNat, Isa
    <2>3. F(q) = 1 BY ONLY q.t \in {"alloc", "pin"}, q.r = r DEF F
    <2>4. HIDE DEF F
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1>6. SumSeq(SubSeq(pipe, 1, j - 1), F) \in Nat
    <2>0. SubSeq(pipe, 1, j - 1) \in Seq(AllReqs) BY ONLY pipe \in Seq(AllReqs), <1>1, SubSeqProp, LenProperties
    <2>1. HIDE DEF F
    <2> QED BY ONLY <2>0, <1>2, SumSeqNat, Isa
  <1>7. SumSeq(pipe, F) = CountAllocPinReq(pipe, r) BY ONLY Isa DEF CountAllocPinReq, F
  <1>h. HIDE DEF F
  <1>8. SumSeq(pipe, F) >= 1 BY ONLY <1>3, <1>5, <1>6
  <1> QED BY ONLY CountAllocPinReq(pipe, r) = 0, <1>7, <1>8

LEMMA CountAllocPinAnsZero ==
  ASSUME NEW cqq \in Seq(AllAns), NEW r, CountAllocPinAns(cqq, r) = 0
  PROVE  ~\E a \in Elems(cqq) : a.t \in {"allocated", "full", "pinned"} /\ a.q.r = r
  <1> SUFFICES ASSUME NEW a \in Elems(cqq), a.t \in {"allocated", "full", "pinned"}, a.q.r = r PROVE FALSE OBVIOUS
  <1>1. PICK j \in 1..Len(cqq) : cqq[j] = a BY ONLY a \in Elems(cqq) DEF Elems
  <1> DEFINE F(y) == IF y.t \in {"allocated", "full", "pinned"} /\ y.q.r = r THEN 1 ELSE 0
  <1>2. \A y \in AllAns : F(y) \in Nat BY DEF F
  <1>3. SumSeq(cqq, F) = SumSeq(SubSeq(cqq, 1, j - 1), F) + SumSeq(SubSeq(cqq, j, Len(cqq)), F)
    <2> DEFINE k == j - 1
    <2>0. k \in 0..Len(cqq) /\ k + 1 = j BY ONLY cqq \in Seq(AllAns), <1>1, LenProperties DEF k
    <2>1. SumSeq(cqq, F) = SumSeq(SubSeq(cqq, 1, k), F) + SumSeq(SubSeq(cqq, k + 1, Len(cqq)), F)
      <3>1. HIDE DEF F, k
      <3> QED BY ONLY cqq \in Seq(AllAns), <2>0, <1>2, SumSeqSubSeqSplit, Isa
    <2>2. HIDE DEF F
    <2> QED BY ONLY <2>0, <2>1 DEF k
  <1>4. SubSeq(cqq, j, Len(cqq)) \in Seq(AllAns) /\ SubSeq(cqq, j, Len(cqq)) # <<>>
        /\ Head(SubSeq(cqq, j, Len(cqq))) = a
    <2>1. j \in Int /\ Len(cqq) \in Int /\ j >= 1 /\ j <= Len(cqq) BY ONLY cqq \in Seq(AllAns), <1>1, LenProperties
    <2>2. SubSeq(cqq, j, Len(cqq)) \in Seq(AllAns) /\ Len(SubSeq(cqq, j, Len(cqq))) = Len(cqq) - j + 1
          /\ SubSeq(cqq, j, Len(cqq))[1] = a
      BY ONLY cqq \in Seq(AllAns), <1>1, <2>1, SubSeqProp
    <2> QED BY ONLY <2>1, <2>2, EmptySeq, HeadTailProperties
  <1>5. SumSeq(SubSeq(cqq, j, Len(cqq)), F) \in Nat /\ SumSeq(SubSeq(cqq, j, Len(cqq)), F) >= 1
    <2>1. SumSeq(SubSeq(cqq, j, Len(cqq)), F) = F(a) + SumSeq(Tail(SubSeq(cqq, j, Len(cqq))), F)
      <3>0. SubSeq(cqq, j, Len(cqq)) \in Seq(AllAns) /\ SubSeq(cqq, j, Len(cqq)) # <<>> BY ONLY <1>4
      <3>1. HIDE DEF F
      <3> QED BY ONLY <3>0, <1>2, <1>4, SumSeqTail, Isa
    <2>2. SumSeq(Tail(SubSeq(cqq, j, Len(cqq))), F) \in Nat
      <3>0. Tail(SubSeq(cqq, j, Len(cqq))) \in Seq(AllAns) BY ONLY <1>4, HeadTailProperties
      <3>1. HIDE DEF F
      <3> QED BY ONLY <3>0, <1>2, SumSeqNat, Isa
    <2>3. F(a) = 1 BY ONLY a.t \in {"allocated", "full", "pinned"}, a.q.r = r DEF F
    <2>4. HIDE DEF F
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1>6. SumSeq(SubSeq(cqq, 1, j - 1), F) \in Nat
    <2>0. SubSeq(cqq, 1, j - 1) \in Seq(AllAns) BY ONLY cqq \in Seq(AllAns), <1>1, SubSeqProp, LenProperties
    <2>1. HIDE DEF F
    <2> QED BY ONLY <2>0, <1>2, SumSeqNat, Isa
  <1>7. SumSeq(cqq, F) = CountAllocPinAns(cqq, r) BY ONLY Isa DEF CountAllocPinAns, F
  <1>h. HIDE DEF F
  <1>8. SumSeq(cqq, F) >= 1 BY ONLY <1>3, <1>5, <1>6
  <1> QED BY ONLY CountAllocPinAns(cqq, r) = 0, <1>7, <1>8

LEMMA PinPipeKeys ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh,
         SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh),
         OwnerInvAt(ss, pp, xx, sqq, cqq)
  PROVE  \A q \in Elems(sqq \o ss.held) : q.t = "pin" => \A j \in 0..(q.n - 1) : KeyAt(q.r, j) \in Keys
  <1> DEFINE pipe == sqq \o ss.held
  <1> SUFFICES ASSUME NEW q \in Elems(pipe), q.t = "pin", NEW j \in 0..(q.n - 1)
               PROVE  KeyAt(q.r, j) \in Keys OBVIOUS
  <1>1. pipe \in Seq(AllReqs)
    BY ONLY SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh), ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
  <1>2. PICK i \in 1..Len(pipe) : pipe[i] = q BY ONLY q \in Elems(pipe) DEF Elems
  <1>3. q \in PinReqs /\ q.r \in Req /\ q.n \in Nat
    <2>1. q \in AllReqs BY ONLY <1>1, q \in Elems(pipe), ElemsSubset
    <2>2. q \in PinReqs BY ONLY <2>1, q.t = "pin", AllReqsTag
    <2> QED BY ONLY <2>2 DEF PinReqs
  <1>4. q.n <= Prompt[q.r] - 1
    <2>1. PipeAllocValid(pp, pipe, q.r)
      BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), <1>3, Zenon DEF OwnerInvAt
    <2> QED BY ONLY <2>1, <1>2, q.t = "pin" DEF PipeAllocValid
  <1>5. j \in 0..(Prompt[q.r] - 1) BY ONLY <1>3, <1>4, j \in 0..(q.n - 1), ReqProp
  <1> QED BY ONLY <1>3, <1>5, KeyAtProp

LEMMA PinnedAnsKeys ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh,
         SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh),
         OwnerInvAt(ss, pp, xx, sqq, cqq)
  PROVE  \A a \in Elems(cqq) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) : KeyAt(a.q.r, j) \in Keys
  <1> DEFINE pipe == sqq \o ss.held
  <1> SUFFICES ASSUME NEW a \in Elems(cqq), a.t = "pinned", NEW j \in 0..(a.q.n - 1)
               PROVE  KeyAt(a.q.r, j) \in Keys OBVIOUS
  <1>1. cqq \in Seq(AllAns) BY ONLY SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh) DEF SchedTypeInvAt, QueueType
  <1>2. PICK i \in 1..Len(cqq) : cqq[i] = a BY ONLY a \in Elems(cqq) DEF Elems
  <1>3. a.q \in PinReqs /\ a.q.r \in Req /\ a.q.n \in Nat /\ HasReq(a.q, a.q.r)
    <2>1. a \in AllAns BY ONLY <1>1, a \in Elems(cqq), ElemsSubset
    <2>2. a \in [t : {"pinned"}, q : PinReqs, m : Nat] BY ONLY <2>1, a.t = "pinned", AllAnsTag
    <2> QED BY ONLY <2>2 DEF PinReqs, HasReq
  <1>4. ss.st[a.q.r] = "adm"
    <2>1. ss.st[a.q.r] \in {"wait", "adm", "run", "drop", "done"}
      BY ONLY SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh), <1>3 DEF SchedTypeInvAt, SchedPosType
    <2>2. ss.st[a.q.r] \notin {"wait", "done"}
      <3> SUFFICES ASSUME ss.st[a.q.r] \in {"wait", "done"} PROVE FALSE OBVIOUS
      <3>1. ReqIdleInv(ss, pp, xx, pipe, cqq, a.q.r)
        BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), <1>3, ss.st[a.q.r] \in {"wait", "done"}, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>3, a \in Elems(cqq), a.t = "pinned" DEF ReqIdleInv
    <2>3. ss.st[a.q.r] \notin {"run", "drop"}
      <3> SUFFICES ASSUME ss.st[a.q.r] \in {"run", "drop"} PROVE FALSE OBVIOUS
      <3>1. ReqRunInv(ss, pp, xx, pipe, cqq, a.q.r)
        BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), <1>3, ss.st[a.q.r] \in {"run", "drop"}, Zenon DEF OwnerInvAt
      <3>2. ~\E c0 \in Elems(cqq) : c0.t = "pinned" /\ c0.q.r = a.q.r
        BY ONLY <3>1, Zenon DEF ReqRunInv
      <3> QED BY ONLY <3>2, a \in Elems(cqq), a.t = "pinned"
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1>5. a.q.n <= Prompt[a.q.r] - 1
    <2>1. ReqAdmInv(ss, pp, xx, pipe, cqq, a.q.r)
      BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), <1>3, <1>4, Zenon DEF OwnerInvAt
    <2>2. ss.exp[a.q.r] <= Prompt[a.q.r] - 1
          /\ (\A k \in 1..Len(cqq) : cqq[k].t = "pinned" /\ cqq[k].q.r = a.q.r =>
                cqq[k].q.n = ss.exp[a.q.r] /\ cqq[k].m <= cqq[k].q.n)
      BY ONLY <2>1, Zenon DEF ReqAdmInv
    <2> QED BY ONLY <2>2, <1>2, a.t = "pinned"
  <1>6. j \in 0..(Prompt[a.q.r] - 1) BY ONLY <1>3, <1>5, j \in 0..(a.q.n - 1), ReqProp
  <1> QED BY ONLY <1>3, <1>6, KeyAtProp

LEMMA ReqIdleTailSame ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW x1, NEW x2, NEW pipe, NEW cqq, NEW r \in Req,
         ReqIdleInv(s1, pp, x1, pipe, cqq, r),
         cqq \in Seq(AllAns), cqq # <<>>, ~HasReq(Head(cqq).q, r),
         s2.comp[r] = s1.comp[r], s2.asked[r] = s1.asked[r], s2.exp[r] = s1.exp[r],
         s2.hit[r] = s1.hit[r], s2.shr[r] = s1.shr[r], s2.know[r] = s1.know[r],
         s2.infl[r] = s1.infl[r], s2.pend[r] = s1.pend[r], s2.det[r] = s1.det[r],
         x2.stamping = x1.stamping
  PROVE  ReqIdleInv(s2, pp, x2, pipe, Tail(cqq), r)
  <1> DEFINE c == Head(cqq)
             cq2 == Tail(cqq)
  <1>0. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cq2) = Len(cqq) - 1
        /\ c = cqq[1] /\ (\A i \in 1..Len(cq2) : cq2[i] = cqq[i + 1]) /\ Elems(cq2) \subseteq Elems(cqq)
    BY ONLY cqq \in Seq(AllAns), cqq # <<>>, HeadTailProperties, LenProperties DEF Elems
  <1>1. DetachLoc(pp, x1, pipe, cqq, r) => DetachLoc(pp, x2, pipe, cq2, r)
    <2> SUFFICES ASSUME DetachLoc(pp, x1, pipe, cqq, r) PROVE DetachLoc(pp, x2, pipe, cq2, r) OBVIOUS
    <2>1. ~(c.q.t = "detach" /\ c.q.r = r) BY ONLY ~HasReq(c.q, r) DEF HasReq
    <2>2. CASE \E d \in 1..Len(cqq) :
                 /\ cqq[d].t = "done" /\ cqq[d].q.t = "detach" /\ cqq[d].q.r = r
                 /\ ~\E q \in Elems(x1.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
                 /\ ~\E j \in 1..Len(cqq) : j # d /\ cqq[j].q.t = "detach" /\ cqq[j].q.r = r
                 /\ ~\E j \in (d + 1)..Len(cqq) : HasReq(cqq[j].q, r)
                 /\ \A i \in Pos : pp.pos[r][i] = None
      <3>1. PICK d \in 1..Len(cqq) :
              /\ cqq[d].t = "done" /\ cqq[d].q.t = "detach" /\ cqq[d].q.r = r
              /\ ~\E q \in Elems(x1.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
              /\ ~\E j \in 1..Len(cqq) : j # d /\ cqq[j].q.t = "detach" /\ cqq[j].q.r = r
              /\ ~\E j \in (d + 1)..Len(cqq) : HasReq(cqq[j].q, r)
              /\ \A i \in Pos : pp.pos[r][i] = None
        BY ONLY <2>2
      <3>2. d >= 2 /\ d - 1 \in 1..Len(cq2) /\ cq2[d - 1] = cqq[d]
        BY ONLY <1>0, <2>1, <3>1
      <3>3. /\ cq2[d - 1].t = "done" /\ cq2[d - 1].q.t = "detach" /\ cq2[d - 1].q.r = r
            /\ ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
            /\ ~\E j \in 1..Len(cq2) : j # (d - 1) /\ cq2[j].q.t = "detach" /\ cq2[j].q.r = r
            /\ ~\E j \in ((d - 1) + 1)..Len(cq2) : HasReq(cq2[j].q, r)
            /\ \A i \in Pos : pp.pos[r][i] = None
        BY ONLY <1>0, <3>1, <3>2, x2.stamping = x1.stamping
      <3> QED BY ONLY <3>2, <3>3 DEF DetachLoc
    <2>3. CASE ~(\E d \in 1..Len(cqq) :
                 /\ cqq[d].t = "done" /\ cqq[d].q.t = "detach" /\ cqq[d].q.r = r
                 /\ ~\E q \in Elems(x1.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
                 /\ ~\E j \in 1..Len(cqq) : j # d /\ cqq[j].q.t = "detach" /\ cqq[j].q.r = r
                 /\ ~\E j \in (d + 1)..Len(cqq) : HasReq(cqq[j].q, r)
                 /\ \A i \in Pos : pp.pos[r][i] = None)
      BY ONLY DetachLoc(pp, x1, pipe, cqq, r), <1>0, <2>3, x2.stamping = x1.stamping DEF DetachLoc
    <2> QED BY ONLY <2>2, <2>3
  <1> QED BY ONLY ReqIdleInv(s1, pp, x1, pipe, cqq, r), <1>0, <1>1,
                  s2.comp[r] = s1.comp[r], s2.asked[r] = s1.asked[r], s2.exp[r] = s1.exp[r],
                  s2.hit[r] = s1.hit[r], s2.shr[r] = s1.shr[r], s2.know[r] = s1.know[r],
                  s2.infl[r] = s1.infl[r], s2.pend[r] = s1.pend[r], s2.det[r] = s1.det[r],
                  x2.stamping = x1.stamping DEF ReqIdleInv

LEMMA DetachLocTail ==
  ASSUME NEW pp, NEW xx, NEW pipe, NEW cqq, NEW r \in Req,
         DetachLoc(pp, xx, pipe, cqq, r),
         cqq \in Seq(AllAns), cqq # <<>>,
         ~(Head(cqq).q.t = "detach" /\ Head(cqq).q.r = r)
  PROVE  DetachLoc(pp, xx, pipe, Tail(cqq), r)
  <1> DEFINE c == Head(cqq)
             cq2 == Tail(cqq)
  <1>0. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cq2) = Len(cqq) - 1
        /\ c = cqq[1] /\ (\A i \in 1..Len(cq2) : cq2[i] = cqq[i + 1]) /\ Elems(cq2) \subseteq Elems(cqq)
    BY ONLY cqq \in Seq(AllAns), cqq # <<>>, HeadTailProperties, LenProperties DEF Elems
  <1>1. CASE \E d \in 1..Len(cqq) :
               /\ cqq[d].t = "done" /\ cqq[d].q.t = "detach" /\ cqq[d].q.r = r
               /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
               /\ ~\E j \in 1..Len(cqq) : j # d /\ cqq[j].q.t = "detach" /\ cqq[j].q.r = r
               /\ ~\E j \in (d + 1)..Len(cqq) : HasReq(cqq[j].q, r)
               /\ \A i \in Pos : pp.pos[r][i] = None
    <2>1. PICK d \in 1..Len(cqq) :
            /\ cqq[d].t = "done" /\ cqq[d].q.t = "detach" /\ cqq[d].q.r = r
            /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
            /\ ~\E j \in 1..Len(cqq) : j # d /\ cqq[j].q.t = "detach" /\ cqq[j].q.r = r
            /\ ~\E j \in (d + 1)..Len(cqq) : HasReq(cqq[j].q, r)
            /\ \A i \in Pos : pp.pos[r][i] = None
      BY ONLY <1>1
    <2>2. d >= 2 /\ d - 1 \in 1..Len(cq2) /\ cq2[d - 1] = cqq[d]
      BY ONLY <1>0, <2>1, ~(c.q.t = "detach" /\ c.q.r = r)
    <2>3. /\ cq2[d - 1].t = "done" /\ cq2[d - 1].q.t = "detach" /\ cq2[d - 1].q.r = r
          /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
          /\ ~\E j \in 1..Len(cq2) : j # (d - 1) /\ cq2[j].q.t = "detach" /\ cq2[j].q.r = r
          /\ ~\E j \in ((d - 1) + 1)..Len(cq2) : HasReq(cq2[j].q, r)
          /\ \A i \in Pos : pp.pos[r][i] = None
      BY ONLY <1>0, <2>1, <2>2
    <2> QED BY ONLY <2>2, <2>3 DEF DetachLoc
  <1>2. CASE ~(\E d \in 1..Len(cqq) :
               /\ cqq[d].t = "done" /\ cqq[d].q.t = "detach" /\ cqq[d].q.r = r
               /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
               /\ ~\E j \in 1..Len(cqq) : j # d /\ cqq[j].q.t = "detach" /\ cqq[j].q.r = r
               /\ ~\E j \in (d + 1)..Len(cqq) : HasReq(cqq[j].q, r)
               /\ \A i \in Pos : pp.pos[r][i] = None)
    BY ONLY DetachLoc(pp, xx, pipe, cqq, r), <1>0, <1>2 DEF DetachLoc
  <1> QED BY ONLY <1>1, <1>2

LEMMA ReqAdmTailSame ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW x1, NEW x2, NEW pipe, NEW cqq, NEW r \in Req,
         ReqAdmInv(s1, pp, x1, pipe, cqq, r),
         cqq \in Seq(AllAns), cqq # <<>>,
         ~(Head(cqq).t \in {"allocated", "full", "pinned"} /\ Head(cqq).q.r = r),
         s2.det[r] = s1.det[r], s2.comp[r] = s1.comp[r], s2.shr[r] = s1.shr[r],
         s2.infl[r] = s1.infl[r], s2.exp[r] = s1.exp[r], s2.hit[r] = s1.hit[r],
         s2.asked[r] = s1.asked[r], s2.know[r] = s1.know[r], s2.pend[r] = s1.pend[r],
         x2.stamping = x1.stamping
           \/ ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer :
                 q.t \in {"detach", "commit"} /\ q.r = r
  PROVE  ReqAdmInv(s2, pp, x2, pipe, Tail(cqq), r)
  <1> DEFINE c == Head(cqq)
             cq2 == Tail(cqq)
  <1>0. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cq2) = Len(cqq) - 1
        /\ c = cqq[1] /\ (\A i \in 1..Len(cq2) : cq2[i] = cqq[i + 1]) /\ Elems(cq2) \subseteq Elems(cqq)
    BY ONLY cqq \in Seq(AllAns), cqq # <<>>, HeadTailProperties, LenProperties DEF Elems
  <1>pp. /\ AllocAnsPos(cq2, r) = AllocAnsPos(cqq, r)
        /\ PinAnsPos(cq2, r) = PinAnsPos(cqq, r)
        /\ PinAnsFullPos(cq2, r) = PinAnsFullPos(cqq, r)
        /\ FullAnsPos(cq2, r) = FullAnsPos(cqq, r)
        /\ CountAllocPinAns(cq2, r) = CountAllocPinAns(cqq, r)
    BY ONLY cqq \in Seq(AllAns), cqq # <<>>, r \in Req,
            ~(Head(cqq).t \in {"allocated", "full", "pinned"} /\ Head(cqq).q.r = r), AnsPosTailSame
  <1>1. /\ ~s2.det[r] /\ s2.comp[r] = 0 /\ s2.shr[r] = 0 /\ ~s2.infl[r]
        /\ s2.exp[r] <= Prompt[r] - 1 /\ s2.hit[r] <= s2.exp[r]
        /\ s2.asked[r] >= s2.exp[r] + 1 /\ s2.asked[r] <= Total[r]
        /\ s2.pend[r] = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq2, r)
        /\ ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer :
              q.t \in {"detach", "commit"} /\ q.r = r
        /\ ~\E a \in Elems(cq2) : a.q.t \in {"detach", "commit"} /\ a.q.r = r
        /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s2.exp[r])
        /\ (\A i \in 1..Len(cq2) : cq2[i].t = "pinned" /\ cq2[i].q.r = r =>
              cq2[i].q.n = s2.exp[r] /\ cq2[i].m <= cq2[i].q.n)
        /\ ~\E i, j \in 1..Len(cq2) : i # j /\ cq2[i].t = "pinned" /\ cq2[j].t = "pinned"
                                        /\ cq2[i].q.r = r /\ cq2[j].q.r = r
        /\ ~(\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
           \/ ~(\E a \in Elems(cq2) : a.t = "pinned" /\ a.q.r = r)
        /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
              /\ ~\E a \in Elems(cq2) : a.t \in {"allocated", "full"} /\ a.q.r = r
              /\ \A i, j \in 1..Len(pipe) :
                    pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
        /\ (\A i, j \in 1..Len(cq2) :
              cq2[i].t = "pinned" /\ cq2[i].q.r = r /\ cq2[j].t \in {"allocated", "full"} /\ cq2[j].q.r = r => i < j)
    <2>0. /\ ~s1.det[r] /\ s1.comp[r] = 0 /\ s1.shr[r] = 0 /\ ~s1.infl[r]
          /\ s1.exp[r] <= Prompt[r] - 1 /\ s1.hit[r] <= s1.exp[r]
          /\ s1.asked[r] >= s1.exp[r] + 1 /\ s1.asked[r] <= Total[r]
          /\ s1.pend[r] = CountAllocPinReq(pipe, r) + CountAllocPinAns(cqq, r)
          /\ ~\E q \in Elems(x1.stamping) \cup Elems(pipe) \cup pp.defer :
                q.t \in {"detach", "commit"} /\ q.r = r
          /\ ~\E a \in Elems(cqq) : a.q.t \in {"detach", "commit"} /\ a.q.r = r
          /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s1.exp[r])
          /\ (\A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r =>
                cqq[i].q.n = s1.exp[r] /\ cqq[i].m <= cqq[i].q.n)
          /\ ~\E i, j \in 1..Len(cqq) : i # j /\ cqq[i].t = "pinned" /\ cqq[j].t = "pinned"
                                         /\ cqq[i].q.r = r /\ cqq[j].q.r = r
          /\ ~(\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
             \/ ~(\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r)
          /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                /\ ~\E a \in Elems(cqq) : a.t \in {"allocated", "full"} /\ a.q.r = r
                /\ \A i, j \in 1..Len(pipe) :
                      pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
          /\ (\A i, j \in 1..Len(cqq) :
                cqq[i].t = "pinned" /\ cqq[i].q.r = r /\ cqq[j].t \in {"allocated", "full"} /\ cqq[j].q.r = r => i < j)
      BY ONLY ReqAdmInv(s1, pp, x1, pipe, cqq, r), Zenon DEF ReqAdmInv
    <2>1. /\ (\A i \in 1..Len(cq2) : cq2[i].t = "pinned" /\ cq2[i].q.r = r =>
                cq2[i].q.n = s2.exp[r] /\ cq2[i].m <= cq2[i].q.n)
          /\ (~\E i, j \in 1..Len(cq2) : i # j /\ cq2[i].t = "pinned" /\ cq2[j].t = "pinned"
                                         /\ cq2[i].q.r = r /\ cq2[j].q.r = r)
          /\ (\A i, j \in 1..Len(cq2) :
                cq2[i].t = "pinned" /\ cq2[i].q.r = r /\ cq2[j].t \in {"allocated", "full"} /\ cq2[j].q.r = r => i < j)
      <3>1. \A i \in 1..Len(cq2) : cq2[i].t = "pinned" /\ cq2[i].q.r = r =>
              cq2[i].q.n = s2.exp[r] /\ cq2[i].m <= cq2[i].q.n
        BY ONLY <2>0, <1>0, s2.exp[r] = s1.exp[r]
      <3>2. ~\E i, j \in 1..Len(cq2) : i # j /\ cq2[i].t = "pinned" /\ cq2[j].t = "pinned"
                                       /\ cq2[i].q.r = r /\ cq2[j].q.r = r
        BY ONLY <2>0, <1>0
      <3>3. \A i, j \in 1..Len(cq2) :
              cq2[i].t = "pinned" /\ cq2[i].q.r = r /\ cq2[j].t \in {"allocated", "full"} /\ cq2[j].q.r = r => i < j
        BY ONLY <2>0, <1>0
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2> QED BY ONLY <2>0, <2>1, <1>0, <1>pp, s2.det[r] = s1.det[r], s2.comp[r] = s1.comp[r],
                    s2.shr[r] = s1.shr[r], s2.infl[r] = s1.infl[r], s2.exp[r] = s1.exp[r],
                    s2.hit[r] = s1.hit[r], s2.asked[r] = s1.asked[r], s2.pend[r] = s1.pend[r],
                    x2.stamping = x1.stamping
                      \/ ~\E q \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer :
                            q.t \in {"detach", "commit"} /\ q.r = r
  <1>2. /\ s2.know[r] \subseteq 0..(s2.asked[r] - 1)
        /\ AllocPipePos(pipe, r) \subseteq 0..(s2.asked[r] - 1)
        /\ PinPipePos(pipe, r) \subseteq 0..(s2.asked[r] - 1)
        /\ AllocAnsPos(cq2, r) \subseteq 0..(s2.asked[r] - 1)
        /\ PinAnsFullPos(cq2, r) \subseteq 0..(s2.asked[r] - 1)
        /\ FullAnsPos(cq2, r) \subseteq 0..(s2.asked[r] - 1)
        /\ s2.know[r] \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                            \cup AllocAnsPos(cq2, r) \cup PinAnsFullPos(cq2, r)) = {}
        /\ AllocAnsPos(cq2, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                     \cup PinAnsFullPos(cq2, r)) = {}
        /\ PinAnsFullPos(cq2, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)) = {}
        /\ (\A i, j \in 1..Len(cq2) :
              i # j /\ cq2[i].t = "allocated" /\ cq2[j].t = "allocated"
              /\ cq2[i].q.r = r /\ cq2[j].q.r = r =>
                 Positions(cq2[i].q.at, cq2[i].q.n) \cap Positions(cq2[j].q.at, cq2[j].q.n) = {})
        /\ (\A i \in 0..(s2.hit[r] - 1) : i \in s2.know[r])
        /\ (((\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
             \/ (\E a \in Elems(cq2) : a.t = "pinned" /\ a.q.r = r)) => s2.hit[r] = 0)
        /\ ((~\E a \in Elems(cq2) : a.t = "full" /\ a.q.r = r) =>
              \A i \in s2.exp[r]..(s2.asked[r] - 1) :
                 i \in s2.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(cq2, r))
        /\ (\A i \in s2.hit[r]..(s2.exp[r] - 1) : i \notin s2.know[r])
        /\ (s2.hit[r]..(s2.exp[r] - 1)) \cap (AllocPipePos(pipe, r) \cup AllocAnsPos(cq2, r)) = {}
        /\ (\A i \in Pos :
              CASE i \in s2.know[r] ->
                     IF i < s2.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                [] i \in AllocAnsPos(cq2, r) -> pp.pos[r][i] = Priv
                [] i \in PinAnsPos(cq2, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                [] OTHER -> pp.pos[r][i] = None)
    <2>0. /\ s1.know[r] \subseteq 0..(s1.asked[r] - 1)
          /\ AllocPipePos(pipe, r) \subseteq 0..(s1.asked[r] - 1)
          /\ PinPipePos(pipe, r) \subseteq 0..(s1.asked[r] - 1)
          /\ AllocAnsPos(cqq, r) \subseteq 0..(s1.asked[r] - 1)
          /\ PinAnsFullPos(cqq, r) \subseteq 0..(s1.asked[r] - 1)
          /\ FullAnsPos(cqq, r) \subseteq 0..(s1.asked[r] - 1)
          /\ s1.know[r] \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                              \cup AllocAnsPos(cqq, r) \cup PinAnsFullPos(cqq, r)) = {}
          /\ AllocAnsPos(cqq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                      \cup PinAnsFullPos(cqq, r)) = {}
          /\ PinAnsFullPos(cqq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)) = {}
          /\ (\A i, j \in 1..Len(cqq) :
                i # j /\ cqq[i].t = "allocated" /\ cqq[j].t = "allocated"
                /\ cqq[i].q.r = r /\ cqq[j].q.r = r =>
                   Positions(cqq[i].q.at, cqq[i].q.n) \cap Positions(cqq[j].q.at, cqq[j].q.n) = {})
          /\ (\A i \in 0..(s1.hit[r] - 1) : i \in s1.know[r])
          /\ (((\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
               \/ (\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r)) => s1.hit[r] = 0)
          /\ ((~\E a \in Elems(cqq) : a.t = "full" /\ a.q.r = r) =>
                \A i \in s1.exp[r]..(s1.asked[r] - 1) :
                   i \in s1.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(cqq, r))
          /\ (\A i \in s1.hit[r]..(s1.exp[r] - 1) : i \notin s1.know[r])
          /\ (s1.hit[r]..(s1.exp[r] - 1)) \cap (AllocPipePos(pipe, r) \cup AllocAnsPos(cqq, r)) = {}
          /\ (\A i \in Pos :
                CASE i \in s1.know[r] ->
                       IF i < s1.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                  [] i \in AllocAnsPos(cqq, r) -> pp.pos[r][i] = Priv
                  [] i \in PinAnsPos(cqq, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                  [] OTHER -> pp.pos[r][i] = None)
      BY ONLY ReqAdmInv(s1, pp, x1, pipe, cqq, r), Zenon DEF ReqAdmInv
    <2>1. (~\E a \in Elems(cq2) : a.t = "full" /\ a.q.r = r) => (~\E a \in Elems(cqq) : a.t = "full" /\ a.q.r = r)
      <3> SUFFICES ASSUME ~\E a \in Elems(cq2) : a.t = "full" /\ a.q.r = r,
                          NEW a \in Elems(cqq), a.t = "full", a.q.r = r
                   PROVE  FALSE OBVIOUS
      <3>1. PICK i \in 1..Len(cqq) : cqq[i] = a BY ONLY a \in Elems(cqq) DEF Elems
      <3>2. i # 1 BY ONLY <1>0, <3>1, a.t = "full", a.q.r = r, ~(c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r)
      <3>3. i - 1 \in 1..Len(cq2) /\ cq2[i - 1] = a BY ONLY <1>0, <3>1, <3>2
      <3> QED BY ONLY <3>3, a.t = "full", a.q.r = r, ~\E a0 \in Elems(cq2) : a0.t = "full" /\ a0.q.r = r DEF Elems
    <2> QED BY ONLY <2>0, <2>1, <1>0, <1>pp, s2.exp[r] = s1.exp[r], s2.hit[r] = s1.hit[r],
                    s2.asked[r] = s1.asked[r], s2.know[r] = s1.know[r]
  <1> QED BY ONLY <1>1, <1>2, Zenon DEF ReqAdmInv

LEMMA ReqRunTailSame ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW x1, NEW x2, NEW pipe, NEW cqq, NEW r \in Req,
         ReqRunInv(s1, pp, x1, pipe, cqq, r),
         cqq \in Seq(AllAns), cqq # <<>>,
         ~(Head(cqq).t \in {"allocated", "full", "pinned"} /\ Head(cqq).q.r = r),
         s2.det[r] = s1.det[r], s2.shr[r] = s1.shr[r], s2.comp[r] = s1.comp[r],
         s2.asked[r] = s1.asked[r], s2.know[r] = s1.know[r],
         End(s2, r) = End(s1, r),
         x2.stamping = x1.stamping
  PROVE  ReqRunInv(s2, pp, x2, pipe, Tail(cqq), r)
  <1>0. Tail(cqq) \in Seq(AllAns) /\ Elems(Tail(cqq)) \subseteq Elems(cqq)
    BY ONLY cqq \in Seq(AllAns), cqq # <<>>, HeadTailProperties, LenProperties DEF Elems
  <1>pp. AllocAnsPos(Tail(cqq), r) = AllocAnsPos(cqq, r)
        /\ CountAllocPinAns(Tail(cqq), r) = CountAllocPinAns(cqq, r)
    BY ONLY cqq \in Seq(AllAns), cqq # <<>>, r \in Req,
            ~(Head(cqq).t \in {"allocated", "full", "pinned"} /\ Head(cqq).q.r = r), AnsPosTailSame
  <1> QED BY ONLY ReqRunInv(s1, pp, x1, pipe, cqq, r), <1>0, <1>pp,
                  s2.det[r] = s1.det[r], s2.shr[r] = s1.shr[r], s2.comp[r] = s1.comp[r],
                  s2.asked[r] = s1.asked[r], s2.know[r] = s1.know[r],
                  End(s2, r) = End(s1, r), x2.stamping = x1.stamping DEF ReqRunInv

LEMMA StaleMidTailSimple ==
  ASSUME NEW s1, NEW s2, NEW pp, NEW sqq, NEW cqq, NEW h1, NEW h2,
         StaleMidAt(s1, pp, sqq, cqq, h1),
         cqq \in Seq(AllAns), cqq # <<>>, Head(cqq).t # "committed",
         s2.vLive = (IF Head(cqq).t = "done" /\ Head(cqq).q.t = "victims" THEN Head(cqq).q.keys ELSE s1.vLive),
         s2.vInst = s1.vInst, s2.vPin = s1.vPin, s2.st = s1.st, s2.exp = s1.exp,
         s2.know = s1.know, s1.stale => s2.stale, s2.held = s1.held,
         h2.env = h1.env, h2.fullAt = h1.fullAt,
         Elems(s2.vOrd) \subseteq s2.vC,
         \A k \in Elems(s2.vOrd) \ Elems(s1.vOrd) : s2.vPin[k] = {},
         \A k \in Elems(s1.vOrd) \ Elems(s2.vOrd) : k \in pp.cached => AnsDropsKey(Head(cqq), k)
  PROVE  StaleMidAt(s2, pp, sqq, Tail(cqq), h2)
  <1> DEFINE c == Head(cqq)
             cq2 == Tail(cqq)
             pipe == sqq \o s1.held
  <1>0. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cq2) = Len(cqq) - 1
        /\ c = cqq[1] /\ (\A i \in 1..Len(cq2) : cq2[i] = cqq[i + 1]) /\ Elems(cq2) \subseteq Elems(cqq)
        /\ LastDoneVictims(s1.vLive, cqq) = LastDoneVictims(s2.vLive, cq2)
        /\ (\A r : FreshAt(s2, h2, r) <=> FreshAt(s1, h1, r))
    <2>1. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cq2) = Len(cqq) - 1
          /\ c = cqq[1] /\ (\A i \in 1..Len(cq2) : cq2[i] = cqq[i + 1]) /\ Elems(cq2) \subseteq Elems(cqq)
      BY ONLY cqq \in Seq(AllAns), cqq # <<>>, HeadTailProperties, LenProperties DEF Elems
    <2>2. LastDoneVictims(s1.vLive, cqq) = LastDoneVictims(s2.vLive, cq2)
      BY ONLY cqq \in Seq(AllAns), cqq # <<>>,
              s2.vLive = (IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE s1.vLive),
              LastDoneVictimsTail
    <2>3. \A r : FreshAt(s2, h2, r) <=> FreshAt(s1, h1, r)
      BY ONLY s2.st = s1.st, s2.exp = s1.exp, s2.know = s1.know, h2.env = h1.env, h2.fullAt = h1.fullAt DEF FreshAt
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1>1. /\ LastDoneVictims(s2.vLive, cq2) = pp.inst
        /\ LastVictims(pp.inst, sqq \o s2.held) = s2.vInst
        /\ (\A q \in Elems(sqq \o s2.held) : q.t = "victims" => DistinctSeq(q.keys))
        /\ (\A i \in 2..Len(s2.held) : s2.held[i].t # "victims")
        /\ (\A a \in Elems(cq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
        /\ Elems(s2.vOrd) \subseteq s2.vC
        /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
        /\ (\A k \in Elems(s2.vOrd) : \A r \in s2.vPin[k] : r \in pp.pins[k])
        /\ (\A q \in Elems(sqq \o s2.held) :
              q.t = "pin" => \A j \in 0..(q.n - 1) :
                 q.r \in s2.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s2.vOrd))
        /\ (\A a \in Elems(cq2) :
              a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                 a.q.r \in s2.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s2.vOrd))
    <2>0. /\ LastDoneVictims(s1.vLive, cqq) = pp.inst
          /\ LastVictims(pp.inst, pipe) = s1.vInst
          /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
          /\ (\A a \in Elems(cqq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
          /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
          /\ (\A k \in Elems(s1.vOrd) : \A r \in s1.vPin[k] : r \in pp.pins[k])
          /\ (\A q \in Elems(pipe) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
          /\ (\A a \in Elems(cqq) :
                a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                   a.q.r \in s1.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s1.vOrd))
      BY ONLY StaleMidAt(s1, pp, sqq, cqq, h1), Zenon DEF StaleMidAt
    <2> QED BY ONLY <2>0, <1>0, s2.vInst = s1.vInst, s2.vPin = s1.vPin, s2.held = s1.held,
                    Elems(s2.vOrd) \subseteq s2.vC,
                    \A k \in Elems(s2.vOrd) \ Elems(s1.vOrd) : s2.vPin[k] = {}
  <1>2. /\ (\A r \in Req : s2.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s2.vPin[k])
        /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
        /\ (\A a \in Elems(cq2) : a.t = "committed" /\ s2.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
        /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
        /\ ((\E r \in Req : h2.fullAt[r] > 0) => s2.stale)
        /\ (\A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => h2.fullAt[r] = 0)
        /\ (\A a \in Elems(cq2) : a.t = "full" => ~FreshAt(s2, h2, a.q.r))
    <2>0. /\ (\A r \in Req : s1.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s1.vPin[k])
          /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
          /\ (\A a \in Elems(cqq) : a.t = "committed" /\ s1.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
          /\ (\A r \in Req : h1.fullAt[r] <= h1.env + 1)
          /\ ((\E r \in Req : h1.fullAt[r] > 0) => s1.stale)
          /\ (\A r \in Req : s1.st[r] = "adm" /\ s1.exp[r] \in s1.know[r] => h1.fullAt[r] = 0)
          /\ (\A a \in Elems(cqq) : a.t = "full" => ~FreshAt(s1, h1, a.q.r))
      BY ONLY StaleMidAt(s1, pp, sqq, cqq, h1), Zenon DEF StaleMidAt
    <2> QED BY ONLY <2>0, <1>0, s2.vPin = s1.vPin, s2.st = s1.st, s2.exp = s1.exp,
                    s2.know = s1.know, s1.stale => s2.stale, h2.env = h1.env, h2.fullAt = h1.fullAt
  <1>3. \A idx \in 1..Len(sqq \o s2.held) :
          (sqq \o s2.held)[idx].t = "alloc" /\ FreshAt(s2, h2, (sqq \o s2.held)[idx].r) =>
             LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
             /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
             /\ \A j \in 1..(idx - 1) :
                   (sqq \o s2.held)[j].t = "pin" =>
                      \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
             /\ (idx > Len(sqq) =>
                    /\ \A k \in Elems(H) \cap Evictable(pp) :
                          /\ s2.vPin[k] = {}
                          /\ (k \in Elems(s2.vOrd)
                              \/ \E j2 \in 1..Len(cq2) :
                                    /\ cq2[j2].t = "committed"
                                    /\ cq2[j2].q.k = k
                                    /\ s2.st[cq2[j2].q.r] \in {"wait", "done"})
                    /\ \A j \in 1..Len(cq2), k \in pp.cached :
                          AnsDropsKey(cq2[j], k) =>
                             \E j2 \in (j + 1)..Len(cq2) :
                                /\ cq2[j2].t = "committed"
                                /\ cq2[j2].q.k = k
                                /\ (k \in Evictable(pp) => s2.st[cq2[j2].q.r] \in {"wait", "done"}))
    <2>0. \A idx \in 1..Len(pipe) :
            pipe[idx].t = "alloc" /\ FreshAt(s1, h1, pipe[idx].r) =>
               LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
               /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                  <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
               /\ \A j \in 1..(idx - 1) :
                     pipe[j].t = "pin" =>
                        \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
               /\ (idx > Len(sqq) =>
                      /\ \A k \in Elems(H) \cap Evictable(pp) :
                            /\ s1.vPin[k] = {}
                            /\ (k \in Elems(s1.vOrd)
                                \/ \E j2 \in 1..Len(cqq) :
                                      /\ cqq[j2].t = "committed"
                                      /\ cqq[j2].q.k = k
                                      /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
                      /\ \A j \in 1..Len(cqq), k \in pp.cached :
                            AnsDropsKey(cqq[j], k) =>
                               \E j2 \in (j + 1)..Len(cqq) :
                                  /\ cqq[j2].t = "committed"
                                  /\ cqq[j2].q.k = k
                                  /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"}))
      BY ONLY StaleMidAt(s1, pp, sqq, cqq, h1), Zenon DEF StaleMidAt
    <2> SUFFICES ASSUME NEW idx \in 1..Len(sqq \o s2.held),
                        (sqq \o s2.held)[idx].t = "alloc",
                        FreshAt(s2, h2, (sqq \o s2.held)[idx].r)
                 PROVE  LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
                        /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                           <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                        /\ \A j \in 1..(idx - 1) :
                              (sqq \o s2.held)[j].t = "pin" =>
                                 \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
                        /\ (idx > Len(sqq) =>
                               /\ \A k \in Elems(H) \cap Evictable(pp) :
                                     /\ s2.vPin[k] = {}
                                     /\ (k \in Elems(s2.vOrd)
                                         \/ \E j2 \in 1..Len(cq2) :
                                               /\ cq2[j2].t = "committed"
                                               /\ cq2[j2].q.k = k
                                               /\ s2.st[cq2[j2].q.r] \in {"wait", "done"})
                               /\ \A j \in 1..Len(cq2), k \in pp.cached :
                                     AnsDropsKey(cq2[j], k) =>
                                        \E j2 \in (j + 1)..Len(cq2) :
                                           /\ cq2[j2].t = "committed"
                                           /\ cq2[j2].q.k = k
                                           /\ (k \in Evictable(pp) => s2.st[cq2[j2].q.r] \in {"wait", "done"}))
      OBVIOUS
    <2> DEFINE H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))
    <2>1. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
          /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
          /\ (idx > Len(sqq) =>
                 /\ \A k \in Elems(H) \cap Evictable(pp) :
                       /\ s1.vPin[k] = {}
                       /\ (k \in Elems(s1.vOrd)
                           \/ \E j2 \in 1..Len(cqq) :
                                 /\ cqq[j2].t = "committed"
                                 /\ cqq[j2].q.k = k
                                 /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
                 /\ \A j \in 1..Len(cqq), k \in pp.cached :
                       AnsDropsKey(cqq[j], k) =>
                          \E j2 \in (j + 1)..Len(cqq) :
                             /\ cqq[j2].t = "committed"
                             /\ cqq[j2].q.k = k
                             /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"}))
      BY ONLY <2>0, <1>0, s2.held = s1.held, idx \in 1..Len(sqq \o s2.held),
              (sqq \o s2.held)[idx].t = "alloc", FreshAt(s2, h2, (sqq \o s2.held)[idx].r)
    <2>hH. HIDE DEF H
    <2>2a. idx > Len(sqq) =>
             \A k \in Elems(H) \cap Evictable(pp) :
                /\ s2.vPin[k] = {}
                /\ (k \in Elems(s2.vOrd)
                    \/ \E j2 \in 1..Len(cq2) :
                          /\ cq2[j2].t = "committed"
                          /\ cq2[j2].q.k = k
                          /\ s2.st[cq2[j2].q.r] \in {"wait", "done"})
      <3> SUFFICES ASSUME idx > Len(sqq), NEW k \in Elems(H) \cap Evictable(pp)
                   PROVE  s2.vPin[k] = {}
                          /\ (k \in Elems(s2.vOrd)
                              \/ \E j2 \in 1..Len(cq2) :
                                    /\ cq2[j2].t = "committed"
                                    /\ cq2[j2].q.k = k
                                    /\ s2.st[cq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
      <3>1. /\ s1.vPin[k] = {}
            /\ (k \in Elems(s1.vOrd)
                \/ \E j2 \in 1..Len(cqq) :
                      /\ cqq[j2].t = "committed"
                      /\ cqq[j2].q.k = k
                      /\ s1.st[cqq[j2].q.r] \in {"wait", "done"})
            /\ (\A j \in 1..Len(cqq), k0 \in pp.cached :
                   AnsDropsKey(cqq[j], k0) =>
                      \E j2 \in (j + 1)..Len(cqq) :
                         /\ cqq[j2].t = "committed"
                         /\ cqq[j2].q.k = k0
                         /\ (k0 \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"}))
        BY ONLY <2>1, idx > Len(sqq), k \in Elems(H) \cap Evictable(pp)
      <3>2. CASE k \in Elems(s2.vOrd) BY ONLY <3>1, <3>2, s2.vPin = s1.vPin
      <3>3. CASE k \notin Elems(s2.vOrd) /\ k \in Elems(s1.vOrd)
        <4>1. k \in pp.cached /\ k \in Evictable(pp) BY ONLY k \in Elems(H) \cap Evictable(pp) DEF Evictable
        <4>2. AnsDropsKey(cqq[1], k)
          BY ONLY <1>0, <3>3, <4>1, \A k0 \in Elems(s1.vOrd) \ Elems(s2.vOrd) : k0 \in pp.cached => AnsDropsKey(Head(cqq), k0)
        <4>3. PICK j2 \in 2..Len(cqq) :
                cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ s1.st[cqq[j2].q.r] \in {"wait", "done"}
          \* <3>1's answers that drop a key, at the head (j = 1) and at `k`.
          <5>1. 1 \in 1..Len(cqq) /\ (1 + 1)..Len(cqq) = 2..Len(cqq) BY ONLY <1>0
          <5>2. \E j2 \in (1 + 1)..Len(cqq) :
                   /\ cqq[j2].t = "committed"
                   /\ cqq[j2].q.k = k
                   /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"})
            BY ONLY <3>1, <4>1, <4>2, <5>1
          <5> QED BY ONLY <4>1, <5>1, <5>2
        <4>4. j2 - 1 \in 1..Len(cq2) /\ cq2[j2 - 1] = cqq[j2] BY ONLY <1>0, <4>3
        <4> QED BY ONLY <3>1, <4>3, <4>4, s2.vPin = s1.vPin, s2.st = s1.st
      <3>4. CASE k \notin Elems(s1.vOrd)
        <4>1. PICK j2 \in 1..Len(cqq) :
                cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ s1.st[cqq[j2].q.r] \in {"wait", "done"}
          BY ONLY <3>1, <3>4
        <4>2. j2 >= 2 /\ j2 - 1 \in 1..Len(cq2) /\ cq2[j2 - 1] = cqq[j2]
          BY ONLY <1>0, <4>1, Head(cqq).t # "committed"
        <4> QED BY ONLY <3>1, <4>1, <4>2, s2.vPin = s1.vPin, s2.st = s1.st
      <3> QED BY ONLY <3>2, <3>3, <3>4
    <2>2b. idx > Len(sqq) =>
             \A j \in 1..Len(cq2), k \in pp.cached :
                AnsDropsKey(cq2[j], k) =>
                   \E j2 \in (j + 1)..Len(cq2) :
                      /\ cq2[j2].t = "committed"
                      /\ cq2[j2].q.k = k
                      /\ (k \in Evictable(pp) => s2.st[cq2[j2].q.r] \in {"wait", "done"})
      <3> SUFFICES ASSUME idx > Len(sqq), NEW j \in 1..Len(cq2), NEW k \in pp.cached,
                          AnsDropsKey(cq2[j], k)
                   PROVE  \E j2 \in (j + 1)..Len(cq2) :
                             /\ cq2[j2].t = "committed"
                             /\ cq2[j2].q.k = k
                             /\ (k \in Evictable(pp) => s2.st[cq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
      <3>1. j + 1 \in 1..Len(cqq) /\ cqq[j + 1] = cq2[j] BY ONLY <1>0, j \in 1..Len(cq2)
      <3>2. PICK j2 \in (j + 2)..Len(cqq) :
              /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
              /\ (k \in Evictable(pp) => s1.st[cqq[j2].q.r] \in {"wait", "done"})
        BY ONLY <2>1, <3>1, idx > Len(sqq), k \in pp.cached, AnsDropsKey(cq2[j], k)
      <3>3. j2 - 1 \in (j + 1)..Len(cq2) /\ cq2[j2 - 1] = cqq[j2] BY ONLY <1>0, <3>2
      <3> QED BY ONLY <3>2, <3>3, s2.st = s1.st
    <2>2c. /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
           /\ (\A j \in 1..(idx - 1) : (sqq \o s2.held)[j].t = "pin" => \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H))
      <3>0. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
            /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
        BY ONLY <2>1, Zenon
      <3> QED BY ONLY <3>0, s2.held = s1.held
    <2>2d. H = LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1))
      BY ONLY s2.held = s1.held DEF H
    <2> QED BY ONLY <2>2a, <2>2b, <2>2c, <2>2d, Zenon
  <1> QED BY ONLY <1>1, <1>2, <1>3, Zenon DEF StaleMidAt

-----------------------------------------------------------------------------
(* Stage 2: `ApplyAnswer` and `ApplyAnswers` drain `cq` to `<<>>`.         *)

LEMMA ApplyAnswerPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh,
         SchedMidInvAt(ss, pp, xx, sqq, cqq, hh),
         cqq # <<>>
  PROVE  LET c == Head(cqq)
             res == ApplyAnswer(ss, xx, hh, c)
         IN  /\ SchedMidInvAt(res[1], pp, res[2], sqq, Tail(cqq), res[3])
             /\ res[2].batch = xx.batch /\ res[2].finished = xx.finished
             /\ res[2].done = xx.done /\ res[2].launched = xx.launched
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE c == Head(cqq)
             q == c.q
             cqq2 == Tail(cqq)
             s0 == [ss EXCEPT !.out = RemoveFirst(@, q)]
             pipe == sqq \o ss.held
             res == ApplyAnswer(ss, xx, hh, c)
  <1>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh)
        /\ StampInvAt(ss, pp, xx, sqq)
        /\ ObsMidAt(ss, hh)
        /\ OutInvAt(ss, pp, sqq, cqq)
        /\ StoreInvAt(ss, pp, sqq, cqq, hh)
        /\ OwnerInvAt(ss, pp, xx, sqq, cqq)
        /\ StaleMidAt(ss, pp, sqq, cqq, hh)
    BY DEF SchedMidInvAt
  <1>a. /\ cqq \in Seq(AllAns) /\ c \in AllAns /\ cqq2 \in Seq(AllAns)
        /\ Len(cqq) \in Nat /\ Len(cqq) >= 1 /\ Len(cqq2) = Len(cqq) - 1
        /\ c = cqq[1] /\ c \in Elems(cqq) /\ Elems(cqq2) \subseteq Elems(cqq)
        /\ \A i \in 1..Len(cqq2) : cqq2[i] = cqq[i + 1]
        /\ q \in AllReqs /\ q.t # "release" /\ c.t # "refused"
    <2>1. cqq \in Seq(AllAns) BY ONLY <1>0 DEF SchedTypeInvAt, QueueType
    <2>2. c \in AllAns /\ cqq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cqq) >= 1
          /\ Len(cqq2) = Len(cqq) - 1 /\ c = cqq[1]
          /\ \A i \in 1..Len(cqq2) : cqq2[i] = cqq[i + 1]
      BY ONLY <2>1, cqq # <<>>, HeadTailProperties, LenProperties
    <2>3. c \in Elems(cqq) /\ Elems(cqq2) \subseteq Elems(cqq) BY ONLY <2>2 DEF Elems
    <2>4. q \in AllReqs BY ONLY <2>2, AllAnsQ
    <2>5. q.t # "release" /\ c.t # "refused" BY ONLY <1>0, <2>3 DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>s0a. s0.st = ss.st /\ s0.comp = ss.comp /\ s0.asked = ss.asked /\ s0.exp = ss.exp
          /\ s0.hit = ss.hit /\ s0.shr = ss.shr /\ s0.know = ss.know /\ SchedPosShape(s0)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
  <1>s0b. s0.infl = ss.infl /\ s0.short = ss.short /\ s0.pend = ss.pend
          /\ s0.adm = ss.adm /\ s0.det = ss.det /\ SchedRunShape(s0)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
  <1>s0c. s0.vC = ss.vC /\ s0.vPin = ss.vPin /\ s0.vOrd = ss.vOrd /\ s0.vInst = ss.vInst
          /\ s0.vLive = ss.vLive /\ s0.vH = ss.vH /\ s0.refused = ss.refused /\ s0.stores = ss.stores /\ SchedCacheShape(s0)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
  <1>s0d. s0.wA = ss.wA /\ s0.wE = ss.wE /\ s0.wH = ss.wH
          /\ s0.avail = ss.avail /\ s0.seen = ss.seen /\ s0.stale = ss.stale /\ SchedCapShape(s0)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
  <1>s0e. s0.held = ss.held /\ s0.out = RemoveFirst(ss.out, q) /\ s0.preempts = ss.preempts
          /\ s0.sched = ss.sched /\ s0.idle = ss.idle /\ SchedCtrlShape(s0)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1>b. \* Removing `q` from `ss.out` preserves `OutInvAt` with `cqq2`.
        /\ q \in Elems(ss.out)
        /\ s0.out \in Seq(AllReqs) /\ Elems(s0.out) \subseteq Elems(ss.out)
        /\ OutInvAt(s0, pp, sqq, cqq2)
    <2>0. ss.out \in Seq(AllReqs) /\ sqq \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
    <2>1. CountAns(cqq, q) = 1 + CountAns(cqq2, q) BY ONLY <1>a, CountAnsTail
    <2>2. CountAns(cqq2, q) \in Nat
      <3> DEFINE F(a) == IF a.q = q THEN 1 ELSE 0
      <3>0. cqq2 \in Seq(AllAns) BY ONLY <1>a
      <3>1. \A a \in AllAns : F(a) \in Nat BY DEF F
      <3>2. SumSeq(cqq2, F) \in Nat
        <4>1. HIDE DEF F, cqq2
        <4> QED BY ONLY <3>0, <3>1, SumSeqNat, Isa
      <3>3. SumSeq(cqq2, F) = CountAns(cqq2, q) BY ONLY Isa DEF CountAns, F
      <3> QED BY ONLY <3>2, <3>3, Zenon
    <2>3. CountReq(ss.out, q) >= 1 /\ q \in Elems(ss.out)
      <3>1. CountReq(sqq, q) \in Nat BY ONLY <2>0, <1>a, CountReqPos
      <3>2. CountReq(ss.out, q) = CountReq(sqq, q) + (IF q \in pp.defer THEN 1 ELSE 0) + CountAns(cqq, q)
        BY ONLY <1>0, <1>a DEF OutInvAt
      <3>3. CountReq(ss.out, q) > 0 BY ONLY <2>1, <2>2, <3>1, <3>2
      <3> QED BY ONLY <2>0, <1>a, <3>3, CountReqPos
    <2>4. s0.out \in Seq(AllReqs) /\ Elems(s0.out) \subseteq Elems(ss.out)
      BY ONLY <2>0, <1>s0e, RemoveFirstProp
    <2>5. \A x0 \in AllReqs :
            CountReq(s0.out, x0) =
              CountReq(sqq, x0) + (IF x0 \in pp.defer THEN 1 ELSE 0) + CountAns(cqq2, x0)
      <3> SUFFICES ASSUME NEW x0 \in AllReqs PROVE
            CountReq(s0.out, x0) =
              CountReq(sqq, x0) + (IF x0 \in pp.defer THEN 1 ELSE 0) + CountAns(cqq2, x0) OBVIOUS
      <3>1. CountReq(s0.out, x0) + (IF q = x0 THEN 1 ELSE 0) = CountReq(ss.out, x0)
        BY ONLY <2>0, <1>s0e, <2>3, x0 \in AllReqs, CountReqRemoveFirst
      <3>2. CountAns(cqq, x0) = (IF q = x0 THEN 1 ELSE 0) + CountAns(cqq2, x0)
        BY ONLY <1>a, x0 \in AllReqs, CountAnsTail
      <3>3. CountReq(s0.out, x0) \in Nat /\ CountReq(sqq, x0) \in Nat
        BY ONLY <2>0, <2>4, x0 \in AllReqs, CountReqPos
      <3>4. CountAns(cqq2, x0) \in Nat
        <4> DEFINE F(a) == IF a.q = x0 THEN 1 ELSE 0
        <4>0. cqq2 \in Seq(AllAns) BY ONLY <1>a
        <4>1. \A a \in AllAns : F(a) \in Nat BY DEF F
        <4>2. SumSeq(cqq2, F) \in Nat
          <5>1. HIDE DEF F, cqq2
          <5> QED BY ONLY <4>0, <4>1, SumSeqNat, Isa
        <4>3. SumSeq(cqq2, F) = CountAns(cqq2, x0) BY ONLY Isa DEF CountAns, F
        <4> QED BY ONLY <4>2, <4>3, Zenon
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, <3>4, x0 \in AllReqs DEF OutInvAt
    <2>6. SumSeq(s0.out, AllocN) = SumSeq(sqq, AllocN) + SumSeq(cqq2, LAMBDA a : AllocN(a.q))
      <3> DEFINE F(a) == AllocN(a.q)
      <3>1. \A y \in AllReqs : AllocN(y) \in Nat
        BY ONLY SchedAssumptions, ReqProp, MaxTProp, PosProp, AllReqsTag DEF AllocReqs, AllocN
      <3>2. \A a \in AllAns : F(a) \in Nat BY ONLY <3>1, AllAnsQ DEF F
      <3>3. SumSeq(s0.out, AllocN) + AllocN(q) = SumSeq(ss.out, AllocN)
        <4>0. ss.out \in Seq(AllReqs) /\ q \in Elems(ss.out) BY ONLY <2>0, <2>3
        <4>1. s0.out = RemoveFirst(ss.out, q) BY ONLY <1>s0e
        <4>2. HIDE DEF AllocN, q, s0
        <4> QED BY ONLY <4>0, <4>1, <3>1, RemoveFirstSum, Isa
      <3>4. SumSeq(cqq, F) = AllocN(q) + SumSeq(cqq2, F)
        <4>0. cqq \in Seq(AllAns) /\ cqq # <<>> /\ Head(cqq) = c /\ Tail(cqq) = cqq2 BY ONLY <1>a
        <4>1. HIDE DEF F, c, cqq2
        <4> QED BY ONLY <4>0, <3>2, SumSeqTail, Isa DEF F, q
      <3>5. SumSeq(s0.out, AllocN) \in Nat /\ SumSeq(sqq, AllocN) \in Nat /\ SumSeq(cqq2, F) \in Nat
        <4>1. SumSeq(s0.out, AllocN) \in Nat
          <5>0. s0.out \in Seq(AllReqs) BY ONLY <2>4
          <5>1. HIDE DEF AllocN, s0
          <5> QED BY ONLY <5>0, <3>1, SumSeqNat, Isa
        <4>2. SumSeq(sqq, AllocN) \in Nat
          <5>0. sqq \in Seq(AllReqs) BY ONLY <2>0
          <5>1. HIDE DEF AllocN
          <5> QED BY ONLY <5>0, <3>1, SumSeqNat, Isa
        <4>3. SumSeq(cqq2, F) \in Nat
          <5>0. cqq2 \in Seq(AllAns) BY ONLY <1>a
          <5>1. HIDE DEF F, cqq2
          <5> QED BY ONLY <5>0, <3>2, SumSeqNat, Isa
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>6. SumSeq(ss.out, AllocN) = SumSeq(sqq, AllocN) + SumSeq(cqq, F)
        <4>1. SumSeq(ss.out, AllocN) = SumSeq(sqq, AllocN) + SumSeq(cqq, LAMBDA a : AllocN(a.q))
          BY ONLY <1>0, Zenon DEF OutInvAt
        <4>2. SumSeq(cqq, F) = SumSeq(cqq, LAMBDA a : AllocN(a.q)) BY ONLY Isa DEF F
        <4> QED BY ONLY <4>1, <4>2
      <3>7. AllocN(q) \in Nat BY ONLY <1>a, <3>1
      <3>8. SumSeq(s0.out, AllocN) = SumSeq(sqq, AllocN) + SumSeq(cqq2, F)
        <4>1. HIDE DEF AllocN, F
        <4> QED BY ONLY <3>3, <3>4, <3>5, <3>6, <3>7
      <3>9. SumSeq(cqq2, F) = SumSeq(cqq2, LAMBDA a : AllocN(a.q)) BY ONLY Isa DEF F
      <3> QED BY ONLY <3>8, <3>9
    <2> QED BY ONLY <1>0, <2>3, <2>4, <2>5, <2>6 DEF OutInvAt
  <1>c. \* Tail shift for `SubSeq(cqq2, 1, i - 1)` and `OkStore`.
        /\ SumSeq(cqq, OkStore) = OkStore(c) + SumSeq(cqq2, OkStore)
        /\ \A i \in 1..Len(cqq2) :
              SumSeq(SubSeq(cqq, 1, i), OkStore) = OkStore(c) + SumSeq(SubSeq(cqq2, 1, i - 1), OkStore)
    <2>1. \A a \in AllAns : OkStore(a) \in Nat BY DEF OkStore
    <2>2. SumSeq(cqq, OkStore) = OkStore(c) + SumSeq(cqq2, OkStore)
      <3>0. cqq \in Seq(AllAns) /\ cqq # <<>> BY ONLY <1>a
      <3>1. HIDE DEF OkStore
      <3> QED BY ONLY <3>0, <2>1, SumSeqTail, Isa
    <2>3. \A i \in 1..Len(cqq2) :
            SumSeq(SubSeq(cqq, 1, i), OkStore) = OkStore(c) + SumSeq(SubSeq(cqq2, 1, i - 1), OkStore)
      <3> SUFFICES ASSUME NEW i \in 1..Len(cqq2)
                   PROVE  SumSeq(SubSeq(cqq, 1, i), OkStore) = OkStore(c) + SumSeq(SubSeq(cqq2, 1, i - 1), OkStore)
        OBVIOUS
      <3>1. i \in 1..Len(cqq) /\ SubSeq(cqq, 1, i) \in Seq(AllAns) /\ SubSeq(cqq, 1, i) # <<>>
            /\ Head(SubSeq(cqq, 1, i)) = c /\ Tail(SubSeq(cqq, 1, i)) = SubSeq(cqq2, 1, i - 1)
        <4>1. i \in 1..Len(cqq) BY ONLY <1>a, i \in 1..Len(cqq2)
        <4>2. SubSeq(cqq, 1, i) \in Seq(AllAns) /\ Len(SubSeq(cqq, 1, i)) = i
              /\ \A j \in 1..i : SubSeq(cqq, 1, i)[j] = cqq[j]
          <5>1. 1 \in Int /\ i \in Int /\ 1 >= 1 /\ i <= Len(cqq) /\ 1 <= i /\ i - 1 + 1 = i /\ \A j \in 1..i : 1 + j - 1 = j
            BY ONLY <1>a, <4>1
          <5> QED BY ONLY <1>a, <5>1, SubSeqProp
        <4>3. SubSeq(cqq2, 1, i - 1) \in Seq(AllAns) /\ Len(SubSeq(cqq2, 1, i - 1)) = i - 1
              /\ \A j \in 1..(i - 1) : SubSeq(cqq2, 1, i - 1)[j] = cqq2[j]
          <5>1. CASE i = 1 BY ONLY <1>a, <5>1, SubSeqEmpty, EmptySeq
          <5>2. CASE i > 1
            <6>1. 1 \in Int /\ i - 1 \in Int /\ 1 >= 1 /\ i - 1 <= Len(cqq2) /\ 1 <= i - 1
                  /\ (i - 1) - 1 + 1 = i - 1 /\ \A j \in 1..(i - 1) : 1 + j - 1 = j
              BY ONLY <1>a, i \in 1..Len(cqq2), <5>2
            <6> QED BY ONLY <1>a, <6>1, SubSeqProp
          <5> QED BY ONLY <1>a, i \in 1..Len(cqq2), <5>1, <5>2
        <4>4. SubSeq(cqq, 1, i) # <<>> BY ONLY <1>a, <4>1, <4>2, EmptySeq
        <4>5. Head(SubSeq(cqq, 1, i)) = c /\ Tail(SubSeq(cqq, 1, i)) = SubSeq(cqq2, 1, i - 1)
          BY ONLY <1>a, <4>1, <4>2, <4>3, <4>4, HeadTailProperties, SeqEqual
        <4> QED BY ONLY <4>1, <4>2, <4>4, <4>5
      <3>2. SumSeq(SubSeq(cqq, 1, i), OkStore) = OkStore(c) + SumSeq(Tail(SubSeq(cqq, 1, i)), OkStore)
        <4>0. SubSeq(cqq, 1, i) \in Seq(AllAns) /\ SubSeq(cqq, 1, i) # <<>> BY ONLY <3>1
        <4>1. HIDE DEF OkStore
        <4> QED BY ONLY <4>0, <2>1, <3>1, SumSeqTail, Isa
      <3> QED BY ONLY <3>1, <3>2, Isa
    <2> QED BY ONLY <2>2, <2>3
  <1>d. \A r \in Req :
          CountAllocPinAns(cqq, r) =
            (IF c.t \in {"allocated", "full", "pinned"} /\ q.r = r THEN 1 ELSE 0)
            + CountAllocPinAns(cqq2, r)
    <2> SUFFICES ASSUME NEW r \in Req PROVE
          CountAllocPinAns(cqq, r) =
            (IF c.t \in {"allocated", "full", "pinned"} /\ q.r = r THEN 1 ELSE 0)
            + CountAllocPinAns(cqq2, r) OBVIOUS
    <2> DEFINE F(a) == IF a.t \in {"allocated", "full", "pinned"} /\ a.q.r = r THEN 1 ELSE 0
    <2>1. \A a \in AllAns : F(a) \in Nat BY DEF F
    <2>2. SumSeq(cqq, F) = F(c) + SumSeq(cqq2, F)
      <3>0. cqq \in Seq(AllAns) /\ cqq # <<>> BY ONLY <1>a
      <3>1. HIDE DEF F
      <3> QED BY ONLY <3>0, <2>1, SumSeqTail, Isa
    <2> QED BY ONLY <2>2, Isa DEF CountAllocPinAns, F

  \* Helper for the `StaleMidAt` `vOrd`/`AnsDropsKey` tail shift when `vOrd` drops `dropped` (subset of `AnsDropsKey(c)`).
  <1>e. LastDoneVictims(ss.vLive, cqq) =
          LastDoneVictims(IF c.t = "done" /\ q.t = "victims" THEN q.keys ELSE ss.vLive, cqq2)
    BY ONLY <1>a, LastDoneVictimsTail

  \* Case 1: `allocated`.
  <1>1. CASE c.t = "allocated"
    <2> DEFINE r0 == q.r
               s1 == [s0 EXCEPT !.vC = @ \ c.ev, !.vOrd = DropAll(@, c.ev)]
    <2>1. q \in AllocReqs /\ r0 \in Req /\ c.ev \subseteq Keys /\ OkStore(c) = 0
      <3>1. c \in [t : {"allocated"}, q : AllocReqs, ev : SUBSET Keys] BY ONLY <1>a, <1>1, AllAnsTag
      <3>2. q \in AllocReqs /\ c.ev \subseteq Keys /\ OkStore(c) = 0 BY ONLY <3>1, <1>1 DEF OkStore
      <3> QED BY ONLY <3>2 DEF AllocReqs
    <2>1r. res = ApplyAllocated(s0, xx, hh, c)
      <3>0. HIDE DEF s1
      <3> QED BY ONLY <1>1 DEF res, ApplyAnswer, s0, q
    <2>hr0. HIDE DEF res
    <2>s1a. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
            /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
      BY ONLY <1>0, <1>s0a DEF s1, SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
            /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
      BY ONLY <1>0, <1>s0b DEF s1, SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s1c. s1.vC = ss.vC \ c.ev /\ s1.vPin = ss.vPin /\ s1.vOrd = DropAll(ss.vOrd, c.ev)
            /\ s1.vInst = ss.vInst /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH
            /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
      BY ONLY <1>0, <1>s0c DEF s1, SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
            /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
      BY ONLY <1>0, <1>s0d DEF s1, SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
            /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
      BY ONLY <1>0, <1>s0e DEF s1, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>2. s1.vOrd \in Seq(Keys) /\ DistinctSeq(s1.vOrd) /\ Elems(s1.vOrd) = Elems(ss.vOrd) \ c.ev
      BY ONLY <1>0, <2>s1c, DropAllProp DEF SchedTypeInvAt, SchedCacheType
    <2>3. CASE Forgotten(s1, r0)
      <3>1. res = <<s1, xx, hh>> /\ ss.st[r0] \in {"wait", "done"}
        <4>0. HIDE DEF s0
        <4>1. ApplyAllocated(s0, xx, hh, c) = <<s1, xx, hh>>
          BY ONLY <2>3 DEF ApplyAllocated, s1, r0, q
        <4>2. ss.st[r0] \in {"wait", "done"} BY ONLY <2>3, <2>s1a DEF Forgotten
        <4> QED BY ONLY <2>1r, <4>1, <4>2, Zenon
      <3>h0. HIDE DEF s0, s1
      <3>2a. SchedTypeInvAt(s1, pp, xx, sqq, cqq2, hh)
        <4>1. SchedPosType(s1) BY ONLY <1>0, <2>s1a DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(s1) BY ONLY <1>0, <2>s1b DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(s1) BY ONLY <1>0, <2>s1c, <2>2 DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(s1) BY ONLY <1>0, <2>s1d DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(s1) BY ONLY <1>0, <1>b, <2>s1e DEF SchedTypeInvAt, SchedCtrlType
        <4>6. QueueType(s1, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <2>s1e DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6 DEF SchedTypeInvAt
      <3>2b. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, hh)
             /\ OutInvAt(s1, pp, sqq, cqq2) /\ StoreInvAt(s1, pp, sqq, cqq2, hh)
        <4>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <1>0, <1>b, <2>s1e DEF StampInvAt
        <4>2. ObsMidAt(s1, hh) BY ONLY <1>0, <2>s1d, <2>s1e, Zenon DEF ObsMidAt
        <4>3. OutInvAt(s1, pp, sqq, cqq2) BY ONLY <1>b, <2>s1e, Zenon DEF OutInvAt
        <4>4. StoreInvAt(s1, pp, sqq, cqq2, hh)
          <5>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
          <5>2. StoreInvAt(ss, pp, sqq, cqq, hh) /\ cqq \in Seq(AllAns)
                /\ s1.stores = ss.stores /\ s1.refused = ss.refused
                /\ s1.held = ss.held /\ hh.storeAt = hh.storeAt
            BY ONLY <1>0, <1>a, <2>s1c, <2>s1e, Zenon
          <5>3. c.t # "stored" BY ONLY <1>1
          <5> QED BY ONLY <5>1, <5>2, <5>3, cqq # <<>>, StoreInvTailNoOp, Zenon
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>3. OwnerInvAt(s1, pp, xx, sqq, cqq2)
        <4>1. s1.held = ss.held /\ (\A r \in Req : End(s1, r) = End(ss, r))
              /\ (\A r \in Req : r # r0 => ~HasReq(q, r))
          BY ONLY <2>1, <2>s1a, <2>s1e, EndCong DEF HasReq, AllocReqs
        <4>3. ss.det[r0] /\ DetachLoc(pp, xx, pipe, cqq2, r0)
          <5>1. HasReq(q, r0) /\ q.t # "detach" BY ONLY <2>1 DEF HasReq, AllocReqs
          <5>2a. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>2. ReqIdleInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <5>2a, <2>1, <3>1
          <5>3. ss.det[r0] /\ DetachLoc(pp, xx, pipe, cqq, r0) BY ONLY <1>a, <5>1, <5>2 DEF ReqIdleInv
          <5>4. DetachLoc(pp, xx, pipe, cqq2, r0) BY ONLY <1>a, <2>1, <5>1, <5>3, cqq # <<>>, DetachLocTail
          <5> QED BY ONLY <5>3, <5>4
        <4>4. \A r \in Req : s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r0)
            <6>1. ReqIdleInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <5>0, <2>1, <3>1
            <6> QED BY ONLY <1>a, <6>1, <2>s1a, <2>s1b, <4>1, <4>3 DEF ReqIdleInv
          <5>2. \A r \in Req : r # r0 /\ s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
            BY ONLY <5>0, <1>a, <2>s1a, <2>s1b, <4>1, cqq # <<>>, ReqIdleTailSame
          <5> QED BY ONLY <5>1, <5>2
        <4>5. \A r \in Req : s1.st[r] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>1, <2>s1a, <2>s1b, <4>1, cqq # <<>>, ReqAdmTailSame
        <4>6. \A r \in Req : s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>1, <2>s1a, <2>s1b, <4>1, cqq # <<>>, ReqRunTailSame
        <4> QED BY ONLY <1>0, <2>s1a, <2>s1b, <4>1, <4>4, <4>5, <4>6, Zenon DEF OwnerInvAt
      <3>4. StaleMidAt(s1, pp, sqq, cqq2, hh)
        <4>0a. c.t # "committed" /\ ~(c.t = "done" /\ c.q.t = "victims") BY ONLY <1>1
        <4>0. /\ StaleMidAt(ss, pp, sqq, cqq, hh)
              /\ cqq \in Seq(AllAns) /\ c.t # "committed"
              /\ s1.vLive = (IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE ss.vLive)
              /\ s1.vInst = ss.vInst /\ s1.vPin = ss.vPin /\ s1.st = ss.st /\ s1.exp = ss.exp
              /\ s1.know = ss.know /\ (ss.stale => s1.stale) /\ s1.held = ss.held
              /\ hh.env = hh.env /\ hh.fullAt = hh.fullAt
          BY ONLY <1>0, <1>a, <4>0a, <2>s1a, <2>s1c, <2>s1d, <2>s1e, Zenon
        <4>1. Elems(s1.vOrd) \subseteq s1.vC
              /\ (\A k \in Elems(s1.vOrd) \ Elems(ss.vOrd) : s1.vPin[k] = {})
              /\ (\A k \in Elems(ss.vOrd) \ Elems(s1.vOrd) : k \in pp.cached => AnsDropsKey(c, k))
          <5>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
          <5> QED BY ONLY <5>0, <1>1, <2>2, <2>s1c DEF AnsDropsKey
        <4> QED BY ONLY <4>0, <4>1, cqq # <<>>, StaleMidTailSimple, Zenon
      <3>m. SchedMidInvAt(s1, pp, xx, sqq, cqq2, hh) BY ONLY <3>2a, <3>2b, <3>3, <3>4, Zenon DEF SchedMidInvAt
      <3>r. res[1] = s1 /\ res[2] = xx /\ res[3] = hh BY ONLY <3>1
      <3> QED BY ONLY <3>r, <3>m, Zenon DEF res
    <2>4. CASE ~Forgotten(s1, r0)
      <3> DEFINE s2 == [s1 EXCEPT !.know[r0] = @ \cup Positions(q.at, q.n),
                                  !.pend[r0] = IF s1.st[r0] = "adm" THEN @ - 1 ELSE @]
                 x2 == [xx EXCEPT !.table[r0] = @ \cup Positions(q.at, q.n)]
                 h2 == [hh EXCEPT !.fullAt[r0] = 0]
      <3>h_s1. HIDE DEF s0, s1
      <3>s2a. s2.st = ss.st /\ s2.comp = ss.comp /\ s2.asked = ss.asked /\ s2.exp = ss.exp
              /\ s2.hit = ss.hit /\ s2.shr = ss.shr
              /\ s2.know = [ss.know EXCEPT ![r0] = ss.know[r0] \cup Positions(q.at, q.n)] /\ SchedPosShape(s2)
        BY ONLY <1>0, <2>s1a DEF s2, SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2b. s2.infl = ss.infl /\ s2.short = ss.short
              /\ s2.pend = [ss.pend EXCEPT ![r0] = IF ss.st[r0] = "adm" THEN ss.pend[r0] - 1 ELSE ss.pend[r0]]
              /\ s2.adm = ss.adm /\ s2.det = ss.det /\ SchedRunShape(s2)
        BY ONLY <1>0, <2>s1a, <2>s1b DEF s2, SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s2c. s2.vC = s1.vC /\ s2.vPin = ss.vPin /\ s2.vOrd = s1.vOrd /\ s2.vInst = ss.vInst
              /\ s2.vLive = ss.vLive /\ s2.vH = ss.vH /\ s2.refused = ss.refused /\ s2.stores = ss.stores /\ SchedCacheShape(s2)
        BY ONLY <1>0, <2>s1c DEF s2, SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s2d. s2.wA = ss.wA /\ s2.wE = ss.wE /\ s2.wH = ss.wH
              /\ s2.avail = ss.avail /\ s2.seen = ss.seen /\ s2.stale = ss.stale /\ SchedCapShape(s2)
        BY ONLY <1>0, <2>s1d DEF s2, SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s2e. s2.held = ss.held /\ s2.out = s0.out /\ s2.preempts = ss.preempts
              /\ s2.sched = ss.sched /\ s2.idle = ss.idle /\ SchedCtrlShape(s2)
        BY ONLY <1>0, <2>s1e DEF s2, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>x. x2.launched = xx.launched /\ x2.done = xx.done /\ x2.batch = xx.batch /\ x2.finished = xx.finished
            /\ x2.table = [xx.table EXCEPT ![r0] = xx.table[r0] \cup Positions(q.at, q.n)]
            /\ x2.stamping = xx.stamping /\ ExecShape(x2)
        BY ONLY <1>0 DEF x2, SchedTypeInvAt, ExecType, ExecShape
      <3>h1. h2.ready = hh.ready /\ h2.formed = hh.formed /\ h2.answered = hh.answered
             /\ h2.defect = hh.defect /\ h2.loop = hh.loop /\ h2.storeLoop = hh.storeLoop
             /\ h2.spin = hh.spin /\ h2.fault = hh.fault /\ HistFlagShape(h2)
        BY ONLY <1>0 DEF h2, SchedTypeInvAt, HistFlagType, HistFlagShape
      <3>h2. h2.env = hh.env /\ h2.fullAt = [hh.fullAt EXCEPT ![r0] = 0] /\ h2.staleFulls = hh.staleFulls
             /\ h2.storeAt = hh.storeAt /\ h2.shortPins = hh.shortPins /\ h2.lists = hh.lists
             /\ h2.duplicates = hh.duplicates /\ h2.fulls = hh.fulls /\ HistStatShape(h2)
        BY ONLY <1>0 DEF h2, SchedTypeInvAt, HistStatType, HistStatShape
      <3>1. res = <<s2, x2, h2>> /\ ss.st[r0] \in {"adm", "run", "drop"}
        <4>1. ApplyAllocated(s0, xx, hh, c) = <<s2, x2, h2>>
          BY ONLY <2>4 DEF ApplyAllocated, s1, s2, x2, h2, r0, q
        <4>2. ss.st[r0] \in {"adm", "run", "drop"}
          BY ONLY <1>0, <2>1, <2>4, <2>s1a DEF Forgotten, SchedTypeInvAt, SchedPosType
        <4> QED BY ONLY <2>1r, <4>1, <4>2, Zenon
      <3>h0. HIDE DEF s2, x2, h2
      <3>2. Positions(q.at, q.n) \subseteq Pos /\ (ss.st[r0] = "adm" => ss.pend[r0] >= 1)
        <4>1. ss.st[r0] = "adm" =>
                /\ Positions(q.at, q.n) \subseteq 0..(ss.asked[r0] - 1)
                /\ ss.asked[r0] <= Total[r0]
                /\ ss.pend[r0] >= 1
          <5> SUFFICES ASSUME ss.st[r0] = "adm"
                       PROVE  Positions(q.at, q.n) \subseteq 0..(ss.asked[r0] - 1)
                              /\ ss.asked[r0] <= Total[r0] /\ ss.pend[r0] >= 1 OBVIOUS
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>0b. /\ ss.asked[r0] <= Total[r0]
                 /\ ss.pend[r0] = CountAllocPinReq(pipe, r0) + CountAllocPinAns(cqq, r0)
                 /\ AllocAnsPos(cqq, r0) \subseteq 0..(ss.asked[r0] - 1)
            BY ONLY <5>0, <2>1, ss.st[r0] = "adm", Zenon DEF ReqAdmInv
          <5>1. CountAllocPinAns(cqq, r0) = 1 + CountAllocPinAns(cqq2, r0) BY ONLY <1>d, <1>1, <2>1
          <5>2. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
          <5>3. CountAllocPinReq(pipe, r0) \in Nat /\ CountAllocPinAns(cqq2, r0) \in Nat
            BY ONLY <1>a, <5>2, CountAllocPinReqNat, CountAllocPinAnsNat
          <5>4. Positions(q.at, q.n) \subseteq AllocAnsPos(cqq, r0) BY ONLY <1>a, <1>1 DEF AllocAnsPos
          <5> QED BY ONLY <5>0b, <5>1, <5>3, <5>4
        <4>2. ss.st[r0] \in {"run", "drop"} => q.at = End(ss, r0) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r0] /\ ss.asked[r0] <= Total[r0]
          <5> SUFFICES ASSUME ss.st[r0] \in {"run", "drop"}
                       PROVE  q.at = End(ss, r0) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r0] /\ ss.asked[r0] <= Total[r0] OBVIOUS
          <5>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. /\ ss.asked[r0] <= Total[r0]
                /\ (\A a \in Elems(cqq) : a.t = "allocated" /\ a.q.r = r0 =>
                      a.q.at = End(ss, r0) /\ a.q.n >= 1 /\ a.q.at + a.q.n = ss.asked[r0])
            BY ONLY <5>0, <2>1, ss.st[r0] \in {"run", "drop"}, Zenon DEF ReqRunInv
          <5> QED BY ONLY <5>1, <1>a, <1>1
        <4>3. ss.st[r0] \in {"run", "drop"} => Positions(q.at, q.n) \subseteq Pos
          <5> SUFFICES ASSUME ss.st[r0] \in {"run", "drop"} PROVE Positions(q.at, q.n) \subseteq Pos OBVIOUS
          <5>1. q.at \in Nat /\ q.n \in Nat /\ q.at + q.n <= MaxT
            BY ONLY <2>1, <4>2, ss.st[r0] \in {"run", "drop"}, ReqProp, MaxTProp DEF AllocReqs
          <5> QED BY ONLY <5>1, PositionsProp
        <4>0. ss.asked[r0] \in 0..MaxT BY ONLY <1>0, <2>1 DEF SchedTypeInvAt, SchedPosType
        <4>1b. ss.st[r0] = "adm" => Positions(q.at, q.n) \subseteq Pos
          <5> SUFFICES ASSUME ss.st[r0] = "adm", NEW i \in Positions(q.at, q.n) PROVE i \in Pos OBVIOUS
          <5>1. i \in 0..(ss.asked[r0] - 1) /\ ss.asked[r0] <= Total[r0]
            BY ONLY <4>1, ss.st[r0] = "adm", i \in Positions(q.at, q.n)
          <5>2. i \in 0..(Total[r0] - 1) BY ONLY <4>0, <5>1, <2>1, ReqProp, MaxTProp
          <5> QED BY ONLY <5>2, <2>1, PosProp
        <4> QED BY ONLY <3>1, <4>1, <4>1b, <4>3
      <3>3a. SchedTypeInvAt(s2, pp, x2, sqq, cqq2, h2)
        <4>1. SchedPosType(s2) BY ONLY <1>0, <2>1, <3>2, <3>s2a DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(s2) BY ONLY <1>0, <2>1, <3>2, <3>s2b DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(s2) BY ONLY <1>0, <2>1, <2>s1c, <2>2, <3>s2c DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(s2) BY ONLY <1>0, <3>s2d DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(s2) BY ONLY <1>0, <1>b, <3>s2e DEF SchedTypeInvAt, SchedCtrlType
        <4>6. ExecType(x2) BY ONLY <1>0, <2>1, <3>2, <3>x DEF SchedTypeInvAt, ExecType
        <4>7. HistFlagType(h2) BY ONLY <1>0, <3>h1 DEF SchedTypeInvAt, HistFlagType
        <4>8. HistStatType(h2) BY ONLY <1>0, <2>1, <3>h2 DEF SchedTypeInvAt, HistStatType
        <4>9. QueueType(s2, pp, x2, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <3>s2e, <3>x DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7, <4>8, <4>9 DEF SchedTypeInvAt
      <3>3b. StampInvAt(s2, pp, x2, sqq) /\ ObsMidAt(s2, h2)
             /\ OutInvAt(s2, pp, sqq, cqq2) /\ StoreInvAt(s2, pp, sqq, cqq2, h2)
        <4>1. StampInvAt(s2, pp, x2, sqq) BY ONLY <1>0, <1>b, <3>s2e, <3>x DEF StampInvAt
        <4>2. ObsMidAt(s2, h2)
          <5>1. h2.fulls = hh.fulls BY ONLY <3>h2, Zenon
          <5> QED BY ONLY <1>0, <3>s2d, <3>s2e, <3>h1, <5>1, Zenon DEF ObsMidAt
        <4>3. OutInvAt(s2, pp, sqq, cqq2) BY ONLY <1>b, <3>s2e, Zenon DEF OutInvAt
        <4>4. StoreInvAt(s2, pp, sqq, cqq2, h2)
          <5>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
          <5>2. StoreInvAt(ss, pp, sqq, cqq, hh) /\ cqq \in Seq(AllAns)
                /\ s2.stores = ss.stores /\ s2.refused = ss.refused
                /\ s2.held = ss.held /\ h2.storeAt = hh.storeAt
            BY ONLY <1>0, <1>a, <3>s2c, <3>s2e, <3>h2, Zenon
          <5>3. c.t # "stored" BY ONLY <1>1
          <5> QED BY ONLY <5>1, <5>2, <5>3, cqq # <<>>, StoreInvTailNoOp, Zenon
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>4. OwnerInvAt(s2, pp, x2, sqq, cqq2)
        <4>0. s2.held = ss.held /\ x2.stamping = xx.stamping /\ x2.table = s2.know
          <5>0. xx.table = ss.know BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ss.know \in [Req -> SUBSET Pos] /\ xx.table \in [Req -> SUBSET Pos]
            BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, ExecType
          <5> QED BY ONLY <5>0, <5>1, <2>1, <3>s2a, <3>s2e, <3>x
        <4>pt. /\ s2.know[r0] = ss.know[r0] \cup Positions(q.at, q.n)
               /\ s2.pend[r0] = (IF ss.st[r0] = "adm" THEN ss.pend[r0] - 1 ELSE ss.pend[r0])
               /\ (\A r \in Req : r # r0 =>
                     s2.know[r] = ss.know[r] /\ s2.pend[r] = ss.pend[r] /\ ~HasReq(q, r))
          BY ONLY <1>0, <2>1, <3>s2a, <3>s2b DEF SchedTypeInvAt, SchedPosType, SchedRunType, HasReq, AllocReqs
        <4>end. \A r \in Req : r # r0 => End(s2, r) = End(ss, r)
          <5> SUFFICES ASSUME NEW r \in Req, r # r0 PROVE End(s2, r) = End(ss, r) OBVIOUS
          <5>1. s2.know[r] = ss.know[r] BY ONLY <4>pt, r \in Req, r # r0
          <5> QED BY ONLY <5>1, Zenon DEF End
        <4>pv. \A r \in Req : PipeAllocValid(pp, sqq \o s2.held, r) /\ CommitUnique(pp, x2, sqq \o s2.held, r)
          <5>0. \A r \in Req : PipeAllocValid(pp, pipe, r) /\ CommitUnique(pp, xx, pipe, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <4>0 DEF CommitUnique, pipe
        <4>inf. \A r \in Req : s2.infl[r] <=> r \in x2.batch
          <5>0. \A r \in Req : ss.infl[r] <=> r \in xx.batch BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <3>s2b, <3>x, Zenon
        <4>fin. /\ (x2.finished => x2.batch # {} /\ x2.done = x2.launched)
                /\ (~x2.finished /\ x2.batch # {} => x2.done < x2.launched)
          BY ONLY <1>0, <3>x, Zenon DEF OwnerInvAt
        <4>3a. \A r \in x2.batch :
                 s2.st[r] \in {"run", "drop"} /\ s2.comp[r] >= 1
                 /\ (s2.comp[r] - 1) \in s2.know[r] /\ (s2.comp[r] - 1) >= s2.shr[r]
          <5>0. \A r \in xx.batch : ss.st[r] \in {"run", "drop"} /\ ss.comp[r] >= 1
                                    /\ (ss.comp[r] - 1) \in ss.know[r] /\ (ss.comp[r] - 1) >= ss.shr[r]
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. xx.batch \subseteq Req BY ONLY <1>0 DEF SchedTypeInvAt, ExecType
          <5> QED BY ONLY <5>0, <5>1, <3>s2a, <3>x, <4>pt
        <4>3b. \A r \in Req : s2.st[r] \in {"wait", "done"} => ReqIdleInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>1, <3>s2a, <3>s2b, <4>0, <4>pt, cqq # <<>>, ReqIdleTailSame
        <4>3. CASE ss.st[r0] = "adm"
          <5>0a. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>0b. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ReqAdmInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <5>0a, <2>1, <4>3
          <5>1a. /\ ~ss.det[r0] /\ ss.comp[r0] = 0 /\ ss.shr[r0] = 0 /\ ~ss.infl[r0]
                 /\ ss.exp[r0] <= Prompt[r0] - 1 /\ ss.hit[r0] <= ss.exp[r0]
                 /\ ss.asked[r0] >= ss.exp[r0] + 1 /\ ss.asked[r0] <= Total[r0]
                 /\ ss.pend[r0] = CountAllocPinReq(pipe, r0) + CountAllocPinAns(cqq, r0)
                 /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer :
                       qq.t \in {"detach", "commit"} /\ qq.r = r0
                 /\ ~\E a \in Elems(cqq) : a.q.t \in {"detach", "commit"} /\ a.q.r = r0
                 /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0 => pipe[i].n = ss.exp[r0])
                 /\ (\A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r0 =>
                       cqq[i].q.n = ss.exp[r0] /\ cqq[i].m <= cqq[i].q.n)
                 /\ ~\E i, j \in 1..Len(cqq) : i # j /\ cqq[i].t = "pinned" /\ cqq[j].t = "pinned"
                                                /\ cqq[i].q.r = r0 /\ cqq[j].q.r = r0
                 /\ ~(\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0)
                    \/ ~(\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0)
                 /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0) =>
                       /\ ~\E a \in Elems(cqq) : a.t \in {"allocated", "full"} /\ a.q.r = r0
                       /\ \A i, j \in 1..Len(pipe) :
                             pipe[i].t = "pin" /\ pipe[i].r = r0 /\ pipe[j].t = "alloc" /\ pipe[j].r = r0 => i < j)
                 /\ (\A i, j \in 1..Len(cqq) :
                       cqq[i].t = "pinned" /\ cqq[i].q.r = r0 /\ cqq[j].t \in {"allocated", "full"} /\ cqq[j].q.r = r0 => i < j)
            BY ONLY <5>1, Zenon DEF ReqAdmInv
          <5>1b. /\ ss.know[r0] \subseteq 0..(ss.asked[r0] - 1)
                 /\ AllocPipePos(pipe, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ PinPipePos(pipe, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ AllocAnsPos(cqq, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ PinAnsFullPos(cqq, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ FullAnsPos(cqq, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ ss.know[r0] \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                      \cup AllocAnsPos(cqq, r0) \cup PinAnsFullPos(cqq, r0)) = {}
                 /\ AllocAnsPos(cqq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                               \cup PinAnsFullPos(cqq, r0)) = {}
                 /\ PinAnsFullPos(cqq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)) = {}
                 /\ (\A i, j \in 1..Len(cqq) :
                       i # j /\ cqq[i].t = "allocated" /\ cqq[j].t = "allocated"
                       /\ cqq[i].q.r = r0 /\ cqq[j].q.r = r0 =>
                          Positions(cqq[i].q.at, cqq[i].q.n) \cap Positions(cqq[j].q.at, cqq[j].q.n) = {})
                 /\ (\A i \in 0..(ss.hit[r0] - 1) : i \in ss.know[r0])
                 /\ (((\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0)
                      \/ (\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0)) => ss.hit[r0] = 0)
                 /\ ((~\E a \in Elems(cqq) : a.t = "full" /\ a.q.r = r0) =>
                       \A i \in ss.exp[r0]..(ss.asked[r0] - 1) :
                          i \in ss.know[r0] \cup AllocPipePos(pipe, r0) \cup AllocAnsPos(cqq, r0))
                 /\ (\A i \in ss.hit[r0]..(ss.exp[r0] - 1) : i \notin ss.know[r0])
                 /\ (ss.hit[r0]..(ss.exp[r0] - 1)) \cap (AllocPipePos(pipe, r0) \cup AllocAnsPos(cqq, r0)) = {}
                 /\ (\A i \in Pos :
                       CASE i \in ss.know[r0] ->
                              IF i < ss.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                         [] i \in AllocAnsPos(cqq, r0) -> pp.pos[r0][i] = Priv
                         [] i \in PinAnsPos(cqq, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                         [] OTHER -> pp.pos[r0][i] = None)
            BY ONLY <5>1, Zenon DEF ReqAdmInv
          <5>2. AllocAnsPos(cqq2, r0) \cup Positions(q.at, q.n) = AllocAnsPos(cqq, r0)
                /\ AllocAnsPos(cqq2, r0) \cap Positions(q.at, q.n) = {}
            <6>1. \A x1 : x1 \in (AllocAnsPos(cqq2, r0) \cup Positions(q.at, q.n)) <=> x1 \in AllocAnsPos(cqq, r0)
              <7> SUFFICES ASSUME NEW x1 PROVE x1 \in (AllocAnsPos(cqq2, r0) \cup Positions(q.at, q.n)) <=> x1 \in AllocAnsPos(cqq, r0) OBVIOUS
              <7>1. x1 \in (AllocAnsPos(cqq2, r0) \cup Positions(q.at, q.n)) => x1 \in AllocAnsPos(cqq, r0)
                <8>1. CASE x1 \in Positions(q.at, q.n) BY ONLY <1>a, <1>1, <8>1 DEF AllocAnsPos
                <8>2. CASE x1 \in AllocAnsPos(cqq2, r0)
                  <9>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "allocated" /\ cqq2[i].q.r = r0 /\ x1 \in Positions(cqq2[i].q.at, cqq2[i].q.n)
                    BY ONLY <8>2 DEF AllocAnsPos
                  <9>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cqq2[i] BY ONLY <1>a, <9>1
                  <9> QED BY ONLY <9>1, <9>2 DEF AllocAnsPos
                <8> QED BY ONLY <8>1, <8>2
              <7>2. x1 \in AllocAnsPos(cqq, r0) => x1 \in (AllocAnsPos(cqq2, r0) \cup Positions(q.at, q.n))
                <8> SUFFICES ASSUME x1 \in AllocAnsPos(cqq, r0) PROVE x1 \in (AllocAnsPos(cqq2, r0) \cup Positions(q.at, q.n)) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i].t = "allocated" /\ cqq[i].q.r = r0 /\ x1 \in Positions(cqq[i].q.at, cqq[i].q.n)
                  BY ONLY x1 \in AllocAnsPos(cqq, r0) DEF AllocAnsPos
                <8>2. CASE i = 1 BY ONLY <1>a, <8>1, <8>2
                <8>3. CASE i > 1
                  <9>1. i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = cqq[i] BY ONLY <1>a, <8>1, <8>3
                  <9> QED BY ONLY <8>1, <9>1 DEF AllocAnsPos
                <8> QED BY ONLY <1>a, <8>1, <8>2, <8>3
              <7> QED BY ONLY <7>1, <7>2
            <6>2. \A x1 : ~(x1 \in AllocAnsPos(cqq2, r0) /\ x1 \in Positions(q.at, q.n))
              <7> SUFFICES ASSUME NEW x1, x1 \in AllocAnsPos(cqq2, r0), x1 \in Positions(q.at, q.n) PROVE FALSE OBVIOUS
              <7>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "allocated" /\ cqq2[i].q.r = r0 /\ x1 \in Positions(cqq2[i].q.at, cqq2[i].q.n)
                BY ONLY x1 \in AllocAnsPos(cqq2, r0) DEF AllocAnsPos
              <7>2. i + 1 \in 2..Len(cqq) /\ cqq[i + 1] = cqq2[i] /\ 1 \in 1..Len(cqq) /\ cqq[1] = c BY ONLY <1>a, <7>1
              <7>3. Positions(cqq[1].q.at, cqq[1].q.n) \cap Positions(cqq[i + 1].q.at, cqq[i + 1].q.n) = {}
                BY ONLY <1>1, <5>1b, <7>1, <7>2
              <7> QED BY ONLY <7>1, <7>2, <7>3, x1 \in Positions(q.at, q.n)
            <6> QED BY ONLY <6>1, <6>2, Zenon
          <5>3. PinAnsPos(cqq2, r0) = PinAnsPos(cqq, r0) /\ PinAnsFullPos(cqq2, r0) = PinAnsFullPos(cqq, r0)
                /\ FullAnsPos(cqq2, r0) = FullAnsPos(cqq, r0)
            <6>1. \A x1 : x1 \in PinAnsPos(cqq2, r0) <=> x1 \in PinAnsPos(cqq, r0)
              <7> SUFFICES ASSUME NEW x1 PROVE x1 \in PinAnsPos(cqq2, r0) <=> x1 \in PinAnsPos(cqq, r0) OBVIOUS
              <7>1. x1 \in PinAnsPos(cqq2, r0) => x1 \in PinAnsPos(cqq, r0)
                <8> SUFFICES ASSUME x1 \in PinAnsPos(cqq2, r0) PROVE x1 \in PinAnsPos(cqq, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 /\ x1 \in Positions(0, cqq2[i].m)
                  BY ONLY x1 \in PinAnsPos(cqq2, r0) DEF PinAnsPos
                <8>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cqq2[i] BY ONLY <1>a, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF PinAnsPos
              <7>2. x1 \in PinAnsPos(cqq, r0) => x1 \in PinAnsPos(cqq2, r0)
                <8> SUFFICES ASSUME x1 \in PinAnsPos(cqq, r0) PROVE x1 \in PinAnsPos(cqq2, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r0 /\ x1 \in Positions(0, cqq[i].m)
                  BY ONLY x1 \in PinAnsPos(cqq, r0) DEF PinAnsPos
                <8>2. i # 1 /\ i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = cqq[i] BY ONLY <1>a, <1>1, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF PinAnsPos
              <7> QED BY ONLY <7>1, <7>2
            <6>2. \A x1 : x1 \in PinAnsFullPos(cqq2, r0) <=> x1 \in PinAnsFullPos(cqq, r0)
              <7> SUFFICES ASSUME NEW x1 PROVE x1 \in PinAnsFullPos(cqq2, r0) <=> x1 \in PinAnsFullPos(cqq, r0) OBVIOUS
              <7>1. x1 \in PinAnsFullPos(cqq2, r0) => x1 \in PinAnsFullPos(cqq, r0)
                <8> SUFFICES ASSUME x1 \in PinAnsFullPos(cqq2, r0) PROVE x1 \in PinAnsFullPos(cqq, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 /\ x1 \in Positions(0, cqq2[i].q.n)
                  BY ONLY x1 \in PinAnsFullPos(cqq2, r0) DEF PinAnsFullPos
                <8>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cqq2[i] BY ONLY <1>a, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF PinAnsFullPos
              <7>2. x1 \in PinAnsFullPos(cqq, r0) => x1 \in PinAnsFullPos(cqq2, r0)
                <8> SUFFICES ASSUME x1 \in PinAnsFullPos(cqq, r0) PROVE x1 \in PinAnsFullPos(cqq2, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r0 /\ x1 \in Positions(0, cqq[i].q.n)
                  BY ONLY x1 \in PinAnsFullPos(cqq, r0) DEF PinAnsFullPos
                <8>2. i # 1 /\ i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = cqq[i] BY ONLY <1>a, <1>1, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF PinAnsFullPos
              <7> QED BY ONLY <7>1, <7>2
            <6>3. \A x1 : x1 \in FullAnsPos(cqq2, r0) <=> x1 \in FullAnsPos(cqq, r0)
              <7> SUFFICES ASSUME NEW x1 PROVE x1 \in FullAnsPos(cqq2, r0) <=> x1 \in FullAnsPos(cqq, r0) OBVIOUS
              <7>1. x1 \in FullAnsPos(cqq2, r0) => x1 \in FullAnsPos(cqq, r0)
                <8> SUFFICES ASSUME x1 \in FullAnsPos(cqq2, r0) PROVE x1 \in FullAnsPos(cqq, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "full" /\ cqq2[i].q.r = r0 /\ x1 \in Positions(cqq2[i].q.at, cqq2[i].q.n)
                  BY ONLY x1 \in FullAnsPos(cqq2, r0) DEF FullAnsPos
                <8>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cqq2[i] BY ONLY <1>a, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF FullAnsPos
              <7>2. x1 \in FullAnsPos(cqq, r0) => x1 \in FullAnsPos(cqq2, r0)
                <8> SUFFICES ASSUME x1 \in FullAnsPos(cqq, r0) PROVE x1 \in FullAnsPos(cqq2, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i].t = "full" /\ cqq[i].q.r = r0 /\ x1 \in Positions(cqq[i].q.at, cqq[i].q.n)
                  BY ONLY x1 \in FullAnsPos(cqq, r0) DEF FullAnsPos
                <8>2. i # 1 /\ i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = cqq[i] BY ONLY <1>a, <1>1, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF FullAnsPos
              <7> QED BY ONLY <7>1, <7>2
            <6> QED BY ONLY <6>1, <6>2, <6>3, Zenon
          <5>4. s2.pend[r0] = CountAllocPinReq(pipe, r0) + CountAllocPinAns(cqq2, r0)
            <6>1. CountAllocPinAns(cqq, r0) = 1 + CountAllocPinAns(cqq2, r0) BY ONLY <1>d, <1>1, <2>1
            <6>2. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>3. CountAllocPinReq(pipe, r0) \in Nat /\ CountAllocPinAns(cqq2, r0) \in Nat
              BY ONLY <1>a, <6>2, CountAllocPinReqNat, CountAllocPinAnsNat
            <6> QED BY ONLY <4>3, <4>pt, <5>1a, <6>1, <6>3
          <5>5. (\A i \in Positions(q.at, q.n) : ~(i < ss.hit[r0]))
                /\ (\A i \in Positions(q.at, q.n) : ~(i \in ss.hit[r0]..(ss.exp[r0] - 1)))
            <6>1. ss.hit[r0] \in 0..MaxT /\ ss.asked[r0] \in 0..MaxT
              BY ONLY <1>0, <2>1 DEF SchedTypeInvAt, SchedPosType
            <6>2. \A i \in Positions(q.at, q.n) : i \in AllocAnsPos(cqq, r0) /\ i \in 0..(ss.asked[r0] - 1)
              BY ONLY <5>1b, <5>2
            <6> QED BY ONLY <5>1b, <6>1, <6>2
          <5>7. ReqAdmInv(s2, pp, x2, sqq \o s2.held, cqq2, r0)
            <6>1. /\ ~s2.det[r0] /\ s2.comp[r0] = 0 /\ s2.shr[r0] = 0 /\ ~s2.infl[r0]
                  /\ s2.exp[r0] <= Prompt[r0] - 1 /\ s2.hit[r0] <= s2.exp[r0]
                  /\ s2.asked[r0] >= s2.exp[r0] + 1 /\ s2.asked[r0] <= Total[r0]
                  /\ s2.pend[r0] = CountAllocPinReq(sqq \o s2.held, r0) + CountAllocPinAns(cqq2, r0)
                  /\ ~\E qq \in Elems(x2.stamping) \cup Elems(sqq \o s2.held) \cup pp.defer :
                        qq.t \in {"detach", "commit"} /\ qq.r = r0
                  /\ ~\E a \in Elems(cqq2) : a.q.t \in {"detach", "commit"} /\ a.q.r = r0
                  /\ (\A i \in 1..Len(sqq \o s2.held) : (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0 => (sqq \o s2.held)[i].n = s2.exp[r0])
                  /\ (\A i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 =>
                        cqq2[i].q.n = s2.exp[r0] /\ cqq2[i].m <= cqq2[i].q.n)
                  /\ ~\E i, j \in 1..Len(cqq2) : i # j /\ cqq2[i].t = "pinned" /\ cqq2[j].t = "pinned"
                                                  /\ cqq2[i].q.r = r0 /\ cqq2[j].q.r = r0
                  /\ ~(\E qq \in Elems(sqq \o s2.held) : qq.t = "pin" /\ qq.r = r0)
                     \/ ~(\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0)
                  /\ ((\E i \in 1..Len(sqq \o s2.held) : (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0) =>
                        /\ ~\E a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r0
                        /\ \A i, j \in 1..Len(sqq \o s2.held) :
                              (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0 /\ (sqq \o s2.held)[j].t = "alloc" /\ (sqq \o s2.held)[j].r = r0 => i < j)
                  /\ (\A i, j \in 1..Len(cqq2) :
                        cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 /\ cqq2[j].t \in {"allocated", "full"} /\ cqq2[j].q.r = r0 => i < j)
              <7>0. sqq \o s2.held = pipe BY ONLY <4>0 DEF pipe
              <7>1. (\A i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 =>
                      cqq2[i].q.n = s2.exp[r0] /\ cqq2[i].m <= cqq2[i].q.n)
                    /\ (~\E i, j \in 1..Len(cqq2) : i # j /\ cqq2[i].t = "pinned" /\ cqq2[j].t = "pinned"
                                                    /\ cqq2[i].q.r = r0 /\ cqq2[j].q.r = r0)
                    /\ (\A i, j \in 1..Len(cqq2) :
                          cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 /\ cqq2[j].t \in {"allocated", "full"} /\ cqq2[j].q.r = r0 => i < j)
                <8>1. \A i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 =>
                        cqq2[i].q.n = s2.exp[r0] /\ cqq2[i].m <= cqq2[i].q.n
                  BY ONLY <1>a, <3>s2a, <5>1a
                <8>2. ~\E i, j \in 1..Len(cqq2) : i # j /\ cqq2[i].t = "pinned" /\ cqq2[j].t = "pinned"
                                                  /\ cqq2[i].q.r = r0 /\ cqq2[j].q.r = r0
                  BY ONLY <1>a, <5>1a
                <8>3. \A i, j \in 1..Len(cqq2) :
                        cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 /\ cqq2[j].t \in {"allocated", "full"} /\ cqq2[j].q.r = r0 => i < j
                  BY ONLY <1>a, <5>1a
                <8> QED BY ONLY <8>1, <8>2, <8>3
              <7>2. /\ ~s2.det[r0] /\ s2.comp[r0] = 0 /\ s2.shr[r0] = 0 /\ ~s2.infl[r0]
                    /\ s2.exp[r0] <= Prompt[r0] - 1 /\ s2.hit[r0] <= s2.exp[r0]
                    /\ s2.asked[r0] >= s2.exp[r0] + 1 /\ s2.asked[r0] <= Total[r0]
                    /\ s2.pend[r0] = CountAllocPinReq(sqq \o s2.held, r0) + CountAllocPinAns(cqq2, r0)
                    /\ ~\E qq \in Elems(x2.stamping) \cup Elems(sqq \o s2.held) \cup pp.defer :
                          qq.t \in {"detach", "commit"} /\ qq.r = r0
                    /\ ~\E a \in Elems(cqq2) : a.q.t \in {"detach", "commit"} /\ a.q.r = r0
                BY ONLY <1>a, <3>s2a, <3>s2b, <4>0, <5>1a, <5>4, <7>0
              <7>3. /\ (\A i \in 1..Len(sqq \o s2.held) : (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0 => (sqq \o s2.held)[i].n = s2.exp[r0])
                    /\ (~(\E qq \in Elems(sqq \o s2.held) : qq.t = "pin" /\ qq.r = r0)
                        \/ ~(\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0))
                    /\ ((\E i \in 1..Len(sqq \o s2.held) : (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0) =>
                          /\ ~\E a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r0
                          /\ \A i, j \in 1..Len(sqq \o s2.held) :
                                (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0 /\ (sqq \o s2.held)[j].t = "alloc" /\ (sqq \o s2.held)[j].r = r0 => i < j)
                BY ONLY <1>a, <3>s2a, <5>1a, <7>0
              <7> QED BY ONLY <7>1, <7>2, <7>3, Zenon
            <6>2. /\ s2.know[r0] \subseteq 0..(s2.asked[r0] - 1)
                  /\ AllocPipePos(sqq \o s2.held, r0) \subseteq 0..(s2.asked[r0] - 1)
                  /\ PinPipePos(sqq \o s2.held, r0) \subseteq 0..(s2.asked[r0] - 1)
                  /\ AllocAnsPos(cqq2, r0) \subseteq 0..(s2.asked[r0] - 1)
                  /\ PinAnsFullPos(cqq2, r0) \subseteq 0..(s2.asked[r0] - 1)
                  /\ FullAnsPos(cqq2, r0) \subseteq 0..(s2.asked[r0] - 1)
                  /\ s2.know[r0] \cap (AllocPipePos(sqq \o s2.held, r0) \cup PinPipePos(sqq \o s2.held, r0)
                                       \cup AllocAnsPos(cqq2, r0) \cup PinAnsFullPos(cqq2, r0)) = {}
                  /\ AllocAnsPos(cqq2, r0) \cap (AllocPipePos(sqq \o s2.held, r0) \cup PinPipePos(sqq \o s2.held, r0)
                                                 \cup PinAnsFullPos(cqq2, r0)) = {}
                  /\ PinAnsFullPos(cqq2, r0) \cap (AllocPipePos(sqq \o s2.held, r0) \cup PinPipePos(sqq \o s2.held, r0)) = {}
                  /\ (\A i, j \in 1..Len(cqq2) :
                        i # j /\ cqq2[i].t = "allocated" /\ cqq2[j].t = "allocated"
                        /\ cqq2[i].q.r = r0 /\ cqq2[j].q.r = r0 =>
                           Positions(cqq2[i].q.at, cqq2[i].q.n) \cap Positions(cqq2[j].q.at, cqq2[j].q.n) = {})
                  /\ (\A i \in 0..(s2.hit[r0] - 1) : i \in s2.know[r0])
                  /\ (((\E qq \in Elems(sqq \o s2.held) : qq.t = "pin" /\ qq.r = r0)
                       \/ (\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0)) => s2.hit[r0] = 0)
                  /\ ((~\E a \in Elems(cqq2) : a.t = "full" /\ a.q.r = r0) =>
                        \A i \in s2.exp[r0]..(s2.asked[r0] - 1) :
                           i \in s2.know[r0] \cup AllocPipePos(sqq \o s2.held, r0) \cup AllocAnsPos(cqq2, r0))
                  /\ (\A i \in s2.hit[r0]..(s2.exp[r0] - 1) : i \notin s2.know[r0])
                  /\ (s2.hit[r0]..(s2.exp[r0] - 1)) \cap (AllocPipePos(sqq \o s2.held, r0) \cup AllocAnsPos(cqq2, r0)) = {}
                  /\ (\A i \in Pos :
                        CASE i \in s2.know[r0] ->
                               IF i < s2.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                          [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                          [] i \in PinAnsPos(cqq2, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                          [] OTHER -> pp.pos[r0][i] = None)
              <7>1. (~\E a \in Elems(cqq2) : a.t = "full" /\ a.q.r = r0) => (~\E a \in Elems(cqq) : a.t = "full" /\ a.q.r = r0)
                <8> SUFFICES ASSUME ~\E a \in Elems(cqq2) : a.t = "full" /\ a.q.r = r0,
                                    NEW a \in Elems(cqq), a.t = "full", a.q.r = r0 PROVE FALSE OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i] = a BY ONLY a \in Elems(cqq) DEF Elems
                <8>2. i # 1 /\ i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = a BY ONLY <1>a, <1>1, <8>1, a.t = "full"
                <8> QED BY ONLY <8>2, a.t = "full", a.q.r = r0, ~\E a0 \in Elems(cqq2) : a0.t = "full" /\ a0.q.r = r0 DEF Elems
              <7>2. \A i \in Pos :
                      CASE i \in s2.know[r0] ->
                             IF i < s2.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                        [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                        [] i \in PinAnsPos(cqq2, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                        [] OTHER -> pp.pos[r0][i] = None
                <8> SUFFICES ASSUME NEW i \in Pos PROVE
                      CASE i \in s2.know[r0] ->
                             IF i < s2.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                        [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                        [] i \in PinAnsPos(cqq2, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                        [] OTHER -> pp.pos[r0][i] = None OBVIOUS
                <8>1. (CASE i \in ss.know[r0] ->
                              IF i < ss.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                         [] i \in AllocAnsPos(cqq, r0) -> pp.pos[r0][i] = Priv
                         [] i \in PinAnsPos(cqq, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                         [] OTHER -> pp.pos[r0][i] = None)
                  BY ONLY <5>1b, i \in Pos
                <8>2. CASE i \in Positions(q.at, q.n)
                  <9>0. i \notin PinAnsPos(cqq, r0) /\ i \notin PinAnsPos(cqq2, r0)
                    <10>1. PinAnsPos(cqq, r0) \subseteq PinAnsFullPos(cqq, r0)
                      <11> SUFFICES ASSUME NEW j \in PinAnsPos(cqq, r0) PROVE j \in PinAnsFullPos(cqq, r0) OBVIOUS
                      <11>1. PICK k \in 1..Len(cqq) : cqq[k].t = "pinned" /\ cqq[k].q.r = r0 /\ j \in Positions(0, cqq[k].m)
                        BY ONLY j \in PinAnsPos(cqq, r0) DEF PinAnsPos
                      <11>2. cqq[k] \in AllAns BY ONLY <1>a, <11>1, ElementOfSeq
                      <11>3. cqq[k].m \in Nat /\ cqq[k].q.n \in Nat /\ cqq[k].m <= cqq[k].q.n
                        BY ONLY <11>1, <11>2, <5>1a, AllAnsTag DEF PinReqs
                      <11>4. j \in Positions(0, cqq[k].q.n) BY ONLY <11>1, <11>3 DEF Positions
                      <11> QED BY ONLY <11>1, <11>4 DEF PinAnsFullPos
                    <10> QED BY ONLY <5>1b, <5>2, <5>3, <8>2, <10>1
                  <9>1. i \in s2.know[r0] /\ i \notin ss.know[r0] /\ i \in AllocAnsPos(cqq, r0)
                        /\ i \notin AllocAnsPos(cqq2, r0) /\ ~(i < s2.hit[r0])
                    BY ONLY <3>s2a, <4>pt, <5>1b, <5>2, <5>5, <8>2
                  <9>2. pp.pos[r0][i] = Priv BY ONLY <8>1, <9>0, <9>1
                  <9> QED BY ONLY <9>0, <9>1, <9>2
                <8>3. CASE i \notin Positions(q.at, q.n)
                  <9>1. (i \in s2.know[r0] <=> i \in ss.know[r0])
                        /\ (i \in AllocAnsPos(cqq2, r0) <=> i \in AllocAnsPos(cqq, r0))
                        /\ (i \in PinAnsPos(cqq2, r0) <=> i \in PinAnsPos(cqq, r0))
                        /\ s2.hit[r0] = ss.hit[r0]
                    BY ONLY <3>s2a, <4>pt, <5>2, <5>3, <8>3
                  <9> QED BY ONLY <8>1, <9>1
                <8> QED BY ONLY <8>2, <8>3
              <7> QED BY ONLY <1>a, <3>s2a, <4>0, <4>pt, <5>1b, <5>2, <5>3, <5>5, <7>1, <7>2
            <6> QED BY ONLY <6>1, <6>2, Zenon DEF ReqAdmInv
          <5>8. \A r \in Req : s2.st[r] = "adm" => ReqAdmInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
            <6>1. \A r \in Req : r # r0 /\ s2.st[r] = "adm" => ReqAdmInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
              BY ONLY <5>0a, <1>a, <3>s2a, <3>s2b, <4>0, <4>pt, cqq # <<>>, ReqAdmTailSame
            <6> QED BY ONLY <5>7, <6>1
          <5>9. \A r \in Req : s2.st[r] \in {"run", "drop"} => ReqRunInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
            BY ONLY <5>0b, <1>a, <4>3, <3>s2a, <3>s2b, <4>0, <4>pt, <4>end, cqq # <<>>, ReqRunTailSame
          <5> QED BY ONLY <4>0, <4>pv, <4>inf, <4>fin, <4>3a, <4>3b, <5>8, <5>9, Zenon DEF OwnerInvAt
        <4>4. CASE ss.st[r0] \in {"run", "drop"}
          <5>0a. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>0b. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ReqRunInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <5>0b, <2>1, <4>4
          <5>2. q.at = End(ss, r0) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r0]
                /\ CountAllocPinReq(pipe, r0) = 0 /\ CountAllocPinAns(cqq2, r0) = 0
                /\ (~\E qq \in Elems(pipe) : qq.t \in {"alloc", "pin"} /\ qq.r = r0)
                /\ (~\E a \in Elems(cqq2) : a.t \in {"allocated", "full", "pinned"} /\ a.q.r = r0)
            <6>1. CountAllocPinAns(cqq, r0) = 1 + CountAllocPinAns(cqq2, r0) BY ONLY <1>d, <1>1, <2>1
            <6>2. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>3. CountAllocPinReq(pipe, r0) \in Nat /\ CountAllocPinAns(cqq2, r0) \in Nat
              BY ONLY <1>a, <6>2, CountAllocPinReqNat, CountAllocPinAnsNat
            <6>4. q.at = End(ss, r0) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r0]
                  /\ CountAllocPinReq(pipe, r0) = 0 /\ CountAllocPinAns(cqq2, r0) = 0
              BY ONLY <1>a, <1>1, <2>1, <5>1, <6>1, <6>3 DEF ReqRunInv
            <6>5. ~\E qq \in Elems(pipe) : qq.t \in {"alloc", "pin"} /\ qq.r = r0
              BY ONLY <6>2, <6>4, CountAllocPinReqElemsZero
            <6>6. ~\E a \in Elems(cqq2) : a.t \in {"allocated", "full", "pinned"} /\ a.q.r = r0
              BY ONLY <1>a, <6>4, CountAllocPinAnsZero
            <6> QED BY ONLY <6>4, <6>5, <6>6
          <5>3. s2.know[r0] = 0..(ss.asked[r0] - 1) /\ End(s2, r0) = ss.asked[r0]
            <6>0. q.at \in Nat /\ q.n \in Nat /\ ss.asked[r0] \in 0..MaxT /\ MaxT \in Nat
              BY ONLY <1>0, <2>1, MaxTProp DEF AllocReqs, SchedTypeInvAt, SchedPosType
            <6>1. ss.know[r0] = 0..(End(ss, r0) - 1) /\ End(ss, r0) \in 0..MaxT
              BY ONLY <1>0, <2>1, <5>1, EndProp DEF ReqRunInv, SchedTypeInvAt, SchedPosType
            <6>2. s2.know[r0] = 0..(ss.asked[r0] - 1)
              <7>1. \A x1 : x1 \in s2.know[r0] <=> x1 \in 0..(ss.asked[r0] - 1)
                BY ONLY <6>0, <4>pt, <5>2, <6>1 DEF Positions
              <7> QED BY ONLY <7>1, Zenon
            <6> QED BY ONLY <2>1, <6>0, <6>2, EndPrefix
          <5>4. AllocAnsPos(cqq2, r0) = {}
            <6>1. \A x1 : x1 \in AllocAnsPos(cqq2, r0) <=> FALSE
              <7> SUFFICES ASSUME NEW x1, x1 \in AllocAnsPos(cqq2, r0) PROVE FALSE OBVIOUS
              <7>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "allocated" /\ cqq2[i].q.r = r0
                BY ONLY x1 \in AllocAnsPos(cqq2, r0) DEF AllocAnsPos
              <7>2. cqq2[i] \in Elems(cqq2) BY ONLY <7>1 DEF Elems
              <7> QED BY ONLY <5>2, <7>1, <7>2
            <6> QED BY ONLY <6>1, Zenon
          <5>5. ReqRunInv(s2, pp, x2, sqq \o s2.held, cqq2, r0)
            <6>0. ss.shr[r0] \in 0..MaxT /\ ss.comp[r0] \in 0..MaxT /\ ss.asked[r0] \in 0..MaxT
                  /\ End(ss, r0) \in 0..MaxT /\ q.at \in Nat /\ q.n \in Nat /\ MaxT \in Nat
              BY ONLY <1>0, <2>1, EndProp, MaxTProp DEF AllocReqs, SchedTypeInvAt, SchedPosType
            <6>1. \A i \in Positions(q.at, q.n) : i \in AllocAnsPos(cqq, r0) /\ ~(i < ss.shr[r0]) /\ i \notin ss.know[r0]
              BY ONLY <1>a, <1>1, <5>1, <5>2, <6>0 DEF AllocAnsPos, ReqRunInv, Positions
            <6>3. \A i \in Pos :
                    CASE i \in s2.know[r0] ->
                           IF i < s2.shr[r0]
                           THEN pp.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                           ELSE pp.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                      [] OTHER -> pp.pos[r0][i] = None
              <7> SUFFICES ASSUME NEW i \in Pos PROVE
                    CASE i \in s2.know[r0] ->
                           IF i < s2.shr[r0]
                           THEN pp.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                           ELSE pp.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                      [] OTHER -> pp.pos[r0][i] = None OBVIOUS
              <7>1. (CASE i \in ss.know[r0] ->
                            IF i < ss.shr[r0]
                            THEN pp.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                            ELSE pp.pos[r0][i] = Priv
                       [] i \in AllocAnsPos(cqq, r0) -> pp.pos[r0][i] = Priv
                       [] OTHER -> pp.pos[r0][i] = None)
                BY ONLY <5>1, i \in Pos DEF ReqRunInv
              <7>2. CASE i \in Positions(q.at, q.n)
                <8>1. i \in s2.know[r0] /\ ~(i < s2.shr[r0]) /\ i \notin ss.know[r0] /\ i \in AllocAnsPos(cqq, r0)
                  BY ONLY <3>s2a, <4>pt, <6>1, <7>2
                <8>2. pp.pos[r0][i] = Priv BY ONLY <7>1, <8>1
                <8> QED BY ONLY <8>1, <8>2
              <7>3. CASE i \notin Positions(q.at, q.n)
                <8>1. i \notin AllocAnsPos(cqq, r0)
                  <9> SUFFICES ASSUME i \in AllocAnsPos(cqq, r0) PROVE FALSE OBVIOUS
                  <9>1. PICK k \in 1..Len(cqq) : cqq[k].t = "allocated" /\ cqq[k].q.r = r0 /\ i \in Positions(cqq[k].q.at, cqq[k].q.n)
                    BY ONLY i \in AllocAnsPos(cqq, r0) DEF AllocAnsPos
                  <9>2. k # 1 BY ONLY <1>a, <7>3, <9>1
                  <9>3. k - 1 \in 1..Len(cqq2) /\ cqq2[k - 1] = cqq[k] /\ cqq2[k - 1] \in Elems(cqq2)
                    BY ONLY <1>a, <9>1, <9>2 DEF Elems
                  <9> QED BY ONLY <5>2, <9>1, <9>3
                <8>2. (i \in s2.know[r0] <=> i \in ss.know[r0]) /\ i \notin AllocAnsPos(cqq2, r0) /\ s2.shr[r0] = ss.shr[r0]
                  BY ONLY <3>s2a, <4>pt, <5>4, <7>3
                <8> QED BY ONLY <7>1, <8>1, <8>2
              <7> QED BY ONLY <7>2, <7>3
            <6>4. ss.comp[r0] <= ss.asked[r0] BY ONLY <5>1, <6>0 DEF ReqRunInv
            <6>5a. /\ ~ss.det[r0]
                   /\ ss.shr[r0] <= ss.comp[r0] /\ ss.comp[r0] <= Total[r0]
                   /\ ss.shr[r0] <= Prompt[r0]
                   /\ ss.asked[r0] <= Total[r0]
                   /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : qq.t = "detach" /\ qq.r = r0
                   /\ ~\E a \in Elems(cqq) : a.q.t = "detach" /\ a.q.r = r0
                   /\ ~\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0
                   /\ ~\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0
                   /\ \A qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer :
                         qq.t = "commit" /\ qq.r = r0 => qq.at < ss.shr[r0]
              BY ONLY <5>1, Zenon DEF ReqRunInv
            <6>5b. /\ ~s2.det[r0]
                   /\ s2.shr[r0] <= s2.comp[r0] /\ s2.comp[r0] <= Total[r0]
                   /\ s2.shr[r0] <= Prompt[r0]
                   /\ s2.asked[r0] <= Total[r0]
                   /\ ~\E qq \in Elems(x2.stamping) \cup Elems(sqq \o s2.held) \cup pp.defer : qq.t = "detach" /\ qq.r = r0
                   /\ ~\E a \in Elems(cqq2) : a.q.t = "detach" /\ a.q.r = r0
                   /\ ~\E qq \in Elems(sqq \o s2.held) : qq.t = "pin" /\ qq.r = r0
                   /\ ~\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0
                   /\ \A qq \in Elems(x2.stamping) \cup Elems(sqq \o s2.held) \cup pp.defer :
                         qq.t = "commit" /\ qq.r = r0 => qq.at < s2.shr[r0]
              BY ONLY <6>5a, <1>a, <3>s2a, <3>s2b, <4>0 DEF pipe
            <6>5c. /\ s2.know[r0] = 0..(End(s2, r0) - 1)
                   /\ s2.comp[r0] <= End(s2, r0) /\ End(s2, r0) <= s2.asked[r0]
                   /\ CountAllocPinReq(sqq \o s2.held, r0) + CountAllocPinAns(cqq2, r0) <= 1
                   /\ (CountAllocPinReq(sqq \o s2.held, r0) + CountAllocPinAns(cqq2, r0) = 0) => End(s2, r0) = s2.asked[r0]
                   /\ \A qq \in Elems(sqq \o s2.held) : qq.t = "alloc" /\ qq.r = r0 =>
                         qq.at = End(s2, r0) /\ qq.n >= 1 /\ qq.at + qq.n = s2.asked[r0]
                   /\ \A a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r0 =>
                         a.q.at = End(s2, r0) /\ a.q.n >= 1 /\ a.q.at + a.q.n = s2.asked[r0]
              BY ONLY <3>s2a, <4>0, <5>2, <5>3, <6>0, <6>4 DEF pipe
            <6> QED BY ONLY <6>3, <6>5b, <6>5c, Zenon DEF ReqRunInv
          <5>6. \A r \in Req : s2.st[r] = "adm" => ReqAdmInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
            BY ONLY <5>0a, <1>a, <4>4, <3>s2a, <3>s2b, <4>0, <4>pt, cqq # <<>>, ReqAdmTailSame
          <5>7. \A r \in Req : s2.st[r] \in {"run", "drop"} => ReqRunInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
            <6>1. \A r \in Req : r # r0 /\ s2.st[r] \in {"run", "drop"} => ReqRunInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
              <7> SUFFICES ASSUME NEW r \in Req, r # r0, s2.st[r] \in {"run", "drop"}
                           PROVE  ReqRunInv(s2, pp, x2, sqq \o s2.held, cqq2, r) OBVIOUS
              <7>1. ReqRunInv(ss, pp, xx, pipe, cqq, r) BY ONLY <5>0b, <3>s2a, r \in Req, s2.st[r] \in {"run", "drop"}
              <7>2. ~(Head(cqq).t \in {"allocated", "full", "pinned"} /\ Head(cqq).q.r = r) BY ONLY r # r0 DEF r0, q, c
              <7> QED BY ONLY <7>1, <7>2, <1>a, <3>s2a, <3>s2b, <4>0, <4>pt, <4>end, cqq # <<>>, r \in Req, r # r0, ReqRunTailSame
            <6> QED BY ONLY <5>5, <6>1
          <5> QED BY ONLY <4>0, <4>pv, <4>inf, <4>fin, <4>3a, <4>3b, <5>6, <5>7, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <3>1, <4>3, <4>4
      <3>5. StaleMidAt(s2, pp, sqq, cqq2, h2)
        <4>1. \A r \in Req : FreshAt(s2, h2, r) => r # r0 /\ FreshAt(ss, hh, r)
          <5>1. hh.env \in Nat /\ h2.fullAt[r0] = 0 /\ (\A r \in Req : r # r0 => h2.fullAt[r] = hh.fullAt[r])
            BY ONLY <1>0, <2>1, <3>h2 DEF SchedTypeInvAt, HistStatType
          <5> QED BY ONLY <2>1, <3>s2a, <3>h2, <5>1 DEF FreshAt
        <4>2. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s2, h2, pipe[idx].r) /\ idx > Len(sqq) =>
                   \A k \in Elems(LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))) \cap Evictable(pp) :
                      s2.vPin[k] = {} /\ (k \in Elems(s2.vOrd)
                          \/ \E j2 \in 1..Len(cqq2) :
                                cqq2[j2].t = "committed" /\ cqq2[j2].q.k = k
                                /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
          <5> SUFFICES ASSUME NEW idx \in 1..Len(pipe), pipe[idx].t = "alloc",
                              FreshAt(s2, h2, pipe[idx].r), idx > Len(sqq),
                              NEW k \in Elems(LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))) \cap Evictable(pp)
                       PROVE  s2.vPin[k] = {} /\ (k \in Elems(s2.vOrd)
                              \/ \E j2 \in 1..Len(cqq2) :
                                    cqq2[j2].t = "committed" /\ cqq2[j2].q.k = k
                                    /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
          <5>0. \A i \in 1..Len(pipe) :
                  pipe[i].t = "alloc" /\ FreshAt(ss, hh, pipe[i].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(pipe, 1, i - 1)) IN
                     /\ SumSeq(SubSeq(pipe, 1, i), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(i - 1) :
                           pipe[j].t = "pin" =>
                              \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                     /\ (i > Len(sqq) =>
                            /\ \A k0 \in Elems(H) \cap Evictable(pp) :
                                  /\ ss.vPin[k0] = {}
                                  /\ (k0 \in Elems(ss.vOrd)
                                      \/ \E j2 \in 1..Len(cqq) :
                                            /\ cqq[j2].t = "committed"
                                            /\ cqq[j2].q.k = k0
                                            /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                            /\ \A j \in 1..Len(cqq), k0 \in pp.cached :
                                  AnsDropsKey(cqq[j], k0) =>
                                     \E j2 \in (j + 1)..Len(cqq) :
                                        /\ cqq[j2].t = "committed"
                                        /\ cqq[j2].q.k = k0
                                        /\ (k0 \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <1>0, Zenon DEF StaleMidAt
          <5>0b. pipe[idx].r \in Req
            <6>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>2. pipe[idx] \in AllReqs BY ONLY <6>1, idx \in 1..Len(pipe), ElementOfSeq
            <6>3. pipe[idx] \in AllocReqs BY ONLY <6>2, pipe[idx].t = "alloc", AllReqsTag
            <6> QED BY ONLY <6>3 DEF AllocReqs
          <5>1. k \in pp.cached /\ FreshAt(ss, hh, pipe[idx].r)
            BY ONLY <4>1, <5>0b, FreshAt(s2, h2, pipe[idx].r), k \in Elems(LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))) \cap Evictable(pp) DEF Evictable
          <5>1b. ss.vPin[k] = {}
                 /\ (k \in Elems(ss.vOrd) \/ \E j2 \in 1..Len(cqq) : cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                 /\ (\A j \in 1..Len(cqq), k0 \in pp.cached :
                       AnsDropsKey(cqq[j], k0) =>
                          \E j2 \in (j + 1)..Len(cqq) :
                             cqq[j2].t = "committed" /\ cqq[j2].q.k = k0
                             /\ (k0 \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <5>0, <5>1, idx \in 1..Len(pipe), pipe[idx].t = "alloc", idx > Len(sqq),
                    k \in Elems(LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))) \cap Evictable(pp)
          <5>2. CASE k \in c.ev
            <6>1. AnsDropsKey(cqq[1], k) BY ONLY <1>a, <1>1, <5>2 DEF AnsDropsKey
            <6>2. PICK j2 \in 2..Len(cqq) :
                    cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"}
              BY ONLY <5>1b, <5>1, <1>a, <6>1, k \in Elems(LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))) \cap Evictable(pp)
            <6>3. j2 - 1 \in 1..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <6>2
            <6> QED BY ONLY <5>1b, <3>s2a, <3>s2c, <6>2, <6>3
          <5>3. CASE k \notin c.ev
            <6>1. CASE k \in Elems(ss.vOrd) BY ONLY <5>1b, <2>2, <3>s2c, <5>3, <6>1
            <6>2. CASE k \notin Elems(ss.vOrd)
              <7>1. PICK j2 \in 1..Len(cqq) : cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"}
                BY ONLY <5>1b, <6>2
              <7>2. j2 >= 2 /\ j2 - 1 \in 1..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <1>1, <7>1
              <7> QED BY ONLY <5>1b, <3>s2a, <3>s2c, <7>1, <7>2
            <6> QED BY ONLY <6>1, <6>2
          <5> QED BY ONLY <5>2, <5>3
        <4>3a. /\ LastDoneVictims(s2.vLive, cqq2) = pp.inst
               /\ LastVictims(pp.inst, sqq \o s2.held) = s2.vInst
               /\ (\A qq \in Elems(sqq \o s2.held) : qq.t = "victims" => DistinctSeq(qq.keys))
               /\ (\A i \in 2..Len(s2.held) : s2.held[i].t # "victims")
               /\ Elems(s2.vOrd) \subseteq s2.vC
               /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
               /\ (\A k \in Elems(s2.vOrd) : \A r \in s2.vPin[k] : r \in pp.pins[k])
               /\ (\A qq \in Elems(sqq \o s2.held) :
                     qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                        qq.r \in s2.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s2.vOrd))
               /\ (\A a \in Elems(cqq2) :
                     a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                        a.q.r \in s2.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s2.vOrd))
          <5>0. /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
                /\ LastVictims(pp.inst, pipe) = ss.vInst
                /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
                /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
                /\ Elems(ss.vOrd) \subseteq ss.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k])
                /\ (\A qq \in Elems(pipe) :
                      qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                         qq.r \in ss.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(ss.vOrd))
                /\ (\A a \in Elems(cqq) :
                      a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                         a.q.r \in ss.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(ss.vOrd))
            BY ONLY <1>0, Zenon DEF StaleMidAt
          <5> QED BY ONLY <5>0, <1>a, <1>e, <1>1, <2>s1c, <2>2, <3>s2c, <3>s2e
        <4>3b. /\ (\A r \in Req : s2.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s2.vPin[k])
               /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
               /\ (\A a \in Elems(cqq2) :
                     a.t = "committed" /\ s2.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
               /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
               /\ ((\E r \in Req : h2.fullAt[r] > 0) => s2.stale)
               /\ (\A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => h2.fullAt[r] = 0)
               /\ (\A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s2, h2, a.q.r))
               /\ (\A a \in Elems(cqq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
          <5>0. /\ (\A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k])
                /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
                /\ (\A a \in Elems(cqq) :
                      a.t = "committed" /\ ss.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
                /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
                /\ ((\E r \in Req : hh.fullAt[r] > 0) => ss.stale)
                /\ (\A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0)
                /\ (\A a \in Elems(cqq) : a.t = "full" => ~FreshAt(ss, hh, a.q.r))
                /\ (\A a \in Elems(cqq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            BY ONLY <1>0, Zenon DEF StaleMidAt
          <5>1. hh.env \in Nat /\ h2.fullAt[r0] = 0
                /\ (\A r \in Req : r # r0 => h2.fullAt[r] = hh.fullAt[r] /\ s2.know[r] = ss.know[r])
                /\ (\A a \in Elems(cqq2) : a.t = "full" => a.q.r \in Req)
            <6>1. hh.env \in Nat /\ h2.fullAt[r0] = 0
                  /\ (\A r \in Req : r # r0 => h2.fullAt[r] = hh.fullAt[r] /\ s2.know[r] = ss.know[r])
              BY ONLY <1>0, <2>1, <3>s2a, <3>h2 DEF SchedTypeInvAt, SchedPosType, HistStatType
            <6>2. \A a \in Elems(cqq2) : a \in AllAns BY ONLY <1>a, ElemsSubset
            <6>3. \A a \in Elems(cqq2) : a.t = "full" => a \in [t : {"full"}, q : AllocReqs] BY ONLY <6>2, AllAnsTag
            <6> QED BY ONLY <6>1, <6>3 DEF AllocReqs
          <5>2. s2.stale <=> ss.stale BY ONLY <3>s2d, Zenon
          <5>3. /\ (\A r \in Req : s2.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s2.vPin[k])
                /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
                /\ (\A a \in Elems(cqq2) :
                      a.t = "committed" /\ s2.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
                /\ (\A a \in Elems(cqq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            BY ONLY <5>0, <1>a, <3>s2a, <3>s2c
          <5>4. /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
                /\ ((\E r \in Req : h2.fullAt[r] > 0) => s2.stale)
                /\ (\A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => h2.fullAt[r] = 0)
                /\ (\A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s2, h2, a.q.r))
            <6>1. \A r \in Req : h2.fullAt[r] <= h2.env + 1
              BY ONLY <5>0, <5>1, <3>h2
            <6>2. (\E r \in Req : h2.fullAt[r] > 0) => s2.stale
              BY ONLY <5>0, <5>1, <5>2
            <6>3. \A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => h2.fullAt[r] = 0
              BY ONLY <5>0, <5>1, <3>s2a
            <6>4. \A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s2, h2, a.q.r)
              BY ONLY <5>0, <5>1, <1>a, <4>1
            <6> QED BY ONLY <6>1, <6>2, <6>3, <6>4, Zenon
          <5> QED BY ONLY <5>3, <5>4, Zenon
        <4>4. \A idx \in 1..Len(sqq \o s2.held) :
                (sqq \o s2.held)[idx].t = "alloc" /\ FreshAt(s2, h2, (sqq \o s2.held)[idx].r) =>
                   LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ \A j \in 1..(idx - 1) :
                         (sqq \o s2.held)[j].t = "pin" =>
                            \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sqq) =>
                          /\ \A k \in Elems(H) \cap Evictable(pp) :
                                /\ s2.vPin[k] = {}
                                /\ (k \in Elems(s2.vOrd)
                                    \/ \E j2 \in 1..Len(cqq2) :
                                          /\ cqq2[j2].t = "committed"
                                          /\ cqq2[j2].q.k = k
                                          /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
                          /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                                AnsDropsKey(cqq2[j], k) =>
                                   \E j2 \in (j + 1)..Len(cqq2) :
                                      /\ cqq2[j2].t = "committed"
                                      /\ cqq2[j2].q.k = k
                                      /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}))
          <5>0. \A idx \in 1..Len(pipe) :
                  pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           pipe[j].t = "pin" =>
                              \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                     /\ (idx > Len(sqq) =>
                            \A j \in 1..Len(cqq), k \in pp.cached :
                               AnsDropsKey(cqq[j], k) =>
                                  \E j2 \in (j + 1)..Len(cqq) :
                                     /\ cqq[j2].t = "committed"
                                     /\ cqq[j2].q.k = k
                                     /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <1>0, Zenon DEF StaleMidAt
          <5> SUFFICES ASSUME NEW idx \in 1..Len(sqq \o s2.held), (sqq \o s2.held)[idx].t = "alloc",
                              FreshAt(s2, h2, (sqq \o s2.held)[idx].r)
                       PROVE  LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
                              /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                                 <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                              /\ \A j \in 1..(idx - 1) :
                                    (sqq \o s2.held)[j].t = "pin" =>
                                       \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
                              /\ (idx > Len(sqq) =>
                                     /\ \A k \in Elems(H) \cap Evictable(pp) :
                                           /\ s2.vPin[k] = {}
                                           /\ (k \in Elems(s2.vOrd)
                                               \/ \E j2 \in 1..Len(cqq2) :
                                                     /\ cqq2[j2].t = "committed"
                                                     /\ cqq2[j2].q.k = k
                                                     /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
                                     /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                                           AnsDropsKey(cqq2[j], k) =>
                                              \E j2 \in (j + 1)..Len(cqq2) :
                                                 /\ cqq2[j2].t = "committed"
                                                 /\ cqq2[j2].q.k = k
                                                 /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}))
            OBVIOUS
          <5> DEFINE H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))
          <5>1a. pipe[idx].r \in Req
            <6>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>2. pipe[idx] \in AllReqs BY ONLY <6>1, <3>s2e, idx \in 1..Len(sqq \o s2.held), ElementOfSeq
            <6>3. pipe[idx] \in AllocReqs BY ONLY <6>2, <3>s2e, (sqq \o s2.held)[idx].t = "alloc", AllReqsTag
            <6> QED BY ONLY <6>3 DEF AllocReqs
          <5>1b. FreshAt(ss, hh, pipe[idx].r)
            BY ONLY <4>1, <5>1a, <3>s2e, FreshAt(s2, h2, (sqq \o s2.held)[idx].r)
          <5>2. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
                /\ (idx > Len(sqq) =>
                       \A j \in 1..Len(cqq), k \in pp.cached :
                          AnsDropsKey(cqq[j], k) =>
                             \E j2 \in (j + 1)..Len(cqq) :
                                /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
                                /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <5>0, <5>1b, <3>s2e, idx \in 1..Len(sqq \o s2.held), (sqq \o s2.held)[idx].t = "alloc"
          <5>hH. HIDE DEF H
          <5>3a. idx > Len(sqq) =>
                   \A k \in Elems(H) \cap Evictable(pp) :
                      /\ s2.vPin[k] = {}
                      /\ (k \in Elems(s2.vOrd)
                          \/ \E j2 \in 1..Len(cqq2) :
                                /\ cqq2[j2].t = "committed"
                                /\ cqq2[j2].q.k = k
                                /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
            BY ONLY <4>2, <3>s2e, idx \in 1..Len(sqq \o s2.held), (sqq \o s2.held)[idx].t = "alloc", FreshAt(s2, h2, (sqq \o s2.held)[idx].r) DEF H
          <5>3b. idx > Len(sqq) =>
                   \A j \in 1..Len(cqq2), k \in pp.cached :
                      AnsDropsKey(cqq2[j], k) =>
                         \E j2 \in (j + 1)..Len(cqq2) :
                            /\ cqq2[j2].t = "committed"
                            /\ cqq2[j2].q.k = k
                            /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"})
            <6> SUFFICES ASSUME idx > Len(sqq), NEW j \in 1..Len(cqq2), NEW k \in pp.cached, AnsDropsKey(cqq2[j], k)
                         PROVE  \E j2 \in (j + 1)..Len(cqq2) :
                                   /\ cqq2[j2].t = "committed"
                                   /\ cqq2[j2].q.k = k
                                   /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
            <6>1. j + 1 \in 1..Len(cqq) /\ cqq[j + 1] = cqq2[j] BY ONLY <1>a, j \in 1..Len(cqq2)
            <6>2. PICK j2 \in (j + 2)..Len(cqq) :
                    /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
                    /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"})
              BY ONLY <5>2, <6>1, idx > Len(sqq), k \in pp.cached, AnsDropsKey(cqq2[j], k)
            <6>3. j2 - 1 \in (j + 1)..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <6>2
            <6> QED BY ONLY <3>s2a, <6>2, <6>3
          <5>3c. /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ (\A j \in 1..(idx - 1) : (sqq \o s2.held)[j].t = "pin" => \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H))
            <6>0. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                  /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
              BY ONLY <5>2, Zenon
            <6> QED BY ONLY <6>0, <3>s2e
          <5>3ab. idx > Len(sqq) =>
                    /\ \A k \in Elems(H) \cap Evictable(pp) :
                          /\ s2.vPin[k] = {}
                          /\ (k \in Elems(s2.vOrd)
                              \/ \E j2 \in 1..Len(cqq2) :
                                    /\ cqq2[j2].t = "committed"
                                    /\ cqq2[j2].q.k = k
                                    /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
                    /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                          AnsDropsKey(cqq2[j], k) =>
                             \E j2 \in (j + 1)..Len(cqq2) :
                                /\ cqq2[j2].t = "committed"
                                /\ cqq2[j2].q.k = k
                                /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"})
            BY ONLY <5>3a, <5>3b, Zenon
          <5>3d. H = LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) BY ONLY <3>s2e DEF H
          <5> QED BY ONLY <5>3ab, <5>3c, <5>3d, Zenon
        <4> QED BY ONLY <4>3a, <4>3b, <4>4, Zenon DEF StaleMidAt
      <3>m. SchedMidInvAt(s2, pp, x2, sqq, cqq2, h2) BY ONLY <3>3a, <3>3b, <3>4, <3>5, Zenon DEF SchedMidInvAt
      <3>r. res[1] = s2 /\ res[2] = x2 /\ res[3] = h2 BY ONLY <3>1
      <3> QED BY ONLY <3>r, <3>m, <3>x, Zenon DEF res
    <2> QED BY ONLY <2>3, <2>4

  \* Case 2: `full`.
  <1>2. CASE c.t = "full"
    <2> DEFINE r0 == q.r
               sf == [s0 EXCEPT !.stale = TRUE]
               hf == [hh EXCEPT !.fulls = @ + 1]
    <2>1. q \in AllocReqs /\ r0 \in Req /\ OkStore(c) = 0 /\ ~FreshAt(ss, hh, r0)
      <3>0. \A a \in Elems(cqq) : a.t = "full" => ~FreshAt(ss, hh, a.q.r)
        BY ONLY <1>0, Zenon DEF StaleMidAt
      <3>1. c \in [t : {"full"}, q : AllocReqs] BY ONLY <1>a, <1>2, AllAnsTag
      <3>2. q \in AllocReqs /\ OkStore(c) = 0 BY ONLY <3>1, <1>2 DEF OkStore
      <3> QED BY ONLY <3>0, <3>2, <1>a, <1>2 DEF AllocReqs
    <2>1r. res = ApplyFull(s0, xx, hh, c)
      <3>0. HIDE DEF sf, hf
      <3> QED BY ONLY <1>2 DEF res, ApplyAnswer, s0, q
    <2>hr0. HIDE DEF res
    <2>sfa. sf.st = ss.st /\ sf.comp = ss.comp /\ sf.asked = ss.asked /\ sf.exp = ss.exp
            /\ sf.hit = ss.hit /\ sf.shr = ss.shr /\ sf.know = ss.know /\ SchedPosShape(sf)
      BY ONLY <1>0, <1>s0a DEF sf, SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>sfb. sf.infl = ss.infl /\ sf.short = ss.short /\ sf.pend = ss.pend
            /\ sf.adm = ss.adm /\ sf.det = ss.det /\ SchedRunShape(sf)
      BY ONLY <1>0, <1>s0b DEF sf, SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>sfc. sf.vC = ss.vC /\ sf.vPin = ss.vPin /\ sf.vOrd = ss.vOrd /\ sf.vInst = ss.vInst
            /\ sf.vLive = ss.vLive /\ sf.vH = ss.vH /\ sf.refused = ss.refused /\ sf.stores = ss.stores /\ SchedCacheShape(sf)
      BY ONLY <1>0, <1>s0c DEF sf, SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>sfd. sf.wA = ss.wA /\ sf.wE = ss.wE /\ sf.wH = ss.wH
            /\ sf.avail = ss.avail /\ sf.seen = ss.seen /\ sf.stale = TRUE /\ SchedCapShape(sf)
      BY ONLY <1>0, <1>s0d DEF sf, SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>sfe. sf.held = ss.held /\ sf.out = s0.out /\ sf.preempts = ss.preempts
            /\ sf.sched = ss.sched /\ sf.idle = ss.idle /\ SchedCtrlShape(sf)
      BY ONLY <1>0, <1>s0e DEF sf, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>hfa. hf.ready = hh.ready /\ hf.formed = hh.formed /\ hf.answered = hh.answered
            /\ hf.defect = hh.defect /\ hf.loop = hh.loop /\ hf.storeLoop = hh.storeLoop
            /\ hf.spin = hh.spin /\ hf.fault = hh.fault /\ HistFlagShape(hf)
      BY ONLY <1>0 DEF hf, SchedTypeInvAt, HistFlagType, HistFlagShape
    <2>hfb. hf.env = hh.env /\ hf.fullAt = hh.fullAt /\ hf.staleFulls = hh.staleFulls
            /\ hf.storeAt = hh.storeAt /\ hf.shortPins = hh.shortPins /\ hf.lists = hh.lists
            /\ hf.duplicates = hh.duplicates /\ hf.fulls = hh.fulls + 1 /\ HistStatShape(hf)
      BY ONLY <1>0 DEF hf, SchedTypeInvAt, HistStatType, HistStatShape
    <2>2. /\ ObsMidAt(sf, hf) /\ OutInvAt(sf, pp, sqq, cqq2)
          /\ StoreInvAt(sf, pp, sqq, cqq2, hf) /\ StampInvAt(sf, pp, xx, sqq)
      <3>1. ObsMidAt(sf, hf)
        BY ONLY <1>0, <2>sfd, <2>sfe, <2>hfa DEF ObsMidAt
      <3>2. OutInvAt(sf, pp, sqq, cqq2) /\ StampInvAt(sf, pp, xx, sqq)
        BY ONLY <1>0, <1>b, <2>sfe DEF OutInvAt, StampInvAt
      <3>3. StoreInvAt(sf, pp, sqq, cqq2, hf)
        <4>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
        <4>2. StoreInvAt(ss, pp, sqq, cqq, hh) /\ cqq \in Seq(AllAns)
              /\ sf.stores = ss.stores /\ sf.refused = ss.refused
              /\ sf.held = ss.held /\ hf.storeAt = hh.storeAt
          BY ONLY <1>0, <1>a, <2>sfc, <2>sfe, <2>hfb, Zenon
        <4>3. c.t # "stored" BY ONLY <1>2
        <4> QED BY ONLY <4>1, <4>2, <4>3, cqq # <<>>, StoreInvTailNoOp, Zenon
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2>3. CASE Forgotten(s0, r0)
      <3>1. res = <<sf, xx, hf>> /\ ss.st[r0] \in {"wait", "done"}
        <4>0. HIDE DEF s0
        <4>1. ApplyFull(s0, xx, hh, c) = <<sf, xx, hf>>
          BY ONLY <2>3, SchedAssumptions DEF Design, ApplyFull, sf, hf, r0, q
        <4>2. ss.st[r0] \in {"wait", "done"} BY ONLY <2>3, <1>s0a DEF Forgotten
        <4> QED BY ONLY <2>1r, <4>1, <4>2, Zenon
      <3>h0. HIDE DEF s0, sf, hf
      <3>2. SchedTypeInvAt(sf, pp, xx, sqq, cqq2, hf)
        <4>1. SchedPosType(sf) BY ONLY <1>0, <2>sfa DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(sf) BY ONLY <1>0, <2>sfb DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(sf) BY ONLY <1>0, <2>sfc DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(sf) BY ONLY <1>0, <2>sfd DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(sf) BY ONLY <1>0, <1>b, <2>sfe DEF SchedTypeInvAt, SchedCtrlType
        <4>6. HistFlagType(hf) BY ONLY <1>0, <2>hfa DEF SchedTypeInvAt, HistFlagType
        <4>7. HistStatType(hf) BY ONLY <1>0, <2>hfb DEF SchedTypeInvAt, HistStatType
        <4>8. QueueType(sf, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <2>sfe DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7, <4>8 DEF SchedTypeInvAt
      <3>3. OwnerInvAt(sf, pp, xx, sqq, cqq2)
        <4>1. sf.held = ss.held /\ (\A r \in Req : End(sf, r) = End(ss, r))
              /\ (\A r \in Req : r # r0 => ~HasReq(q, r))
          BY ONLY <2>1, <2>sfa, <2>sfe, EndCong DEF HasReq, AllocReqs
        <4>3. ss.det[r0] /\ DetachLoc(pp, xx, pipe, cqq2, r0)
          <5>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. HasReq(q, r0) /\ q.t # "detach" BY ONLY <2>1 DEF HasReq, AllocReqs
          <5>2. ReqIdleInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <5>0, <2>1, <3>1
          <5>3. ss.det[r0] /\ DetachLoc(pp, xx, pipe, cqq, r0) BY ONLY <1>a, <5>1, <5>2 DEF ReqIdleInv
          <5>4. DetachLoc(pp, xx, pipe, cqq2, r0) BY ONLY <1>a, <2>1, <5>1, <5>3, cqq # <<>>, DetachLocTail
          <5> QED BY ONLY <5>3, <5>4
        <4>4. \A r \in Req : sf.st[r] \in {"wait", "done"} => ReqIdleInv(sf, pp, xx, sqq \o sf.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ReqIdleInv(sf, pp, xx, sqq \o sf.held, cqq2, r0)
            <6>1. ReqIdleInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <5>0, <2>1, <3>1
            <6> QED BY ONLY <1>a, <6>1, <2>sfa, <2>sfb, <4>1, <4>3 DEF ReqIdleInv
          <5>2. \A r \in Req : r # r0 /\ sf.st[r] \in {"wait", "done"} => ReqIdleInv(sf, pp, xx, sqq \o sf.held, cqq2, r)
            BY ONLY <5>0, <1>a, <2>sfa, <2>sfb, <4>1, cqq # <<>>, ReqIdleTailSame
          <5> QED BY ONLY <5>1, <5>2
        <4>5. \A r \in Req : sf.st[r] = "adm" => ReqAdmInv(sf, pp, xx, sqq \o sf.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>1, <2>sfa, <2>sfb, <4>1, cqq # <<>>, ReqAdmTailSame
        <4>6. \A r \in Req : sf.st[r] \in {"run", "drop"} => ReqRunInv(sf, pp, xx, sqq \o sf.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>1, <2>sfa, <2>sfb, <4>1, cqq # <<>>, ReqRunTailSame
        <4> QED BY ONLY <1>0, <2>sfa, <2>sfb, <4>1, <4>4, <4>5, <4>6, Zenon DEF OwnerInvAt
      <3>4. StaleMidAt(sf, pp, sqq, cqq2, hf)
        <4>0a. c.t # "committed" /\ ~(c.t = "done" /\ c.q.t = "victims") BY ONLY <1>2
        <4>0. /\ StaleMidAt(ss, pp, sqq, cqq, hh)
              /\ cqq \in Seq(AllAns) /\ c.t # "committed"
              /\ sf.vLive = (IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE ss.vLive)
              /\ sf.vInst = ss.vInst /\ sf.vPin = ss.vPin /\ sf.st = ss.st /\ sf.exp = ss.exp
              /\ sf.know = ss.know /\ (ss.stale => sf.stale) /\ sf.held = ss.held
              /\ hf.env = hh.env /\ hf.fullAt = hh.fullAt
          BY ONLY <1>0, <1>a, <4>0a, <2>sfa, <2>sfc, <2>sfd, <2>sfe, <2>hfb, Zenon
        <4>1. Elems(sf.vOrd) \subseteq sf.vC
              /\ (\A k \in Elems(sf.vOrd) \ Elems(ss.vOrd) : sf.vPin[k] = {})
              /\ (\A k \in Elems(ss.vOrd) \ Elems(sf.vOrd) : k \in pp.cached => AnsDropsKey(c, k))
          <5>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
          <5> QED BY ONLY <5>0, <2>sfc
        <4> QED BY ONLY <4>0, <4>1, cqq # <<>>, StaleMidTailSimple, Zenon
      <3>m. SchedMidInvAt(sf, pp, xx, sqq, cqq2, hf) BY ONLY <2>2, <3>2, <3>3, <3>4, Zenon DEF SchedMidInvAt
      <3>r. res[1] = sf /\ res[2] = xx /\ res[3] = hf BY ONLY <3>1
      <3> QED BY ONLY <3>r, <3>m, Zenon DEF res
    <2>4. CASE ~Forgotten(s0, r0) /\ s0.st[r0] = "adm"
      <3>1. /\ ss.st[r0] = "adm" /\ r0 \notin xx.batch
            /\ ~\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0
            /\ ~\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0
        <4>1. ss.st[r0] = "adm" BY ONLY <1>s0a, <2>4
        <4>2a. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>2b. \A r \in Req : ss.infl[r] <=> r \in xx.batch
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>2. ReqAdmInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <4>2a, <2>1, <4>1
        <4>2c. /\ ~ss.infl[r0]
               /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0) =>
                     ~\E a \in Elems(cqq) : a.t \in {"allocated", "full"} /\ a.q.r = r0)
               /\ (\A i, j \in 1..Len(cqq) :
                     cqq[i].t = "pinned" /\ cqq[i].q.r = r0 /\ cqq[j].t \in {"allocated", "full"} /\ cqq[j].q.r = r0 => i < j)
          BY ONLY <4>2, Zenon DEF ReqAdmInv
        <4>3. r0 \notin xx.batch BY ONLY <4>2b, <2>1, <4>2c
        <4>4. ~\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0
          BY ONLY <1>a, <1>2, <4>2c DEF Elems
        <4>5. ~\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0
          <5> SUFFICES ASSUME NEW a \in Elems(cqq), a.t = "pinned", a.q.r = r0 PROVE FALSE OBVIOUS
          <5>1. PICK j \in 1..Len(cqq) : cqq[j] = a BY ONLY a \in Elems(cqq) DEF Elems
          <5>2. j < 1 BY ONLY <1>a, <1>2, <4>2c, <5>1, a.t = "pinned", a.q.r = r0
          <5> QED BY ONLY <5>1, <5>2
        <4> QED BY ONLY <4>1, <4>3, <4>4, <4>5
      <3> DEFINE sf0 == [ss EXCEPT !.stale = TRUE]
                 fd0 == HandDetach([Forget(sf0, r0) EXCEPT !.st[r0] = "wait"], xx, r0)
                 fd == HandDetach([Forget(sf, r0) EXCEPT !.st[r0] = "wait"], xx, r0)
      <3>3. res = <<fd[1], fd[2], hf>>
        <4>0. HIDE DEF s0, sf0, fd0
        <4>1. ApplyFull(s0, xx, hh, c) = <<fd[1], fd[2], hf>>
          BY ONLY <2>4, SchedAssumptions DEF Design, ApplyFull, sf, hf, fd, r0, q
        <4> QED BY ONLY <2>1r, <4>1, Zenon
      <3>sf0a. sf0.st = ss.st /\ sf0.comp = ss.comp /\ sf0.asked = ss.asked /\ sf0.exp = ss.exp
               /\ sf0.hit = ss.hit /\ sf0.shr = ss.shr /\ sf0.know = ss.know /\ SchedPosShape(sf0)
        BY ONLY <1>0 DEF sf0, SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>sf0b. sf0.infl = ss.infl /\ sf0.short = ss.short /\ sf0.pend = ss.pend
               /\ sf0.adm = ss.adm /\ sf0.det = ss.det /\ SchedRunShape(sf0)
        BY ONLY <1>0 DEF sf0, SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>sf0c. sf0.vC = ss.vC /\ sf0.vPin = ss.vPin /\ sf0.vOrd = ss.vOrd /\ sf0.vInst = ss.vInst
               /\ sf0.vLive = ss.vLive /\ sf0.vH = ss.vH /\ sf0.refused = ss.refused /\ sf0.stores = ss.stores /\ SchedCacheShape(sf0)
        BY ONLY <1>0 DEF sf0, SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>sf0d. sf0.wA = ss.wA /\ sf0.wE = ss.wE /\ sf0.wH = ss.wH
               /\ sf0.avail = ss.avail /\ sf0.seen = ss.seen /\ sf0.stale = TRUE /\ SchedCapShape(sf0)
        BY ONLY <1>0 DEF sf0, SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>sf0e. sf0.held = ss.held /\ sf0.out = ss.out /\ sf0.preempts = ss.preempts
               /\ sf0.sched = ss.sched /\ sf0.idle = ss.idle /\ SchedCtrlShape(sf0)
        BY ONLY <1>0 DEF sf0, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>mid0. SchedMidInvAt(sf0, pp, xx, sqq, cqq, hf)
        <4>0. HIDE DEF s0, sf, sf0, hf, fd0, fd
        <4>1. SchedTypeInvAt(sf0, pp, xx, sqq, cqq, hf)
          <5>1. SchedPosType(sf0) BY ONLY <1>0, <3>sf0a DEF SchedTypeInvAt, SchedPosType
          <5>2. SchedRunType(sf0) BY ONLY <1>0, <3>sf0b DEF SchedTypeInvAt, SchedRunType
          <5>3. SchedCacheType(sf0) BY ONLY <1>0, <3>sf0c DEF SchedTypeInvAt, SchedCacheType
          <5>4. SchedCapType(sf0) BY ONLY <1>0, <3>sf0d DEF SchedTypeInvAt, SchedCapType
          <5>5. SchedCtrlType(sf0) BY ONLY <1>0, <3>sf0e DEF SchedTypeInvAt, SchedCtrlType
          <5>6. HistFlagType(hf) BY ONLY <1>0, <2>hfa DEF SchedTypeInvAt, HistFlagType
          <5>7. HistStatType(hf) BY ONLY <1>0, <2>hfb DEF SchedTypeInvAt, HistStatType
          <5>8. QueueType(sf0, pp, xx, sqq, cqq) BY ONLY <1>0, <3>sf0e DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <1>0, <5>1, <5>2, <5>3, <5>4, <5>5, <5>6, <5>7, <5>8 DEF SchedTypeInvAt
        <4>2. StampInvAt(sf0, pp, xx, sqq) /\ ObsMidAt(sf0, hf)
              /\ OutInvAt(sf0, pp, sqq, cqq) /\ StoreInvAt(sf0, pp, sqq, cqq, hf)
          <5>1. StampInvAt(sf0, pp, xx, sqq) /\ OutInvAt(sf0, pp, sqq, cqq)
            BY ONLY <1>0, <3>sf0e, Zenon DEF StampInvAt, OutInvAt
          <5>2. ObsMidAt(sf0, hf)
            BY ONLY <1>0, <3>sf0d, <3>sf0e, <2>hfa DEF ObsMidAt
          <5>3. StoreInvAt(sf0, pp, sqq, cqq, hf)
            BY ONLY <1>0, <3>sf0c, <3>sf0e, <2>hfb, StoreInvCong, Zenon
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4>3. OwnerInvAt(sf0, pp, xx, sqq, cqq)
          <5>1. \A r \in Req : End(sf0, r) = End(ss, r) BY ONLY <3>sf0a, EndCong
          <5>2. \A r \in Req : sf0.st[r] \in {"wait", "done"} => ReqIdleInv(sf0, pp, xx, sqq \o sf0.held, cqq, r)
            <6>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r) BY ONLY <1>0, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <3>sf0a, <3>sf0b, <3>sf0e, ReqIdleCong
          <5>3. \A r \in Req : sf0.st[r] = "adm" => ReqAdmInv(sf0, pp, xx, sqq \o sf0.held, cqq, r)
            <6>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r) BY ONLY <1>0, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <3>sf0a, <3>sf0b, <3>sf0e, ReqAdmCong
          <5>4. \A r \in Req : sf0.st[r] \in {"run", "drop"} => ReqRunInv(sf0, pp, xx, sqq \o sf0.held, cqq, r)
            <6>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r) BY ONLY <1>0, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <3>sf0a, <3>sf0b, <3>sf0e, <5>1, ReqRunCong
          <5> QED BY ONLY <1>0, <3>sf0a, <3>sf0b, <3>sf0e, <5>2, <5>3, <5>4, Zenon DEF OwnerInvAt
        <4>4. StaleMidAt(sf0, pp, sqq, cqq, hf)
          <5>0. /\ StaleMidAt(ss, pp, sqq, cqq, hh)
                /\ sf0.vLive = ss.vLive /\ sf0.vInst = ss.vInst /\ sf0.vOrd = ss.vOrd
                /\ sf0.vC = ss.vC /\ sf0.vPin = ss.vPin /\ sf0.st = ss.st /\ sf0.exp = ss.exp
                /\ sf0.know = ss.know /\ (ss.stale => sf0.stale) /\ sf0.held = ss.held
                /\ hf.env = hh.env /\ hf.fullAt = hh.fullAt
            BY ONLY <1>0, <3>sf0a, <3>sf0c, <3>sf0d, <3>sf0e, <2>hfb, Zenon
          <5> QED BY ONLY <5>0, StaleMidCong, Zenon
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4, Zenon DEF SchedMidInvAt
      <3>fd0. /\ SchedMidInvAt(fd0[1], pp, fd0[2], sqq, cqq, hf)
              /\ fd0[1].held = ss.held /\ fd0[1].out = ss.out
              /\ fd0[2].batch = xx.batch /\ fd0[2].finished = xx.finished
              /\ fd0[2].done = xx.done /\ fd0[2].launched = xx.launched
        <4>0. HIDE DEF s0, sf, sf0, hf, fd0, fd
        <4>1. /\ r0 \in Req /\ "wait" \in {"wait", "done"} /\ sf0.st[r0] \in {"adm", "run", "drop"}
              /\ r0 \notin xx.batch
              /\ ~\E qq \in Elems(sqq \o sf0.held) : qq.t = "pin" /\ qq.r = r0
              /\ ~\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0
          BY ONLY <2>1, <3>1, <3>sf0a, <3>sf0e DEF pipe
        <4>2. LET detached == HandDetach([Forget(sf0, r0) EXCEPT !.st[r0] = "wait"], xx, r0)
              IN  /\ SchedMidInvAt(detached[1], pp, detached[2], sqq, cqq, hf)
                  /\ detached[1].avail = sf0.avail /\ detached[1].seen = sf0.seen /\ detached[1].stale = sf0.stale
                  /\ detached[1].wA = sf0.wA /\ detached[1].wE = sf0.wE /\ detached[1].wH = sf0.wH
                  /\ detached[1].stores = sf0.stores /\ detached[1].refused = sf0.refused
                  /\ detached[1].sched = sf0.sched /\ detached[1].held = sf0.held /\ detached[1].out = sf0.out
                  /\ detached[1].vLive = sf0.vLive /\ detached[1].vInst = sf0.vInst
                  /\ Elems(sf0.vOrd) \subseteq Elems(detached[1].vOrd)
                  /\ detached[2].batch = xx.batch /\ detached[2].finished = xx.finished
                  /\ detached[2].done = xx.done /\ detached[2].launched = xx.launched
          BY ONLY <3>mid0, <4>1, ForgetDetachPres
        <4> QED BY ONLY <4>2, <3>sf0e, Zenon DEF fd0
      <3>eq. /\ fd[2] = fd0[2]
             /\ fd[1].st = fd0[1].st /\ fd[1].comp = fd0[1].comp /\ fd[1].asked = fd0[1].asked
             /\ fd[1].exp = fd0[1].exp /\ fd[1].hit = fd0[1].hit /\ fd[1].shr = fd0[1].shr
             /\ fd[1].know = fd0[1].know /\ SchedPosShape(fd[1])
             /\ fd[1].infl = fd0[1].infl /\ fd[1].short = fd0[1].short /\ fd[1].pend = fd0[1].pend
             /\ fd[1].adm = fd0[1].adm /\ fd[1].det = fd0[1].det /\ SchedRunShape(fd[1])
             /\ fd[1].vC = fd0[1].vC /\ fd[1].vPin = fd0[1].vPin /\ fd[1].vOrd = fd0[1].vOrd
             /\ fd[1].vInst = fd0[1].vInst /\ fd[1].vLive = fd0[1].vLive /\ fd[1].vH = fd0[1].vH
             /\ fd[1].refused = fd0[1].refused /\ fd[1].stores = fd0[1].stores /\ SchedCacheShape(fd[1])
             /\ fd[1].wA = fd0[1].wA /\ fd[1].wE = fd0[1].wE /\ fd[1].wH = fd0[1].wH
             /\ fd[1].avail = fd0[1].avail /\ fd[1].seen = fd0[1].seen /\ fd[1].stale = fd0[1].stale
             /\ SchedCapShape(fd[1])
             /\ fd[1].held = fd0[1].held /\ fd[1].out = s0.out /\ fd[1].preempts = fd0[1].preempts
             /\ fd[1].sched = fd0[1].sched /\ fd[1].idle = fd0[1].idle /\ SchedCtrlShape(fd[1])
             /\ fd[1].st[r0] = "wait" /\ fd[1].det[r0] = TRUE
        <4> DEFINE u0 == Unpin(sf0, r0)
                   u1 == Unpin(sf, r0)
                   f0 == ForgetFields(u0, r0)
                   f1 == ForgetFields(u1, r0)
                   xDet == [[xx EXCEPT !.table[r0] = {}] EXCEPT !.stamping = Append(@, [Detach(r0) EXCEPT !.min = xx.launched])]
        <4>0. HIDE DEF s0, sf, sf0, hf
        <4>1a. u1.st = u0.st /\ u1.comp = u0.comp /\ u1.asked = u0.asked /\ u1.exp = u0.exp
               /\ u1.hit = u0.hit /\ u1.shr = u0.shr /\ u1.know = u0.know
               /\ u1.st = ss.st /\ SchedPosShape(u0) /\ SchedPosShape(u1)
          BY ONLY <2>sfa, <3>sf0a DEF u0, u1, Unpin, SchedPosShape
        <4>1b. u1.infl = u0.infl /\ u1.short = u0.short /\ u1.pend = u0.pend
               /\ u1.adm = u0.adm /\ u1.det = u0.det /\ u1.det = ss.det
               /\ SchedRunShape(u0) /\ SchedRunShape(u1)
          BY ONLY <2>sfb, <3>sf0b DEF u0, u1, Unpin, SchedRunShape
        <4>1c. u1.vC = u0.vC /\ u1.vPin = u0.vPin /\ u1.vOrd = u0.vOrd /\ u1.vInst = u0.vInst
               /\ u1.vLive = u0.vLive /\ u1.vH = u0.vH /\ u1.refused = u0.refused /\ u1.stores = u0.stores
               /\ SchedCacheShape(u0) /\ SchedCacheShape(u1)
          BY ONLY <2>sfc, <3>sf0c DEF u0, u1, Unpin, SchedCacheShape
        <4>1d. u1.wA = u0.wA /\ u1.wE = u0.wE /\ u1.wH = u0.wH
               /\ u1.avail = u0.avail /\ u1.seen = u0.seen /\ u1.stale = u0.stale
               /\ SchedCapShape(u0) /\ SchedCapShape(u1)
          BY ONLY <2>sfd, <3>sf0d DEF u0, u1, Unpin, SchedCapShape
        <4>1e. u1.held = u0.held /\ u1.out = s0.out /\ u1.preempts = u0.preempts
               /\ u1.sched = u0.sched /\ u1.idle = u0.idle
               /\ SchedCtrlShape(u0) /\ SchedCtrlShape(u1)
          BY ONLY <2>sfe, <3>sf0e DEF u0, u1, Unpin, SchedCtrlShape
        <4>hu. HIDE DEF u0, u1
        <4>2a. f1.st = f0.st /\ f1.comp = f0.comp /\ f1.asked = f0.asked /\ f1.exp = f0.exp
               /\ f1.hit = f0.hit /\ f1.shr = f0.shr /\ f1.know = f0.know
               /\ f1.st = ss.st /\ SchedPosShape(f0) /\ SchedPosShape(f1)
          BY ONLY <4>1a DEF f0, f1, ForgetFields, SchedPosShape
        <4>2b. f1.infl = f0.infl /\ f1.short = f0.short /\ f1.pend = f0.pend
               /\ f1.adm = f0.adm /\ f1.det = f0.det /\ f1.det = ss.det
               /\ SchedRunShape(f0) /\ SchedRunShape(f1)
          BY ONLY <4>1b DEF f0, f1, ForgetFields, SchedRunShape
        <4>2c. f1.vC = f0.vC /\ f1.vPin = f0.vPin /\ f1.vOrd = f0.vOrd /\ f1.vInst = f0.vInst
               /\ f1.vLive = f0.vLive /\ f1.vH = f0.vH /\ f1.refused = f0.refused /\ f1.stores = f0.stores
               /\ SchedCacheShape(f0) /\ SchedCacheShape(f1)
          BY ONLY <4>1c DEF f0, f1, ForgetFields, SchedCacheShape
        <4>2d. f1.wA = f0.wA /\ f1.wE = f0.wE /\ f1.wH = f0.wH
               /\ f1.avail = f0.avail /\ f1.seen = f0.seen /\ f1.stale = f0.stale
               /\ SchedCapShape(f0) /\ SchedCapShape(f1)
          BY ONLY <4>1d DEF f0, f1, ForgetFields, SchedCapShape
        <4>2e. f1.held = f0.held /\ f1.out = s0.out /\ f1.preempts = f0.preempts
               /\ f1.sched = f0.sched /\ f1.idle = f0.idle
               /\ SchedCtrlShape(f0) /\ SchedCtrlShape(f1)
          BY ONLY <4>1e DEF f0, f1, ForgetFields, SchedCtrlShape
        <4>3. fd0 = <<[[f0 EXCEPT !.st[r0] = "wait"] EXCEPT !.det[r0] = TRUE], xDet>>
              /\ fd = <<[[f1 EXCEPT !.st[r0] = "wait"] EXCEPT !.det[r0] = TRUE], xDet>>
          BY ONLY <1>0, SchedAssumptions DEF Design, fd0, fd, HandDetach, Hand, Forget, f0, f1, u0, u1, xDet, SchedTypeInvAt, ExecType, ExecShape
        <4>hf. HIDE DEF f0, f1, fd0, fd, xDet
        <4>4. /\ fd[2] = fd0[2]
              /\ fd[1].st = [f1.st EXCEPT ![r0] = "wait"] /\ fd0[1].st = [f0.st EXCEPT ![r0] = "wait"]
              /\ fd[1].st = fd0[1].st /\ fd[1].comp = fd0[1].comp /\ fd[1].asked = fd0[1].asked
              /\ fd[1].exp = fd0[1].exp /\ fd[1].hit = fd0[1].hit /\ fd[1].shr = fd0[1].shr
              /\ fd[1].know = fd0[1].know /\ SchedPosShape(fd[1])
          BY ONLY <4>2a, <4>3 DEF SchedPosShape
        <4>5. /\ fd[1].det = [f1.det EXCEPT ![r0] = TRUE] /\ fd0[1].det = [f0.det EXCEPT ![r0] = TRUE]
              /\ fd[1].infl = fd0[1].infl /\ fd[1].short = fd0[1].short /\ fd[1].pend = fd0[1].pend
              /\ fd[1].adm = fd0[1].adm /\ fd[1].det = fd0[1].det /\ SchedRunShape(fd[1])
          BY ONLY <4>2b, <4>3 DEF SchedRunShape
        <4>6. /\ fd[1].vC = fd0[1].vC /\ fd[1].vPin = fd0[1].vPin /\ fd[1].vOrd = fd0[1].vOrd
              /\ fd[1].vInst = fd0[1].vInst /\ fd[1].vLive = fd0[1].vLive /\ fd[1].vH = fd0[1].vH
              /\ fd[1].refused = fd0[1].refused /\ fd[1].stores = fd0[1].stores /\ SchedCacheShape(fd[1])
              /\ fd[1].wA = fd0[1].wA /\ fd[1].wE = fd0[1].wE /\ fd[1].wH = fd0[1].wH
              /\ fd[1].avail = fd0[1].avail /\ fd[1].seen = fd0[1].seen /\ fd[1].stale = fd0[1].stale
              /\ SchedCapShape(fd[1])
              /\ fd[1].held = fd0[1].held /\ fd[1].out = s0.out /\ fd[1].preempts = fd0[1].preempts
              /\ fd[1].sched = fd0[1].sched /\ fd[1].idle = fd0[1].idle /\ SchedCtrlShape(fd[1])
          BY ONLY <4>2c, <4>2d, <4>2e, <4>3 DEF SchedCacheShape, SchedCapShape, SchedCtrlShape
        <4>7. fd[1].st[r0] = "wait" /\ fd[1].det[r0] = TRUE
          BY ONLY <1>0, <2>1, <4>2a, <4>2b, <4>4, <4>5 DEF SchedTypeInvAt, SchedPosType, SchedRunType
        <4> QED BY ONLY <4>4, <4>5, <4>6, <4>7, Zenon
      <3>h0. HIDE DEF s0, sf, sf0, hf, fd0, fd
      <3>4. SchedMidInvAt(fd[1], pp, fd[2], sqq, cqq2, hf)
        <4>0. /\ SchedTypeInvAt(fd0[1], pp, fd0[2], sqq, cqq, hf)
              /\ StampInvAt(fd0[1], pp, fd0[2], sqq)
              /\ ObsMidAt(fd0[1], hf)
              /\ StoreInvAt(fd0[1], pp, sqq, cqq, hf)
              /\ OwnerInvAt(fd0[1], pp, fd0[2], sqq, cqq)
              /\ StaleMidAt(fd0[1], pp, sqq, cqq, hf)
          BY ONLY <3>fd0, Zenon DEF SchedMidInvAt
        <4>1. SchedTypeInvAt(fd[1], pp, fd[2], sqq, cqq2, hf)
          <5>1. SchedPosType(fd[1]) BY ONLY <4>0, <3>eq DEF SchedTypeInvAt, SchedPosType
          <5>2. SchedRunType(fd[1]) BY ONLY <4>0, <3>eq DEF SchedTypeInvAt, SchedRunType
          <5>3. SchedCacheType(fd[1]) BY ONLY <4>0, <3>eq DEF SchedTypeInvAt, SchedCacheType
          <5>4. SchedCapType(fd[1]) BY ONLY <4>0, <3>eq DEF SchedTypeInvAt, SchedCapType
          <5>5. SchedCtrlType(fd[1]) BY ONLY <4>0, <1>b, <3>eq DEF SchedTypeInvAt, SchedCtrlType
          <5>6. QueueType(fd[1], pp, fd[2], sqq, cqq2) BY ONLY <4>0, <1>a, <1>b, <3>fd0, <3>eq DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <4>0, <3>eq, <5>1, <5>2, <5>3, <5>4, <5>5, <5>6 DEF SchedTypeInvAt
        <4>2. StampInvAt(fd[1], pp, fd[2], sqq) /\ ObsMidAt(fd[1], hf)
              /\ OutInvAt(fd[1], pp, sqq, cqq2) /\ StoreInvAt(fd[1], pp, sqq, cqq2, hf)
          <5>1. StampInvAt(fd[1], pp, fd[2], sqq)
            BY ONLY <4>0, <1>b, <3>fd0, <3>eq DEF StampInvAt
          <5>2. ObsMidAt(fd[1], hf)
            BY ONLY <4>0, <3>eq, Zenon DEF ObsMidAt
          <5>3. OutInvAt(fd[1], pp, sqq, cqq2)
            BY ONLY <1>b, <3>eq, Zenon DEF OutInvAt
          <5>4. StoreInvAt(fd[1], pp, sqq, cqq2, hf)
            <6>1. fd0[1].stores \in Nat BY ONLY <4>0 DEF SchedTypeInvAt, SchedCacheType
            <6>2. StoreInvAt(fd0[1], pp, sqq, cqq, hf) /\ cqq \in Seq(AllAns)
                  /\ fd[1].stores = fd0[1].stores /\ fd[1].refused = fd0[1].refused
                  /\ fd[1].held = fd0[1].held /\ hf.storeAt = hf.storeAt
              BY ONLY <4>0, <1>a, <3>eq, Zenon
            <6>3. c.t # "stored" BY ONLY <1>2
            <6> QED BY ONLY <6>1, <6>2, <6>3, cqq # <<>>, StoreInvTailNoOp, Zenon
          <5> QED BY ONLY <5>1, <5>2, <5>3, <5>4
        <4>3. OwnerInvAt(fd[1], pp, fd[2], sqq, cqq2)
          <5>1a. \A r \in Req : End(fd[1], r) = End(fd0[1], r)
            BY ONLY <3>eq, Zenon DEF End
          <5>1b. \A r \in Req : r # r0 => ~HasReq(q, r)
            BY ONLY <2>1 DEF HasReq, AllocReqs
          <5>2. \A r \in Req : fd[1].st[r] \in {"wait", "done"} => ReqIdleInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq2, r)
            <6>0. \A r \in Req : fd0[1].st[r] \in {"wait", "done"} => ReqIdleInv(fd0[1], pp, fd0[2], sqq \o fd0[1].held, cqq, r)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6>1. ReqIdleInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq2, r0)
              <7>1. ReqIdleInv(fd0[1], pp, fd0[2], sqq \o fd0[1].held, cqq, r0) BY ONLY <6>0, <2>1, <3>eq
              <7>2. fd0[1].det[r0] /\ DetachLoc(pp, fd0[2], sqq \o fd0[1].held, cqq, r0) BY ONLY <3>eq, <7>1 DEF ReqIdleInv
              <7>3. q.t # "detach" BY ONLY <2>1 DEF AllocReqs
              <7>4. DetachLoc(pp, fd0[2], sqq \o fd0[1].held, cqq2, r0)
                BY ONLY <1>a, <2>1, <7>2, <7>3, cqq # <<>>, DetachLocTail
              <7> QED BY ONLY <1>a, <3>eq, <7>1, <7>4 DEF ReqIdleInv
            <6>2. \A r \in Req : r # r0 /\ fd[1].st[r] \in {"wait", "done"} => ReqIdleInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq2, r)
              <7> SUFFICES ASSUME NEW r \in Req, r # r0, fd[1].st[r] \in {"wait", "done"}
                           PROVE  ReqIdleInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq2, r) OBVIOUS
              <7>1. ReqIdleInv(fd0[1], pp, fd0[2], sqq \o fd0[1].held, cqq, r)
                BY ONLY <6>0, <3>eq, r \in Req, fd[1].st[r] \in {"wait", "done"}
              <7>2. ~HasReq(Head(cqq).q, r) BY ONLY <5>1b, r \in Req, r # r0
              <7>3. fd[1].comp[r] = fd0[1].comp[r] /\ fd[1].asked[r] = fd0[1].asked[r] /\ fd[1].exp[r] = fd0[1].exp[r]
                    /\ fd[1].hit[r] = fd0[1].hit[r] /\ fd[1].shr[r] = fd0[1].shr[r] /\ fd[1].know[r] = fd0[1].know[r]
                    /\ fd[1].infl[r] = fd0[1].infl[r] /\ fd[1].pend[r] = fd0[1].pend[r] /\ fd[1].det[r] = fd0[1].det[r]
                    /\ fd[1].held = fd0[1].held /\ fd[2].stamping = fd0[2].stamping
                BY ONLY <3>eq, Zenon
              <7> QED BY ONLY <7>1, <7>2, <7>3, <1>a, cqq # <<>>, r \in Req, ReqIdleTailSame, Zenon
            <6> QED BY ONLY <6>1, <6>2
          <5>3. \A r \in Req : fd[1].st[r] = "adm" => ReqAdmInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq2, r)
            <6> SUFFICES ASSUME NEW r \in Req, fd[1].st[r] = "adm"
                         PROVE  ReqAdmInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq2, r) OBVIOUS
            <6>0. \A r1 \in Req : fd0[1].st[r1] = "adm" => ReqAdmInv(fd0[1], pp, fd0[2], sqq \o fd0[1].held, cqq, r1)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6>1. r # r0 /\ ~(Head(cqq).t \in {"allocated", "full", "pinned"} /\ Head(cqq).q.r = r)
              BY ONLY <3>eq, fd[1].st[r] = "adm"
            <6>2. ReqAdmInv(fd0[1], pp, fd0[2], sqq \o fd0[1].held, cqq, r)
              BY ONLY <6>0, <3>eq, r \in Req, fd[1].st[r] = "adm"
            <6>3. fd[1].det[r] = fd0[1].det[r] /\ fd[1].comp[r] = fd0[1].comp[r] /\ fd[1].shr[r] = fd0[1].shr[r]
                  /\ fd[1].infl[r] = fd0[1].infl[r] /\ fd[1].exp[r] = fd0[1].exp[r] /\ fd[1].hit[r] = fd0[1].hit[r]
                  /\ fd[1].asked[r] = fd0[1].asked[r] /\ fd[1].know[r] = fd0[1].know[r] /\ fd[1].pend[r] = fd0[1].pend[r]
                  /\ fd[1].held = fd0[1].held /\ fd[2].stamping = fd0[2].stamping
              BY ONLY <3>eq, Zenon
            <6> QED BY ONLY <6>1, <6>2, <6>3, <1>a, cqq # <<>>, r \in Req, ReqAdmTailSame, Zenon
          <5>4. \A r \in Req : fd[1].st[r] \in {"run", "drop"} => ReqRunInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq2, r)
            <6> SUFFICES ASSUME NEW r \in Req, fd[1].st[r] \in {"run", "drop"}
                         PROVE  ReqRunInv(fd[1], pp, fd[2], sqq \o fd[1].held, cqq2, r) OBVIOUS
            <6>0. \A r1 \in Req : fd0[1].st[r1] \in {"run", "drop"} => ReqRunInv(fd0[1], pp, fd0[2], sqq \o fd0[1].held, cqq, r1)
              BY ONLY <4>0, Zenon DEF OwnerInvAt
            <6>1. r # r0 /\ ~(Head(cqq).t \in {"allocated", "full", "pinned"} /\ Head(cqq).q.r = r)
              BY ONLY <3>eq, fd[1].st[r] \in {"run", "drop"}
            <6>2. ReqRunInv(fd0[1], pp, fd0[2], sqq \o fd0[1].held, cqq, r)
              BY ONLY <6>0, <3>eq, r \in Req, fd[1].st[r] \in {"run", "drop"}
            <6>3. fd[1].det[r] = fd0[1].det[r] /\ fd[1].shr[r] = fd0[1].shr[r] /\ fd[1].comp[r] = fd0[1].comp[r]
                  /\ fd[1].asked[r] = fd0[1].asked[r] /\ fd[1].know[r] = fd0[1].know[r]
                  /\ End(fd[1], r) = End(fd0[1], r) /\ fd[1].held = fd0[1].held /\ fd[2].stamping = fd0[2].stamping
              BY ONLY <3>eq, <5>1a, r \in Req, Zenon
            <6> QED BY ONLY <6>1, <6>2, <6>3, <1>a, cqq # <<>>, r \in Req, ReqRunTailSame, Zenon
          <5> QED BY ONLY <4>0, <3>eq, <5>2, <5>3, <5>4, Zenon DEF OwnerInvAt
        <4>4. StaleMidAt(fd[1], pp, sqq, cqq2, hf)
          <5>0a. c.t # "committed" /\ ~(c.t = "done" /\ c.q.t = "victims") BY ONLY <1>2
          <5>0. /\ StaleMidAt(fd0[1], pp, sqq, cqq, hf)
                /\ cqq \in Seq(AllAns) /\ c.t # "committed"
                /\ fd[1].vLive = (IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE fd0[1].vLive)
                /\ fd[1].vInst = fd0[1].vInst /\ fd[1].vPin = fd0[1].vPin
                /\ fd[1].st = fd0[1].st /\ fd[1].exp = fd0[1].exp
                /\ fd[1].know = fd0[1].know /\ (fd0[1].stale => fd[1].stale) /\ fd[1].held = fd0[1].held
                /\ hf.env = hf.env /\ hf.fullAt = hf.fullAt
            BY ONLY <4>0, <1>a, <5>0a, <3>eq, Zenon
          <5>1. Elems(fd[1].vOrd) \subseteq fd[1].vC
                /\ (\A k \in Elems(fd[1].vOrd) \ Elems(fd0[1].vOrd) : fd[1].vPin[k] = {})
                /\ (\A k \in Elems(fd0[1].vOrd) \ Elems(fd[1].vOrd) : k \in pp.cached => AnsDropsKey(c, k))
            <6>0. Elems(fd0[1].vOrd) \subseteq fd0[1].vC BY ONLY <4>0, Zenon DEF StaleMidAt
            <6> QED BY ONLY <6>0, <3>eq
          <5> QED BY ONLY <5>0, <5>1, cqq # <<>>, StaleMidTailSimple, Zenon
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4, Zenon DEF SchedMidInvAt
      <3>r. res[1] = fd[1] /\ res[2] = fd[2] /\ res[3] = hf BY ONLY <3>3
      <3> QED BY ONLY <3>r, <3>4, <3>fd0, <3>eq, Zenon DEF res
    <2>5. CASE ~Forgotten(s0, r0) /\ s0.st[r0] # "adm"
      <3> DEFINE s1 == [sf EXCEPT !.asked[r0] = End(sf, r0)]
                 pr == Preempt(s1, xx, r0)
                 h2 == [hf EXCEPT !.loop = @ \/ hh.fullAt[r0] = hh.env + 1,
                                  !.fullAt[r0] = hh.env + 1,
                                  !.staleFulls = @ + 1]
      <3>h_sf. HIDE DEF s0, sf, hf
      <3>s1a. s1.st = ss.st /\ s1.comp = ss.comp
              /\ s1.asked = [ss.asked EXCEPT ![r0] = End(sf, r0)]
              /\ s1.exp = ss.exp /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
        BY ONLY <1>0, <2>sfa DEF s1, SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
              /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
        BY ONLY <1>0, <2>sfb DEF s1, SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s1c. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
              /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
        BY ONLY <1>0, <2>sfc DEF s1, SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
              /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = TRUE /\ SchedCapShape(s1)
        BY ONLY <1>0, <2>sfd DEF s1, SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
              /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
        BY ONLY <1>0, <2>sfe DEF s1, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>1. res = <<pr[1], pr[2], h2>> /\ ss.st[r0] \in {"run", "drop"}
            /\ hh.fullAt[r0] # hh.env + 1 /\ ~h2.loop
        <4>1. ss.st[r0] \in {"run", "drop"}
          BY ONLY <1>0, <1>s0a, <2>1, <2>5 DEF Forgotten, SchedTypeInvAt, SchedPosType
        <4>2. hh.fullAt[r0] # hh.env + 1
          BY ONLY <2>1, <4>1 DEF FreshAt
        <4>3. ~hh.loop /\ ~h2.loop
          BY ONLY <1>0, <2>hfa, <4>2 DEF h2, ObsMidAt, SchedTypeInvAt, HistFlagType, HistFlagShape
        <4>4. ApplyFull(s0, xx, hh, c) = <<pr[1], pr[2], h2>>
          BY ONLY <2>5, SchedAssumptions DEF Design, ApplyFull, sf, hf, s1, pr, h2, r0, q
        <4> QED BY ONLY <2>1r, <4>1, <4>2, <4>3, <4>4, Zenon
      <3>h2a. h2.ready = hh.ready /\ h2.formed = hh.formed /\ h2.answered = hh.answered
              /\ h2.defect = hh.defect /\ h2.loop = FALSE /\ h2.storeLoop = hh.storeLoop
              /\ h2.spin = hh.spin /\ h2.fault = hh.fault /\ HistFlagShape(h2)
        BY ONLY <1>0, <2>hfa, <3>1 DEF h2, SchedTypeInvAt, HistFlagType, HistFlagShape, ObsMidAt
      <3>h2b. h2.env = hh.env /\ h2.fullAt = [hh.fullAt EXCEPT ![r0] = hh.env + 1]
              /\ h2.staleFulls = hh.staleFulls + 1 /\ h2.storeAt = hh.storeAt
              /\ h2.shortPins = hh.shortPins /\ h2.lists = hh.lists
              /\ h2.duplicates = hh.duplicates /\ h2.fulls = hh.fulls + 1 /\ HistStatShape(h2)
        BY ONLY <1>0, <2>hfb DEF h2, SchedTypeInvAt, HistStatType, HistStatShape
      <3>h0. HIDE DEF s1, h2
      <3>2. CountAllocPinReq(pipe, r0) = 0 /\ CountAllocPinAns(cqq2, r0) = 0
            /\ (~\E qq \in Elems(pipe) : qq.t = "alloc" /\ qq.r = r0)
            /\ (~\E a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r0)
        <4>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>1. CountAllocPinAns(cqq, r0) = 1 + CountAllocPinAns(cqq2, r0) BY ONLY <1>d, <1>2, <2>1
        <4>2. CountAllocPinReq(pipe, r0) \in Nat /\ CountAllocPinAns(cqq2, r0) \in Nat
          <5>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
          <5> QED BY ONLY <1>a, <5>1, CountAllocPinReqNat, CountAllocPinAnsNat
        <4>3. CountAllocPinReq(pipe, r0) = 0 /\ CountAllocPinAns(cqq2, r0) = 0
          <5>1. CountAllocPinReq(pipe, r0) + CountAllocPinAns(cqq, r0) <= 1
            BY ONLY <4>0, <2>1, <3>1, Zenon DEF ReqRunInv
          <5> QED BY ONLY <4>1, <4>2, <5>1
        <4>4. ~\E qq \in Elems(pipe) : qq.t = "alloc" /\ qq.r = r0
          <5>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
          <5> QED BY ONLY <5>1, <4>3, CountAllocPinReqElemsZero
        <4>5. ~\E a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r0
          BY ONLY <1>a, <4>3, CountAllocPinAnsZero
        <4> QED BY ONLY <4>3, <4>4, <4>5
      <3>3. SchedMidInvAt(s1, pp, xx, sqq, cqq2, h2)
        <4>1. End(sf, r0) = End(ss, r0) /\ End(ss, r0) \in 0..Total[r0] /\ End(ss, r0) \in 0..MaxT
          <5>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. End(sf, r0) = End(ss, r0) BY ONLY <2>sfa, <2>1, EndCong
          <5>2. ss.know[r0] \subseteq Pos /\ ss.asked[r0] \in 0..MaxT BY ONLY <1>0, <2>1 DEF SchedTypeInvAt, SchedPosType
          <5>3. End(ss, r0) <= ss.asked[r0] /\ ss.asked[r0] <= Total[r0]
            BY ONLY <5>0, <2>1, <3>1, Zenon DEF ReqRunInv
          <5> QED BY ONLY <5>1, <5>2, <5>3, <2>1, EndProp, ReqProp, MaxTProp
        <4>2a. SchedTypeInvAt(s1, pp, xx, sqq, cqq2, h2)
          <5>1. SchedPosType(s1) BY ONLY <1>0, <2>1, <3>s1a, <4>1 DEF SchedTypeInvAt, SchedPosType
          <5>2. SchedRunType(s1) BY ONLY <1>0, <3>s1b DEF SchedTypeInvAt, SchedRunType
          <5>3. SchedCacheType(s1) BY ONLY <1>0, <3>s1c DEF SchedTypeInvAt, SchedCacheType
          <5>4. SchedCapType(s1) BY ONLY <1>0, <3>s1d DEF SchedTypeInvAt, SchedCapType
          <5>5. SchedCtrlType(s1) BY ONLY <1>0, <1>b, <3>s1e DEF SchedTypeInvAt, SchedCtrlType
          <5>6. HistFlagType(h2) BY ONLY <1>0, <3>h2a DEF SchedTypeInvAt, HistFlagType
          <5>7. HistStatType(h2) BY ONLY <1>0, <2>1, <3>h2b DEF SchedTypeInvAt, HistStatType
          <5>8. QueueType(s1, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <3>s1e DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <1>0, <5>1, <5>2, <5>3, <5>4, <5>5, <5>6, <5>7, <5>8 DEF SchedTypeInvAt
        <4>2b. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, h2)
               /\ OutInvAt(s1, pp, sqq, cqq2) /\ StoreInvAt(s1, pp, sqq, cqq2, h2)
          <5>1. ObsMidAt(s1, h2)
            BY ONLY <1>0, <3>s1d, <3>s1e, <3>h2a DEF ObsMidAt
          <5>2. StampInvAt(s1, pp, xx, sqq) /\ OutInvAt(s1, pp, sqq, cqq2)
            BY ONLY <2>2, <2>sfe, <3>s1e, Zenon DEF StampInvAt, OutInvAt
          <5>3. StoreInvAt(s1, pp, sqq, cqq2, h2)
            BY ONLY <2>2, <2>sfc, <2>sfe, <2>hfb, <3>s1c, <3>s1e, <3>h2b, StoreInvCong, Zenon
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4>3. OwnerInvAt(s1, pp, xx, sqq, cqq2)
          <5>1. s1.held = ss.held /\ (\A r \in Req : End(s1, r) = End(ss, r))
            BY ONLY <3>s1a, <3>s1e, EndCong
          <5>pt. s1.asked[r0] = End(ss, r0)
                 /\ (\A r \in Req : r # r0 => s1.asked[r] = ss.asked[r] /\ ~HasReq(q, r))
            BY ONLY <1>0, <2>1, <3>s1a, <4>1 DEF SchedTypeInvAt, SchedPosType, HasReq, AllocReqs
          <5>3. AllocAnsPos(cqq2, r0) = {} /\ AllocAnsPos(cqq, r0) = {}
            <6>1. \A x1 : x1 \in AllocAnsPos(cqq2, r0) <=> FALSE
              <7> SUFFICES ASSUME NEW x1, x1 \in AllocAnsPos(cqq2, r0) PROVE FALSE OBVIOUS
              <7>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "allocated" /\ cqq2[i].q.r = r0
                BY ONLY x1 \in AllocAnsPos(cqq2, r0) DEF AllocAnsPos
              <7>2. cqq2[i] \in Elems(cqq2) BY ONLY <7>1 DEF Elems
              <7> QED BY ONLY <3>2, <7>1, <7>2
            <6>2. \A x1 : x1 \in AllocAnsPos(cqq, r0) <=> FALSE
              <7> SUFFICES ASSUME NEW x1, x1 \in AllocAnsPos(cqq, r0) PROVE FALSE OBVIOUS
              <7>1. PICK i \in 1..Len(cqq) : cqq[i].t = "allocated" /\ cqq[i].q.r = r0
                BY ONLY x1 \in AllocAnsPos(cqq, r0) DEF AllocAnsPos
              <7>2. i # 1 /\ i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = cqq[i] /\ cqq2[i - 1] \in Elems(cqq2)
                BY ONLY <1>a, <1>2, <7>1 DEF Elems
              <7> QED BY ONLY <3>2, <7>1, <7>2
            <6> QED BY ONLY <6>1, <6>2, Zenon
          <5>5. \A r \in Req : s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
            <6>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
              BY ONLY <1>0, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <1>a, <3>1, <3>s1a, <3>s1b, <5>1, <5>pt, cqq # <<>>, ReqIdleTailSame
          <5>6. \A r \in Req : s1.st[r] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
            <6>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
              BY ONLY <1>0, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <1>a, <3>1, <3>s1a, <3>s1b, <5>1, <5>pt, cqq # <<>>, ReqAdmTailSame
          <5>7. \A r \in Req : s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
            <6>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
              BY ONLY <1>0, Zenon DEF OwnerInvAt
            <6>1. ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r0)
              <7>1. ReqRunInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <6>0, <2>1, <3>1
              <7>2. \A i \in Pos :
                      CASE i \in s1.know[r0] ->
                             IF i < s1.shr[r0]
                             THEN pp.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                             ELSE pp.pos[r0][i] = Priv
                        [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                        [] OTHER -> pp.pos[r0][i] = None
                <8> SUFFICES ASSUME NEW i \in Pos PROVE
                      CASE i \in s1.know[r0] ->
                             IF i < s1.shr[r0]
                             THEN pp.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                             ELSE pp.pos[r0][i] = Priv
                        [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                        [] OTHER -> pp.pos[r0][i] = None OBVIOUS
                <8>1. (CASE i \in ss.know[r0] ->
                              IF i < ss.shr[r0]
                              THEN pp.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                              ELSE pp.pos[r0][i] = Priv
                         [] i \in AllocAnsPos(cqq, r0) -> pp.pos[r0][i] = Priv
                         [] OTHER -> pp.pos[r0][i] = None)
                  BY ONLY <7>1, i \in Pos DEF ReqRunInv
                <8> QED BY ONLY <8>1, <3>s1a, <5>3
              <7>3a. /\ ~ss.det[r0]
                     /\ ss.shr[r0] <= ss.comp[r0] /\ ss.comp[r0] <= Total[r0]
                     /\ ss.shr[r0] <= Prompt[r0]
                     /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : qq.t = "detach" /\ qq.r = r0
                     /\ ~\E a \in Elems(cqq) : a.q.t = "detach" /\ a.q.r = r0
                     /\ ~\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0
                     /\ ~\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0
                     /\ \A qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer :
                           qq.t = "commit" /\ qq.r = r0 => qq.at < ss.shr[r0]
                     /\ ss.know[r0] = 0..(End(ss, r0) - 1)
                     /\ ss.comp[r0] <= End(ss, r0)
                BY ONLY <7>1, Zenon DEF ReqRunInv
              <7>3b. /\ ~s1.det[r0]
                     /\ s1.shr[r0] <= s1.comp[r0] /\ s1.comp[r0] <= Total[r0]
                     /\ s1.shr[r0] <= Prompt[r0]
                     /\ s1.asked[r0] <= Total[r0]
                     /\ ~\E qq \in Elems(xx.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer : qq.t = "detach" /\ qq.r = r0
                     /\ ~\E a \in Elems(cqq2) : a.q.t = "detach" /\ a.q.r = r0
                     /\ ~\E qq \in Elems(sqq \o s1.held) : qq.t = "pin" /\ qq.r = r0
                     /\ ~\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0
                     /\ \A qq \in Elems(xx.stamping) \cup Elems(sqq \o s1.held) \cup pp.defer :
                           qq.t = "commit" /\ qq.r = r0 => qq.at < s1.shr[r0]
                BY ONLY <7>3a, <1>a, <2>1, <3>s1a, <3>s1b, <4>1, <5>1, <5>pt, ReqProp DEF pipe
              <7>3c. /\ s1.know[r0] = 0..(End(s1, r0) - 1)
                     /\ s1.comp[r0] <= End(s1, r0) /\ End(s1, r0) <= s1.asked[r0]
                     /\ CountAllocPinReq(sqq \o s1.held, r0) + CountAllocPinAns(cqq2, r0) <= 1
                     /\ (CountAllocPinReq(sqq \o s1.held, r0) + CountAllocPinAns(cqq2, r0) = 0) => End(s1, r0) = s1.asked[r0]
                     /\ \A qq \in Elems(sqq \o s1.held) : qq.t = "alloc" /\ qq.r = r0 =>
                           qq.at = End(s1, r0) /\ qq.n >= 1 /\ qq.at + qq.n = s1.asked[r0]
                     /\ \A a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r0 =>
                           a.q.at = End(s1, r0) /\ a.q.n >= 1 /\ a.q.at + a.q.n = s1.asked[r0]
                BY ONLY <7>3a, <2>1, <3>2, <3>s1a, <4>1, <5>1, <5>pt, MaxTProp DEF pipe
              <7> QED BY ONLY <7>2, <7>3b, <7>3c, Zenon DEF ReqRunInv
            <6>2. \A r \in Req : r # r0 /\ s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
              BY ONLY <6>0, <1>a, <3>s1a, <3>s1b, <5>1, <5>pt, cqq # <<>>, ReqRunTailSame
            <6> QED BY ONLY <6>1, <6>2
          <5> QED BY ONLY <1>0, <3>s1a, <3>s1b, <5>1, <5>5, <5>6, <5>7, Zenon DEF OwnerInvAt
        <4>4. StaleMidAt(s1, pp, sqq, cqq2, h2)
          <5>fa. h2.fullAt[r0] = hh.env + 1 /\ (\A r \in Req : r # r0 => h2.fullAt[r] = hh.fullAt[r])
                 /\ (\A r \in Req : r # r0 => (FreshAt(s1, h2, r) <=> FreshAt(ss, hh, r)))
            <6>1. h2.fullAt[r0] = hh.env + 1 /\ (\A r \in Req : r # r0 => h2.fullAt[r] = hh.fullAt[r])
              BY ONLY <1>0, <2>1, <3>h2b DEF SchedTypeInvAt, HistStatType
            <6> QED BY ONLY <2>1, <3>s1a, <3>h2b, <6>1 DEF FreshAt
          <5>1a. /\ LastDoneVictims(s1.vLive, cqq2) = pp.inst
                 /\ LastVictims(pp.inst, sqq \o s1.held) = s1.vInst
                 /\ (\A qq \in Elems(sqq \o s1.held) : qq.t = "victims" => DistinctSeq(qq.keys))
                 /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
                 /\ Elems(s1.vOrd) \subseteq s1.vC
                 /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                 /\ (\A k \in Elems(s1.vOrd) : \A r \in s1.vPin[k] : r \in pp.pins[k])
                 /\ (\A qq \in Elems(sqq \o s1.held) :
                       qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                          qq.r \in s1.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s1.vOrd))
                 /\ (\A a \in Elems(cqq2) :
                       a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                          a.q.r \in s1.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s1.vOrd))
            <6>0. /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
                  /\ LastVictims(pp.inst, pipe) = ss.vInst
                  /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
                  /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
                  /\ Elems(ss.vOrd) \subseteq ss.vC
                  /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                  /\ (\A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k])
                  /\ (\A qq \in Elems(pipe) :
                        qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                           qq.r \in ss.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(ss.vOrd))
                  /\ (\A a \in Elems(cqq) :
                        a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                           a.q.r \in ss.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(ss.vOrd))
              BY ONLY <1>0, Zenon DEF StaleMidAt
            <6> QED BY ONLY <6>0, <1>a, <1>e, <1>2, <3>s1c, <3>s1e
          <5>1b. /\ (\A r \in Req : s1.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s1.vPin[k])
                 /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
                 /\ (\A a \in Elems(cqq2) :
                       a.t = "committed" /\ s1.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
                 /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
                 /\ ((\E r \in Req : h2.fullAt[r] > 0) => s1.stale)
                 /\ (\A r \in Req : s1.st[r] = "adm" /\ s1.exp[r] \in s1.know[r] => h2.fullAt[r] = 0)
                 /\ (\A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s1, h2, a.q.r))
                 /\ (\A a \in Elems(cqq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            <6>0. /\ (\A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k])
                  /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
                  /\ (\A a \in Elems(cqq) :
                        a.t = "committed" /\ ss.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
                  /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
                  /\ ((\E r \in Req : hh.fullAt[r] > 0) => ss.stale)
                  /\ (\A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0)
                  /\ (\A a \in Elems(cqq) : a.t = "full" => ~FreshAt(ss, hh, a.q.r))
                  /\ (\A a \in Elems(cqq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              BY ONLY <1>0, Zenon DEF StaleMidAt
            <6>1. \A a \in Elems(cqq2) : a.t = "full" => a.q.r \in Req
              <7>1. \A a \in Elems(cqq2) : a \in AllAns BY ONLY <1>a, ElemsSubset
              <7>2. \A a \in Elems(cqq2) : a.t = "full" => a \in [t : {"full"}, q : AllocReqs] BY ONLY <7>1, AllAnsTag
              <7> QED BY ONLY <7>2 DEF AllocReqs
            <6>2. s1.stale = TRUE /\ hh.env \in Nat BY ONLY <1>0, <3>s1d DEF SchedTypeInvAt, HistStatType
            <6>3. /\ (\A r \in Req : s1.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s1.vPin[k])
                  /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
                  /\ (\A a \in Elems(cqq2) :
                        a.t = "committed" /\ s1.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
                  /\ (\A a \in Elems(cqq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              BY ONLY <6>0, <1>a, <3>s1a, <3>s1c
            <6>4. /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
                  /\ ((\E r \in Req : h2.fullAt[r] > 0) => s1.stale)
                  /\ (\A r \in Req : s1.st[r] = "adm" /\ s1.exp[r] \in s1.know[r] => h2.fullAt[r] = 0)
                  /\ (\A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s1, h2, a.q.r))
              <7>1. \A r \in Req : h2.fullAt[r] <= h2.env + 1
                BY ONLY <6>0, <6>2, <3>h2b, <5>fa
              <7>2. (\E r \in Req : h2.fullAt[r] > 0) => s1.stale
                BY ONLY <6>2
              <7>3. \A r \in Req : s1.st[r] = "adm" /\ s1.exp[r] \in s1.know[r] => h2.fullAt[r] = 0
                BY ONLY <6>0, <3>1, <3>s1a, <5>fa
              <7>4. \A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s1, h2, a.q.r)
                BY ONLY <6>0, <6>1, <1>a, <3>2, <5>fa
              <7> QED BY ONLY <7>1, <7>2, <7>3, <7>4, Zenon
            <6> QED BY ONLY <6>3, <6>4, Zenon
          <5>2. \A idx \in 1..Len(sqq \o s1.held) :
                  (sqq \o s1.held)[idx].t = "alloc" /\ FreshAt(s1, h2, (sqq \o s1.held)[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(sqq \o s1.held, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           (sqq \o s1.held)[j].t = "pin" =>
                              \A m \in 0..((sqq \o s1.held)[j].n - 1) : KeyAt((sqq \o s1.held)[j].r, m) \notin Elems(H)
                     /\ (idx > Len(sqq) =>
                            /\ \A k \in Elems(H) \cap Evictable(pp) :
                                  /\ s1.vPin[k] = {}
                                  /\ (k \in Elems(s1.vOrd)
                                      \/ \E j2 \in 1..Len(cqq2) :
                                            /\ cqq2[j2].t = "committed"
                                            /\ cqq2[j2].q.k = k
                                            /\ s1.st[cqq2[j2].q.r] \in {"wait", "done"})
                            /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                                  AnsDropsKey(cqq2[j], k) =>
                                     \E j2 \in (j + 1)..Len(cqq2) :
                                        /\ cqq2[j2].t = "committed"
                                        /\ cqq2[j2].q.k = k
                                        /\ (k \in Evictable(pp) => s1.st[cqq2[j2].q.r] \in {"wait", "done"}))
            <6>0. \A idx \in 1..Len(pipe) :
                    pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                       LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                       /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                       /\ \A j \in 1..(idx - 1) :
                             pipe[j].t = "pin" =>
                                \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                       /\ (idx > Len(sqq) =>
                              /\ \A k \in Elems(H) \cap Evictable(pp) :
                                    /\ ss.vPin[k] = {}
                                    /\ (k \in Elems(ss.vOrd)
                                        \/ \E j2 \in 1..Len(cqq) :
                                              /\ cqq[j2].t = "committed"
                                              /\ cqq[j2].q.k = k
                                              /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                              /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                    AnsDropsKey(cqq[j], k) =>
                                       \E j2 \in (j + 1)..Len(cqq) :
                                          /\ cqq[j2].t = "committed"
                                          /\ cqq[j2].q.k = k
                                          /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
              BY ONLY <1>0, Zenon DEF StaleMidAt
            <6> SUFFICES ASSUME NEW idx \in 1..Len(sqq \o s1.held), (sqq \o s1.held)[idx].t = "alloc",
                                FreshAt(s1, h2, (sqq \o s1.held)[idx].r)
                         PROVE  LET H == LastVictims(pp.inst, SubSeq(sqq \o s1.held, 1, idx - 1)) IN
                                /\ SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN)
                                   <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                                /\ \A j \in 1..(idx - 1) :
                                      (sqq \o s1.held)[j].t = "pin" =>
                                         \A m \in 0..((sqq \o s1.held)[j].n - 1) : KeyAt((sqq \o s1.held)[j].r, m) \notin Elems(H)
                                /\ (idx > Len(sqq) =>
                                       /\ \A k \in Elems(H) \cap Evictable(pp) :
                                             /\ s1.vPin[k] = {}
                                             /\ (k \in Elems(s1.vOrd)
                                                 \/ \E j2 \in 1..Len(cqq2) :
                                                       /\ cqq2[j2].t = "committed"
                                                       /\ cqq2[j2].q.k = k
                                                       /\ s1.st[cqq2[j2].q.r] \in {"wait", "done"})
                                       /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                                             AnsDropsKey(cqq2[j], k) =>
                                                \E j2 \in (j + 1)..Len(cqq2) :
                                                   /\ cqq2[j2].t = "committed"
                                                   /\ cqq2[j2].q.k = k
                                                   /\ (k \in Evictable(pp) => s1.st[cqq2[j2].q.r] \in {"wait", "done"}))
              OBVIOUS
            <6> DEFINE H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))
            <6>1a. pipe[idx].r \in Req
              <7>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
              <7>2. pipe[idx] \in AllReqs BY ONLY <7>1, <3>s1e, idx \in 1..Len(sqq \o s1.held), ElementOfSeq
              <7>3. pipe[idx] \in AllocReqs BY ONLY <7>2, <3>s1e, (sqq \o s1.held)[idx].t = "alloc", AllReqsTag
              <7> QED BY ONLY <7>3 DEF AllocReqs
            <6>1b. pipe[idx].r # r0 /\ FreshAt(ss, hh, pipe[idx].r)
              <7>1. pipe[idx] \in Elems(pipe) BY ONLY <3>s1e, idx \in 1..Len(sqq \o s1.held) DEF Elems
              <7>2. pipe[idx].r # r0 BY ONLY <3>2, <3>s1e, <7>1, (sqq \o s1.held)[idx].t = "alloc"
              <7> QED BY ONLY <5>fa, <6>1a, <7>2, <3>s1e, FreshAt(s1, h2, (sqq \o s1.held)[idx].r)
            <6>2. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                  /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
                  /\ (idx > Len(sqq) =>
                         /\ \A k \in Elems(H) \cap Evictable(pp) :
                               /\ ss.vPin[k] = {}
                               /\ (k \in Elems(ss.vOrd)
                                   \/ \E j2 \in 1..Len(cqq) :
                                         /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
                                         /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                         /\ \A j \in 1..Len(cqq), k \in pp.cached :
                               AnsDropsKey(cqq[j], k) =>
                                  \E j2 \in (j + 1)..Len(cqq) :
                                     /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
                                     /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
              BY ONLY <6>0, <6>1b, <3>s1e, idx \in 1..Len(sqq \o s1.held), (sqq \o s1.held)[idx].t = "alloc"
            <6>hH. HIDE DEF H
            <6>3a. idx > Len(sqq) =>
                     \A k \in Elems(H) \cap Evictable(pp) :
                        /\ s1.vPin[k] = {}
                        /\ (k \in Elems(s1.vOrd)
                            \/ \E j2 \in 1..Len(cqq2) :
                                  /\ cqq2[j2].t = "committed"
                                  /\ cqq2[j2].q.k = k
                                  /\ s1.st[cqq2[j2].q.r] \in {"wait", "done"})
              <7> SUFFICES ASSUME idx > Len(sqq), NEW k \in Elems(H) \cap Evictable(pp)
                           PROVE  s1.vPin[k] = {}
                                  /\ (k \in Elems(s1.vOrd)
                                      \/ \E j2 \in 1..Len(cqq2) :
                                            /\ cqq2[j2].t = "committed"
                                            /\ cqq2[j2].q.k = k
                                            /\ s1.st[cqq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
              <7>1. ss.vPin[k] = {}
                    /\ (k \in Elems(ss.vOrd) \/ \E j2 \in 1..Len(cqq) : cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                BY ONLY <6>2, idx > Len(sqq), k \in Elems(H) \cap Evictable(pp)
              <7>2. CASE k \in Elems(ss.vOrd) BY ONLY <3>s1c, <7>1, <7>2
              <7>3. CASE k \notin Elems(ss.vOrd)
                <8>1. PICK j2 \in 1..Len(cqq) : cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"}
                  BY ONLY <7>1, <7>3
                <8>2. j2 >= 2 /\ j2 - 1 \in 1..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <1>2, <8>1
                <8> QED BY ONLY <3>s1a, <3>s1c, <7>1, <8>1, <8>2
              <7> QED BY ONLY <7>2, <7>3
            <6>3b. idx > Len(sqq) =>
                     \A j \in 1..Len(cqq2), k \in pp.cached :
                        AnsDropsKey(cqq2[j], k) =>
                           \E j2 \in (j + 1)..Len(cqq2) :
                              /\ cqq2[j2].t = "committed"
                              /\ cqq2[j2].q.k = k
                              /\ (k \in Evictable(pp) => s1.st[cqq2[j2].q.r] \in {"wait", "done"})
              <7> SUFFICES ASSUME idx > Len(sqq), NEW j \in 1..Len(cqq2), NEW k \in pp.cached, AnsDropsKey(cqq2[j], k)
                           PROVE  \E j2 \in (j + 1)..Len(cqq2) :
                                     /\ cqq2[j2].t = "committed"
                                     /\ cqq2[j2].q.k = k
                                     /\ (k \in Evictable(pp) => s1.st[cqq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
              <7>1. j + 1 \in 1..Len(cqq) /\ cqq[j + 1] = cqq2[j] BY ONLY <1>a, j \in 1..Len(cqq2)
              <7>2. PICK j2 \in (j + 2)..Len(cqq) :
                      /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
                      /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"})
                BY ONLY <6>2, <7>1, idx > Len(sqq), k \in pp.cached, AnsDropsKey(cqq2[j], k)
              <7>3. j2 - 1 \in (j + 1)..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <7>2
              <7> QED BY ONLY <3>s1a, <7>2, <7>3
            <6>3c. /\ SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ (\A j \in 1..(idx - 1) : (sqq \o s1.held)[j].t = "pin" => \A m \in 0..((sqq \o s1.held)[j].n - 1) : KeyAt((sqq \o s1.held)[j].r, m) \notin Elems(H))
              <7>0. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                    /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
                BY ONLY <6>2, Zenon
              <7> QED BY ONLY <7>0, <3>s1e
            <6>3ab. idx > Len(sqq) =>
                      /\ \A k \in Elems(H) \cap Evictable(pp) :
                            /\ s1.vPin[k] = {}
                            /\ (k \in Elems(s1.vOrd)
                                \/ \E j2 \in 1..Len(cqq2) :
                                      /\ cqq2[j2].t = "committed"
                                      /\ cqq2[j2].q.k = k
                                      /\ s1.st[cqq2[j2].q.r] \in {"wait", "done"})
                      /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                            AnsDropsKey(cqq2[j], k) =>
                               \E j2 \in (j + 1)..Len(cqq2) :
                                  /\ cqq2[j2].t = "committed"
                                  /\ cqq2[j2].q.k = k
                                  /\ (k \in Evictable(pp) => s1.st[cqq2[j2].q.r] \in {"wait", "done"})
              BY ONLY <6>3a, <6>3b, Zenon
            <6>3d. H = LastVictims(pp.inst, SubSeq(sqq \o s1.held, 1, idx - 1)) BY ONLY <3>s1e DEF H
            <6> QED BY ONLY <6>3ab, <6>3c, <6>3d, Zenon
          <5> QED BY ONLY <5>1a, <5>1b, <5>2, Zenon DEF StaleMidAt
        <4> QED BY ONLY <4>2a, <4>2b, <4>3, <4>4, Zenon DEF SchedMidInvAt
      <3>4. SchedMidInvAt(pr[1], pp, pr[2], sqq, cqq2, h2)
            /\ pr[2].batch = xx.batch /\ pr[2].finished = xx.finished
            /\ pr[2].done = xx.done /\ pr[2].launched = xx.launched
        <4>1. LET rpr == Preempt(s1, xx, r0)
              IN  /\ SchedMidInvAt(rpr[1], pp, rpr[2], sqq, cqq2, h2)
                  /\ rpr[2].batch = xx.batch /\ rpr[2].finished = xx.finished
                  /\ rpr[2].done = xx.done /\ rpr[2].launched = xx.launched
          BY ONLY <2>1, <3>3, PreemptPres
        <4> QED BY ONLY <4>1, Zenon DEF pr
      <3>r. res[1] = pr[1] /\ res[2] = pr[2] /\ res[3] = h2 BY ONLY <3>1
      <3> QED BY ONLY <3>r, <3>4, Zenon DEF res
    <2> QED BY ONLY <2>3, <2>4, <2>5

  \* Case 3: `pinned`.
  <1>3. CASE c.t = "pinned"
    <2> DEFINE r0 == q.r
               lost == {KeyAt(r0, i) : i \in c.m..(q.n - 1)}
               s1 == [s0 EXCEPT !.vC = @ \ lost]
               hh1 == IF c.m < q.n THEN [hh EXCEPT !.shortPins = @ + 1] ELSE hh
    <2>1. q \in PinReqs /\ r0 \in Req /\ c.m \in Nat /\ OkStore(c) = 0
      <3>1. c \in [t : {"pinned"}, q : PinReqs, m : Nat] BY ONLY <1>a, <1>3, AllAnsTag
      <3>2. q \in PinReqs /\ c.m \in Nat /\ OkStore(c) = 0 BY ONLY <3>1, <1>3 DEF OkStore
      <3> QED BY ONLY <3>2 DEF PinReqs
    <2>1r. res = ApplyPinned(s0, xx, hh, c)
      <3>0. HIDE DEF lost, s1, hh1
      <3> QED BY ONLY <1>3 DEF res, ApplyAnswer, s0, q
    <2>s1a. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
            /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
      BY ONLY <1>0, <1>s0a DEF s1, SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
            /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
      BY ONLY <1>0, <1>s0b DEF s1, SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s1c. s1.vC = ss.vC \ lost /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd
            /\ s1.vInst = ss.vInst /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH
            /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
      BY ONLY <1>0, <1>s0c DEF s1, SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
            /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
      BY ONLY <1>0, <1>s0d DEF s1, SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
            /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
      BY ONLY <1>0, <1>s0e DEF s1, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>h1. hh1.ready = hh.ready /\ hh1.formed = hh.formed /\ hh1.answered = hh.answered
           /\ hh1.defect = hh.defect /\ hh1.loop = hh.loop /\ hh1.storeLoop = hh.storeLoop
           /\ hh1.spin = hh.spin /\ hh1.fault = hh.fault /\ HistFlagShape(hh1)
      BY ONLY <1>0 DEF hh1, SchedTypeInvAt, HistFlagType, HistFlagShape
    <2>h2. hh1.env = hh.env /\ hh1.fullAt = hh.fullAt /\ hh1.staleFulls = hh.staleFulls
           /\ hh1.storeAt = hh.storeAt
           /\ hh1.shortPins = (IF c.m < q.n THEN hh.shortPins + 1 ELSE hh.shortPins)
           /\ hh1.lists = hh.lists /\ hh1.duplicates = hh.duplicates /\ hh1.fulls = hh.fulls /\ HistStatShape(hh1)
      BY ONLY <1>0 DEF hh1, SchedTypeInvAt, HistStatType, HistStatShape
    <2>ord. Elems(ss.vOrd) \subseteq s1.vC
      <3>0. /\ Elems(ss.vOrd) \subseteq ss.vC
            /\ \A a \in Elems(cqq) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) : KeyAt(a.q.r, j) \notin Elems(ss.vOrd)
        BY ONLY <1>0, Zenon DEF StaleMidAt
      <3>1. \A k \in lost : k \notin Elems(ss.vOrd)
        BY ONLY <3>0, <1>a, <1>3, <2>1 DEF lost
      <3> QED BY ONLY <3>0, <3>1, <2>s1c
    <2>2. CASE Forgotten(s1, r0)
      <3>1. ss.st[r0] \in {"wait", "done"} BY ONLY <2>2, <2>s1a DEF Forgotten
      <3>2. HasReq(q, r0) BY ONLY <2>1 DEF HasReq, PinReqs
      <3>3a. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3>3. ReqIdleInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <3>3a, <2>1, <3>1
      <3> QED BY ONLY <1>a, <1>3, <3>2, <3>3 DEF ReqIdleInv
    <2>3. CASE ~Forgotten(s1, r0)
      <3> DEFINE s2 == [s1 EXCEPT !.know[r0] = @ \cup Positions(0, c.m),
                                  !.hit[r0] = c.m,
                                  !.pend[r0] = @ - 1,
                                  !.vPin = [k \in Keys |-> IF k \in lost THEN @[k] \ {r0} ELSE @[k]]]
                 x2 == [xx EXCEPT !.table[r0] = @ \cup Positions(0, c.m)]
      <3>h_s1. HIDE DEF s0, s1, hh1, lost, res
      <3>s2a. s2.st = ss.st /\ s2.comp = ss.comp /\ s2.asked = ss.asked /\ s2.exp = ss.exp
              /\ s2.hit = [ss.hit EXCEPT ![r0] = c.m] /\ s2.shr = ss.shr
              /\ s2.know = [ss.know EXCEPT ![r0] = ss.know[r0] \cup Positions(0, c.m)] /\ SchedPosShape(s2)
        BY ONLY <1>0, <2>s1a DEF s2, SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2b. s2.infl = ss.infl /\ s2.short = ss.short
              /\ s2.pend = [ss.pend EXCEPT ![r0] = ss.pend[r0] - 1]
              /\ s2.adm = ss.adm /\ s2.det = ss.det /\ SchedRunShape(s2)
        BY ONLY <1>0, <2>s1b DEF s2, SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s2c. s2.vC = ss.vC \ lost
              /\ s2.vPin = [k \in Keys |-> IF k \in lost THEN ss.vPin[k] \ {r0} ELSE ss.vPin[k]]
              /\ s2.vOrd = ss.vOrd /\ s2.vInst = ss.vInst /\ s2.vLive = ss.vLive
              /\ s2.vH = ss.vH /\ s2.refused = ss.refused /\ s2.stores = ss.stores /\ SchedCacheShape(s2)
        BY ONLY <1>0, <2>s1c DEF s2, SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s2d. s2.wA = ss.wA /\ s2.wE = ss.wE /\ s2.wH = ss.wH
              /\ s2.avail = ss.avail /\ s2.seen = ss.seen /\ s2.stale = ss.stale /\ SchedCapShape(s2)
        BY ONLY <1>0, <2>s1d DEF s2, SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s2e. s2.held = ss.held /\ s2.out = s0.out /\ s2.preempts = ss.preempts
              /\ s2.sched = ss.sched /\ s2.idle = ss.idle /\ SchedCtrlShape(s2)
        BY ONLY <1>0, <2>s1e DEF s2, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>x. x2.launched = xx.launched /\ x2.done = xx.done /\ x2.batch = xx.batch /\ x2.finished = xx.finished
            /\ x2.table = [xx.table EXCEPT ![r0] = xx.table[r0] \cup Positions(0, c.m)]
            /\ x2.stamping = xx.stamping /\ ExecShape(x2)
        BY ONLY <1>0 DEF x2, SchedTypeInvAt, ExecType, ExecShape
      <3>1. res = <<s2, x2, hh1>> /\ ss.st[r0] = "adm"
            /\ q.n = ss.exp[r0] /\ c.m <= q.n /\ q.n <= Prompt[r0] - 1
            /\ Positions(0, c.m) \subseteq Pos /\ ss.pend[r0] >= 1
        <4>1. ss.st[r0] \in {"adm", "run", "drop"}
          BY ONLY <1>0, <2>1, <2>3, <2>s1a DEF Forgotten, SchedTypeInvAt, SchedPosType
        <4>2. ss.st[r0] = "adm"
          <5>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ss.st[r0] \notin {"run", "drop"}
            <6> SUFFICES ASSUME ss.st[r0] \in {"run", "drop"} PROVE FALSE OBVIOUS
            <6>1. ~\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0
              BY ONLY <5>0, <2>1, ss.st[r0] \in {"run", "drop"}, Zenon DEF ReqRunInv
            <6> QED BY ONLY <6>1, <1>a, <1>3
          <5> QED BY ONLY <4>1, <5>1
        <4>3a. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>3. ReqAdmInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <4>3a, <2>1, <4>2
        <4>4. q.n = ss.exp[r0] /\ c.m <= q.n /\ q.n <= Prompt[r0] - 1
          <5>1. ss.exp[r0] <= Prompt[r0] - 1
                /\ (\A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r0 =>
                      cqq[i].q.n = ss.exp[r0] /\ cqq[i].m <= cqq[i].q.n)
            BY ONLY <4>3, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <5>1, <1>a, <1>3
        <4>5. Positions(0, c.m) \subseteq Pos
          <5>1. 0 \in Nat /\ c.m \in Nat /\ 0 + c.m <= MaxT BY ONLY <2>1, <4>4, ReqProp, MaxTProp DEF PinReqs
          <5> QED BY ONLY <5>1, PositionsProp
        <4>6. ss.pend[r0] >= 1
          <5>0. ss.pend[r0] = CountAllocPinReq(pipe, r0) + CountAllocPinAns(cqq, r0)
            BY ONLY <4>3, Zenon DEF ReqAdmInv
          <5>1. CountAllocPinAns(cqq, r0) = 1 + CountAllocPinAns(cqq2, r0) BY ONLY <1>d, <1>3, <2>1
          <5>2. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
          <5>3. CountAllocPinReq(pipe, r0) \in Nat /\ CountAllocPinAns(cqq2, r0) \in Nat
            BY ONLY <1>a, <5>2, CountAllocPinReqNat, CountAllocPinAnsNat
          <5> QED BY ONLY <5>0, <5>1, <5>3
        <4>7. ApplyPinned(s0, xx, hh, c) = <<s2, x2, hh1>>
          BY ONLY <2>3 DEF ApplyPinned, s1, s2, x2, hh1, lost, r0, q
        <4> QED BY ONLY <2>1r, <4>2, <4>4, <4>5, <4>6, <4>7, Zenon
      <3>h0. HIDE DEF s2, x2
      <3>2a. SchedTypeInvAt(s2, pp, x2, sqq, cqq2, hh1)
        <4>0. c.m \in 0..MaxT
          <5>1. c.m <= Prompt[r0] - 1 BY ONLY <2>1, <3>1, ReqProp DEF PinReqs
          <5> QED BY ONLY <2>1, <5>1, ReqProp, MaxTProp
        <4>1. SchedPosType(s2) BY ONLY <1>0, <2>1, <3>1, <3>s2a, <4>0 DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(s2) BY ONLY <1>0, <2>1, <3>1, <3>s2b DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(s2) BY ONLY <1>0, <3>s2c DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(s2) BY ONLY <1>0, <3>s2d DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(s2) BY ONLY <1>0, <1>b, <3>s2e DEF SchedTypeInvAt, SchedCtrlType
        <4>6. ExecType(x2) BY ONLY <1>0, <2>1, <3>1, <3>x DEF SchedTypeInvAt, ExecType
        <4>7. HistFlagType(hh1) BY ONLY <1>0, <2>h1 DEF SchedTypeInvAt, HistFlagType
        <4>8. HistStatType(hh1) BY ONLY <1>0, <2>h2 DEF SchedTypeInvAt, HistStatType
        <4>9. QueueType(s2, pp, x2, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <3>s2e, <3>x DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7, <4>8, <4>9 DEF SchedTypeInvAt
      <3>2b. StampInvAt(s2, pp, x2, sqq) /\ ObsMidAt(s2, hh1)
             /\ OutInvAt(s2, pp, sqq, cqq2) /\ StoreInvAt(s2, pp, sqq, cqq2, hh1)
        <4>1. StampInvAt(s2, pp, x2, sqq) BY ONLY <1>0, <1>b, <3>s2e, <3>x DEF StampInvAt
        <4>2. ObsMidAt(s2, hh1)
          <5>1. hh1.fulls = hh.fulls BY ONLY <2>h2, Zenon
          <5> QED BY ONLY <1>0, <3>s2d, <3>s2e, <2>h1, <5>1, Zenon DEF ObsMidAt
        <4>3. OutInvAt(s2, pp, sqq, cqq2) BY ONLY <1>b, <3>s2e, Zenon DEF OutInvAt
        <4>4. StoreInvAt(s2, pp, sqq, cqq2, hh1)
          <5>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
          <5>2. StoreInvAt(ss, pp, sqq, cqq, hh) /\ cqq \in Seq(AllAns)
                /\ s2.stores = ss.stores /\ s2.refused = ss.refused
                /\ s2.held = ss.held /\ hh1.storeAt = hh.storeAt
            BY ONLY <1>0, <1>a, <3>s2c, <3>s2e, <2>h2, Zenon
          <5>3. c.t # "stored" BY ONLY <1>3
          <5> QED BY ONLY <5>1, <5>2, <5>3, cqq # <<>>, StoreInvTailNoOp, Zenon
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>3. OwnerInvAt(s2, pp, x2, sqq, cqq2)
        <4>0. s2.held = ss.held /\ x2.stamping = xx.stamping /\ x2.table = s2.know
          <5>0. xx.table = ss.know BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ss.know \in [Req -> SUBSET Pos] /\ xx.table \in [Req -> SUBSET Pos]
            BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, ExecType
          <5> QED BY ONLY <5>0, <5>1, <2>1, <3>s2a, <3>s2e, <3>x
        <4>pt. /\ s2.hit[r0] = c.m /\ s2.know[r0] = ss.know[r0] \cup Positions(0, c.m)
               /\ s2.pend[r0] = ss.pend[r0] - 1
               /\ (\A r \in Req : r # r0 =>
                     s2.hit[r] = ss.hit[r] /\ s2.know[r] = ss.know[r]
                     /\ s2.pend[r] = ss.pend[r] /\ ~HasReq(q, r))
          BY ONLY <1>0, <2>1, <3>s2a, <3>s2b DEF SchedTypeInvAt, SchedPosType, SchedRunType, HasReq, PinReqs
        <4>end. \A r \in Req : r # r0 => End(s2, r) = End(ss, r)
          <5> SUFFICES ASSUME NEW r \in Req, r # r0 PROVE End(s2, r) = End(ss, r) OBVIOUS
          <5>1. s2.know[r] = ss.know[r] BY ONLY <4>pt, r \in Req, r # r0
          <5> QED BY ONLY <5>1, Zenon DEF End
        <4>3. ReqAdmInv(s2, pp, x2, sqq \o s2.held, cqq2, r0)
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ReqAdmInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <5>0, <2>1, <3>1
          <5>1a. /\ ~ss.det[r0] /\ ss.comp[r0] = 0 /\ ss.shr[r0] = 0 /\ ~ss.infl[r0]
                 /\ ss.exp[r0] <= Prompt[r0] - 1 /\ ss.hit[r0] <= ss.exp[r0]
                 /\ ss.asked[r0] >= ss.exp[r0] + 1 /\ ss.asked[r0] <= Total[r0]
                 /\ ss.pend[r0] = CountAllocPinReq(pipe, r0) + CountAllocPinAns(cqq, r0)
                 /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer :
                       qq.t \in {"detach", "commit"} /\ qq.r = r0
                 /\ ~\E a \in Elems(cqq) : a.q.t \in {"detach", "commit"} /\ a.q.r = r0
                 /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0 => pipe[i].n = ss.exp[r0])
                 /\ (\A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r0 =>
                       cqq[i].q.n = ss.exp[r0] /\ cqq[i].m <= cqq[i].q.n)
                 /\ ~\E i, j \in 1..Len(cqq) : i # j /\ cqq[i].t = "pinned" /\ cqq[j].t = "pinned"
                                                /\ cqq[i].q.r = r0 /\ cqq[j].q.r = r0
                 /\ ~(\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0)
                    \/ ~(\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0)
                 /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0) =>
                       /\ ~\E a \in Elems(cqq) : a.t \in {"allocated", "full"} /\ a.q.r = r0
                       /\ \A i, j \in 1..Len(pipe) :
                             pipe[i].t = "pin" /\ pipe[i].r = r0 /\ pipe[j].t = "alloc" /\ pipe[j].r = r0 => i < j)
                 /\ (\A i, j \in 1..Len(cqq) :
                       cqq[i].t = "pinned" /\ cqq[i].q.r = r0 /\ cqq[j].t \in {"allocated", "full"} /\ cqq[j].q.r = r0 => i < j)
            BY ONLY <5>1, Zenon DEF ReqAdmInv
          <5>1b. /\ ss.know[r0] \subseteq 0..(ss.asked[r0] - 1)
                 /\ AllocPipePos(pipe, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ PinPipePos(pipe, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ AllocAnsPos(cqq, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ PinAnsFullPos(cqq, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ FullAnsPos(cqq, r0) \subseteq 0..(ss.asked[r0] - 1)
                 /\ ss.know[r0] \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                      \cup AllocAnsPos(cqq, r0) \cup PinAnsFullPos(cqq, r0)) = {}
                 /\ AllocAnsPos(cqq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                               \cup PinAnsFullPos(cqq, r0)) = {}
                 /\ PinAnsFullPos(cqq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)) = {}
                 /\ (\A i, j \in 1..Len(cqq) :
                       i # j /\ cqq[i].t = "allocated" /\ cqq[j].t = "allocated"
                       /\ cqq[i].q.r = r0 /\ cqq[j].q.r = r0 =>
                          Positions(cqq[i].q.at, cqq[i].q.n) \cap Positions(cqq[j].q.at, cqq[j].q.n) = {})
                 /\ (\A i \in 0..(ss.hit[r0] - 1) : i \in ss.know[r0])
                 /\ (((\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0)
                      \/ (\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0)) => ss.hit[r0] = 0)
                 /\ ((~\E a \in Elems(cqq) : a.t = "full" /\ a.q.r = r0) =>
                       \A i \in ss.exp[r0]..(ss.asked[r0] - 1) :
                          i \in ss.know[r0] \cup AllocPipePos(pipe, r0) \cup AllocAnsPos(cqq, r0))
                 /\ (\A i \in ss.hit[r0]..(ss.exp[r0] - 1) : i \notin ss.know[r0])
                 /\ (ss.hit[r0]..(ss.exp[r0] - 1)) \cap (AllocPipePos(pipe, r0) \cup AllocAnsPos(cqq, r0)) = {}
                 /\ (\A i \in Pos :
                       CASE i \in ss.know[r0] ->
                              IF i < ss.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                         [] i \in AllocAnsPos(cqq, r0) -> pp.pos[r0][i] = Priv
                         [] i \in PinAnsPos(cqq, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                         [] OTHER -> pp.pos[r0][i] = None)
            BY ONLY <5>1, Zenon DEF ReqAdmInv
          <5>2. PinAnsPos(cqq2, r0) = {} /\ PinAnsFullPos(cqq2, r0) = {}
                /\ PinAnsPos(cqq, r0) = Positions(0, c.m) /\ PinAnsFullPos(cqq, r0) = Positions(0, q.n)
                /\ AllocAnsPos(cqq2, r0) = AllocAnsPos(cqq, r0) /\ FullAnsPos(cqq2, r0) = FullAnsPos(cqq, r0)
            <6>1. ~\E i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0
              BY ONLY <1>a, <1>3, <5>1a
            <6>2. (\A x1 : x1 \in PinAnsPos(cqq2, r0) <=> FALSE)
                  /\ (\A x1 : x1 \in PinAnsFullPos(cqq2, r0) <=> FALSE)
              BY ONLY <6>1 DEF PinAnsPos, PinAnsFullPos
            <6>3. \A x1 : x1 \in PinAnsPos(cqq, r0) <=> x1 \in Positions(0, c.m)
              <7> SUFFICES ASSUME NEW x1 PROVE x1 \in PinAnsPos(cqq, r0) <=> x1 \in Positions(0, c.m) OBVIOUS
              <7>1. x1 \in PinAnsPos(cqq, r0) => x1 \in Positions(0, c.m)
                <8> SUFFICES ASSUME x1 \in PinAnsPos(cqq, r0) PROVE x1 \in Positions(0, c.m) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r0 /\ x1 \in Positions(0, cqq[i].m)
                  BY ONLY x1 \in PinAnsPos(cqq, r0) DEF PinAnsPos
                <8>2. i = 1 BY ONLY <1>a, <6>1, <8>1
                <8> QED BY ONLY <1>a, <8>1, <8>2
              <7>2. x1 \in Positions(0, c.m) => x1 \in PinAnsPos(cqq, r0)
                BY ONLY <1>a, <1>3 DEF PinAnsPos
              <7> QED BY ONLY <7>1, <7>2
            <6>4. \A x1 : x1 \in PinAnsFullPos(cqq, r0) <=> x1 \in Positions(0, q.n)
              <7> SUFFICES ASSUME NEW x1 PROVE x1 \in PinAnsFullPos(cqq, r0) <=> x1 \in Positions(0, q.n) OBVIOUS
              <7>1. x1 \in PinAnsFullPos(cqq, r0) => x1 \in Positions(0, q.n)
                <8> SUFFICES ASSUME x1 \in PinAnsFullPos(cqq, r0) PROVE x1 \in Positions(0, q.n) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r0 /\ x1 \in Positions(0, cqq[i].q.n)
                  BY ONLY x1 \in PinAnsFullPos(cqq, r0) DEF PinAnsFullPos
                <8>2. i = 1 BY ONLY <1>a, <6>1, <8>1
                <8> QED BY ONLY <1>a, <8>1, <8>2
              <7>2. x1 \in Positions(0, q.n) => x1 \in PinAnsFullPos(cqq, r0)
                BY ONLY <1>a, <1>3 DEF PinAnsFullPos
              <7> QED BY ONLY <7>1, <7>2
            <6>5. \A x1 : x1 \in AllocAnsPos(cqq2, r0) <=> x1 \in AllocAnsPos(cqq, r0)
              <7> SUFFICES ASSUME NEW x1 PROVE x1 \in AllocAnsPos(cqq2, r0) <=> x1 \in AllocAnsPos(cqq, r0) OBVIOUS
              <7>1. x1 \in AllocAnsPos(cqq2, r0) => x1 \in AllocAnsPos(cqq, r0)
                <8> SUFFICES ASSUME x1 \in AllocAnsPos(cqq2, r0) PROVE x1 \in AllocAnsPos(cqq, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "allocated" /\ cqq2[i].q.r = r0 /\ x1 \in Positions(cqq2[i].q.at, cqq2[i].q.n)
                  BY ONLY x1 \in AllocAnsPos(cqq2, r0) DEF AllocAnsPos
                <8>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cqq2[i] BY ONLY <1>a, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF AllocAnsPos
              <7>2. x1 \in AllocAnsPos(cqq, r0) => x1 \in AllocAnsPos(cqq2, r0)
                <8> SUFFICES ASSUME x1 \in AllocAnsPos(cqq, r0) PROVE x1 \in AllocAnsPos(cqq2, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i].t = "allocated" /\ cqq[i].q.r = r0 /\ x1 \in Positions(cqq[i].q.at, cqq[i].q.n)
                  BY ONLY x1 \in AllocAnsPos(cqq, r0) DEF AllocAnsPos
                <8>2. i # 1 /\ i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = cqq[i] BY ONLY <1>a, <1>3, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF AllocAnsPos
              <7> QED BY ONLY <7>1, <7>2
            <6>6. \A x1 : x1 \in FullAnsPos(cqq2, r0) <=> x1 \in FullAnsPos(cqq, r0)
              <7> SUFFICES ASSUME NEW x1 PROVE x1 \in FullAnsPos(cqq2, r0) <=> x1 \in FullAnsPos(cqq, r0) OBVIOUS
              <7>1. x1 \in FullAnsPos(cqq2, r0) => x1 \in FullAnsPos(cqq, r0)
                <8> SUFFICES ASSUME x1 \in FullAnsPos(cqq2, r0) PROVE x1 \in FullAnsPos(cqq, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq2) : cqq2[i].t = "full" /\ cqq2[i].q.r = r0 /\ x1 \in Positions(cqq2[i].q.at, cqq2[i].q.n)
                  BY ONLY x1 \in FullAnsPos(cqq2, r0) DEF FullAnsPos
                <8>2. i + 1 \in 1..Len(cqq) /\ cqq[i + 1] = cqq2[i] BY ONLY <1>a, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF FullAnsPos
              <7>2. x1 \in FullAnsPos(cqq, r0) => x1 \in FullAnsPos(cqq2, r0)
                <8> SUFFICES ASSUME x1 \in FullAnsPos(cqq, r0) PROVE x1 \in FullAnsPos(cqq2, r0) OBVIOUS
                <8>1. PICK i \in 1..Len(cqq) : cqq[i].t = "full" /\ cqq[i].q.r = r0 /\ x1 \in Positions(cqq[i].q.at, cqq[i].q.n)
                  BY ONLY x1 \in FullAnsPos(cqq, r0) DEF FullAnsPos
                <8>2. i # 1 /\ i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = cqq[i] BY ONLY <1>a, <1>3, <8>1
                <8> QED BY ONLY <8>1, <8>2 DEF FullAnsPos
              <7> QED BY ONLY <7>1, <7>2
            <6> QED BY ONLY <6>2, <6>3, <6>4, <6>5, <6>6, Zenon
          <5>3. s2.pend[r0] = CountAllocPinReq(pipe, r0) + CountAllocPinAns(cqq2, r0)
            <6>1. CountAllocPinAns(cqq, r0) = 1 + CountAllocPinAns(cqq2, r0) BY ONLY <1>d, <1>3, <2>1
            <6>2. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>3. CountAllocPinReq(pipe, r0) \in Nat /\ CountAllocPinAns(cqq2, r0) \in Nat
              BY ONLY <1>a, <6>2, CountAllocPinReqNat, CountAllocPinAnsNat
            <6> QED BY ONLY <4>pt, <5>1a, <6>1, <6>3
          <5>4. Positions(0, c.m) \subseteq Positions(0, q.n) /\ Positions(0, q.n) \cap ss.know[r0] = {}
                /\ Positions(0, c.m) = 0..(c.m - 1) /\ ss.hit[r0] = 0
            BY ONLY <1>a, <1>3, <2>1, <3>1, <5>1b, <5>2 DEF PinReqs, Positions
          <5>5. \A i \in c.m..(ss.exp[r0] - 1) : i \notin s2.know[r0]
            BY ONLY <2>1, <3>1, <4>pt, <5>1b, <5>4 DEF Positions
          <5>6. /\ ~s2.det[r0] /\ s2.comp[r0] = 0 /\ s2.shr[r0] = 0 /\ ~s2.infl[r0]
                /\ s2.exp[r0] <= Prompt[r0] - 1 /\ s2.hit[r0] <= s2.exp[r0]
                /\ s2.asked[r0] >= s2.exp[r0] + 1 /\ s2.asked[r0] <= Total[r0]
                /\ s2.pend[r0] = CountAllocPinReq(sqq \o s2.held, r0) + CountAllocPinAns(cqq2, r0)
                /\ ~\E qq \in Elems(x2.stamping) \cup Elems(sqq \o s2.held) \cup pp.defer :
                      qq.t \in {"detach", "commit"} /\ qq.r = r0
                /\ ~\E a \in Elems(cqq2) : a.q.t \in {"detach", "commit"} /\ a.q.r = r0
                /\ (\A i \in 1..Len(sqq \o s2.held) : (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0 => (sqq \o s2.held)[i].n = s2.exp[r0])
                /\ (\A i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 =>
                      cqq2[i].q.n = s2.exp[r0] /\ cqq2[i].m <= cqq2[i].q.n)
                /\ ~\E i, j \in 1..Len(cqq2) : i # j /\ cqq2[i].t = "pinned" /\ cqq2[j].t = "pinned"
                                                /\ cqq2[i].q.r = r0 /\ cqq2[j].q.r = r0
                /\ ~(\E qq \in Elems(sqq \o s2.held) : qq.t = "pin" /\ qq.r = r0)
                   \/ ~(\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0)
                /\ ((\E i \in 1..Len(sqq \o s2.held) : (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0) =>
                      /\ ~\E a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r0
                      /\ \A i, j \in 1..Len(sqq \o s2.held) :
                            (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0 /\ (sqq \o s2.held)[j].t = "alloc" /\ (sqq \o s2.held)[j].r = r0 => i < j)
                /\ (\A i, j \in 1..Len(cqq2) :
                      cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 /\ cqq2[j].t \in {"allocated", "full"} /\ cqq2[j].q.r = r0 => i < j)
            <6>0. sqq \o s2.held = pipe BY ONLY <4>0 DEF pipe
            <6>1. ~\E i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0
              BY ONLY <1>a, <1>3, <5>1a
            <6>2. /\ ~s2.det[r0] /\ s2.comp[r0] = 0 /\ s2.shr[r0] = 0 /\ ~s2.infl[r0]
                  /\ s2.exp[r0] <= Prompt[r0] - 1 /\ s2.hit[r0] <= s2.exp[r0]
                  /\ s2.asked[r0] >= s2.exp[r0] + 1 /\ s2.asked[r0] <= Total[r0]
                  /\ s2.pend[r0] = CountAllocPinReq(sqq \o s2.held, r0) + CountAllocPinAns(cqq2, r0)
                  /\ ~\E qq \in Elems(x2.stamping) \cup Elems(sqq \o s2.held) \cup pp.defer :
                        qq.t \in {"detach", "commit"} /\ qq.r = r0
                  /\ ~\E a \in Elems(cqq2) : a.q.t \in {"detach", "commit"} /\ a.q.r = r0
              BY ONLY <1>a, <3>1, <3>s2a, <3>s2b, <4>0, <4>pt, <5>1a, <5>3, <6>0
            <6>3. /\ (\A i \in 1..Len(sqq \o s2.held) : (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0 => (sqq \o s2.held)[i].n = s2.exp[r0])
                  /\ (\A i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 =>
                        cqq2[i].q.n = s2.exp[r0] /\ cqq2[i].m <= cqq2[i].q.n)
                  /\ ~\E i, j \in 1..Len(cqq2) : i # j /\ cqq2[i].t = "pinned" /\ cqq2[j].t = "pinned"
                                                  /\ cqq2[i].q.r = r0 /\ cqq2[j].q.r = r0
                  /\ (~(\E qq \in Elems(sqq \o s2.held) : qq.t = "pin" /\ qq.r = r0)
                      \/ ~(\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0))
                  /\ ((\E i \in 1..Len(sqq \o s2.held) : (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0) =>
                        /\ ~\E a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r0
                        /\ \A i, j \in 1..Len(sqq \o s2.held) :
                              (sqq \o s2.held)[i].t = "pin" /\ (sqq \o s2.held)[i].r = r0 /\ (sqq \o s2.held)[j].t = "alloc" /\ (sqq \o s2.held)[j].r = r0 => i < j)
                  /\ (\A i, j \in 1..Len(cqq2) :
                        cqq2[i].t = "pinned" /\ cqq2[i].q.r = r0 /\ cqq2[j].t \in {"allocated", "full"} /\ cqq2[j].q.r = r0 => i < j)
              BY ONLY <1>a, <3>s2a, <5>1a, <6>0, <6>1 DEF Elems
            <6> QED BY ONLY <6>2, <6>3, Zenon
          <5>7. /\ s2.know[r0] \subseteq 0..(s2.asked[r0] - 1)
                /\ AllocPipePos(sqq \o s2.held, r0) \subseteq 0..(s2.asked[r0] - 1)
                /\ PinPipePos(sqq \o s2.held, r0) \subseteq 0..(s2.asked[r0] - 1)
                /\ AllocAnsPos(cqq2, r0) \subseteq 0..(s2.asked[r0] - 1)
                /\ PinAnsFullPos(cqq2, r0) \subseteq 0..(s2.asked[r0] - 1)
                /\ FullAnsPos(cqq2, r0) \subseteq 0..(s2.asked[r0] - 1)
                /\ s2.know[r0] \cap (AllocPipePos(sqq \o s2.held, r0) \cup PinPipePos(sqq \o s2.held, r0)
                                     \cup AllocAnsPos(cqq2, r0) \cup PinAnsFullPos(cqq2, r0)) = {}
                /\ AllocAnsPos(cqq2, r0) \cap (AllocPipePos(sqq \o s2.held, r0) \cup PinPipePos(sqq \o s2.held, r0)
                                               \cup PinAnsFullPos(cqq2, r0)) = {}
                /\ PinAnsFullPos(cqq2, r0) \cap (AllocPipePos(sqq \o s2.held, r0) \cup PinPipePos(sqq \o s2.held, r0)) = {}
                /\ (\A i, j \in 1..Len(cqq2) :
                      i # j /\ cqq2[i].t = "allocated" /\ cqq2[j].t = "allocated"
                      /\ cqq2[i].q.r = r0 /\ cqq2[j].q.r = r0 =>
                         Positions(cqq2[i].q.at, cqq2[i].q.n) \cap Positions(cqq2[j].q.at, cqq2[j].q.n) = {})
                /\ (\A i \in 0..(s2.hit[r0] - 1) : i \in s2.know[r0])
                /\ (((\E qq \in Elems(sqq \o s2.held) : qq.t = "pin" /\ qq.r = r0)
                     \/ (\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0)) => s2.hit[r0] = 0)
                /\ ((~\E a \in Elems(cqq2) : a.t = "full" /\ a.q.r = r0) =>
                      \A i \in s2.exp[r0]..(s2.asked[r0] - 1) :
                         i \in s2.know[r0] \cup AllocPipePos(sqq \o s2.held, r0) \cup AllocAnsPos(cqq2, r0))
                /\ (\A i \in s2.hit[r0]..(s2.exp[r0] - 1) : i \notin s2.know[r0])
                /\ (s2.hit[r0]..(s2.exp[r0] - 1)) \cap (AllocPipePos(sqq \o s2.held, r0) \cup AllocAnsPos(cqq2, r0)) = {}
                /\ (\A i \in Pos :
                      CASE i \in s2.know[r0] ->
                             IF i < s2.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                        [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                        [] i \in PinAnsPos(cqq2, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                        [] OTHER -> pp.pos[r0][i] = None)
            <6>1. (~\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0)
                  /\ (~\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r0)
              BY ONLY <1>a, <1>3, <5>1a DEF Elems
            <6>2. (~\E a \in Elems(cqq2) : a.t = "full" /\ a.q.r = r0) => (~\E a \in Elems(cqq) : a.t = "full" /\ a.q.r = r0)
              <7> SUFFICES ASSUME ~\E a \in Elems(cqq2) : a.t = "full" /\ a.q.r = r0,
                                  NEW a \in Elems(cqq), a.t = "full", a.q.r = r0 PROVE FALSE OBVIOUS
              <7>1. PICK i \in 1..Len(cqq) : cqq[i] = a BY ONLY a \in Elems(cqq) DEF Elems
              <7>2. i # 1 /\ i - 1 \in 1..Len(cqq2) /\ cqq2[i - 1] = a BY ONLY <1>a, <1>3, <7>1, a.t = "full"
              <7> QED BY ONLY <7>2, a.t = "full", a.q.r = r0, ~\E a0 \in Elems(cqq2) : a0.t = "full" /\ a0.q.r = r0 DEF Elems
            <6>3. \A i \in Pos :
                    CASE i \in s2.know[r0] ->
                           IF i < s2.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                      [] i \in PinAnsPos(cqq2, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                      [] OTHER -> pp.pos[r0][i] = None
              <7> SUFFICES ASSUME NEW i \in Pos PROVE
                    CASE i \in s2.know[r0] ->
                           IF i < s2.hit[r0] THEN pp.pos[r0][i] = KeyAt(r0, i) ELSE pp.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cqq2, r0) -> pp.pos[r0][i] = Priv
                      [] i \in PinAnsPos(cqq2, r0) -> i < Prompt[r0] /\ pp.pos[r0][i] = KeyAt(r0, i)
                      [] OTHER -> pp.pos[r0][i] = None OBVIOUS
              <7>1. \A j \in ss.know[r0] : ~(j < c.m)
                <8> SUFFICES ASSUME NEW j \in ss.know[r0], j < c.m PROVE FALSE OBVIOUS
                <8>1. ss.asked[r0] \in Nat /\ j \in 0..(ss.asked[r0] - 1)
                  BY ONLY <1>0, <2>1, <5>1b, MaxTProp DEF SchedTypeInvAt, SchedPosType
                <8>2. j \in 0..(c.m - 1) BY ONLY <2>1, <8>1, j < c.m
                <8> QED BY ONLY <5>4, <8>2, j \in ss.know[r0]
              <7> QED BY ONLY <2>1, <3>1, <4>pt, <5>1b, <5>2, <5>4, <7>1, i \in Pos DEF Positions
            <6> QED BY ONLY <1>a, <2>1, <3>1, <3>s2a, <4>0, <4>pt, <5>1b, <5>2, <5>4, <5>5, <6>1, <6>2, <6>3
          <5> QED BY ONLY <5>6, <5>7, Zenon DEF ReqAdmInv
        <4>4. \A r \in Req : s2.st[r] \in {"wait", "done"} => ReqIdleInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>1, <3>s2a, <3>s2b, <4>0, <4>pt, cqq # <<>>, ReqIdleTailSame
        <4>5. \A r \in Req : s2.st[r] = "adm" => ReqAdmInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. \A r \in Req : r # r0 /\ s2.st[r] = "adm" => ReqAdmInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
            BY ONLY <5>0, <1>a, <3>s2a, <3>s2b, <4>0, <4>pt, cqq # <<>>, ReqAdmTailSame
          <5> QED BY ONLY <4>3, <5>1
        <4>6. \A r \in Req : s2.st[r] \in {"run", "drop"} => ReqRunInv(s2, pp, x2, sqq \o s2.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>1, <3>s2a, <3>s2b, <4>0, <4>pt, <4>end, cqq # <<>>, ReqRunTailSame
        <4>7. \A r \in x2.batch :
                s2.st[r] \in {"run", "drop"} /\ s2.comp[r] >= 1
                /\ (s2.comp[r] - 1) \in s2.know[r] /\ (s2.comp[r] - 1) >= s2.shr[r]
          <5>0. \A r \in xx.batch : ss.st[r] \in {"run", "drop"} /\ ss.comp[r] >= 1
                                    /\ (ss.comp[r] - 1) \in ss.know[r] /\ (ss.comp[r] - 1) >= ss.shr[r]
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. xx.batch \subseteq Req BY ONLY <1>0 DEF SchedTypeInvAt, ExecType
          <5> QED BY ONLY <5>0, <5>1, <2>1, <3>1, <3>s2a, <3>x, <4>pt
        <4>pv. \A r \in Req : PipeAllocValid(pp, sqq \o s2.held, r) /\ CommitUnique(pp, x2, sqq \o s2.held, r)
          <5>0. \A r \in Req : PipeAllocValid(pp, pipe, r) /\ CommitUnique(pp, xx, pipe, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <4>0 DEF CommitUnique, pipe
        <4>inf. \A r \in Req : s2.infl[r] <=> r \in x2.batch
          <5>0. \A r \in Req : ss.infl[r] <=> r \in xx.batch BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <3>s2b, <3>x, Zenon
        <4>fin. /\ (x2.finished => x2.batch # {} /\ x2.done = x2.launched)
                /\ (~x2.finished /\ x2.batch # {} => x2.done < x2.launched)
          BY ONLY <1>0, <3>x, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <4>pv, <4>inf, <4>fin, <4>4, <4>5, <4>6, <4>7, Zenon DEF OwnerInvAt
      <3>4. StaleMidAt(s2, pp, sqq, cqq2, hh1)
        <4>1. \A k \in Keys : s2.vPin[k] \subseteq ss.vPin[k]
          BY ONLY <3>s2c
        <4>2. \A qq \in Elems(pipe) : qq.t = "pin" => qq.r # r0
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. ~(\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r0)
                \/ ~(\E a \in Elems(cqq) : a.t = "pinned" /\ a.q.r = r0)
            BY ONLY <5>0, <2>1, <3>1, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <5>1, <1>a, <1>3
        <4>3. \A a \in Elems(cqq2) : a.t = "pinned" => a.q.r # r0
          <5> SUFFICES ASSUME NEW a \in Elems(cqq2), a.t = "pinned", a.q.r = r0 PROVE FALSE OBVIOUS
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>0b. ~\E i, j \in 1..Len(cqq) : i # j /\ cqq[i].t = "pinned" /\ cqq[j].t = "pinned"
                                            /\ cqq[i].q.r = r0 /\ cqq[j].q.r = r0
            BY ONLY <5>0, <2>1, <3>1, Zenon DEF ReqAdmInv
          <5>1. PICK j \in 1..Len(cqq2) : cqq2[j] = a BY ONLY a \in Elems(cqq2) DEF Elems
          <5>2. j + 1 \in 2..Len(cqq) /\ cqq[j + 1] = a /\ 1 \in 1..Len(cqq) /\ cqq[1] = c BY ONLY <1>a, <5>1
          <5> QED BY ONLY <5>0b, <1>3, <5>2, a.t = "pinned", a.q.r = r0
        <4>4. ss.exp[r0] \notin Positions(0, c.m)
          BY ONLY <2>1, <3>1 DEF Positions
        <4>5. Elems(s2.vOrd) \subseteq s2.vC
          BY ONLY <2>ord, <2>s1c, <3>s2c
        <4>6a. /\ LastDoneVictims(s2.vLive, cqq2) = pp.inst
               /\ LastVictims(pp.inst, sqq \o s2.held) = s2.vInst
               /\ (\A qq \in Elems(sqq \o s2.held) : qq.t = "victims" => DistinctSeq(qq.keys))
               /\ (\A i \in 2..Len(s2.held) : s2.held[i].t # "victims")
               /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
               /\ (\A k \in Elems(s2.vOrd) : \A r \in s2.vPin[k] : r \in pp.pins[k])
               /\ (\A qq \in Elems(sqq \o s2.held) :
                     qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                        qq.r \in s2.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s2.vOrd))
               /\ (\A a \in Elems(cqq2) :
                     a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                        a.q.r \in s2.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s2.vOrd))
          <5>0. /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
                /\ LastVictims(pp.inst, pipe) = ss.vInst
                /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
                /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k])
                /\ (\A qq \in Elems(pipe) :
                      qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                         qq.r \in ss.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(ss.vOrd))
                /\ (\A a \in Elems(cqq) :
                      a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                         a.q.r \in ss.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(ss.vOrd))
            BY ONLY <1>0, Zenon DEF StaleMidAt
          <5>1. Elems(ss.vOrd) \subseteq Keys BY ONLY <1>0, ElemsSubset DEF SchedTypeInvAt, SchedCacheType
          <5>2. \A qq \in Elems(pipe) : qq.t = "pin" => \A j \in 0..(qq.n - 1) : KeyAt(qq.r, j) \in Keys
            BY ONLY <1>0, PinPipeKeys
          <5>3. \A a \in Elems(cqq2) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) : KeyAt(a.q.r, j) \in Keys
            <6>1. \A a \in Elems(cqq) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) : KeyAt(a.q.r, j) \in Keys
              BY ONLY <1>0, PinnedAnsKeys
            <6> QED BY ONLY <6>1, <1>a
          <5> QED BY ONLY <5>0, <5>1, <5>2, <5>3, <1>a, <1>e, <1>3, <3>s2c, <3>s2e, <4>1, <4>2, <4>3
        <4>6b. /\ (\A r \in Req : s2.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s2.vPin[k])
               /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
               /\ (\A a \in Elems(cqq2) :
                     a.t = "committed" /\ s2.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
               /\ (\A r \in Req : hh1.fullAt[r] <= hh1.env + 1)
               /\ ((\E r \in Req : hh1.fullAt[r] > 0) => s2.stale)
               /\ (\A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => hh1.fullAt[r] = 0)
               /\ (\A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s2, hh1, a.q.r))
               /\ (\A a \in Elems(cqq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
          <5>0. /\ (\A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k])
                /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
                /\ (\A a \in Elems(cqq) :
                      a.t = "committed" /\ ss.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
                /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
                /\ ((\E r \in Req : hh.fullAt[r] > 0) => ss.stale)
                /\ (\A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0)
                /\ (\A a \in Elems(cqq) : a.t = "full" => ~FreshAt(ss, hh, a.q.r))
                /\ (\A a \in Elems(cqq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            BY ONLY <1>0, Zenon DEF StaleMidAt
          <5>1. \A r \in Req : (s2.exp[r] \in s2.know[r]) <=> (ss.exp[r] \in ss.know[r])
            BY ONLY <1>0, <2>1, <3>s2a, <4>4 DEF SchedTypeInvAt, SchedPosType
          <5>2. \A a \in Elems(cqq2) : a.t = "full" => a.q.r \in Req
            <6>1. \A a \in Elems(cqq2) : a \in AllAns BY ONLY <1>a, ElemsSubset
            <6>2. \A a \in Elems(cqq2) : a.t = "full" => a \in [t : {"full"}, q : AllocReqs] BY ONLY <6>1, AllAnsTag
            <6> QED BY ONLY <6>2 DEF AllocReqs
          <5>3. \A r \in Req : FreshAt(s2, hh1, r) <=> FreshAt(ss, hh, r)
            BY ONLY <3>s2a, <2>h2, <5>1 DEF FreshAt
          <5>4. /\ (\A r \in Req : s2.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s2.vPin[k])
                /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
                /\ (\A a \in Elems(cqq2) :
                      a.t = "committed" /\ s2.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
                /\ (\A a \in Elems(cqq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            BY ONLY <5>0, <1>a, <3>s2a, <4>1
          <5>5. /\ (\A r \in Req : hh1.fullAt[r] <= hh1.env + 1)
                /\ ((\E r \in Req : hh1.fullAt[r] > 0) => s2.stale)
                /\ (\A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => hh1.fullAt[r] = 0)
                /\ (\A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s2, hh1, a.q.r))
            <6>0. s2.stale <=> ss.stale BY ONLY <3>s2d, Zenon
            <6>1. \A r \in Req : hh1.fullAt[r] <= hh1.env + 1 BY ONLY <5>0, <2>h2
            <6>2. (\E r \in Req : hh1.fullAt[r] > 0) => s2.stale BY ONLY <5>0, <2>h2, <6>0
            <6>3. \A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => hh1.fullAt[r] = 0
              BY ONLY <5>0, <5>1, <3>s2a, <2>h2
            <6>4. \A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s2, hh1, a.q.r)
              BY ONLY <5>0, <5>2, <5>3, <1>a
            <6> QED BY ONLY <6>1, <6>2, <6>3, <6>4, Zenon
          <5> QED BY ONLY <5>4, <5>5, Zenon
        <4>7. \A idx \in 1..Len(sqq \o s2.held) :
                (sqq \o s2.held)[idx].t = "alloc" /\ FreshAt(s2, hh1, (sqq \o s2.held)[idx].r) =>
                   LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ \A j \in 1..(idx - 1) :
                         (sqq \o s2.held)[j].t = "pin" =>
                            \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sqq) =>
                          /\ \A k \in Elems(H) \cap Evictable(pp) :
                                /\ s2.vPin[k] = {}
                                /\ (k \in Elems(s2.vOrd)
                                    \/ \E j2 \in 1..Len(cqq2) :
                                          /\ cqq2[j2].t = "committed"
                                          /\ cqq2[j2].q.k = k
                                          /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
                          /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                                AnsDropsKey(cqq2[j], k) =>
                                   \E j2 \in (j + 1)..Len(cqq2) :
                                      /\ cqq2[j2].t = "committed"
                                      /\ cqq2[j2].q.k = k
                                      /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}))
          <5>0. \A idx \in 1..Len(pipe) :
                  pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           pipe[j].t = "pin" =>
                              \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                     /\ (idx > Len(sqq) =>
                            /\ \A k \in Elems(H) \cap Evictable(pp) :
                                  /\ ss.vPin[k] = {}
                                  /\ (k \in Elems(ss.vOrd)
                                      \/ \E j2 \in 1..Len(cqq) :
                                            /\ cqq[j2].t = "committed"
                                            /\ cqq[j2].q.k = k
                                            /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                            /\ \A j \in 1..Len(cqq), k \in pp.cached :
                                  AnsDropsKey(cqq[j], k) =>
                                     \E j2 \in (j + 1)..Len(cqq) :
                                        /\ cqq[j2].t = "committed"
                                        /\ cqq[j2].q.k = k
                                        /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <1>0, Zenon DEF StaleMidAt
          <5> SUFFICES ASSUME NEW idx \in 1..Len(sqq \o s2.held),
                              (sqq \o s2.held)[idx].t = "alloc",
                              FreshAt(s2, hh1, (sqq \o s2.held)[idx].r)
                       PROVE  LET H == LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) IN
                              /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN)
                                 <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                              /\ \A j \in 1..(idx - 1) :
                                    (sqq \o s2.held)[j].t = "pin" =>
                                       \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H)
                              /\ (idx > Len(sqq) =>
                                     /\ \A k \in Elems(H) \cap Evictable(pp) :
                                           /\ s2.vPin[k] = {}
                                           /\ (k \in Elems(s2.vOrd)
                                               \/ \E j2 \in 1..Len(cqq2) :
                                                     /\ cqq2[j2].t = "committed"
                                                     /\ cqq2[j2].q.k = k
                                                     /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
                                     /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                                           AnsDropsKey(cqq2[j], k) =>
                                              \E j2 \in (j + 1)..Len(cqq2) :
                                                 /\ cqq2[j2].t = "committed"
                                                 /\ cqq2[j2].q.k = k
                                                 /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}))
            OBVIOUS
          <5> DEFINE H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))
          <5>1a. pipe[idx].r \in Req
            <6>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>2. pipe[idx] \in AllReqs BY ONLY <6>1, <3>s2e, idx \in 1..Len(sqq \o s2.held), ElementOfSeq
            <6>3. pipe[idx] \in AllocReqs BY ONLY <6>2, <3>s2e, (sqq \o s2.held)[idx].t = "alloc", AllReqsTag
            <6> QED BY ONLY <6>3 DEF AllocReqs
          <5>1b. FreshAt(ss, hh, pipe[idx].r)
            BY ONLY <1>0, <2>1, <3>s2a, <3>s2e, <2>h2, <4>4, <5>1a, FreshAt(s2, hh1, (sqq \o s2.held)[idx].r)
            DEF FreshAt, SchedTypeInvAt, SchedPosType
          <5>1. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
                /\ (idx > Len(sqq) =>
                       /\ \A k \in Elems(H) \cap Evictable(pp) :
                             /\ ss.vPin[k] = {}
                             /\ (k \in Elems(ss.vOrd)
                                 \/ \E j2 \in 1..Len(cqq) :
                                       /\ cqq[j2].t = "committed"
                                       /\ cqq[j2].q.k = k
                                       /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                       /\ \A j \in 1..Len(cqq), k \in pp.cached :
                             AnsDropsKey(cqq[j], k) =>
                                \E j2 \in (j + 1)..Len(cqq) :
                                   /\ cqq[j2].t = "committed"
                                   /\ cqq[j2].q.k = k
                                   /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <5>0, <5>1b, <3>s2e, idx \in 1..Len(sqq \o s2.held), (sqq \o s2.held)[idx].t = "alloc"
          <5>hH. HIDE DEF H
          <5>2a. idx > Len(sqq) =>
                   \A k \in Elems(H) \cap Evictable(pp) :
                      /\ s2.vPin[k] = {}
                      /\ (k \in Elems(s2.vOrd)
                          \/ \E j2 \in 1..Len(cqq2) :
                                /\ cqq2[j2].t = "committed"
                                /\ cqq2[j2].q.k = k
                                /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
            <6> SUFFICES ASSUME idx > Len(sqq), NEW k \in Elems(H) \cap Evictable(pp)
                         PROVE  s2.vPin[k] = {}
                                /\ (k \in Elems(s2.vOrd)
                                    \/ \E j2 \in 1..Len(cqq2) :
                                          /\ cqq2[j2].t = "committed"
                                          /\ cqq2[j2].q.k = k
                                          /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
            <6>1. k \in Keys /\ ss.vPin[k] = {}
                  /\ (k \in Elems(ss.vOrd)
                      \/ \E j2 \in 1..Len(cqq) :
                            cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
              BY ONLY <1>0, <5>1, idx > Len(sqq), k \in Elems(H) \cap Evictable(pp) DEF Evictable, SchedTypeInvAt, PoolType
            <6>2. s2.vPin[k] = {} BY ONLY <4>1, <6>1
            <6>3. CASE k \in Elems(ss.vOrd) BY ONLY <3>s2c, <6>2, <6>3
            <6>4. CASE k \notin Elems(ss.vOrd)
              <7>1. PICK j2 \in 1..Len(cqq) : cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"}
                BY ONLY <6>1, <6>4
              <7>2. j2 >= 2 /\ j2 - 1 \in 1..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <1>3, <7>1
              <7> QED BY ONLY <3>s2a, <6>2, <7>1, <7>2
            <6> QED BY ONLY <6>3, <6>4
          <5>2b. idx > Len(sqq) =>
                   \A j \in 1..Len(cqq2), k \in pp.cached :
                      AnsDropsKey(cqq2[j], k) =>
                         \E j2 \in (j + 1)..Len(cqq2) :
                            /\ cqq2[j2].t = "committed"
                            /\ cqq2[j2].q.k = k
                            /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"})
            <6> SUFFICES ASSUME idx > Len(sqq), NEW j \in 1..Len(cqq2), NEW k \in pp.cached, AnsDropsKey(cqq2[j], k)
                         PROVE  \E j2 \in (j + 1)..Len(cqq2) :
                                   /\ cqq2[j2].t = "committed" /\ cqq2[j2].q.k = k
                                   /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
            <6>1. j + 1 \in 1..Len(cqq) /\ cqq[j + 1] = cqq2[j] BY ONLY <1>a, j \in 1..Len(cqq2)
            <6>2. PICK j2 \in (j + 2)..Len(cqq) :
                    /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
                    /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"})
              BY ONLY <5>1, <6>1, idx > Len(sqq), k \in pp.cached, AnsDropsKey(cqq2[j], k)
            <6>3. j2 - 1 \in (j + 1)..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <6>2
            <6> QED BY ONLY <3>s2a, <6>2, <6>3
          <5>2c. /\ SumSeq(SubSeq(sqq \o s2.held, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ (\A j \in 1..(idx - 1) : (sqq \o s2.held)[j].t = "pin" => \A m \in 0..((sqq \o s2.held)[j].n - 1) : KeyAt((sqq \o s2.held)[j].r, m) \notin Elems(H))
            <6>0. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                  /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
              BY ONLY <5>1, Zenon
            <6> QED BY ONLY <6>0, <3>s2e
          <5>2d. H = LastVictims(pp.inst, SubSeq(sqq \o s2.held, 1, idx - 1)) BY ONLY <3>s2e DEF H
          <5> QED BY ONLY <5>2a, <5>2b, <5>2c, <5>2d, Zenon
        <4> QED BY ONLY <4>5, <4>6a, <4>6b, <4>7, Zenon DEF StaleMidAt
      <3>m. SchedMidInvAt(s2, pp, x2, sqq, cqq2, hh1) BY ONLY <3>2a, <3>2b, <3>3, <3>4, Zenon DEF SchedMidInvAt
      <3>r. res[1] = s2 /\ res[2] = x2 /\ res[3] = hh1 BY ONLY <3>1
      <3> QED BY ONLY <3>r, <3>m, <3>x, Zenon DEF res
    <2> QED BY ONLY <2>2, <2>3

  \* Case 4: `committed` or `duplicate`.
  <1>4. CASE c.t \in {"committed", "duplicate"}
    <2> DEFINE r0 == q.r
               k0 == q.k
               mine == s0.st[r0] = "run"
               s1 == IF c.t = "committed"
                     THEN [s0 EXCEPT !.vC = @ \cup {k0},
                                     !.vPin[k0] = IF mine THEN @ \cup {r0} ELSE @,
                                     !.vOrd = IF ~mine /\ s0.vPin[k0] = {} /\ k0 \notin Elems(@)
                                              THEN Append(@, k0) ELSE @]
                     ELSE s0
               stQ == StoreReq(k0, FALSE)
               addsStore == c.t = "committed" /\ HostUnits > 0 /\ k0 \notin s1.vH
               s2 == IF addsStore THEN [s1 EXCEPT !.held = Append(@, stQ)] ELSE s1
               h2 == IF c.t = "duplicate" THEN [hh EXCEPT !.duplicates = @ + 1] ELSE hh
               pipe2 == sqq \o s2.held
    <2>1. q \in CommitReqs /\ r0 \in Req /\ k0 \in Keys /\ stQ \in StoreReqs /\ stQ \in AllReqs
          /\ stQ.t = "store" /\ ~stQ.again /\ AllocN(stQ) = 0 /\ OkStore(c) = 0
      <3>1. c \in [t : {"committed", "duplicate"}, q : CommitReqs] BY ONLY <1>a, <1>4, AllAnsTag
      <3>2a. q \in CommitReqs /\ OkStore(c) = 0 BY ONLY <3>1, <1>4 DEF OkStore
      <3>2. r0 \in Req /\ k0 \in Keys BY ONLY <3>2a DEF CommitReqs
      <3> QED BY ONLY <3>2a, <3>2 DEF stQ, StoreReq, StoreReqs, AllReqs, AllocN
    <2>2. res = <<s2, xx, h2>>
      <3>1. res = ApplyCommitted(s0, xx, hh, c)
        <4>0. HIDE DEF mine, s1, stQ, addsStore, s2, h2, pipe2
        <4> QED BY ONLY <1>4 DEF res, ApplyAnswer, s0, q
      <3>2. ApplyCommitted(s0, xx, hh, c) = <<s2, xx, h2>>
        <4>0. HIDE DEF s0, res, pipe2
        <4> QED BY ONLY DEF ApplyCommitted, r0, k0, mine, s1, stQ, addsStore, s2, h2, q
      <3> QED BY ONLY <3>1, <3>2
    <2>hr1. HIDE DEF res, s2, h2, addsStore, pipe2
    <2>s1a0. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
             /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
      BY ONLY <1>0, <1>s0a DEF s1, SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s1b0. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
             /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
      BY ONLY <1>0, <1>s0b DEF s1, SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s1c0. s1.vC = (IF c.t = "committed" THEN ss.vC \cup {k0} ELSE ss.vC)
             /\ s1.vPin = (IF c.t = "committed"
                           THEN [ss.vPin EXCEPT ![k0] = IF ss.st[r0] = "run" THEN ss.vPin[k0] \cup {r0} ELSE ss.vPin[k0]]
                           ELSE ss.vPin)
             /\ s1.vOrd = (IF c.t = "committed" /\ ss.st[r0] # "run" /\ ss.vPin[k0] = {} /\ k0 \notin Elems(ss.vOrd)
                           THEN Append(ss.vOrd, k0) ELSE ss.vOrd)
             /\ s1.vInst = ss.vInst /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH
             /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
      <3>1. CASE c.t = "committed"
        <4>1. mine <=> ss.st[r0] = "run" BY ONLY <1>s0a DEF mine
        <4> QED BY ONLY <1>0, <1>s0c, <3>1, <4>1 DEF s1, SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>2. CASE c.t # "committed"
        BY ONLY <1>0, <1>s0c, <3>2 DEF s1, SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3> QED BY ONLY <3>1, <3>2
    <2>s1d0. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
             /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
      BY ONLY <1>0, <1>s0d DEF s1, SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s1e0. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
             /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
      BY ONLY <1>0, <1>s0e DEF s1, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>hr2. HIDE DEF s0, s1, mine
    <2>s1a. s2.st = ss.st /\ s2.comp = ss.comp /\ s2.asked = ss.asked /\ s2.exp = ss.exp
            /\ s2.hit = ss.hit /\ s2.shr = ss.shr /\ s2.know = ss.know /\ SchedPosShape(s2)
      BY ONLY <2>s1a0 DEF s2, SchedPosShape
    <2>s1b. s2.infl = ss.infl /\ s2.short = ss.short /\ s2.pend = ss.pend
            /\ s2.adm = ss.adm /\ s2.det = ss.det /\ SchedRunShape(s2)
      BY ONLY <2>s1b0 DEF s2, SchedRunShape
    <2>s1c. s2.vC = s1.vC /\ s2.vPin = s1.vPin /\ s2.vOrd = s1.vOrd
            /\ s2.vInst = ss.vInst /\ s2.vLive = ss.vLive /\ s2.vH = ss.vH
            /\ s2.refused = ss.refused /\ s2.stores = ss.stores /\ SchedCacheShape(s2)
      BY ONLY <2>s1c0 DEF s2, SchedCacheShape
    <2>s1d. s2.wA = ss.wA /\ s2.wE = ss.wE /\ s2.wH = ss.wH
            /\ s2.avail = ss.avail /\ s2.seen = ss.seen /\ s2.stale = ss.stale /\ SchedCapShape(s2)
      BY ONLY <2>s1d0 DEF s2, SchedCapShape
    <2>s1e. s2.held = (IF addsStore THEN Append(ss.held, stQ) ELSE ss.held)
            /\ s2.out = s0.out /\ s2.preempts = ss.preempts
            /\ s2.sched = ss.sched /\ s2.idle = ss.idle /\ SchedCtrlShape(s2)
      BY ONLY <2>s1e0 DEF s2, SchedCtrlShape
    <2>h1. h2.ready = hh.ready /\ h2.formed = hh.formed /\ h2.answered = hh.answered
           /\ h2.defect = hh.defect /\ h2.loop = hh.loop /\ h2.storeLoop = hh.storeLoop
           /\ h2.spin = hh.spin /\ h2.fault = hh.fault /\ HistFlagShape(h2)
      BY ONLY <1>0 DEF h2, SchedTypeInvAt, HistFlagType, HistFlagShape
    <2>h2. h2.env = hh.env /\ h2.fullAt = hh.fullAt /\ h2.staleFulls = hh.staleFulls
           /\ h2.storeAt = hh.storeAt /\ h2.shortPins = hh.shortPins /\ h2.lists = hh.lists
           /\ h2.duplicates = (IF c.t = "duplicate" THEN hh.duplicates + 1 ELSE hh.duplicates)
           /\ h2.fulls = hh.fulls /\ HistStatShape(h2)
      BY ONLY <1>0 DEF h2, SchedTypeInvAt, HistStatType, HistStatShape
    <2>3. s2.vOrd \in Seq(Keys) /\ DistinctSeq(s2.vOrd) /\ Elems(ss.vOrd) \subseteq Elems(s2.vOrd)
          /\ (c.t = "committed" /\ ss.st[r0] # "run" /\ ss.vPin[k0] = {} => k0 \in Elems(s2.vOrd))
          /\ Elems(s2.vOrd) \subseteq Elems(ss.vOrd) \cup (IF c.t = "committed" /\ ss.st[r0] # "run" /\ ss.vPin[k0] = {} THEN {k0} ELSE {})
      <3>1. CASE c.t = "committed" /\ ss.st[r0] # "run" /\ ss.vPin[k0] = {} /\ k0 \notin Elems(ss.vOrd)
        <4>1. ss.vOrd \in Seq(Keys) /\ DistinctSeq(ss.vOrd) /\ Len(ss.vOrd) \in Nat
          BY ONLY <1>0, LenProperties DEF SchedTypeInvAt, SchedCacheType
        <4>2. Append(ss.vOrd, k0) \in Seq(Keys) /\ Elems(Append(ss.vOrd, k0)) = Elems(ss.vOrd) \cup {k0}
              /\ Len(Append(ss.vOrd, k0)) = Len(ss.vOrd) + 1
              /\ (\A i \in 1..Len(ss.vOrd) : Append(ss.vOrd, k0)[i] = ss.vOrd[i])
              /\ Append(ss.vOrd, k0)[Len(ss.vOrd) + 1] = k0
          BY ONLY <2>1, <4>1, AppendProperties, ElemsAppend
        <4>3. DistinctSeq(Append(ss.vOrd, k0))
          <5> SUFFICES ASSUME NEW a \in 1..Len(Append(ss.vOrd, k0)), NEW b \in 1..Len(Append(ss.vOrd, k0)), a # b
                       PROVE  Append(ss.vOrd, k0)[a] # Append(ss.vOrd, k0)[b] BY DEF DistinctSeq
          <5>1. CASE a <= Len(ss.vOrd) /\ b <= Len(ss.vOrd) BY ONLY <5>1, <4>1, <4>2, a \in 1..Len(Append(ss.vOrd, k0)), b \in 1..Len(Append(ss.vOrd, k0)), a # b DEF DistinctSeq
          <5>2. CASE a <= Len(ss.vOrd) /\ b = Len(ss.vOrd) + 1
            <6>1. ss.vOrd[a] \in Elems(ss.vOrd) BY ONLY <5>2, <4>1, a \in 1..Len(Append(ss.vOrd, k0)) DEF Elems
            <6> QED BY ONLY <3>1, <4>2, <5>2, <6>1, a \in 1..Len(Append(ss.vOrd, k0))
          <5>3. CASE b <= Len(ss.vOrd) /\ a = Len(ss.vOrd) + 1
            <6>1. ss.vOrd[b] \in Elems(ss.vOrd) BY ONLY <5>3, <4>1, b \in 1..Len(Append(ss.vOrd, k0)) DEF Elems
            <6> QED BY ONLY <3>1, <4>2, <5>3, <6>1, b \in 1..Len(Append(ss.vOrd, k0))
          <5> QED BY ONLY <5>1, <5>2, <5>3, <4>1, <4>2, a \in 1..Len(Append(ss.vOrd, k0)), b \in 1..Len(Append(ss.vOrd, k0)), a # b
        <4> QED BY ONLY <2>s1c0, <2>s1c, <3>1, <4>2, <4>3
      <3>2. CASE ~(c.t = "committed" /\ ss.st[r0] # "run" /\ ss.vPin[k0] = {} /\ k0 \notin Elems(ss.vOrd))
        BY ONLY <1>0, <2>s1c0, <2>s1c, <3>2 DEF SchedTypeInvAt, SchedCacheType
      <3> QED BY ONLY <3>1, <3>2
    <2>4. /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ Len(pipe) \in Nat /\ Len(pipe2) \in Nat
          /\ (addsStore => pipe2 = Append(pipe, stQ) /\ Len(pipe2) = Len(pipe) + 1
                           /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i])
                           /\ pipe2[Len(pipe) + 1] = stQ /\ Elems(pipe2) = Elems(pipe) \cup {stQ}
                           /\ Elems(s2.held) = Elems(ss.held) \cup {stQ})
          /\ (~addsStore => pipe2 = pipe /\ s2.held = ss.held)
          /\ \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m)
      <3>1. CASE ~addsStore
        <4>1. pipe \in Seq(AllReqs) /\ pipe2 = pipe /\ s2.held = ss.held
          BY ONLY <1>0, <2>s1e, <3>1, ConcatProperties DEF pipe2, SchedTypeInvAt, SchedCtrlType, QueueType
        <4> QED BY ONLY <4>1, <3>1, LenProperties
      <3>2. CASE addsStore
        <4>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ s2.held = Append(ss.held, stQ)
          BY ONLY <1>0, <2>s1e, <3>2 DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>2a. pipe \in Seq(AllReqs) /\ s2.held \in Seq(AllReqs)
          BY ONLY <2>1, <4>1, ConcatProperties, AppendProperties
        <4>2. pipe2 \in Seq(AllReqs) /\ Append(pipe, stQ) \in Seq(AllReqs)
          BY ONLY <2>1, <4>1, <4>2a, ConcatProperties, AppendProperties DEF pipe2
        <4>3. pipe2 = Append(pipe, stQ)
          <5>1. Len(sqq) \in Nat /\ Len(ss.held) \in Nat BY ONLY <4>1, LenProperties
          <5>2. Len(pipe2) = Len(sqq) + Len(ss.held) + 1 /\ Len(Append(pipe, stQ)) = Len(sqq) + Len(ss.held) + 1
            BY ONLY <2>1, <4>1, <4>2a, <4>2, <5>1, ConcatProperties, AppendProperties DEF pipe2
          <5>3. \A i \in 1..(Len(sqq) + Len(ss.held) + 1) : pipe2[i] = Append(pipe, stQ)[i]
            <6> SUFFICES ASSUME NEW i \in 1..(Len(sqq) + Len(ss.held) + 1)
                         PROVE  pipe2[i] = Append(pipe, stQ)[i] OBVIOUS
            <6>1. CASE i <= Len(sqq) BY ONLY <6>1, <2>1, <4>1, <4>2a, <4>2, <5>1, i \in 1..(Len(sqq) + Len(ss.held) + 1), ConcatProperties, AppendProperties DEF pipe2
            <6>2. CASE i > Len(sqq) /\ i <= Len(sqq) + Len(ss.held)
              <7>1. i - Len(sqq) \in 1..Len(ss.held) /\ Len(s2.held) = Len(ss.held) + 1
                BY ONLY <6>2, <2>1, <4>1, <5>1, AppendProperties
              <7>2. pipe2[i] = s2.held[i - Len(sqq)]
                BY ONLY <6>2, <4>1, <4>2a, <5>1, <7>1, ConcatProperties DEF pipe2
              <7>3. s2.held[i - Len(sqq)] = ss.held[i - Len(sqq)] BY ONLY <7>1, <2>1, <4>1, AppendProperties
              <7>4. Append(pipe, stQ)[i] = pipe[i]
                BY ONLY <6>2, <2>1, <4>1, <4>2a, <5>1, ConcatProperties, AppendProperties
              <7>5. pipe[i] = ss.held[i - Len(sqq)] BY ONLY <6>2, <4>1, <5>1, ConcatProperties
              <7> QED BY ONLY <7>2, <7>3, <7>4, <7>5
            <6>3. CASE i = Len(sqq) + Len(ss.held) + 1
              <7>1. pipe2[i] = s2.held[Len(ss.held) + 1]
                BY ONLY <6>3, <2>1, <4>1, <4>2a, <5>1, ConcatProperties, AppendProperties DEF pipe2
              <7>2. s2.held[Len(ss.held) + 1] = stQ BY ONLY <2>1, <4>1, AppendProperties
              <7>3. Append(pipe, stQ)[i] = stQ BY ONLY <6>3, <2>1, <4>1, <4>2a, <5>1, ConcatProperties, AppendProperties
              <7> QED BY ONLY <7>1, <7>2, <7>3
            <6> QED BY ONLY <6>1, <6>2, <6>3, <5>1, i \in 1..(Len(sqq) + Len(ss.held) + 1)
          <5> QED BY ONLY <4>2, <5>2, <5>3, SeqEqual
        <4>4. \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m)
          <5> SUFFICES ASSUME NEW m \in 0..Len(pipe) PROVE SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m) OBVIOUS
          <5>1. CASE m = 0 BY ONLY <5>1, SubSeqEmpty
          <5>2. CASE m >= 1
            <6>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(pipe) /\ m <= Len(pipe2)
                  /\ 1 <= m /\ m - 1 + 1 = m /\ \A k \in 1..m : 1 + k - 1 = k
              BY ONLY <4>2a, <4>2, <4>3, LenProperties, AppendProperties, <5>2, m \in 0..Len(pipe)
            <6>2a. SubSeq(pipe2, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(pipe2, 1, m)) = m - 1 + 1
                   /\ (\A k \in 1..(m - 1 + 1) : SubSeq(pipe2, 1, m)[k] = pipe2[1 + k - 1])
              BY ONLY <4>2, <6>1, SubSeqProp
            <6>2b. SubSeq(pipe, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(pipe, 1, m)) = m - 1 + 1
                   /\ (\A k \in 1..(m - 1 + 1) : SubSeq(pipe, 1, m)[k] = pipe[1 + k - 1])
              BY ONLY <4>2a, <6>1, SubSeqProp
            <6>2. SubSeq(pipe2, 1, m) \in Seq(AllReqs) /\ SubSeq(pipe, 1, m) \in Seq(AllReqs)
                  /\ Len(SubSeq(pipe2, 1, m)) = m /\ Len(SubSeq(pipe, 1, m)) = m
                  /\ (\A k \in 1..m : SubSeq(pipe2, 1, m)[k] = pipe2[k])
                  /\ (\A k \in 1..m : SubSeq(pipe, 1, m)[k] = pipe[k])
              BY ONLY <6>1, <6>2a, <6>2b
            <6> QED BY ONLY <2>1, <4>2a, <4>2, <4>3, <6>2, AppendProperties, SeqEqual
          <5> QED BY ONLY <5>1, <5>2, <4>2a, LenProperties, m \in 0..Len(pipe)
        <4> QED BY ONLY <2>1, <3>2, <4>1, <4>2a, <4>2, <4>3, <4>4, AppendProperties, LenProperties, ElemsAppend
      <3> QED BY ONLY <3>1, <3>2
    <2>5a. SchedTypeInvAt(s2, pp, xx, sqq, cqq2, h2)
      <3>1. SchedPosType(s2) BY ONLY <1>0, <2>s1a DEF SchedTypeInvAt, SchedPosType
      <3>2. SchedRunType(s2) BY ONLY <1>0, <2>s1b DEF SchedTypeInvAt, SchedRunType
      <3>3. SchedCacheType(s2) BY ONLY <1>0, <2>1, <2>s1c0, <2>s1c, <2>3 DEF SchedTypeInvAt, SchedCacheType
      <3>4. SchedCapType(s2) BY ONLY <1>0, <2>s1d DEF SchedTypeInvAt, SchedCapType
      <3>5. SchedCtrlType(s2) BY ONLY <1>0, <1>b, <2>1, <2>s1e, AppendProperties DEF SchedTypeInvAt, SchedCtrlType
      <3>6. HistFlagType(h2) BY ONLY <1>0, <2>h1 DEF SchedTypeInvAt, HistFlagType
      <3>7. HistStatType(h2) BY ONLY <1>0, <2>h2 DEF SchedTypeInvAt, HistStatType
      <3>8. QueueType(s2, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <2>1, <2>s1e, <2>4 DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <3>7, <3>8 DEF SchedTypeInvAt
    <2>5b. StampInvAt(s2, pp, xx, sqq) /\ ObsMidAt(s2, h2)
           /\ OutInvAt(s2, pp, sqq, cqq2) /\ StoreInvAt(s2, pp, sqq, cqq2, h2)
      <3>1. StampInvAt(s2, pp, xx, sqq) BY ONLY <1>0, <1>b, <2>1, <2>s1e, <2>4 DEF StampInvAt, Stamped
      <3>2. ObsMidAt(s2, h2)
        <4>1. h2.fulls = hh.fulls BY ONLY <2>h2, Zenon
        <4> QED BY ONLY <1>0, <2>s1d, <2>s1e, <2>h1, <4>1, Zenon DEF ObsMidAt
      <3>3. OutInvAt(s2, pp, sqq, cqq2) BY ONLY <1>b, <2>s1e, Zenon DEF OutInvAt
      <3>4. StoreInvAt(s2, pp, sqq, cqq2, h2)
        <4>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
        <4>2. StoreInvAt(s1, pp, sqq, cqq2, h2)
          <5>1. StoreInvAt(ss, pp, sqq, cqq, hh) /\ cqq \in Seq(AllAns)
                /\ s1.stores = ss.stores /\ s1.refused = ss.refused
                /\ s1.held = ss.held /\ h2.storeAt = hh.storeAt
            BY ONLY <1>0, <1>a, <2>s1c0, <2>s1e0, <2>h2, Zenon
          <5>2. c.t # "stored" BY ONLY <1>4
          <5> QED BY ONLY <4>1, <5>1, <5>2, cqq # <<>>, StoreInvTailNoOp, Zenon
        <4>3. CASE ~addsStore
          BY ONLY <4>2, <4>3, <2>s1c, <2>s1e, <2>s1c0, <2>s1e0, StoreInvCong
        <4>4. CASE addsStore
          <5>1. \A i \in 1..Len(pipe2) : pipe2[i].t = "store" /\ pipe2[i].again =>
                  i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
                  /\ (\A j \in 1..(i - 1) : pipe2[j] = pipe[j])
            BY ONLY <2>1, <2>4, <4>4
          <5> QED BY ONLY <4>2, <5>1, <2>s1c, <2>s1c0, <2>s1e0 DEF StoreInvAt, pipe2
        <4> QED BY ONLY <4>3, <4>4
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>6. OwnerInvAt(s2, pp, xx, sqq, cqq2)
      <3>0. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"alloc", "pin", "commit", "detach"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
        <4>1. CASE ~addsStore BY ONLY <2>4, <4>1
        <4>2. CASE addsStore BY ONLY <2>1, <2>4, <4>2
        <4> QED BY ONLY <4>1, <4>2
      <3>1. \A r \in Req :
              /\ End(s2, r) = End(ss, r)
              /\ ~HasReq(stQ, r)
              /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
              /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
              /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE
              /\ End(s2, r) = End(ss, r)
              /\ ~HasReq(stQ, r)
              /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
              /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
              /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r) OBVIOUS
        <4> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
        <4>1. CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
          <5>1. CASE ~addsStore BY ONLY <2>4, <5>1
          <5>2. CASE addsStore
            <6>1. pipe \in Seq(AllReqs) BY ONLY <2>4
            <6>2. SumSeq(Append(pipe, stQ), F) = SumSeq(pipe, F) + F(stQ)
              <7>0a. pipe \in Seq(AllReqs) BY ONLY <6>1
              <7>0b. stQ \in AllReqs BY ONLY <2>1
              <7>1. HIDE DEF F, pipe, stQ
              <7> QED BY ONLY <7>0a, <7>0b, SumSeqAppend, Isa
            <6>3. SumSeq(pipe, F) \in Nat
              <7>0. pipe \in Seq(AllReqs) BY ONLY <6>1
              <7>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
              <7>2. HIDE DEF F, pipe
              <7> QED BY ONLY <7>0, <7>1, SumSeqNat, Isa
            <6>4. F(stQ) = 0 BY ONLY <2>1 DEF F
            <6>5. SumSeq(pipe2, F) = SumSeq(pipe, F)
              <7>1. HIDE DEF F
              <7> QED BY ONLY <2>4, <5>2, <6>2, <6>3, <6>4
            <6>6. SumSeq(pipe2, F) = CountAllocPinReq(pipe2, r) /\ SumSeq(pipe, F) = CountAllocPinReq(pipe, r)
              BY ONLY Isa DEF CountAllocPinReq, F
            <6> QED BY ONLY <6>5, <6>6, Zenon
          <5> QED BY ONLY <5>1, <5>2
        <4>2. End(s2, r) = End(ss, r) /\ ~HasReq(stQ, r)
          BY ONLY <2>s1a, <2>1, EndCong, r \in Req DEF HasReq
        <4>3. AllocPipePos(pipe2, r) = AllocPipePos(pipe, r) /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
          <5>1. \A x1 : x1 \in AllocPipePos(pipe2, r) <=> x1 \in AllocPipePos(pipe, r)
            <6> SUFFICES ASSUME NEW x1 PROVE x1 \in AllocPipePos(pipe2, r) <=> x1 \in AllocPipePos(pipe, r) OBVIOUS
            <6>1. x1 \in AllocPipePos(pipe2, r) => x1 \in AllocPipePos(pipe, r)
              <7> SUFFICES ASSUME x1 \in AllocPipePos(pipe2, r) PROVE x1 \in AllocPipePos(pipe, r) OBVIOUS
              <7>1. PICK i \in 1..Len(pipe2) : pipe2[i].t = "alloc" /\ pipe2[i].r = r /\ x1 \in Positions(pipe2[i].at, pipe2[i].n)
                BY ONLY x1 \in AllocPipePos(pipe2, r) DEF AllocPipePos
              <7>2. i \in 1..Len(pipe) /\ pipe[i] = pipe2[i] BY ONLY <3>0, <7>1
              <7> QED BY ONLY <7>1, <7>2 DEF AllocPipePos
            <6>2. x1 \in AllocPipePos(pipe, r) => x1 \in AllocPipePos(pipe2, r)
              <7> SUFFICES ASSUME x1 \in AllocPipePos(pipe, r) PROVE x1 \in AllocPipePos(pipe2, r) OBVIOUS
              <7>1. PICK i \in 1..Len(pipe) : pipe[i].t = "alloc" /\ pipe[i].r = r /\ x1 \in Positions(pipe[i].at, pipe[i].n)
                BY ONLY x1 \in AllocPipePos(pipe, r) DEF AllocPipePos
              <7>2. i \in 1..Len(pipe2) /\ pipe2[i] = pipe[i] BY ONLY <2>4, <7>1
              <7> QED BY ONLY <7>1, <7>2 DEF AllocPipePos
            <6> QED BY ONLY <6>1, <6>2
          <5>2. \A x1 : x1 \in PinPipePos(pipe2, r) <=> x1 \in PinPipePos(pipe, r)
            <6> SUFFICES ASSUME NEW x1 PROVE x1 \in PinPipePos(pipe2, r) <=> x1 \in PinPipePos(pipe, r) OBVIOUS
            <6>1. x1 \in PinPipePos(pipe2, r) => x1 \in PinPipePos(pipe, r)
              <7> SUFFICES ASSUME x1 \in PinPipePos(pipe2, r) PROVE x1 \in PinPipePos(pipe, r) OBVIOUS
              <7>1. PICK i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ x1 \in Positions(0, pipe2[i].n)
                BY ONLY x1 \in PinPipePos(pipe2, r) DEF PinPipePos
              <7>2. i \in 1..Len(pipe) /\ pipe[i] = pipe2[i] BY ONLY <3>0, <7>1
              <7> QED BY ONLY <7>1, <7>2 DEF PinPipePos
            <6>2. x1 \in PinPipePos(pipe, r) => x1 \in PinPipePos(pipe2, r)
              <7> SUFFICES ASSUME x1 \in PinPipePos(pipe, r) PROVE x1 \in PinPipePos(pipe2, r) OBVIOUS
              <7>1. PICK i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ x1 \in Positions(0, pipe[i].n)
                BY ONLY x1 \in PinPipePos(pipe, r) DEF PinPipePos
              <7>2. i \in 1..Len(pipe2) /\ pipe2[i] = pipe[i] BY ONLY <2>4, <7>1
              <7> QED BY ONLY <7>1, <7>2 DEF PinPipePos
            <6> QED BY ONLY <6>1, <6>2
          <5> QED BY ONLY <5>1, <5>2, Zenon
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>2. \A r \in Req : PipeAllocValid(pp, pipe2, r) /\ CommitUnique(pp, xx, pipe2, r)
        <4>0. \A r \in Req : PipeAllocValid(pp, pipe, r) /\ CommitUnique(pp, xx, pipe, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <3>0, <2>1, <2>4 DEF PipeAllocValid, CommitUnique, HasReq
      <3>3. \A r \in Req : s2.st[r] \in {"wait", "done"} => ReqIdleInv(s2, pp, xx, pipe2, cqq2, r)
        <4> SUFFICES ASSUME NEW r \in Req, s2.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s2, pp, xx, pipe2, cqq2, r) OBVIOUS
        <4>0. \A r1 \in Req : ss.st[r1] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r1)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>1. ReqIdleInv(s1, pp, xx, pipe, cqq2, r)
          <5>1. CASE r # r0
            <6>1. ~HasReq(q, r) BY ONLY <2>1, <5>1 DEF HasReq, CommitReqs
            <6> QED BY ONLY <4>0, <1>a, <2>s1a, <2>s1a0, <2>s1b0, <6>1, cqq # <<>>, r \in Req, s2.st[r] \in {"wait", "done"}, ReqIdleTailSame
          <5>2. CASE r = r0
            <6>1. HasReq(q, r0) /\ q.t # "detach" BY ONLY <2>1 DEF HasReq, CommitReqs
            <6>2. ReqIdleInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <4>0, <2>1, <2>s1a, <5>2, s2.st[r] \in {"wait", "done"}
            <6>3. ss.det[r0] /\ DetachLoc(pp, xx, pipe, cqq, r0) BY ONLY <1>a, <6>1, <6>2 DEF ReqIdleInv
            <6>4. DetachLoc(pp, xx, pipe, cqq2, r0)
              BY ONLY <1>a, <2>1, <6>1, <6>3, cqq # <<>>, DetachLocTail
            <6> QED BY ONLY <1>a, <6>2, <6>3, <6>4, <2>s1a0, <2>s1b0, <5>2 DEF ReqIdleInv
          <5> QED BY ONLY <5>1, <5>2
        <4>2. CASE ~addsStore
          BY ONLY <4>1, <4>2, <2>4, <2>s1a, <2>s1a0, <2>s1b, <2>s1b0, ReqIdleCong
        <4>3. CASE addsStore
          <5>0. ~HasReq(stQ, r) /\ stQ.t = "store" /\ Elems(pipe2) = Elems(pipe) \cup {stQ}
                /\ Len(pipe2) = Len(pipe) + 1 /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i])
                /\ pipe2[Len(pipe) + 1] = stQ
            BY ONLY <2>1, <2>4, <4>3 DEF HasReq
          <5>1. DetachLoc(pp, xx, pipe, cqq2, r) => DetachLoc(pp, xx, pipe2, cqq2, r)
            <6> SUFFICES ASSUME DetachLoc(pp, xx, pipe, cqq2, r) PROVE DetachLoc(pp, xx, pipe2, cqq2, r) OBVIOUS
            <6>1. CASE \E d \in 1..Len(pipe) :
                         /\ pipe[d].t = "detach" /\ pipe[d].r = r
                         /\ ~\E qq \in Elems(xx.stamping) : HasReq(qq, r)
                         /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                         /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                         /\ ~\E qq \in pp.defer : qq.t = "detach" /\ qq.r = r
                         /\ ~\E a \in Elems(cqq2) : a.q.t = "detach" /\ a.q.r = r
                         /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                         /\ \A qq \in pp.defer : qq.t = "commit" /\ qq.r = r => qq.s <= pipe[d].s
              <7>1. PICK d \in 1..Len(pipe) :
                      /\ pipe[d].t = "detach" /\ pipe[d].r = r
                      /\ ~\E qq \in Elems(xx.stamping) : HasReq(qq, r)
                      /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                      /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                      /\ ~\E qq \in pp.defer : qq.t = "detach" /\ qq.r = r
                      /\ ~\E a \in Elems(cqq2) : a.q.t = "detach" /\ a.q.r = r
                      /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                      /\ \A qq \in pp.defer : qq.t = "commit" /\ qq.r = r => qq.s <= pipe[d].s
                BY ONLY <6>1
              <7>2. /\ d \in 1..Len(pipe2) /\ pipe2[d] = pipe[d]
                    /\ ~\E j \in 1..Len(pipe2) : j # d /\ pipe2[j].t = "detach" /\ pipe2[j].r = r
                    /\ ~\E j \in (d + 1)..Len(pipe2) : HasReq(pipe2[j], r)
                    /\ \A j \in 1..(d - 1) : pipe2[j].t = "commit" /\ pipe2[j].r = r => pipe2[j].s <= pipe2[d].s
                BY ONLY <2>1, <2>4, <4>3, <5>0, <7>1
              <7> QED BY ONLY <7>1, <7>2 DEF DetachLoc
            <6>2. CASE ~(\E d \in 1..Len(pipe) :
                         /\ pipe[d].t = "detach" /\ pipe[d].r = r
                         /\ ~\E qq \in Elems(xx.stamping) : HasReq(qq, r)
                         /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                         /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                         /\ ~\E qq \in pp.defer : qq.t = "detach" /\ qq.r = r
                         /\ ~\E a \in Elems(cqq2) : a.q.t = "detach" /\ a.q.r = r
                         /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                         /\ \A qq \in pp.defer : qq.t = "commit" /\ qq.r = r => qq.s <= pipe[d].s)
              BY ONLY DetachLoc(pp, xx, pipe, cqq2, r), <2>1, <2>4, <4>3, <5>0, <6>2 DEF DetachLoc
            <6> QED BY ONLY <6>1, <6>2
          <5>2. s2.comp[r] = s1.comp[r] /\ s2.asked[r] = s1.asked[r] /\ s2.exp[r] = s1.exp[r]
                /\ s2.hit[r] = s1.hit[r] /\ s2.shr[r] = s1.shr[r] /\ s2.know[r] = s1.know[r]
                /\ (s2.infl[r] <=> s1.infl[r]) /\ s2.pend[r] = s1.pend[r] /\ (s2.det[r] <=> s1.det[r])
            BY ONLY <2>s1a, <2>s1a0, <2>s1b, <2>s1b0, Zenon
          <5> QED BY ONLY <4>1, <5>0, <5>1, <5>2 DEF ReqIdleInv
        <4> QED BY ONLY <4>2, <4>3
      <3>4. \A r \in Req : s2.st[r] = "adm" => ReqAdmInv(s2, pp, xx, pipe2, cqq2, r)
        <4> SUFFICES ASSUME NEW r \in Req, s2.st[r] = "adm"
                     PROVE  ReqAdmInv(s2, pp, xx, pipe2, cqq2, r) OBVIOUS
        <4>0. \A r1 \in Req : ss.st[r1] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r1)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>1. ReqAdmInv(s1, pp, xx, pipe, cqq2, r)
          BY ONLY <4>0, <1>a, <1>4, <2>s1a, <2>s1a0, <2>s1b0, cqq # <<>>, r \in Req, s2.st[r] = "adm", ReqAdmTailSame
        <4>2. CASE ~addsStore
          BY ONLY <4>1, <4>2, <2>4, <2>s1a, <2>s1a0, <2>s1b, <2>s1b0, ReqAdmCong
        <4>3. CASE addsStore
          <5>0r. /\ s2.comp[r] = s1.comp[r] /\ s2.shr[r] = s1.shr[r]
                 /\ s2.exp[r] = s1.exp[r] /\ s2.hit[r] = s1.hit[r] /\ s2.asked[r] = s1.asked[r]
                 /\ s2.know[r] = s1.know[r] /\ s2.pend[r] = s1.pend[r]
                 /\ (s2.det[r] <=> s1.det[r]) /\ (s2.infl[r] <=> s1.infl[r])
                 /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
                 /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                 /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
            BY ONLY <2>s1a, <2>s1a0, <2>s1b, <2>s1b0, <3>1, r \in Req, Zenon
          <5>1a. /\ ~s1.det[r] /\ s1.comp[r] = 0 /\ s1.shr[r] = 0 /\ ~s1.infl[r]
                 /\ s1.exp[r] <= Prompt[r] - 1 /\ s1.hit[r] <= s1.exp[r]
                 /\ s1.asked[r] >= s1.exp[r] + 1 /\ s1.asked[r] <= Total[r]
                 /\ s1.pend[r] = CountAllocPinReq(pipe, r) + CountAllocPinAns(cqq2, r)
                 /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer :
                       qq.t \in {"detach", "commit"} /\ qq.r = r
                 /\ ~\E a \in Elems(cqq2) : a.q.t \in {"detach", "commit"} /\ a.q.r = r
                 /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s1.exp[r])
                 /\ (\A i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r =>
                       cqq2[i].q.n = s1.exp[r] /\ cqq2[i].m <= cqq2[i].q.n)
                 /\ ~\E i, j \in 1..Len(cqq2) : i # j /\ cqq2[i].t = "pinned" /\ cqq2[j].t = "pinned"
                                                /\ cqq2[i].q.r = r /\ cqq2[j].q.r = r
                 /\ ~(\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r)
                    \/ ~(\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r)
                 /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                       /\ ~\E a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r
                       /\ \A i, j \in 1..Len(pipe) :
                             pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
                 /\ (\A i, j \in 1..Len(cqq2) :
                       cqq2[i].t = "pinned" /\ cqq2[i].q.r = r /\ cqq2[j].t \in {"allocated", "full"} /\ cqq2[j].q.r = r => i < j)
            BY ONLY <4>1, Zenon DEF ReqAdmInv
          <5>1b. /\ s1.know[r] \subseteq 0..(s1.asked[r] - 1)
                 /\ AllocPipePos(pipe, r) \subseteq 0..(s1.asked[r] - 1)
                 /\ PinPipePos(pipe, r) \subseteq 0..(s1.asked[r] - 1)
                 /\ AllocAnsPos(cqq2, r) \subseteq 0..(s1.asked[r] - 1)
                 /\ PinAnsFullPos(cqq2, r) \subseteq 0..(s1.asked[r] - 1)
                 /\ FullAnsPos(cqq2, r) \subseteq 0..(s1.asked[r] - 1)
                 /\ s1.know[r] \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                     \cup AllocAnsPos(cqq2, r) \cup PinAnsFullPos(cqq2, r)) = {}
                 /\ AllocAnsPos(cqq2, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                               \cup PinAnsFullPos(cqq2, r)) = {}
                 /\ PinAnsFullPos(cqq2, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)) = {}
                 /\ (\A i, j \in 1..Len(cqq2) :
                       i # j /\ cqq2[i].t = "allocated" /\ cqq2[j].t = "allocated"
                       /\ cqq2[i].q.r = r /\ cqq2[j].q.r = r =>
                          Positions(cqq2[i].q.at, cqq2[i].q.n) \cap Positions(cqq2[j].q.at, cqq2[j].q.n) = {})
                 /\ (\A i \in 0..(s1.hit[r] - 1) : i \in s1.know[r])
                 /\ (((\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = r)
                      \/ (\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r)) => s1.hit[r] = 0)
                 /\ ((~\E a \in Elems(cqq2) : a.t = "full" /\ a.q.r = r) =>
                       \A i \in s1.exp[r]..(s1.asked[r] - 1) :
                          i \in s1.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(cqq2, r))
                 /\ (\A i \in s1.hit[r]..(s1.exp[r] - 1) : i \notin s1.know[r])
                 /\ (s1.hit[r]..(s1.exp[r] - 1)) \cap (AllocPipePos(pipe, r) \cup AllocAnsPos(cqq2, r)) = {}
                 /\ (\A i \in Pos :
                       CASE i \in s1.know[r] ->
                              IF i < s1.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                         [] i \in AllocAnsPos(cqq2, r) -> pp.pos[r][i] = Priv
                         [] i \in PinAnsPos(cqq2, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                         [] OTHER -> pp.pos[r][i] = None)
            BY ONLY <4>1, Zenon DEF ReqAdmInv
          <5>2a. /\ ~s2.det[r] /\ s2.comp[r] = 0 /\ s2.shr[r] = 0 /\ ~s2.infl[r]
                 /\ s2.exp[r] <= Prompt[r] - 1 /\ s2.hit[r] <= s2.exp[r]
                 /\ s2.asked[r] >= s2.exp[r] + 1 /\ s2.asked[r] <= Total[r]
                 /\ s2.pend[r] = CountAllocPinReq(pipe2, r) + CountAllocPinAns(cqq2, r)
                 /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer :
                       qq.t \in {"detach", "commit"} /\ qq.r = r
                 /\ ~\E a \in Elems(cqq2) : a.q.t \in {"detach", "commit"} /\ a.q.r = r
                 /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => pipe2[i].n = s2.exp[r])
                 /\ (\A i \in 1..Len(cqq2) : cqq2[i].t = "pinned" /\ cqq2[i].q.r = r =>
                       cqq2[i].q.n = s2.exp[r] /\ cqq2[i].m <= cqq2[i].q.n)
                 /\ ~\E i, j \in 1..Len(cqq2) : i # j /\ cqq2[i].t = "pinned" /\ cqq2[j].t = "pinned"
                                                /\ cqq2[i].q.r = r /\ cqq2[j].q.r = r
                 /\ ~(\E qq \in Elems(pipe2) : qq.t = "pin" /\ qq.r = r)
                    \/ ~(\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r)
                 /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                       /\ ~\E a \in Elems(cqq2) : a.t \in {"allocated", "full"} /\ a.q.r = r
                       /\ \A i, j \in 1..Len(pipe2) :
                             pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j)
                 /\ (\A i, j \in 1..Len(cqq2) :
                       cqq2[i].t = "pinned" /\ cqq2[i].q.r = r /\ cqq2[j].t \in {"allocated", "full"} /\ cqq2[j].q.r = r => i < j)
            BY ONLY <5>0r, <5>1a, <2>1, <2>4, <3>0, <4>3
          <5>2b. /\ s2.know[r] \subseteq 0..(s2.asked[r] - 1)
                 /\ AllocPipePos(pipe2, r) \subseteq 0..(s2.asked[r] - 1)
                 /\ PinPipePos(pipe2, r) \subseteq 0..(s2.asked[r] - 1)
                 /\ AllocAnsPos(cqq2, r) \subseteq 0..(s2.asked[r] - 1)
                 /\ PinAnsFullPos(cqq2, r) \subseteq 0..(s2.asked[r] - 1)
                 /\ FullAnsPos(cqq2, r) \subseteq 0..(s2.asked[r] - 1)
                 /\ s2.know[r] \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)
                                     \cup AllocAnsPos(cqq2, r) \cup PinAnsFullPos(cqq2, r)) = {}
                 /\ AllocAnsPos(cqq2, r) \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)
                                               \cup PinAnsFullPos(cqq2, r)) = {}
                 /\ PinAnsFullPos(cqq2, r) \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)) = {}
                 /\ (\A i, j \in 1..Len(cqq2) :
                       i # j /\ cqq2[i].t = "allocated" /\ cqq2[j].t = "allocated"
                       /\ cqq2[i].q.r = r /\ cqq2[j].q.r = r =>
                          Positions(cqq2[i].q.at, cqq2[i].q.n) \cap Positions(cqq2[j].q.at, cqq2[j].q.n) = {})
                 /\ (\A i \in 0..(s2.hit[r] - 1) : i \in s2.know[r])
                 /\ (((\E qq \in Elems(pipe2) : qq.t = "pin" /\ qq.r = r)
                      \/ (\E a \in Elems(cqq2) : a.t = "pinned" /\ a.q.r = r)) => s2.hit[r] = 0)
                 /\ ((~\E a \in Elems(cqq2) : a.t = "full" /\ a.q.r = r) =>
                       \A i \in s2.exp[r]..(s2.asked[r] - 1) :
                          i \in s2.know[r] \cup AllocPipePos(pipe2, r) \cup AllocAnsPos(cqq2, r))
                 /\ (\A i \in s2.hit[r]..(s2.exp[r] - 1) : i \notin s2.know[r])
                 /\ (s2.hit[r]..(s2.exp[r] - 1)) \cap (AllocPipePos(pipe2, r) \cup AllocAnsPos(cqq2, r)) = {}
                 /\ (\A i \in Pos :
                       CASE i \in s2.know[r] ->
                              IF i < s2.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                         [] i \in AllocAnsPos(cqq2, r) -> pp.pos[r][i] = Priv
                         [] i \in PinAnsPos(cqq2, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                         [] OTHER -> pp.pos[r][i] = None)
            BY ONLY <5>0r, <5>1b, <2>1, <2>4, <4>3
          <5> QED BY ONLY <5>2a, <5>2b, Zenon DEF ReqAdmInv
        <4> QED BY ONLY <4>2, <4>3
      <3>5. \A r \in Req : s2.st[r] \in {"run", "drop"} => ReqRunInv(s2, pp, xx, pipe2, cqq2, r)
        <4> SUFFICES ASSUME NEW r \in Req, s2.st[r] \in {"run", "drop"}
                     PROVE  ReqRunInv(s2, pp, xx, pipe2, cqq2, r) OBVIOUS
        <4>0. \A r1 \in Req : ss.st[r1] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r1)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>1. End(s1, r) = End(ss, r) BY ONLY <2>s1a0, EndCong, r \in Req
        <4>2. ReqRunInv(s1, pp, xx, pipe, cqq2, r)
          BY ONLY <4>0, <4>1, <1>a, <1>4, <2>s1a, <2>s1a0, <2>s1b0, cqq # <<>>, r \in Req, s2.st[r] \in {"run", "drop"}, ReqRunTailSame
        <4>3. CASE ~addsStore
          BY ONLY <4>2, <4>3, <2>4, <2>s1a, <2>s1a0, <2>s1b, <2>s1b0, <3>1, <4>1, r \in Req, ReqRunCong
        <4>4. CASE addsStore
          <5>0r. /\ (s2.det[r] <=> s1.det[r]) /\ s2.shr[r] = s1.shr[r] /\ s2.comp[r] = s1.comp[r]
                 /\ s2.asked[r] = s1.asked[r] /\ s2.know[r] = s1.know[r]
                 /\ End(s2, r) = End(s1, r)
                 /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
            BY ONLY <2>s1a, <2>s1a0, <2>s1b, <2>s1b0, <3>1, <4>1, r \in Req, Zenon
          <5> QED BY ONLY <4>2, <4>4, <5>0r, <2>1, <2>4, <3>0 DEF ReqRunInv
        <4> QED BY ONLY <4>3, <4>4
      <3> QED BY ONLY <1>0, <2>s1a, <2>s1b, <3>2, <3>3, <3>4, <3>5, Zenon DEF OwnerInvAt, pipe2
    <2>7. StaleMidAt(s2, pp, sqq, cqq2, h2)
      <3>vp. /\ (\A k \in Keys : k # k0 => s2.vPin[k] = ss.vPin[k])
             /\ s2.vPin[k0] = (IF c.t = "committed" /\ ss.st[r0] = "run" THEN ss.vPin[k0] \cup {r0} ELSE ss.vPin[k0])
             /\ (\A k \in Keys : ss.vPin[k] \subseteq s2.vPin[k])
             /\ (c.t = "committed" => s2.vC = ss.vC \cup {k0})
             /\ (c.t # "committed" => s2.vC = ss.vC)
        BY ONLY <1>0, <2>1, <2>s1c0, <2>s1c DEF SchedTypeInvAt, SchedCacheType
      <3>1. LastVictims(pp.inst, pipe2) = s2.vInst
        <4>0. LastVictims(pp.inst, pipe) = ss.vInst BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. CASE ~addsStore BY ONLY <4>0, <2>s1c, <2>4, <4>1
        <4>2. CASE addsStore
          <5>1. pipe \in Seq(AllReqs) BY ONLY <2>4
          <5>2. LastVictims(pp.inst, Append(pipe, stQ)) = LastVictims(pp.inst, pipe)
            BY ONLY <2>1, <5>1, LastVictimsAppend
          <5> QED BY ONLY <4>0, <2>s1c, <2>4, <4>2, <5>2
        <4> QED BY ONLY <4>1, <4>2
      <3>2. \A k \in Elems(s2.vOrd) : \A r \in s2.vPin[k] : r \in pp.pins[k]
        <4>0. /\ (\A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k])
              /\ (\A a \in Elems(cqq) : a.t = "committed" /\ ss.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. Elems(s2.vOrd) \subseteq Keys BY ONLY <2>3, ElemsSubset
        <4> QED BY ONLY <4>0, <4>1, <1>a, <1>4, <2>1, <2>3, <3>vp
      <3>3. \A qq \in Elems(pipe2) :
              qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                 qq.r \in s2.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s2.vOrd)
        <4>0. \A qq \in Elems(pipe) : qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                 qq.r \in ss.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(ss.vOrd)
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. \A qq \in Elems(pipe) : qq.t = "pin" => \A j \in 0..(qq.n - 1) : KeyAt(qq.r, j) \in Keys
          BY ONLY <1>0, PinPipeKeys
        <4> QED BY ONLY <4>0, <4>1, <2>1, <2>3, <2>4, <3>vp
      <3>4. \A idx \in 1..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s2, h2, pipe2[idx].r) /\ idx > Len(sqq) =>
                 \A k \in Elems(LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1))) \cap Evictable(pp) :
                    s2.vPin[k] = {} /\ (k \in Elems(s2.vOrd)
                        \/ \E j2 \in 1..Len(cqq2) :
                              cqq2[j2].t = "committed" /\ cqq2[j2].q.k = k
                              /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe2), pipe2[idx].t = "alloc",
                            FreshAt(s2, h2, pipe2[idx].r), idx > Len(sqq),
                            NEW k \in Elems(LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1))) \cap Evictable(pp)
                     PROVE  s2.vPin[k] = {} /\ (k \in Elems(s2.vOrd)
                            \/ \E j2 \in 1..Len(cqq2) :
                                  cqq2[j2].t = "committed" /\ cqq2[j2].q.k = k
                                  /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
        <4>0a. \A a \in Elems(cqq) : a.t = "committed" /\ ss.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k]
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>0b. \A i \in 1..Len(pipe) :
                 pipe[i].t = "alloc" /\ FreshAt(ss, hh, pipe[i].r) =>
                    LET H == LastVictims(pp.inst, SubSeq(pipe, 1, i - 1)) IN
                    /\ SumSeq(SubSeq(pipe, 1, i), AllocN)
                       <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                    /\ \A j \in 1..(i - 1) :
                          pipe[j].t = "pin" =>
                             \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                    /\ (i > Len(sqq) =>
                           /\ \A k00 \in Elems(H) \cap Evictable(pp) :
                                 /\ ss.vPin[k00] = {}
                                 /\ (k00 \in Elems(ss.vOrd)
                                     \/ \E j2 \in 1..Len(cqq) :
                                           /\ cqq[j2].t = "committed"
                                           /\ cqq[j2].q.k = k00
                                           /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
                           /\ \A j \in 1..Len(cqq), k00 \in pp.cached :
                                 AnsDropsKey(cqq[j], k00) =>
                                    \E j2 \in (j + 1)..Len(cqq) :
                                       /\ cqq[j2].t = "committed"
                                       /\ cqq[j2].q.k = k00
                                       /\ (k00 \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. idx \in 1..Len(pipe) /\ pipe[idx] = pipe2[idx] /\ SubSeq(pipe2, 1, idx - 1) = SubSeq(pipe, 1, idx - 1)
          <5>1. CASE ~addsStore BY ONLY <2>4, <5>1, idx \in 1..Len(pipe2)
          <5>2. CASE addsStore BY ONLY <2>1, <2>4, <5>2, idx \in 1..Len(pipe2), pipe2[idx].t = "alloc"
          <5> QED BY ONLY <5>1, <5>2
        <4>1b. FreshAt(ss, hh, pipe[idx].r)
          BY ONLY <2>s1a, <2>h2, <4>1, FreshAt(s2, h2, pipe2[idx].r) DEF FreshAt
        <4>2. ss.vPin[k] = {} /\ (k \in Elems(ss.vOrd)
              \/ \E j2 \in 1..Len(cqq) :
                    cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"})
          BY ONLY <4>0b, <4>1, <4>1b, pipe2[idx].t = "alloc", idx > Len(sqq),
                  k \in Elems(LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1))) \cap Evictable(pp)
        <4>3. s2.vPin[k] = {}
          <5>1. k \in Keys /\ pp.pins[k] = {}
            BY ONLY <1>0, k \in Elems(LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1))) \cap Evictable(pp) DEF Evictable, SchedTypeInvAt, PoolType
          <5> QED BY ONLY <4>0a, <1>a, <3>vp, <4>2, <5>1
        <4>4. CASE k \in Elems(ss.vOrd)
          BY ONLY <2>3, <4>3, <4>4
        <4>5. CASE k \notin Elems(ss.vOrd)
          <5>1. PICK j2 \in 1..Len(cqq) : cqq[j2].t = "committed" /\ cqq[j2].q.k = k /\ ss.st[cqq[j2].q.r] \in {"wait", "done"}
            BY ONLY <4>2, <4>5
          <5>2. CASE j2 = 1
            BY ONLY <1>a, <2>3, <4>2, <4>3, <5>1, <5>2
          <5>3. CASE j2 > 1
            <6>1. j2 - 1 \in 1..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <5>1, <5>3
            <6> QED BY ONLY <2>s1a, <4>3, <5>1, <6>1
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4> QED BY ONLY <4>4, <4>5
      <3>5. \A i \in 2..Len(s2.held) : s2.held[i].t # "victims"
        <4>0. \A i \in 2..Len(ss.held) : ss.held[i].t # "victims" BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. ss.held \in Seq(AllReqs) /\ Len(ss.held) \in Nat BY ONLY <1>0, LenProperties DEF SchedTypeInvAt, SchedCtrlType
        <4>2. CASE ~addsStore BY ONLY <4>0, <2>s1e, <4>2
        <4>3. CASE addsStore BY ONLY <4>0, <4>1, <2>1, <2>s1e, <4>3, AppendProperties
        <4> QED BY ONLY <4>2, <4>3
      <3>6a. /\ LastDoneVictims(s2.vLive, cqq2) = pp.inst
             /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
             /\ Elems(s2.vOrd) \subseteq s2.vC
             /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
             /\ (\A a \in Elems(cqq2) :
                   a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                      a.q.r \in s2.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s2.vOrd))
        <4>0. /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
              /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ Elems(ss.vOrd) \subseteq ss.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A a \in Elems(cqq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in ss.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(ss.vOrd))
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. \A a \in Elems(cqq2) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) : KeyAt(a.q.r, j) \in Keys
          <5>1. \A a \in Elems(cqq) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) : KeyAt(a.q.r, j) \in Keys
            BY ONLY <1>0, PinnedAnsKeys
          <5> QED BY ONLY <5>1, <1>a
        <4>2. \A a \in Elems(cqq2) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                a.q.r \in s2.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s2.vOrd)
          BY ONLY <4>0, <4>1, <1>a, <2>3, <3>vp
        <4> QED BY ONLY <4>0, <4>2, <1>a, <1>e, <1>4, <2>1, <2>s1c, <2>3, <2>4, <3>vp
      <3>6b. /\ (\A r \in Req : s2.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s2.vPin[k])
             /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
             /\ (\A a \in Elems(cqq2) :
                   a.t = "committed" /\ s2.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
             /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
             /\ ((\E r \in Req : h2.fullAt[r] > 0) => s2.stale)
             /\ (\A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => h2.fullAt[r] = 0)
             /\ (\A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s2, h2, a.q.r))
             /\ (\A a \in Elems(cqq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
        <4>0. /\ (\A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k])
              /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
              /\ (\A a \in Elems(cqq) :
                    a.t = "committed" /\ ss.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
              /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
              /\ ((\E r \in Req : hh.fullAt[r] > 0) => ss.stale)
              /\ (\A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0)
              /\ (\A a \in Elems(cqq) : a.t = "full" => ~FreshAt(ss, hh, a.q.r))
              /\ (\A a \in Elems(cqq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. (\A r : FreshAt(s2, h2, r) <=> FreshAt(ss, hh, r)) /\ (s2.stale <=> ss.stale)
          <5>1. \A r : FreshAt(s2, h2, r) <=> FreshAt(ss, hh, r) BY ONLY <2>s1a, <2>h2 DEF FreshAt
          <5>2. s2.stale <=> ss.stale BY ONLY <2>s1d, Zenon
          <5> QED BY ONLY <5>1, <5>2, Zenon
        <4>2. /\ (\A r \in Req : s2.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s2.vPin[k])
              /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
              /\ (\A a \in Elems(cqq2) :
                    a.t = "committed" /\ s2.st[a.q.r] \in {"run", "drop"} => a.q.r \in pp.pins[a.q.k])
              /\ (\A a \in Elems(cqq2) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
          BY ONLY <4>0, <1>a, <2>1, <2>s1a, <3>vp
        <4>3. /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
              /\ ((\E r \in Req : h2.fullAt[r] > 0) => s2.stale)
              /\ (\A r \in Req : s2.st[r] = "adm" /\ s2.exp[r] \in s2.know[r] => h2.fullAt[r] = 0)
              /\ (\A a \in Elems(cqq2) : a.t = "full" => ~FreshAt(s2, h2, a.q.r))
          BY ONLY <4>0, <4>1, <1>a, <2>s1a, <2>h2
        <4> QED BY ONLY <4>2, <4>3, Zenon
      <3>7. \A idx \in 1..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s2, h2, pipe2[idx].r) =>
                 LET H == LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ \A j \in 1..(idx - 1) :
                       pipe2[j].t = "pin" =>
                          \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sqq) =>
                        /\ \A k \in Elems(H) \cap Evictable(pp) :
                              /\ s2.vPin[k] = {}
                              /\ (k \in Elems(s2.vOrd)
                                  \/ \E j2 \in 1..Len(cqq2) :
                                        /\ cqq2[j2].t = "committed"
                                        /\ cqq2[j2].q.k = k
                                        /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
                        /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                              AnsDropsKey(cqq2[j], k) =>
                                 \E j2 \in (j + 1)..Len(cqq2) :
                                    /\ cqq2[j2].t = "committed"
                                    /\ cqq2[j2].q.k = k
                                    /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                   LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sqq) =>
                          \A j \in 1..Len(cqq), k \in pp.cached :
                             AnsDropsKey(cqq[j], k) =>
                                \E j2 \in (j + 1)..Len(cqq) :
                                   /\ cqq[j2].t = "committed"
                                   /\ cqq[j2].q.k = k
                                   /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe2), pipe2[idx].t = "alloc", FreshAt(s2, h2, pipe2[idx].r)
                     PROVE  LET H == LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                               <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                            /\ \A j \in 1..(idx - 1) :
                                  pipe2[j].t = "pin" =>
                                     \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sqq) =>
                                   /\ \A k \in Elems(H) \cap Evictable(pp) :
                                         /\ s2.vPin[k] = {}
                                         /\ (k \in Elems(s2.vOrd)
                                             \/ \E j2 \in 1..Len(cqq2) :
                                                   /\ cqq2[j2].t = "committed"
                                                   /\ cqq2[j2].q.k = k
                                                   /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
                                   /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                                         AnsDropsKey(cqq2[j], k) =>
                                            \E j2 \in (j + 1)..Len(cqq2) :
                                               /\ cqq2[j2].t = "committed"
                                               /\ cqq2[j2].q.k = k
                                               /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4> DEFINE H == LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1))
        <4>1. idx \in 1..Len(pipe) /\ pipe[idx] = pipe2[idx]
              /\ SubSeq(pipe2, 1, idx) = SubSeq(pipe, 1, idx)
              /\ SubSeq(pipe2, 1, idx - 1) = SubSeq(pipe, 1, idx - 1)
              /\ (\A j \in 1..(idx - 1) : pipe2[j] = pipe[j])
          <5>1. CASE ~addsStore BY ONLY <2>4, <5>1, idx \in 1..Len(pipe2)
          <5>2. CASE addsStore BY ONLY <2>1, <2>4, <5>2, idx \in 1..Len(pipe2), pipe2[idx].t = "alloc"
          <5> QED BY ONLY <5>1, <5>2
        <4>1b. FreshAt(ss, hh, pipe[idx].r)
          BY ONLY <2>s1a, <2>h2, <4>1, FreshAt(s2, h2, pipe2[idx].r) DEF FreshAt
        <4>2. /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
              /\ (\A j \in 1..(idx - 1) : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
              /\ (idx > Len(sqq) =>
                     \A j \in 1..Len(cqq), k \in pp.cached :
                        AnsDropsKey(cqq[j], k) =>
                           \E j2 \in (j + 1)..Len(cqq) :
                              /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
                              /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <4>0, <4>1, <4>1b, pipe2[idx].t = "alloc"
        <4>hH. HIDE DEF H
        <4>3a. idx > Len(sqq) =>
                 \A k \in Elems(H) \cap Evictable(pp) :
                    /\ s2.vPin[k] = {}
                    /\ (k \in Elems(s2.vOrd)
                        \/ \E j2 \in 1..Len(cqq2) :
                              /\ cqq2[j2].t = "committed"
                              /\ cqq2[j2].q.k = k
                              /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
          BY ONLY <3>4, idx \in 1..Len(pipe2), pipe2[idx].t = "alloc", FreshAt(s2, h2, pipe2[idx].r) DEF H
        <4>3b. idx > Len(sqq) =>
                 \A j \in 1..Len(cqq2), k \in pp.cached :
                    AnsDropsKey(cqq2[j], k) =>
                       \E j2 \in (j + 1)..Len(cqq2) :
                          /\ cqq2[j2].t = "committed"
                          /\ cqq2[j2].q.k = k
                          /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"})
          <5> SUFFICES ASSUME idx > Len(sqq), NEW j \in 1..Len(cqq2), NEW k \in pp.cached, AnsDropsKey(cqq2[j], k)
                       PROVE  \E j2 \in (j + 1)..Len(cqq2) :
                                 /\ cqq2[j2].t = "committed"
                                 /\ cqq2[j2].q.k = k
                                 /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"}) OBVIOUS
          <5>1. j + 1 \in 1..Len(cqq) /\ cqq[j + 1] = cqq2[j] BY ONLY <1>a, j \in 1..Len(cqq2)
          <5>2. PICK j2 \in (j + 2)..Len(cqq) :
                  /\ cqq[j2].t = "committed" /\ cqq[j2].q.k = k
                  /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"})
            BY ONLY <4>2, <5>1, idx > Len(sqq), k \in pp.cached, AnsDropsKey(cqq2[j], k)
          <5>3. j2 - 1 \in (j + 1)..Len(cqq2) /\ cqq2[j2 - 1] = cqq[j2] BY ONLY <1>a, <5>2
          <5> QED BY ONLY <2>s1a, <5>2, <5>3
        <4>3c. /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
               /\ (\A j \in 1..(idx - 1) : pipe2[j].t = "pin" => \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H))
          BY ONLY <4>1, <4>2
        <4>3ab. idx > Len(sqq) =>
                  /\ \A k \in Elems(H) \cap Evictable(pp) :
                        /\ s2.vPin[k] = {}
                        /\ (k \in Elems(s2.vOrd)
                            \/ \E j2 \in 1..Len(cqq2) :
                                  /\ cqq2[j2].t = "committed"
                                  /\ cqq2[j2].q.k = k
                                  /\ s2.st[cqq2[j2].q.r] \in {"wait", "done"})
                  /\ \A j \in 1..Len(cqq2), k \in pp.cached :
                        AnsDropsKey(cqq2[j], k) =>
                           \E j2 \in (j + 1)..Len(cqq2) :
                              /\ cqq2[j2].t = "committed"
                              /\ cqq2[j2].q.k = k
                              /\ (k \in Evictable(pp) => s2.st[cqq2[j2].q.r] \in {"wait", "done"})
          BY ONLY <4>3a, <4>3b, Zenon
        <4> QED BY ONLY <4>3ab, <4>3c, Zenon DEF H
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>5, <3>6a, <3>6b, <3>7, Zenon DEF StaleMidAt, pipe2
    <2>m. SchedMidInvAt(s2, pp, xx, sqq, cqq2, h2) BY ONLY <2>5a, <2>5b, <2>6, <2>7, Zenon DEF SchedMidInvAt
    <2>r. res[1] = s2 /\ res[2] = xx /\ res[3] = h2 BY ONLY <2>2
    <2> QED BY ONLY <2>r, <2>m, Zenon DEF res

  \* Case 5: `evicted`.
  <1>5. CASE c.t = "evicted"
    <2> DEFINE s1 == [s0 EXCEPT !.vC = @ \ c.keys, !.vOrd = DropAll(@, c.keys)]
    <2>1. q \in EvictReqs /\ c.keys \subseteq Keys /\ OkStore(c) = 0 /\ res = <<s1, xx, hh>>
      <3>1. c \in [t : {"evicted"}, q : EvictReqs, keys : SUBSET Keys] BY ONLY <1>a, <1>5, AllAnsTag
      <3>2. q \in EvictReqs /\ c.keys \subseteq Keys /\ OkStore(c) = 0 BY ONLY <3>1, <1>5 DEF OkStore
      <3>3. res = <<s1, xx, hh>> BY ONLY <1>5 DEF res, s1, s0, q, ApplyAnswer
      <3> QED BY ONLY <3>2, <3>3
    <2>s1a. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
            /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
      BY ONLY <1>0, <1>s0a DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
            /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
      BY ONLY <1>0, <1>s0b DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s1c. s1.vC = ss.vC \ c.keys /\ s1.vPin = ss.vPin /\ s1.vOrd = DropAll(ss.vOrd, c.keys)
            /\ s1.vInst = ss.vInst /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH
            /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
      BY ONLY <1>0, <1>s0c DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
            /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
      BY ONLY <1>0, <1>s0d DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
            /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
      BY ONLY <1>0, <1>s0e DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>h0. HIDE DEF s0, s1, res
    <2>2. s1.vOrd \in Seq(Keys) /\ DistinctSeq(s1.vOrd) /\ Elems(s1.vOrd) = Elems(ss.vOrd) \ c.keys
      BY ONLY <1>0, <2>s1c, DropAllProp DEF SchedTypeInvAt, SchedCacheType
    <2>3a. SchedTypeInvAt(s1, pp, xx, sqq, cqq2, hh)
      <3>1. SchedPosType(s1) BY ONLY <1>0, <2>s1a DEF SchedTypeInvAt, SchedPosType
      <3>2. SchedRunType(s1) BY ONLY <1>0, <2>s1b DEF SchedTypeInvAt, SchedRunType
      <3>3. SchedCacheType(s1) BY ONLY <1>0, <2>s1c, <2>2 DEF SchedTypeInvAt, SchedCacheType
      <3>4. SchedCapType(s1) BY ONLY <1>0, <2>s1d DEF SchedTypeInvAt, SchedCapType
      <3>5. SchedCtrlType(s1) BY ONLY <1>0, <1>b, <2>s1e DEF SchedTypeInvAt, SchedCtrlType
      <3>6. QueueType(s1, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <2>s1e DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6 DEF SchedTypeInvAt
    <2>3b. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, hh)
           /\ OutInvAt(s1, pp, sqq, cqq2) /\ StoreInvAt(s1, pp, sqq, cqq2, hh)
      <3>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <1>0, <1>b, <2>s1e DEF StampInvAt
      <3>2. ObsMidAt(s1, hh) BY ONLY <1>0, <2>s1d, <2>s1e, Zenon DEF ObsMidAt
      <3>3. OutInvAt(s1, pp, sqq, cqq2) BY ONLY <1>b, <2>s1e, Zenon DEF OutInvAt
      <3>4. StoreInvAt(s1, pp, sqq, cqq2, hh)
        <4>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
        <4> QED BY ONLY <1>0, <1>a, <1>5, <2>s1c, <2>s1e, <4>1, cqq # <<>>, StoreInvTailNoOp
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>4. OwnerInvAt(s1, pp, xx, sqq, cqq2)
      <3>0. s1.held = ss.held /\ (\A r \in Req : End(s1, r) = End(ss, r) /\ ~HasReq(q, r))
        BY ONLY <2>1, <2>s1a, <2>s1e, EndCong DEF HasReq, EvictReqs
      <3>1. \A r \in Req : s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqIdleTailSame
      <3>2. \A r \in Req : s1.st[r] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>5, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqAdmTailSame
      <3>3. \A r \in Req : s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>5, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqRunTailSame
      <3> QED BY ONLY <1>0, <2>s1a, <2>s1b, <3>0, <3>1, <3>2, <3>3, Zenon DEF OwnerInvAt
    <2>5. StaleMidAt(s1, pp, sqq, cqq2, hh)
      <3>1. Elems(s1.vOrd) \subseteq s1.vC
            /\ (\A k \in Elems(s1.vOrd) \ Elems(ss.vOrd) : s1.vPin[k] = {})
            /\ (\A k \in Elems(ss.vOrd) \ Elems(s1.vOrd) : k \in pp.cached => AnsDropsKey(c, k))
        <4>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
        <4> QED BY ONLY <4>0, <1>5, <2>2, <2>s1c DEF AnsDropsKey
      <3>2a. c.t # "committed" /\ ~(c.t = "done" /\ q.t = "victims") BY ONLY <1>5
      <3>2. /\ c.t # "committed"
            /\ s1.vLive = (IF c.t = "done" /\ q.t = "victims" THEN q.keys ELSE ss.vLive)
            /\ s1.vInst = ss.vInst /\ s1.vPin = ss.vPin /\ s1.st = ss.st /\ s1.exp = ss.exp
            /\ s1.know = ss.know /\ (ss.stale => s1.stale) /\ s1.held = ss.held
            /\ hh.env = hh.env /\ hh.fullAt = hh.fullAt
        BY ONLY <3>2a, <2>s1a, <2>s1c, <2>s1d, <2>s1e, Zenon, Zenon
      <3>3. StaleMidAt(ss, pp, sqq, cqq, hh) /\ cqq \in Seq(AllAns) BY ONLY <1>0, <1>a, Zenon
      <3> QED BY ONLY <3>1, <3>2, <3>3, cqq # <<>>, StaleMidTailSimple, Zenon
    <2>m. SchedMidInvAt(s1, pp, xx, sqq, cqq2, hh) BY ONLY <2>3a, <2>3b, <2>4, <2>5, Zenon DEF SchedMidInvAt
    <2>q. res[1] = s1 /\ res[2] = xx /\ res[3] = hh BY ONLY <2>1
    <2> QED BY ONLY <2>q, <2>m, Zenon DEF res

  \* Case 6: `listing`.
  <1>6. CASE c.t = "listing"
    <2> DEFINE known == s0.vC
               gone == known \ c.keys
               new == {k \in c.keys \ known : s0.vPin[k] = {}}
               s1 == [s0 EXCEPT !.vC = c.keys, !.vOrd = PrependKeys(DropAll(@, gone), new)]
               h1 == [hh EXCEPT !.lists = @ + 1]
    <2>1. q \in ListReqs /\ c.keys \subseteq Keys /\ OkStore(c) = 0 /\ res = <<s1, xx, h1>>
      <3>1. c \in [t : {"listing"}, q : ListReqs, keys : SUBSET Keys] BY ONLY <1>a, <1>6, AllAnsTag
      <3>2. q \in ListReqs /\ c.keys \subseteq Keys /\ OkStore(c) = 0 BY ONLY <3>1, <1>6 DEF OkStore
      <3>3a. res = ApplyListing(s0, xx, hh, c)
        <4>0. HIDE DEF known, gone, new, s1, h1
        <4> QED BY ONLY <1>6 DEF res, ApplyAnswer, s0, q
      <3>3b. ApplyListing(s0, xx, hh, c) = <<s1, xx, h1>>
        <4>0. HIDE DEF s0, res
        <4> QED BY ONLY DEF ApplyListing, s1, h1, known, gone, new
      <3> QED BY ONLY <3>2, <3>3a, <3>3b
    <2>s1a. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
            /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
      BY ONLY <1>0, <1>s0a DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
            /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
      BY ONLY <1>0, <1>s0b DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s1c. s1.vC = c.keys /\ s1.vPin = ss.vPin /\ s1.vOrd = PrependKeys(DropAll(ss.vOrd, gone), new)
            /\ s1.vInst = ss.vInst /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH
            /\ s1.refused = ss.refused /\ s1.stores = ss.stores
            /\ known = ss.vC /\ new = {k \in c.keys \ ss.vC : ss.vPin[k] = {}} /\ SchedCacheShape(s1)
      BY ONLY <1>0, <1>s0c DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
            /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
      BY ONLY <1>0, <1>s0d DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
            /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
      BY ONLY <1>0, <1>s0e DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>h1a. h1.ready = hh.ready /\ h1.formed = hh.formed /\ h1.answered = hh.answered
            /\ h1.defect = hh.defect /\ h1.loop = hh.loop /\ h1.storeLoop = hh.storeLoop
            /\ h1.spin = hh.spin /\ h1.fault = hh.fault /\ HistFlagShape(h1)
      BY ONLY <1>0 DEF SchedTypeInvAt, HistFlagType, HistFlagShape
    <2>h1b. h1.env = hh.env /\ h1.fullAt = hh.fullAt /\ h1.staleFulls = hh.staleFulls
            /\ h1.storeAt = hh.storeAt /\ h1.shortPins = hh.shortPins /\ h1.lists = hh.lists + 1
            /\ h1.duplicates = hh.duplicates /\ h1.fulls = hh.fulls /\ HistStatShape(h1)
      BY ONLY <1>0 DEF SchedTypeInvAt, HistStatType, HistStatShape
    <2>h0. HIDE DEF s0, s1, h1, res
    <2>2. s1.vOrd \in Seq(Keys) /\ DistinctSeq(s1.vOrd)
          /\ Elems(s1.vOrd) = (Elems(ss.vOrd) \ gone) \cup new
      <3>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
      <3>1. DropAll(ss.vOrd, gone) \in Seq(Keys) /\ DistinctSeq(DropAll(ss.vOrd, gone))
            /\ Elems(DropAll(ss.vOrd, gone)) = Elems(ss.vOrd) \ gone
        BY ONLY <1>0, DropAllProp DEF SchedTypeInvAt, SchedCacheType
      <3>2. new \subseteq Keys BY ONLY <2>1, <2>s1c
      <3>3. Elems(DropAll(ss.vOrd, gone)) \cap new = {}
        BY ONLY <3>0, <3>1, <2>s1c
      <3> QED BY ONLY <2>s1c, <3>1, <3>2, <3>3, PrependKeysProp
    <2>3a. SchedTypeInvAt(s1, pp, xx, sqq, cqq2, h1)
      <3>1. SchedPosType(s1) BY ONLY <1>0, <2>s1a DEF SchedTypeInvAt, SchedPosType
      <3>2. SchedRunType(s1) BY ONLY <1>0, <2>s1b DEF SchedTypeInvAt, SchedRunType
      <3>3. SchedCacheType(s1) BY ONLY <1>0, <2>1, <2>s1c, <2>2 DEF SchedTypeInvAt, SchedCacheType
      <3>4. SchedCapType(s1) BY ONLY <1>0, <2>s1d DEF SchedTypeInvAt, SchedCapType
      <3>5. SchedCtrlType(s1) BY ONLY <1>0, <1>b, <2>s1e DEF SchedTypeInvAt, SchedCtrlType
      <3>6. HistFlagType(h1) BY ONLY <1>0, <2>h1a DEF SchedTypeInvAt, HistFlagType
      <3>7. HistStatType(h1) BY ONLY <1>0, <2>h1b DEF SchedTypeInvAt, HistStatType
      <3>8. QueueType(s1, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <2>s1e DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <3>7, <3>8 DEF SchedTypeInvAt
    <2>3b. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, h1)
           /\ OutInvAt(s1, pp, sqq, cqq2) /\ StoreInvAt(s1, pp, sqq, cqq2, h1)
      <3>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <1>0, <1>b, <2>s1e DEF StampInvAt
      <3>2. ObsMidAt(s1, h1)
        <4>1. h1.fulls = hh.fulls BY ONLY <2>h1b, Zenon
        <4> QED BY ONLY <1>0, <2>s1d, <2>s1e, <2>h1a, <4>1, Zenon DEF ObsMidAt
      <3>3. OutInvAt(s1, pp, sqq, cqq2) BY ONLY <1>b, <2>s1e, Zenon DEF OutInvAt
      <3>4. StoreInvAt(s1, pp, sqq, cqq2, h1)
        <4>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
        <4> QED BY ONLY <1>0, <1>a, <1>6, <2>s1c, <2>s1e, <2>h1b, <4>1, cqq # <<>>, StoreInvTailNoOp
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>4. OwnerInvAt(s1, pp, xx, sqq, cqq2)
      <3>0. s1.held = ss.held /\ (\A r \in Req : End(s1, r) = End(ss, r) /\ ~HasReq(q, r))
        BY ONLY <2>1, <2>s1a, <2>s1e, EndCong DEF HasReq, ListReqs
      <3>1. \A r \in Req : s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqIdleTailSame
      <3>2. \A r \in Req : s1.st[r] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>6, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqAdmTailSame
      <3>3. \A r \in Req : s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>6, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqRunTailSame
      <3> QED BY ONLY <1>0, <2>s1a, <2>s1b, <3>0, <3>1, <3>2, <3>3, Zenon DEF OwnerInvAt
    <2>5. StaleMidAt(s1, pp, sqq, cqq2, h1)
      <3>1. Elems(s1.vOrd) \subseteq s1.vC
            /\ (\A k \in Elems(s1.vOrd) \ Elems(ss.vOrd) : s1.vPin[k] = {})
            /\ (\A k \in Elems(ss.vOrd) \ Elems(s1.vOrd) : k \in pp.cached => AnsDropsKey(c, k))
        <4>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
        <4> QED BY ONLY <4>0, <1>6, <2>2, <2>s1c DEF AnsDropsKey, gone
      <3>2a. c.t # "committed" /\ ~(c.t = "done" /\ q.t = "victims") BY ONLY <1>6
      <3>2. /\ c.t # "committed"
            /\ s1.vLive = (IF c.t = "done" /\ q.t = "victims" THEN q.keys ELSE ss.vLive)
            /\ s1.vInst = ss.vInst /\ s1.vPin = ss.vPin /\ s1.st = ss.st /\ s1.exp = ss.exp
            /\ s1.know = ss.know /\ (ss.stale => s1.stale) /\ s1.held = ss.held
            /\ h1.env = hh.env /\ h1.fullAt = hh.fullAt
        BY ONLY <3>2a, <2>s1a, <2>s1c, <2>s1d, <2>s1e, <2>h1b, Zenon, Zenon
      <3>3. StaleMidAt(ss, pp, sqq, cqq, hh) /\ cqq \in Seq(AllAns) BY ONLY <1>0, <1>a, Zenon
      <3> QED BY ONLY <3>1, <3>2, <3>3, cqq # <<>>, StaleMidTailSimple, Zenon
    <2>m. SchedMidInvAt(s1, pp, xx, sqq, cqq2, h1) BY ONLY <2>3a, <2>3b, <2>4, <2>5, Zenon DEF SchedMidInvAt
    <2>q. res[1] = s1 /\ res[2] = xx /\ res[3] = h1 BY ONLY <2>1
    <2> QED BY ONLY <2>q, <2>m, Zenon DEF res

  \* Case 7: `stored`.
  <1>7. CASE c.t = "stored"
    <2> DEFINE k0 == q.k
    <2>1. q \in StoreReqs /\ k0 \in Keys /\ c.ok \in BOOLEAN /\ c.host \in HostSnap /\ c.full \in BOOLEAN
      <3>1. c \in [t : {"stored"}, q : StoreReqs, ok : BOOLEAN, host : HostSnap, full : BOOLEAN]
        BY ONLY <1>a, <1>7, AllAnsTag
      <3>2. q \in StoreReqs /\ c.ok \in BOOLEAN /\ c.host \in HostSnap /\ c.full \in BOOLEAN BY ONLY <3>1
      <3> QED BY ONLY <3>2 DEF StoreReqs
    <2>1r. res = ApplyStored(s0, xx, hh, c)
      BY ONLY <1>7 DEF res, ApplyAnswer, s0, q
    <2>2. CASE c.ok
      <3> DEFINE s1 == [s0 EXCEPT !.vH = @ \cup {k0}, !.stores = @ + 1, !.refused[k0] = <<>>]
      <3>1. res = <<s1, xx, hh>> /\ OkStore(c) = 1
        <4>0. HIDE DEF s0, res
        <4>1. ApplyStored(s0, xx, hh, c) = <<s1, xx, hh>> BY ONLY <2>2 DEF ApplyStored, s1, k0, q
        <4>2. OkStore(c) = 1 BY ONLY <1>7, <2>2 DEF OkStore
        <4> QED BY ONLY <2>1r, <4>1, <4>2
      <3>s1a. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
              /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
        BY ONLY <1>0, <1>s0a DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
              /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
        BY ONLY <1>0, <1>s0b DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s1c. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
              /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH \cup {k0}
              /\ s1.refused = [ss.refused EXCEPT ![k0] = <<>>] /\ s1.stores = ss.stores + 1 /\ SchedCacheShape(s1)
        BY ONLY <1>0, <1>s0c DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
              /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
        BY ONLY <1>0, <1>s0d DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
              /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
        BY ONLY <1>0, <1>s0e DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>h0. HIDE DEF s0, s1, res
      <3>2a. SchedTypeInvAt(s1, pp, xx, sqq, cqq2, hh)
        <4>1. SchedPosType(s1) BY ONLY <1>0, <3>s1a DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(s1) BY ONLY <1>0, <3>s1b DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(s1) BY ONLY <1>0, <2>1, <3>s1c DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(s1) BY ONLY <1>0, <3>s1d DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(s1) BY ONLY <1>0, <1>b, <3>s1e DEF SchedTypeInvAt, SchedCtrlType
        <4>6. QueueType(s1, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <3>s1e DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6 DEF SchedTypeInvAt
      <3>2b. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, hh) /\ OutInvAt(s1, pp, sqq, cqq2)
        <4>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <1>0, <1>b, <3>s1e DEF StampInvAt
        <4>2. ObsMidAt(s1, hh) BY ONLY <1>0, <3>s1d, <3>s1e, Zenon DEF ObsMidAt
        <4>3. OutInvAt(s1, pp, sqq, cqq2) BY ONLY <1>b, <3>s1e, Zenon DEF OutInvAt
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>3. StoreInvAt(s1, pp, sqq, cqq2, hh)
        <4>1. ss.stores \in Nat /\ SumSeq(cqq2, OkStore) \in Nat
              /\ (\A i \in 1..Len(cqq2) : SumSeq(SubSeq(cqq2, 1, i - 1), OkStore) \in Nat)
              /\ (\A k \in Keys : ss.refused[k] # <<>> => ss.refused[k][1] \in Nat)
          <5>1. ss.stores \in Nat /\ (\A k \in Keys : ss.refused[k] # <<>> => ss.refused[k][1] \in Nat)
            BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
          <5>2. \A a \in AllAns : OkStore(a) \in Nat BY DEF OkStore
          <5>3. SumSeq(cqq2, OkStore) \in Nat
            <6>0. cqq2 \in Seq(AllAns) BY ONLY <1>a
            <6>1. HIDE DEF OkStore, cqq2
            <6> QED BY ONLY <6>0, <5>2, SumSeqNat, Isa
          <5>4. \A i \in 1..Len(cqq2) : SumSeq(SubSeq(cqq2, 1, i - 1), OkStore) \in Nat
            <6> SUFFICES ASSUME NEW i \in 1..Len(cqq2) PROVE SumSeq(SubSeq(cqq2, 1, i - 1), OkStore) \in Nat OBVIOUS
            <6>0. SubSeq(cqq2, 1, i - 1) \in Seq(AllAns) BY ONLY <1>a, i \in 1..Len(cqq2), SubSeqProp
            <6>1. HIDE DEF OkStore
            <6> QED BY ONLY <6>0, <5>2, SumSeqNat, Isa
          <5> QED BY ONLY <5>1, <5>3, <5>4
        <4>pt. s1.refused[k0] = <<>> /\ (\A k \in Keys : k # k0 => s1.refused[k] = ss.refused[k])
          BY ONLY <1>0, <2>1, <3>s1c DEF SchedTypeInvAt, SchedCacheType
        <4>2. s1.stores + SumSeq(cqq2, OkStore) = pp.hstores
          BY ONLY <1>0, <1>c, <3>1, <3>s1c, <4>1 DEF StoreInvAt
        <4>3. \A i \in 1..Len(cqq2) : cqq2[i].t = "stored" /\ ~cqq2[i].ok =>
                /\ cqq2[i].host[1] = s1.stores + SumSeq(SubSeq(cqq2, 1, i - 1), OkStore)
                /\ (cqq2[i].full => cqq2[i].host[2] = 0)
          BY ONLY <1>0, <1>a, <1>c, <3>1, <3>s1c, <4>1 DEF StoreInvAt
        <4>4. /\ (\A k \in Keys : hh.storeAt[k] # <<>> => hh.storeAt[k][1] <= pp.hstores)
              /\ (\A k \in Keys : s1.refused[k] # <<>> =>
                    /\ hh.storeAt[k] # <<>>
                    /\ s1.refused[k][1] = hh.storeAt[k][1]
                    /\ s1.refused[k][1] <= s1.stores
                    /\ (s1.refused[k][2] <= HostUnits => hh.storeAt[k][2] = 0))
          BY ONLY <1>0, <3>s1c, <4>1, <4>pt DEF StoreInvAt
        <4>5. /\ (\A i \in 1..Len(sqq \o s1.held) : (sqq \o s1.held)[i].t = "store" /\ (sqq \o s1.held)[i].again =>
                    /\ hh.storeAt[(sqq \o s1.held)[i].k] # <<>>
                    /\ (pp.hstores > hh.storeAt[(sqq \o s1.held)[i].k][1]
                        \/ (hh.storeAt[(sqq \o s1.held)[i].k][2] = 0 /\ pp.hfree > 0))
                    /\ ~\E j \in 1..Len(cqq2) : cqq2[j].t = "stored" /\ cqq2[j].q.k = (sqq \o s1.held)[i].k
                    /\ ~\E j \in 1..(i - 1) : (sqq \o s1.held)[j].t = "store" /\ (sqq \o s1.held)[j].k = (sqq \o s1.held)[i].k)
              /\ (\A i \in 1..Len(cqq2) : cqq2[i].t = "stored" /\ cqq2[i].q.again =>
                    /\ ~\E j \in 1..(i - 1) : cqq2[j].t = "stored" /\ cqq2[j].q.k = cqq2[i].q.k
                    /\ (~cqq2[i].ok => cqq2[i].host # hh.storeAt[cqq2[i].q.k]))
          BY ONLY <1>0, <1>a, <3>s1e DEF StoreInvAt
        <4> QED BY ONLY <4>2, <4>3, <4>4, <4>5, Zenon DEF StoreInvAt
      <3>4. OwnerInvAt(s1, pp, xx, sqq, cqq2)
        <4>0. s1.held = ss.held /\ (\A r \in Req : End(s1, r) = End(ss, r) /\ ~HasReq(q, r))
          BY ONLY <2>1, <3>s1a, <3>s1e, EndCong DEF HasReq, StoreReqs
        <4>1. \A r \in Req : s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>s1a, <3>s1b, <4>0, cqq # <<>>, ReqIdleTailSame
        <4>2. \A r \in Req : s1.st[r] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>7, <3>s1a, <3>s1b, <4>0, cqq # <<>>, ReqAdmTailSame
        <4>3. \A r \in Req : s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>7, <3>s1a, <3>s1b, <4>0, cqq # <<>>, ReqRunTailSame
        <4> QED BY ONLY <1>0, <3>s1a, <3>s1b, <4>0, <4>1, <4>2, <4>3, Zenon DEF OwnerInvAt
      <3>5. StaleMidAt(s1, pp, sqq, cqq2, hh)
        <4>0a. c.t # "committed" /\ ~(c.t = "done" /\ c.q.t = "victims") BY ONLY <1>7
        <4>0. /\ StaleMidAt(ss, pp, sqq, cqq, hh)
              /\ cqq \in Seq(AllAns) /\ c.t # "committed"
              /\ s1.vLive = (IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE ss.vLive)
              /\ s1.vInst = ss.vInst /\ s1.vPin = ss.vPin /\ s1.st = ss.st /\ s1.exp = ss.exp
              /\ s1.know = ss.know /\ (ss.stale => s1.stale) /\ s1.held = ss.held
              /\ hh.env = hh.env /\ hh.fullAt = hh.fullAt
          BY ONLY <1>0, <1>a, <4>0a, <3>s1a, <3>s1c, <3>s1d, <3>s1e, Zenon, Zenon
        <4>1. Elems(s1.vOrd) \subseteq s1.vC
              /\ (\A k \in Elems(s1.vOrd) \ Elems(ss.vOrd) : s1.vPin[k] = {})
              /\ (\A k \in Elems(ss.vOrd) \ Elems(s1.vOrd) : k \in pp.cached => AnsDropsKey(c, k))
          <5>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
          <5> QED BY ONLY <5>0, <3>s1c
        <4> QED BY ONLY <4>0, <4>1, cqq # <<>>, StaleMidTailSimple, Zenon
      <3>m. SchedMidInvAt(s1, pp, xx, sqq, cqq2, hh) BY ONLY <3>2a, <3>2b, <3>3, <3>4, <3>5, Zenon DEF SchedMidInvAt
      <3>r. res[1] = s1 /\ res[2] = xx /\ res[3] = hh BY ONLY <3>1
      <3> QED BY ONLY <3>r, <3>m, Zenon DEF res
    <2>3. CASE ~c.ok
      <3> DEFINE s1 == [s0 EXCEPT !.refused[k0] = <<s0.stores, IF c.full THEN s0.wH ELSE HostUnits + 1>>]
                 h1 == [hh EXCEPT !.storeLoop = @ \/ (q.again /\ hh.storeAt[k0] = c.host),
                                  !.storeAt[k0] = c.host]
      <3>1. res = <<s1, xx, h1>> /\ OkStore(c) = 0
            /\ c.host[1] = ss.stores /\ (c.full => c.host[2] = 0)
            /\ (q.again => c.host # hh.storeAt[k0]) /\ ~h1.storeLoop
        <4>1. SubSeq(cqq, 1, 0) = <<>> /\ SumSeq(<<>>, OkStore) = 0
          BY ONLY SubSeqEmpty, SumSeqEmpty, Isa
        <4>2. c.host[1] = ss.stores /\ (c.full => c.host[2] = 0)
          <5>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
          <5> QED BY ONLY <1>0, <1>a, <1>7, <2>3, <4>1, <5>1 DEF StoreInvAt
        <4>3. q.again => c.host # hh.storeAt[k0]
          BY ONLY <1>0, <1>a, <1>7, <2>3 DEF StoreInvAt
        <4>4. ~h1.storeLoop BY ONLY <1>0, <4>3 DEF h1, ObsMidAt, SchedTypeInvAt, HistFlagType, HistFlagShape
        <4>5. res = <<s1, xx, h1>> /\ OkStore(c) = 0
          <5>0. HIDE DEF s0, res
          <5>1. ApplyStored(s0, xx, hh, c) = <<s1, xx, h1>> BY ONLY <2>3 DEF ApplyStored, s1, h1, k0, q
          <5>2. OkStore(c) = 0 BY ONLY <1>7, <2>3 DEF OkStore
          <5> QED BY ONLY <2>1r, <5>1, <5>2
        <4> QED BY ONLY <4>2, <4>3, <4>4, <4>5
      <3>s1a. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
              /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
        BY ONLY <1>0, <1>s0a DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
              /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
        BY ONLY <1>0, <1>s0b DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s1c. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
              /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH
              /\ s1.refused = [ss.refused EXCEPT ![k0] = <<ss.stores, IF c.full THEN ss.wH ELSE HostUnits + 1>>]
              /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
        BY ONLY <1>0, <1>s0c, <1>s0d DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
              /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
        BY ONLY <1>0, <1>s0d DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
              /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
        BY ONLY <1>0, <1>s0e DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>h1a. h1.ready = hh.ready /\ h1.formed = hh.formed /\ h1.answered = hh.answered
              /\ h1.defect = hh.defect /\ h1.loop = hh.loop /\ h1.storeLoop = FALSE
              /\ h1.spin = hh.spin /\ h1.fault = hh.fault /\ HistFlagShape(h1)
        BY ONLY <1>0, <3>1 DEF SchedTypeInvAt, HistFlagType, HistFlagShape, ObsMidAt
      <3>h1b. h1.env = hh.env /\ h1.fullAt = hh.fullAt /\ h1.staleFulls = hh.staleFulls
              /\ h1.storeAt = [hh.storeAt EXCEPT ![k0] = c.host]
              /\ h1.shortPins = hh.shortPins /\ h1.lists = hh.lists
              /\ h1.duplicates = hh.duplicates /\ h1.fulls = hh.fulls /\ HistStatShape(h1)
        BY ONLY <1>0 DEF SchedTypeInvAt, HistStatType, HistStatShape
      <3>h0. HIDE DEF s0, s1, h1, res
      <3>2a. SchedTypeInvAt(s1, pp, xx, sqq, cqq2, h1)
        <4>0. ss.wH \in 0..HostUnits /\ ss.stores \in Nat
          BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCapType
        <4>1. SchedPosType(s1) BY ONLY <1>0, <3>s1a DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(s1) BY ONLY <1>0, <3>s1b DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(s1) BY ONLY <1>0, <2>1, <3>s1c, <4>0, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(s1) BY ONLY <1>0, <3>s1d DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(s1) BY ONLY <1>0, <1>b, <3>s1e DEF SchedTypeInvAt, SchedCtrlType
        <4>6. HistFlagType(h1) BY ONLY <1>0, <3>h1a DEF SchedTypeInvAt, HistFlagType
        <4>7. HistStatType(h1) BY ONLY <1>0, <2>1, <3>h1b DEF SchedTypeInvAt, HistStatType
        <4>8. QueueType(s1, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <3>s1e DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7, <4>8 DEF SchedTypeInvAt
      <3>2b. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, h1) /\ OutInvAt(s1, pp, sqq, cqq2)
        <4>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <1>0, <1>b, <3>s1e DEF StampInvAt
        <4>2. ObsMidAt(s1, h1)
          <5>1. h1.fulls = hh.fulls BY ONLY <3>h1b, Zenon
          <5> QED BY ONLY <1>0, <3>s1d, <3>s1e, <3>h1a, <5>1, Zenon DEF ObsMidAt
        <4>3. OutInvAt(s1, pp, sqq, cqq2) BY ONLY <1>b, <3>s1e, Zenon DEF OutInvAt
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>3. StoreInvAt(s1, pp, sqq, cqq2, h1)
        <4>1. ss.stores \in Nat /\ SumSeq(cqq2, OkStore) \in Nat
              /\ (\A i \in 1..Len(cqq2) : SumSeq(SubSeq(cqq2, 1, i - 1), OkStore) \in Nat)
              /\ ss.stores <= pp.hstores /\ c.host # <<>> /\ ss.wH \in 0..HostUnits
          <5>1. ss.stores \in Nat /\ ss.wH \in 0..HostUnits
            BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCapType
          <5>2. \A a \in AllAns : OkStore(a) \in Nat BY DEF OkStore
          <5>3. SumSeq(cqq2, OkStore) \in Nat
            <6>0. cqq2 \in Seq(AllAns) BY ONLY <1>a
            <6>1. HIDE DEF OkStore, cqq2
            <6> QED BY ONLY <6>0, <5>2, SumSeqNat, Isa
          <5>4. \A i \in 1..Len(cqq2) : SumSeq(SubSeq(cqq2, 1, i - 1), OkStore) \in Nat
            <6> SUFFICES ASSUME NEW i \in 1..Len(cqq2) PROVE SumSeq(SubSeq(cqq2, 1, i - 1), OkStore) \in Nat OBVIOUS
            <6>0. SubSeq(cqq2, 1, i - 1) \in Seq(AllAns) BY ONLY <1>a, i \in 1..Len(cqq2), SubSeqProp
            <6>1. HIDE DEF OkStore
            <6> QED BY ONLY <6>0, <5>2, SumSeqNat, Isa
          <5>5. ss.stores <= pp.hstores BY ONLY <1>0, <1>c, <3>1, <5>1, <5>3 DEF StoreInvAt
          <5>6. c.host # <<>> BY ONLY <2>1 DEF HostSnap
          <5> QED BY ONLY <5>1, <5>3, <5>4, <5>5, <5>6
        <4>pt. /\ s1.refused[k0] = <<ss.stores, IF c.full THEN ss.wH ELSE HostUnits + 1>>
               /\ (\A k \in Keys : k # k0 => s1.refused[k] = ss.refused[k])
               /\ h1.storeAt[k0] = c.host
               /\ (\A k \in Keys : k # k0 => h1.storeAt[k] = hh.storeAt[k])
          BY ONLY <1>0, <2>1, <3>s1c, <3>h1b DEF SchedTypeInvAt, SchedCacheType, HistStatType
        <4>2. /\ s1.stores + SumSeq(cqq2, OkStore) = pp.hstores
              /\ (\A i \in 1..Len(cqq2) : cqq2[i].t = "stored" /\ ~cqq2[i].ok =>
                    /\ cqq2[i].host[1] = s1.stores + SumSeq(SubSeq(cqq2, 1, i - 1), OkStore)
                    /\ (cqq2[i].full => cqq2[i].host[2] = 0))
          BY ONLY <1>0, <1>a, <1>c, <3>1, <3>s1c, <4>1 DEF StoreInvAt
        <4>3. /\ (\A k \in Keys : h1.storeAt[k] # <<>> => h1.storeAt[k][1] <= pp.hstores)
              /\ (\A k \in Keys : s1.refused[k] # <<>> =>
                    /\ h1.storeAt[k] # <<>>
                    /\ s1.refused[k][1] = h1.storeAt[k][1]
                    /\ s1.refused[k][1] <= s1.stores
                    /\ (s1.refused[k][2] <= HostUnits => h1.storeAt[k][2] = 0))
          BY ONLY <1>0, <2>1, <3>1, <3>s1c, <4>1, <4>pt, SchedAssumptions DEF Sizes, StoreInvAt
        <4>4. \A i \in 1..Len(sqq \o s1.held) : (sqq \o s1.held)[i].t = "store" /\ (sqq \o s1.held)[i].again =>
                /\ h1.storeAt[(sqq \o s1.held)[i].k] # <<>>
                /\ (pp.hstores > h1.storeAt[(sqq \o s1.held)[i].k][1]
                    \/ (h1.storeAt[(sqq \o s1.held)[i].k][2] = 0 /\ pp.hfree > 0))
                /\ ~\E j \in 1..Len(cqq2) : cqq2[j].t = "stored" /\ cqq2[j].q.k = (sqq \o s1.held)[i].k
                /\ ~\E j \in 1..(i - 1) : (sqq \o s1.held)[j].t = "store" /\ (sqq \o s1.held)[j].k = (sqq \o s1.held)[i].k
          <5>1. \A i \in 1..Len(pipe) : pipe[i].t = "store" => pipe[i].k \in Keys
            <6>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>2. \A i \in 1..Len(pipe) : pipe[i] \in AllReqs BY ONLY <6>1, ElementOfSeq
            <6> QED BY ONLY <6>2, AllReqsTag DEF StoreReqs
          <5> QED BY ONLY <1>0, <1>a, <1>7, <3>s1e, <4>pt, <5>1 DEF StoreInvAt
        <4>5. \A i \in 1..Len(cqq2) : cqq2[i].t = "stored" /\ cqq2[i].q.again =>
                /\ ~\E j \in 1..(i - 1) : cqq2[j].t = "stored" /\ cqq2[j].q.k = cqq2[i].q.k
                /\ (~cqq2[i].ok => cqq2[i].host # h1.storeAt[cqq2[i].q.k])
          <5>1. \A i \in 1..Len(cqq2) : cqq2[i].t = "stored" => cqq2[i].q.k \in Keys
            <6>1. \A i \in 1..Len(cqq2) : cqq2[i] \in AllAns BY ONLY <1>a, ElementOfSeq
            <6>2. \A i \in 1..Len(cqq2) : cqq2[i].t = "stored" => cqq2[i].q \in StoreReqs BY ONLY <6>1, AllAnsTag
            <6> QED BY ONLY <6>2 DEF StoreReqs
          <5> QED BY ONLY <1>0, <1>a, <1>7, <4>pt, <5>1 DEF StoreInvAt
        <4> QED BY ONLY <4>2, <4>3, <4>4, <4>5, Zenon DEF StoreInvAt
      <3>4. OwnerInvAt(s1, pp, xx, sqq, cqq2)
        <4>0. s1.held = ss.held /\ (\A r \in Req : End(s1, r) = End(ss, r) /\ ~HasReq(q, r))
          BY ONLY <2>1, <3>s1a, <3>s1e, EndCong DEF HasReq, StoreReqs
        <4>1. \A r \in Req : s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <3>s1a, <3>s1b, <4>0, cqq # <<>>, ReqIdleTailSame
        <4>2. \A r \in Req : s1.st[r] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>7, <3>s1a, <3>s1b, <4>0, cqq # <<>>, ReqAdmTailSame
        <4>3. \A r \in Req : s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          <5>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>7, <3>s1a, <3>s1b, <4>0, cqq # <<>>, ReqRunTailSame
        <4> QED BY ONLY <1>0, <3>s1a, <3>s1b, <4>0, <4>1, <4>2, <4>3, Zenon DEF OwnerInvAt
      <3>5. StaleMidAt(s1, pp, sqq, cqq2, h1)
        <4>0a. c.t # "committed" /\ ~(c.t = "done" /\ c.q.t = "victims") BY ONLY <1>7
        <4>0. /\ StaleMidAt(ss, pp, sqq, cqq, hh)
              /\ cqq \in Seq(AllAns) /\ c.t # "committed"
              /\ s1.vLive = (IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE ss.vLive)
              /\ s1.vInst = ss.vInst /\ s1.vPin = ss.vPin /\ s1.st = ss.st /\ s1.exp = ss.exp
              /\ s1.know = ss.know /\ (ss.stale => s1.stale) /\ s1.held = ss.held
              /\ h1.env = hh.env /\ h1.fullAt = hh.fullAt
          BY ONLY <1>0, <1>a, <4>0a, <3>s1a, <3>s1c, <3>s1d, <3>s1e, <3>h1b, Zenon, Zenon
        <4>1. Elems(s1.vOrd) \subseteq s1.vC
              /\ (\A k \in Elems(s1.vOrd) \ Elems(ss.vOrd) : s1.vPin[k] = {})
              /\ (\A k \in Elems(ss.vOrd) \ Elems(s1.vOrd) : k \in pp.cached => AnsDropsKey(c, k))
          <5>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
          <5> QED BY ONLY <5>0, <3>s1c
        <4> QED BY ONLY <4>0, <4>1, cqq # <<>>, StaleMidTailSimple, Zenon
      <3>m. SchedMidInvAt(s1, pp, xx, sqq, cqq2, h1) BY ONLY <3>2a, <3>2b, <3>3, <3>4, <3>5, Zenon DEF SchedMidInvAt
      <3>r. res[1] = s1 /\ res[2] = xx /\ res[3] = h1 BY ONLY <3>1
      <3> QED BY ONLY <3>r, <3>m, Zenon DEF res
    <2> QED BY ONLY <2>2, <2>3

  \* Case 8: `done` for `detach`.
  <1>8. CASE c.t = "done" /\ q.t = "detach"
    <2> DEFINE r0 == q.r
               s1 == [s0 EXCEPT !.det[r0] = FALSE]
    <2>1. q \in DetachReqs /\ r0 \in Req /\ OkStore(c) = 0 /\ res = <<s1, xx, hh>>
      <3>1. q \in DetachReqs BY ONLY <1>a, <1>8, AllReqsTag
      <3>2. r0 \in Req /\ OkStore(c) = 0 BY ONLY <3>1, <1>8 DEF DetachReqs, OkStore
      <3>3. res = <<s1, xx, hh>> BY ONLY <1>8 DEF res, s1, s0, q, ApplyAnswer
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2>s1a. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
            /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
      BY ONLY <1>0, <1>s0a DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
            /\ s1.adm = ss.adm /\ s1.det = [ss.det EXCEPT ![r0] = FALSE] /\ SchedRunShape(s1)
      BY ONLY <1>0, <1>s0b DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s1c. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
            /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
      BY ONLY <1>0, <1>s0c DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
            /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
      BY ONLY <1>0, <1>s0d DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
            /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
      BY ONLY <1>0, <1>s0e DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>h0. HIDE DEF s0, s1, res
    <2>2a. SchedTypeInvAt(s1, pp, xx, sqq, cqq2, hh)
      <3>1. SchedPosType(s1) BY ONLY <1>0, <2>s1a DEF SchedTypeInvAt, SchedPosType
      <3>2. SchedRunType(s1) BY ONLY <1>0, <2>1, <2>s1b DEF SchedTypeInvAt, SchedRunType
      <3>3. SchedCacheType(s1) BY ONLY <1>0, <2>s1c DEF SchedTypeInvAt, SchedCacheType
      <3>4. SchedCapType(s1) BY ONLY <1>0, <2>s1d DEF SchedTypeInvAt, SchedCapType
      <3>5. SchedCtrlType(s1) BY ONLY <1>0, <1>b, <2>s1e DEF SchedTypeInvAt, SchedCtrlType
      <3>6. QueueType(s1, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <2>s1e DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6 DEF SchedTypeInvAt
    <2>2b. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, hh)
           /\ OutInvAt(s1, pp, sqq, cqq2) /\ StoreInvAt(s1, pp, sqq, cqq2, hh)
      <3>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <1>0, <1>b, <2>s1e DEF StampInvAt
      <3>2. ObsMidAt(s1, hh) BY ONLY <1>0, <2>s1d, <2>s1e, Zenon DEF ObsMidAt
      <3>3. OutInvAt(s1, pp, sqq, cqq2) BY ONLY <1>b, <2>s1e, Zenon DEF OutInvAt
      <3>4. StoreInvAt(s1, pp, sqq, cqq2, hh)
        <4>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
        <4> QED BY ONLY <1>0, <1>a, <1>8, <2>s1c, <2>s1e, <4>1, cqq # <<>>, StoreInvTailNoOp
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>3. OwnerInvAt(s1, pp, xx, sqq, cqq2)
      <3>0. s1.held = ss.held /\ (\A r \in Req : End(s1, r) = End(ss, r))
        BY ONLY <2>s1a, <2>s1e, EndCong
      <3>pt. s1.det[r0] = FALSE /\ (\A r \in Req : r # r0 => s1.det[r] = ss.det[r])
        BY ONLY <1>0, <2>1, <2>s1b DEF SchedTypeInvAt, SchedRunType
      <3>1. ss.st[r0] \in {"wait", "done"} /\ ss.det[r0]
        <4>1. ss.st[r0] \in {"wait", "adm", "run", "drop", "done"} BY ONLY <1>0, <2>1 DEF SchedTypeInvAt, SchedPosType
        <4>2a. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r) BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>2. ss.st[r0] # "adm"
          <5> SUFFICES ASSUME ss.st[r0] = "adm" PROVE FALSE OBVIOUS
          <5>1. ~\E a \in Elems(cqq) : a.q.t \in {"detach", "commit"} /\ a.q.r = r0
            BY ONLY <4>2a, <2>1, ss.st[r0] = "adm", Zenon DEF ReqAdmInv
          <5> QED BY ONLY <5>1, <1>a, <1>8
        <4>3a. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r) BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>3. ss.st[r0] \notin {"run", "drop"}
          <5> SUFFICES ASSUME ss.st[r0] \in {"run", "drop"} PROVE FALSE OBVIOUS
          <5>1. ~\E a \in Elems(cqq) : a.q.t = "detach" /\ a.q.r = r0
            BY ONLY <4>3a, <2>1, ss.st[r0] \in {"run", "drop"}, Zenon DEF ReqRunInv
          <5> QED BY ONLY <5>1, <1>a, <1>8
        <4>4. ss.st[r0] \in {"wait", "done"} BY ONLY <4>1, <4>2, <4>3
        <4>5a. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r) BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>5. ss.det[r0] BY ONLY <4>5a, <1>a, <1>8, <2>1, <4>4 DEF ReqIdleInv, HasReq
        <4> QED BY ONLY <4>4, <4>5
      <3>2. /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(qq, r0)
            /\ ~\E a \in Elems(cqq2) : HasReq(a.q, r0)
            /\ \A i \in Pos : pp.pos[r0][i] = None
        <4>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>1. DetachLoc(pp, xx, pipe, cqq, r0) BY ONLY <4>0, <2>1, <3>1 DEF ReqIdleInv
        <4>2. PICK d \in 1..Len(cqq) :
                /\ cqq[d].t = "done" /\ cqq[d].q.t = "detach" /\ cqq[d].q.r = r0
                /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(qq, r0)
                /\ ~\E j \in 1..Len(cqq) : j # d /\ cqq[j].q.t = "detach" /\ cqq[j].q.r = r0
                /\ ~\E j \in (d + 1)..Len(cqq) : HasReq(cqq[j].q, r0)
                /\ \A i \in Pos : pp.pos[r0][i] = None
          BY ONLY <1>a, <1>8, <4>1 DEF DetachLoc
        <4>3. d = 1 BY ONLY <1>a, <1>8, <4>2
        <4>4. ~\E a \in Elems(cqq2) : HasReq(a.q, r0)
          <5> SUFFICES ASSUME NEW a \in Elems(cqq2), HasReq(a.q, r0) PROVE FALSE OBVIOUS
          <5>1. PICK j \in 1..Len(cqq2) : cqq2[j] = a BY DEF Elems
          <5>2. j + 1 \in 2..Len(cqq) /\ cqq[j + 1] = a BY ONLY <1>a, <5>1
          <5> QED BY ONLY <4>2, <4>3, <5>2, HasReq(a.q, r0)
        <4> QED BY ONLY <4>2, <4>4
      <3>3. \A r \in Req : r # r0 => ~HasReq(q, r)
        BY ONLY <1>8 DEF HasReq
      <3>4. \A r \in Req : s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>1. ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r0)
          <5>1. ReqIdleInv(ss, pp, xx, pipe, cqq, r0) BY ONLY <4>0, <2>1, <3>1
          <5> QED BY ONLY <5>1, <3>0, <3>pt, <3>2, <2>s1a, <2>s1b DEF ReqIdleInv
        <4>2. \A r \in Req : r # r0 /\ s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
          BY ONLY <4>0, <1>a, <2>s1a, <2>s1b, <3>0, <3>pt, <3>3, cqq # <<>>, ReqIdleTailSame
        <4> QED BY ONLY <4>1, <4>2
      <3>5. \A r \in Req : s1.st[r] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>8, <3>1, <2>s1a, <2>s1b, <3>0, <3>pt, cqq # <<>>, ReqAdmTailSame
      <3>6. \A r \in Req : s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>8, <3>1, <2>s1a, <2>s1b, <3>0, <3>pt, cqq # <<>>, ReqRunTailSame
      <3> QED BY ONLY <1>0, <2>s1a, <2>s1b, <3>0, <3>4, <3>5, <3>6, Zenon DEF OwnerInvAt
    <2>4. StaleMidAt(s1, pp, sqq, cqq2, hh)
      <3>0a. c.t # "committed" /\ ~(c.t = "done" /\ c.q.t = "victims") BY ONLY <1>8
      <3>0. /\ StaleMidAt(ss, pp, sqq, cqq, hh)
            /\ cqq \in Seq(AllAns) /\ c.t # "committed"
            /\ s1.vLive = (IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE ss.vLive)
            /\ s1.vInst = ss.vInst /\ s1.vPin = ss.vPin /\ s1.st = ss.st /\ s1.exp = ss.exp
            /\ s1.know = ss.know /\ (ss.stale => s1.stale) /\ s1.held = ss.held
            /\ hh.env = hh.env /\ hh.fullAt = hh.fullAt
        BY ONLY <1>0, <1>a, <3>0a, <2>s1a, <2>s1c, <2>s1d, <2>s1e, Zenon, Zenon
      <3>1. Elems(s1.vOrd) \subseteq s1.vC
            /\ (\A k \in Elems(s1.vOrd) \ Elems(ss.vOrd) : s1.vPin[k] = {})
            /\ (\A k \in Elems(ss.vOrd) \ Elems(s1.vOrd) : k \in pp.cached => AnsDropsKey(c, k))
        <4>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
        <4> QED BY ONLY <4>0, <2>s1c
      <3> QED BY ONLY <3>0, <3>1, cqq # <<>>, StaleMidTailSimple, Zenon
    <2>m. SchedMidInvAt(s1, pp, xx, sqq, cqq2, hh) BY ONLY <2>2a, <2>2b, <2>3, <2>4, Zenon DEF SchedMidInvAt
    <2>r. res[1] = s1 /\ res[2] = xx /\ res[3] = hh BY ONLY <2>1
    <2> QED BY ONLY <2>r, <2>m, Zenon DEF res

  \* Case 9: `done` for `victims`.
  <1>9. CASE c.t = "done" /\ q.t = "victims"
    <2> DEFINE s1 == [s0 EXCEPT !.vLive = q.keys]
    <2>1. q \in VictimsReqs /\ q.keys \in Seq(Keys) /\ OkStore(c) = 0 /\ res = <<s1, xx, hh>>
      <3>1. q \in VictimsReqs BY ONLY <1>a, <1>9, AllReqsTag
      <3>2. q.keys \in Seq(Keys) /\ OkStore(c) = 0 BY ONLY <3>1, <1>9 DEF VictimsReqs, OkStore
      <3>3. res = <<s1, xx, hh>> BY ONLY <1>9 DEF res, s1, s0, q, ApplyAnswer
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2>2. DistinctSeq(q.keys)
      <3>0. \A a \in Elems(cqq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
        BY ONLY <1>0, Zenon DEF StaleMidAt
      <3> QED BY ONLY <3>0, <1>a, <1>9
    <2>s1a. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
            /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
      BY ONLY <1>0, <1>s0a DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s1b. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
            /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
      BY ONLY <1>0, <1>s0b DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s1c. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
            /\ s1.vLive = q.keys /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
      BY ONLY <1>0, <1>s0c DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s1d. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
            /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
      BY ONLY <1>0, <1>s0d DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s1e. s1.held = ss.held /\ s1.out = s0.out /\ s1.preempts = ss.preempts
            /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
      BY ONLY <1>0, <1>s0e DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>h0. HIDE DEF s0, s1, res
    <2>3a. SchedTypeInvAt(s1, pp, xx, sqq, cqq2, hh)
      <3>1. SchedPosType(s1) BY ONLY <1>0, <2>s1a DEF SchedTypeInvAt, SchedPosType
      <3>2. SchedRunType(s1) BY ONLY <1>0, <2>s1b DEF SchedTypeInvAt, SchedRunType
      <3>3. SchedCacheType(s1) BY ONLY <1>0, <2>1, <2>2, <2>s1c DEF SchedTypeInvAt, SchedCacheType
      <3>4. SchedCapType(s1) BY ONLY <1>0, <2>s1d DEF SchedTypeInvAt, SchedCapType
      <3>5. SchedCtrlType(s1) BY ONLY <1>0, <1>b, <2>s1e DEF SchedTypeInvAt, SchedCtrlType
      <3>6. QueueType(s1, pp, xx, sqq, cqq2) BY ONLY <1>0, <1>a, <1>b, <2>s1e DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6 DEF SchedTypeInvAt
    <2>3b. StampInvAt(s1, pp, xx, sqq) /\ ObsMidAt(s1, hh)
           /\ OutInvAt(s1, pp, sqq, cqq2) /\ StoreInvAt(s1, pp, sqq, cqq2, hh)
      <3>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <1>0, <1>b, <2>s1e DEF StampInvAt
      <3>2. ObsMidAt(s1, hh) BY ONLY <1>0, <2>s1d, <2>s1e, Zenon DEF ObsMidAt
      <3>3. OutInvAt(s1, pp, sqq, cqq2) BY ONLY <1>b, <2>s1e, Zenon DEF OutInvAt
      <3>4. StoreInvAt(s1, pp, sqq, cqq2, hh)
        <4>1. ss.stores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType
        <4> QED BY ONLY <1>0, <1>a, <1>9, <2>s1c, <2>s1e, <4>1, cqq # <<>>, StoreInvTailNoOp
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>4. OwnerInvAt(s1, pp, xx, sqq, cqq2)
      <3>0. s1.held = ss.held /\ (\A r \in Req : End(s1, r) = End(ss, r) /\ ~HasReq(q, r))
        BY ONLY <1>9, <2>s1a, <2>s1e, EndCong DEF HasReq
      <3>1. \A r \in Req : s1.st[r] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqIdleTailSame
      <3>2. \A r \in Req : s1.st[r] = "adm" => ReqAdmInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>9, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqAdmTailSame
      <3>3. \A r \in Req : s1.st[r] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, sqq \o s1.held, cqq2, r)
        <4>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>9, <2>s1a, <2>s1b, <3>0, cqq # <<>>, ReqRunTailSame
      <3> QED BY ONLY <1>0, <2>s1a, <2>s1b, <3>0, <3>1, <3>2, <3>3, Zenon DEF OwnerInvAt
    <2>5. StaleMidAt(s1, pp, sqq, cqq2, hh)
      <3>0a. c.t # "committed" /\ (c.t = "done" /\ c.q.t = "victims") BY ONLY <1>9
      <3>0. /\ StaleMidAt(ss, pp, sqq, cqq, hh)
            /\ cqq \in Seq(AllAns) /\ c.t # "committed"
            /\ s1.vLive = (IF c.t = "done" /\ c.q.t = "victims" THEN c.q.keys ELSE ss.vLive)
            /\ s1.vInst = ss.vInst /\ s1.vPin = ss.vPin /\ s1.st = ss.st /\ s1.exp = ss.exp
            /\ s1.know = ss.know /\ (ss.stale => s1.stale) /\ s1.held = ss.held
            /\ hh.env = hh.env /\ hh.fullAt = hh.fullAt
        BY ONLY <1>0, <1>a, <3>0a, <2>s1a, <2>s1c, <2>s1d, <2>s1e, Zenon, Zenon
      <3>1. Elems(s1.vOrd) \subseteq s1.vC
            /\ (\A k \in Elems(s1.vOrd) \ Elems(ss.vOrd) : s1.vPin[k] = {})
            /\ (\A k \in Elems(ss.vOrd) \ Elems(s1.vOrd) : k \in pp.cached => AnsDropsKey(c, k))
        <4>0. Elems(ss.vOrd) \subseteq ss.vC BY ONLY <1>0, Zenon DEF StaleMidAt
        <4> QED BY ONLY <4>0, <2>s1c
      <3> QED BY ONLY <3>0, <3>1, cqq # <<>>, StaleMidTailSimple, Zenon
    <2>m. SchedMidInvAt(s1, pp, xx, sqq, cqq2, hh) BY ONLY <2>3a, <2>3b, <2>4, <2>5, Zenon DEF SchedMidInvAt
    <2>r. res[1] = s1 /\ res[2] = xx /\ res[3] = hh BY ONLY <2>1
    <2> QED BY ONLY <2>r, <2>m, Zenon DEF res

  <1>10. c.t = "allocated" \/ c.t = "full" \/ c.t = "pinned" \/ c.t \in {"committed", "duplicate"}
         \/ c.t = "evicted" \/ c.t = "listing" \/ c.t = "stored"
         \/ (c.t = "done" /\ q.t = "detach") \/ (c.t = "done" /\ q.t = "victims")
    <2>1. c.t = "allocated" \/ c.t = "full" \/ c.t = "refused" \/ c.t = "pinned"
          \/ c.t \in {"committed", "duplicate"} \/ c.t = "evicted" \/ c.t = "listing"
          \/ c.t = "stored" \/ (c.t = "done" /\ q \in ReleaseReqs \cup DetachReqs \cup VictimsReqs)
      BY ONLY <1>a DEF AllAns
    <2>2. c.t = "done" => q.t = "detach" \/ q.t = "victims"
      BY ONLY <1>a, <2>1 DEF ReleaseReqs, DetachReqs, VictimsReqs
    <2> QED BY ONLY <1>a, <2>1, <2>2
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10

THEOREM ApplyAnswersPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW cqq, NEW hh,
         SchedMidInvAt(ss, pp, xx, sqq, cqq, hh)
  PROVE  LET h0 == [hh EXCEPT !.fulls = 0]
             a == ApplyAnswers(ss, xx, h0, cqq)
         IN  /\ SchedMidInvAt(a[1], pp, a[2], sqq, <<>>, a[3])
             /\ a[1].vLive = pp.inst
             /\ a[1].stores = pp.hstores
             /\ SumSeq(a[1].out, AllocN) = SumSeq(sqq, AllocN)
             /\ a[2].batch = xx.batch /\ a[2].finished = xx.finished
             /\ a[2].done = xx.done /\ a[2].launched = xx.launched
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE h0 == [hh EXCEPT !.fulls = 0]
             StepF(acc, i) == ApplyAnswer(acc[1], acc[2], acc[3], cqq[i])
             Q(k) == k <= Len(cqq) =>
               LET res == Fold(k, <<ss, xx, h0>>, StepF)
                   rem == SubSeq(cqq, k + 1, Len(cqq))
               IN  /\ SchedMidInvAt(res[1], pp, res[2], sqq, rem, res[3])
                   /\ res[2].batch = xx.batch /\ res[2].finished = xx.finished
                   /\ res[2].done = xx.done /\ res[2].launched = xx.launched
  <1>1. cqq \in Seq(AllAns) /\ Len(cqq) \in Nat
    BY ONLY SchedMidInvAt(ss, pp, xx, sqq, cqq, hh), LenProperties DEF SchedMidInvAt, SchedTypeInvAt, QueueType
  <1>2. SchedMidInvAt(ss, pp, xx, sqq, cqq, h0)
    <2>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh)
          /\ StampInvAt(ss, pp, xx, sqq) /\ ObsMidAt(ss, hh)
          /\ OutInvAt(ss, pp, sqq, cqq) /\ StoreInvAt(ss, pp, sqq, cqq, hh)
          /\ OwnerInvAt(ss, pp, xx, sqq, cqq) /\ StaleMidAt(ss, pp, sqq, cqq, hh)
      BY ONLY SchedMidInvAt(ss, pp, xx, sqq, cqq, hh) DEF SchedMidInvAt
    <2>h1. h0.ready = hh.ready /\ h0.formed = hh.formed /\ h0.answered = hh.answered
           /\ h0.defect = hh.defect /\ h0.loop = hh.loop /\ h0.storeLoop = hh.storeLoop
           /\ h0.spin = hh.spin /\ h0.fault = hh.fault /\ HistFlagShape(h0)
      BY ONLY <2>0 DEF SchedTypeInvAt, HistFlagType, HistFlagShape
    <2>h2. h0.env = hh.env /\ h0.fullAt = hh.fullAt /\ h0.staleFulls = hh.staleFulls
           /\ h0.storeAt = hh.storeAt /\ h0.shortPins = hh.shortPins /\ h0.lists = hh.lists
           /\ h0.duplicates = hh.duplicates /\ h0.fulls = 0 /\ HistStatShape(h0)
      BY ONLY <2>0 DEF SchedTypeInvAt, HistStatType, HistStatShape
    <2>h0. HIDE DEF h0
    <2>1. SchedTypeInvAt(ss, pp, xx, sqq, cqq, h0)
      <3>1. HistFlagType(h0) BY ONLY <2>0, <2>h1 DEF SchedTypeInvAt, HistFlagType
      <3>2. HistStatType(h0) BY ONLY <2>0, <2>h2 DEF SchedTypeInvAt, HistStatType
      <3> QED BY ONLY <2>0, <3>1, <3>2 DEF SchedTypeInvAt
    <2>2a. ObsMidAt(ss, h0) BY ONLY <2>0, <2>h1, <2>h2 DEF ObsMidAt
    <2>2b. StoreInvAt(ss, pp, sqq, cqq, h0) BY ONLY <2>0, <2>h2, StoreInvCong
    <2>3. StaleMidAt(ss, pp, sqq, cqq, h0) BY ONLY <2>0, <2>h2, StaleMidCong
    <2> QED BY ONLY <2>0, <2>1, <2>2a, <2>2b, <2>3, Zenon DEF SchedMidInvAt
  <1>3. Q(0)
    <2>1. Fold(0, <<ss, xx, h0>>, StepF) = <<ss, xx, h0>> BY ONLY FoldZero, Isa
    <2>2. SubSeq(cqq, 1, Len(cqq)) = cqq
      <3>1. CASE Len(cqq) = 0 BY ONLY <1>1, <3>1, SubSeqEmpty, EmptySeq, SeqEqual
      <3>2. CASE Len(cqq) >= 1
        <4>1. 1 \in Int /\ Len(cqq) \in Int /\ 1 >= 1 /\ Len(cqq) <= Len(cqq)
              /\ 1 <= Len(cqq) /\ Len(cqq) - 1 + 1 = Len(cqq) /\ \A j \in 1..Len(cqq) : 1 + j - 1 = j
          BY ONLY <1>1, <3>2
        <4> QED BY ONLY <1>1, <4>1, SubSeqProp, SeqEqual
      <3> QED BY ONLY <1>1, <3>1, <3>2
    <2> QED BY ONLY <1>2, <2>1, <2>2, Isa DEF Q
  <1>4. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(cqq)
                 PROVE  LET res1 == Fold(k + 1, <<ss, xx, h0>>, StepF)
                            rem1 == SubSeq(cqq, k + 2, Len(cqq))
                        IN  /\ SchedMidInvAt(res1[1], pp, res1[2], sqq, rem1, res1[3])
                            /\ res1[2].batch = xx.batch /\ res1[2].finished = xx.finished
                            /\ res1[2].done = xx.done /\ res1[2].launched = xx.launched
      BY DEF Q
    <2> DEFINE res == Fold(k, <<ss, xx, h0>>, StepF)
               res1 == Fold(k + 1, <<ss, xx, h0>>, StepF)
               rem == SubSeq(cqq, k + 1, Len(cqq))
               rem1 == SubSeq(cqq, k + 2, Len(cqq))
    <2>0. k <= Len(cqq) BY ONLY <1>1, k \in Nat, k + 1 <= Len(cqq)
    <2>a. res1 = StepF(res, k + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY k \in Nat, FoldStep, Isa
    <2>1. SchedMidInvAt(res[1], pp, res[2], sqq, rem, res[3])
          /\ res[2].batch = xx.batch /\ res[2].finished = xx.finished
          /\ res[2].done = xx.done /\ res[2].launched = xx.launched
      BY ONLY <2>0, Q(k), Isa DEF Q
    <2>2. rem \in Seq(AllAns) /\ rem # <<>> /\ Head(rem) = cqq[k + 1] /\ Tail(rem) = rem1
      <3>1. k + 1 \in Int /\ Len(cqq) \in Int /\ k + 1 >= 1 /\ k + 1 <= Len(cqq) BY ONLY <1>1, k \in Nat, k + 1 <= Len(cqq)
      <3>2. rem \in Seq(AllAns) /\ Len(rem) = Len(cqq) - k /\ \A j \in 1..(Len(cqq) - k) : rem[j] = cqq[k + j]
        <4>1. Len(cqq) - (k + 1) + 1 = Len(cqq) - k /\ \A j \in 1..(Len(cqq) - k) : (k + 1) + j - 1 = k + j
          BY ONLY <1>1, k \in Nat, k + 1 <= Len(cqq)
        <4> QED BY ONLY <1>1, <3>1, <4>1, SubSeqProp
      <3>3. rem1 \in Seq(AllAns) /\ Len(rem1) = Len(cqq) - (k + 1)
            /\ \A j \in 1..(Len(cqq) - (k + 1)) : rem1[j] = cqq[k + 1 + j]
        <4>1. CASE k + 1 = Len(cqq) BY ONLY <1>1, <4>1, SubSeqEmpty, EmptySeq
        <4>2. CASE k + 1 < Len(cqq)
          <5>1. k + 2 \in Int /\ Len(cqq) \in Int /\ k + 2 >= 1 /\ k + 2 <= Len(cqq)
                /\ Len(cqq) - (k + 2) + 1 = Len(cqq) - (k + 1)
                /\ \A j \in 1..(Len(cqq) - (k + 1)) : (k + 2) + j - 1 = k + 1 + j
            BY ONLY <1>1, k \in Nat, <4>2
          <5> QED BY ONLY <1>1, <5>1, SubSeqProp
        <4> QED BY ONLY <1>1, k \in Nat, k + 1 <= Len(cqq), <4>1, <4>2
      <3>4. rem # <<>> BY ONLY <1>1, k \in Nat, k + 1 <= Len(cqq), <3>2, EmptySeq
      <3>5. Head(rem) = cqq[k + 1] /\ Tail(rem) = rem1
        BY ONLY <1>1, k \in Nat, k + 1 <= Len(cqq), <3>2, <3>3, <3>4, HeadTailProperties, SeqEqual
      <3> QED BY ONLY <3>2, <3>4, <3>5
    <2>b. HIDE DEF StepF, res, res1, Q
    <2>3. res1 = ApplyAnswer(res[1], res[2], res[3], Head(rem))
      BY ONLY <2>a, <2>2 DEF StepF
    <2>4. SchedMidInvAt(res1[1], pp, res1[2], sqq, rem1, res1[3])
          /\ res1[2].batch = res[2].batch /\ res1[2].finished = res[2].finished
          /\ res1[2].done = res[2].done /\ res1[2].launched = res[2].launched
      BY ONLY <2>1, <2>2, <2>3, ApplyAnswerPres
    <2> QED BY ONLY <2>1, <2>4 DEF res1
  <1>5. HIDE DEF Q
  <1>6. \A k \in Nat : Q(k) BY ONLY <1>3, <1>4, NatInduction, Isa
  <1>7. Fold(Len(cqq), <<ss, xx, h0>>, StepF) = ApplyAnswers(ss, xx, h0, cqq)
    <2>1. \A i \in 1..Len(cqq) : \A acc : StepF(acc, i) = ApplyAnswer(acc[1], acc[2], acc[3], cqq[i])
      BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt, Isa DEF ApplyAnswers
  <1>8. SubSeq(cqq, Len(cqq) + 1, Len(cqq)) = <<>> BY ONLY <1>1, SubSeqEmpty
  <1>9. HIDE DEF StepF
  <1>10. LET a == ApplyAnswers(ss, xx, h0, cqq) IN
         /\ SchedMidInvAt(a[1], pp, a[2], sqq, <<>>, a[3])
         /\ a[2].batch = xx.batch /\ a[2].finished = xx.finished
         /\ a[2].done = xx.done /\ a[2].launched = xx.launched
    BY ONLY <1>1, <1>6, <1>7, <1>8, Isa DEF Q
  <1>11. LET a == ApplyAnswers(ss, xx, h0, cqq) IN
         /\ a[1].vLive = pp.inst
         /\ a[1].stores = pp.hstores
         /\ SumSeq(a[1].out, AllocN) = SumSeq(sqq, AllocN)
    <2> DEFINE a == ApplyAnswers(ss, xx, h0, cqq)
    <2>1. LastDoneVictims(a[1].vLive, <<>>) = a[1].vLive BY ONLY LastDoneVictimsEmpty
    <2>2. SumSeq(<<>>, OkStore) = 0 /\ SumSeq(<<>>, LAMBDA c : AllocN(c.q)) = 0 BY ONLY SumSeqEmpty, Isa
    <2>3. SumSeq(sqq, AllocN) \in Nat
      <3>0. sqq \in Seq(AllReqs) BY ONLY <1>10 DEF SchedMidInvAt, SchedTypeInvAt, QueueType
      <3>1. \A y \in AllReqs : AllocN(y) \in Nat
        BY ONLY SchedAssumptions, ReqProp, MaxTProp, PosProp, AllReqsTag DEF AllocReqs, AllocN
      <3>2. HIDE DEF AllocN
      <3> QED BY ONLY <3>0, <3>1, SumSeqNat, Isa
    <2>4. a[1].stores \in Nat BY ONLY <1>10 DEF SchedMidInvAt, SchedTypeInvAt, SchedCacheType
    <2>5. LastDoneVictims(a[1].vLive, <<>>) = pp.inst
          /\ a[1].stores + SumSeq(<<>>, OkStore) = pp.hstores
          /\ SumSeq(a[1].out, AllocN) = SumSeq(sqq, AllocN) + SumSeq(<<>>, LAMBDA c : AllocN(c.q))
      BY ONLY <1>10, Isa DEF SchedMidInvAt, StaleMidAt, StoreInvAt, OutInvAt
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, Isa
  <1> QED BY ONLY <1>10, <1>11
=============================================================================
