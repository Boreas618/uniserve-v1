------------------------ MODULE ConvergenceUpdater1 ------------------------
(***************************************************************************)
(* Part 1 of the updater library: finite-image / `Sorted` / `Filter`       *)
(* helpers, `EnvInv` and `Deliver` algebra, `DeliverOne` preservation      *)
(* lemmas, `SetU` shape lemmas, and the first batch of updater subroutines *)
(* (`OnRecords`, `PublishHosts`, `Heads`, `GrowOn`, `StopAll`,             *)
(* `ClaimHosts`).                                                          *)
(***************************************************************************)
EXTENDS ConvergenceBase

USE Assumptions DEF Design

-----------------------------------------------------------------------------
(* Finite image, Sorted, and Filter helpers.                               *)

LEMMA FiniteRange ==
  ASSUME NEW s, IsSeq(s), NEW F(_)
  PROVE  IsFiniteSet({F(s[i]) : i \in 1..Len(s)})
  <1> DEFINE P(k) == IsFiniteSet({F(s[i]) : i \in 1..k})
  <1>0. Len(s) \in Nat
    BY IsSeqLen
  <1>1. P(0)
    <2>1. {F(s[i]) : i \in 1..0} = {}
      OBVIOUS
    <2> QED
      BY <2>1, FS_EmptySet DEF P
  <1>2. \A k \in Nat : P(k) => P(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, P(k) PROVE P(k + 1)
      OBVIOUS
    <2>1. {F(s[i]) : i \in 1..(k + 1)} = {F(s[i]) : i \in 1..k} \cup {F(s[k + 1])}
      OBVIOUS
    <2> QED
      BY <2>1, FS_AddElement DEF P
  <1>3. \A k \in Nat : P(k)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction, IsaM("blast")
  <1> QED
    BY <1>0, <1>3 DEF P

LEMMA NatSetHasMin ==
  ASSUME NEW S, S \subseteq Nat, S # {}
  PROVE  \E m \in S : \A y \in S : m <= y
  <1>1. PICK x \in S : TRUE
    OBVIOUS
  <1>2. x \in Nat
    BY <1>1
  <1> DEFINE P(n) == n \in S
  <1>2b. P(x)
    BY <1>1 DEF P
  <1>3. \E m \in Nat : P(m) /\ \A k \in 0..(m - 1) : ~P(k)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>2, <1>2b, SmallestNatural, IsaM("blast")
  <1>4. PICK m \in Nat : m \in S /\ \A k \in 0..(m - 1) : k \notin S
    BY <1>3 DEF P
  <1>5. \A y \in S : m <= y
    <2> SUFFICES ASSUME NEW y \in S PROVE m <= y
      OBVIOUS
    <2>1. y \in Nat
      OBVIOUS
    <2> QED
      BY <1>4, <2>1
  <1> QED
    BY <1>4, <1>5

LEMMA SortedProp ==
  ASSUME NEW S, IsFiniteSet(S), S \subseteq Nat
  PROVE  IsSeq(Sorted(S)) /\ \A i \in 1..Len(Sorted(S)) : Sorted(S)[i] \in S
  <1> DEFINE n == Cardinality(S)
             base == [seq |-> << >>, rem |-> S]
             StepOp(st, i) ==
               LET m == CHOOSE x \in st.rem : \A y \in st.rem : x <= y
               IN [seq |-> Append(st.seq, m), rem |-> st.rem \ {m}]
  <1>0. n \in Nat /\ IsNat(n)
    BY FS_CardinalityType DEF IsNat
  <1>1a. \E f : /\ f = [i \in 0..n |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], i)]
                 /\ FoldRange(n, base, StepOp) = f[n]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0, FoldRangeDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..n |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], i)]
                 /\ FoldRange(n, base, StepOp) = f[n]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..n |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], i)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= n =>
           /\ IsFiniteSet(f[k].rem) /\ f[k].rem \subseteq S /\ Cardinality(f[k].rem) = n - k
           /\ IsSeq(f[k].seq) /\ \A i \in 1..Len(f[k].seq) : f[k].seq[i] \in S
  <1>2. Inv(0)
    BY <1>0, <1>1b, IsSeqEmpty DEF Inv, base
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= n
                 PROVE  /\ IsFiniteSet(f[k + 1].rem) /\ f[k + 1].rem \subseteq S
                        /\ Cardinality(f[k + 1].rem) = n - (k + 1)
                        /\ IsSeq(f[k + 1].seq) /\ \A i \in 1..Len(f[k + 1].seq) : f[k + 1].seq[i] \in S
      BY DEF Inv
    <2>1. k <= n /\ f[k + 1] = StepOp(f[k], k + 1)
      <3>1. k <= n /\ k + 1 \in 0..n /\ k + 1 # 0 /\ (k + 1) - 1 = k
        BY <1>0
      <3> HIDE DEF StepOp
      <3> QED
        BY <3>1, <1>1b
    <2>2. IsFiniteSet(f[k].rem) /\ f[k].rem \subseteq S /\ Cardinality(f[k].rem) = n - k
          /\ IsSeq(f[k].seq) /\ Len(f[k].seq) \in Nat /\ \A i \in 1..Len(f[k].seq) : f[k].seq[i] \in S
      BY <2>1, IsSeqLen DEF Inv
    <2>3. f[k].rem # {}
      BY <1>0, <2>2, FS_EmptySet
    <2> DEFINE m == CHOOSE x \in f[k].rem : \A y \in f[k].rem : x <= y
    <2>4. m \in f[k].rem /\ m \in S
      <3>1. f[k].rem \subseteq Nat
        BY <2>2
      <3>2. \E x \in f[k].rem : \A y \in f[k].rem : x <= y
        BY <2>3, <3>1, NatSetHasMin
      <3> QED
        BY <3>2, <2>2
    <2>5. IsFiniteSet(f[k].rem \ {m}) /\ Cardinality(f[k].rem \ {m}) = n - (k + 1)
      <3>1. IsFiniteSet(f[k].rem \ {m}) /\ Cardinality(f[k].rem \ {m}) = (n - k) - 1
        BY <2>2, <2>4, FS_RemoveElement
      <3> QED
        BY <1>0, <3>1
    <2>6. /\ IsSeq(Append(f[k].seq, m)) /\ Len(Append(f[k].seq, m)) = Len(f[k].seq) + 1
          /\ (\A i \in 1..Len(f[k].seq) : Append(f[k].seq, m)[i] = f[k].seq[i])
          /\ Append(f[k].seq, m)[Len(f[k].seq) + 1] = m
      <3> HIDE DEF m
      <3> QED
        BY <2>2, IsSeqAppend
    <2>7. f[k + 1].seq = Append(f[k].seq, m) /\ f[k + 1].rem = f[k].rem \ {m}
      BY <2>1 DEF StepOp
    <2> QED
      <3> HIDE DEF m
      <3> QED
        BY <1>0, <2>2, <2>4, <2>5, <2>6, <2>7
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. IsSeq(f[n].seq) /\ \A i \in 1..Len(f[n].seq) : f[n].seq[i] \in S
    BY <1>0, <1>4 DEF Inv
  <1>6. Sorted(S) = f[n].seq
    BY ONLY <1>1, IsaM("auto") DEF Sorted, n, base, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA FilterProp ==
  ASSUME NEW s, IsSeq(s), NEW P(_)
  PROVE  /\ IsSeq(Filter(s, P))
         /\ \A i \in 1..Len(Filter(s, P)) : \E j \in 1..Len(s) : Filter(s, P)[i] = s[j] /\ P(s[j])
         /\ \A j \in 1..Len(s) : P(s[j]) => \E i \in 1..Len(Filter(s, P)) : Filter(s, P)[i] = s[j]
  <1> DEFINE StepOp(acc, x) == IF P(x) THEN Append(acc, x) ELSE acc
  <1>0a. IsSeq(s)
    OBVIOUS
  <1>0. Len(s) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(s) |-> IF i = 0 THEN << >> ELSE StepOp(f[i - 1], s[i])]
                 /\ Fold(s, << >>, StepOp) = f[Len(s)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(s) |-> IF i = 0 THEN << >> ELSE StepOp(f[i - 1], s[i])]
                 /\ Fold(s, << >>, StepOp) = f[Len(s)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(s) |-> IF i = 0 THEN << >> ELSE StepOp(f[i - 1], s[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(s) =>
           /\ IsSeq(f[k])
           /\ \A i \in 1..Len(f[k]) : \E j \in 1..k : f[k][i] = s[j] /\ P(s[j])
           /\ \A j \in 1..k : P(s[j]) => \E i \in 1..Len(f[k]) : f[k][i] = s[j]
  <1>2. Inv(0)
    BY <1>0, <1>1b, IsSeqEmpty DEF Inv
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(s)
                 PROVE  /\ IsSeq(f[k + 1])
                        /\ \A i \in 1..Len(f[k + 1]) : \E j \in 1..(k + 1) : f[k + 1][i] = s[j] /\ P(s[j])
                        /\ \A j \in 1..(k + 1) : P(s[j]) => \E i \in 1..Len(f[k + 1]) : f[k + 1][i] = s[j]
      BY DEF Inv
    <2>1. k <= Len(s) /\ f[k + 1] = StepOp(f[k], s[k + 1])
      BY <1>0, <1>1b
    <2>2. IsSeq(f[k]) /\ Len(f[k]) \in Nat
          /\ (\A i \in 1..Len(f[k]) : \E j \in 1..k : f[k][i] = s[j] /\ P(s[j]))
          /\ (\A j \in 1..k : P(s[j]) => \E i \in 1..Len(f[k]) : f[k][i] = s[j])
      BY <2>1, IsSeqLen DEF Inv
    <2>3. CASE P(s[k + 1])
      <3>1. f[k + 1] = Append(f[k], s[k + 1])
        BY <2>1, <2>3 DEF StepOp
      <3>2. IsSeq(f[k + 1]) /\ Len(f[k + 1]) = Len(f[k]) + 1
            /\ (\A i \in 1..Len(f[k]) : f[k + 1][i] = f[k][i])
            /\ f[k + 1][Len(f[k]) + 1] = s[k + 1]
        BY <2>2, <3>1, IsSeqAppend
      <3> QED
        BY <2>2, <2>3, <3>2
    <2>4. CASE ~P(s[k + 1])
      <3>1. f[k + 1] = f[k]
        BY <2>1, <2>4 DEF StepOp
      <3> QED
        BY <2>2, <2>4, <3>1
    <2> QED
      BY <2>3, <2>4
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. /\ IsSeq(f[Len(s)])
        /\ \A i \in 1..Len(f[Len(s)]) : \E j \in 1..Len(s) : f[Len(s)][i] = s[j] /\ P(s[j])
        /\ \A j \in 1..Len(s) : P(s[j]) => \E i \in 1..Len(f[Len(s)]) : f[Len(s)][i] = s[j]
    BY <1>0, <1>4 DEF Inv
  <1>6. Filter(s, P) = f[Len(s)]
    BY ONLY <1>1, IsaM("auto") DEF Filter, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

-----------------------------------------------------------------------------
(* Environment invariant and Deliver algebra.                              *)

EnvShape(env) ==
    env = [cmds |-> env.cmds, eng |-> env.eng, pages |-> env.pages,
           req |-> env.req, served |-> env.served, exits |-> env.exits]

EnvType(env) ==
    /\ EnvShape(env)
    /\ DOMAIN env.cmds = Launches /\ \A l \in Launches : IsSeq(env.cmds[l])
    /\ DOMAIN env.eng = Launches /\ \A l \in Launches :
          /\ EngShape(env.eng[l]) /\ env.eng[l].life \in Lives /\ env.eng[l].gst \in GStates
          /\ env.eng[l].gen \in Nat \ {0} /\ env.eng[l].next \in Nat /\ env.eng[l].numbered \in Nat \ {0}
          /\ env.eng[l].whole \in BOOLEAN /\ env.eng[l].helloed \in BOOLEAN
    /\ DOMAIN env.pages = DOMAIN Pages0
    /\ \A h \in DOMAIN Pages0 :
          /\ DOMAIN env.pages[h] = DOMAIN Pages0[h]
          /\ \A k \in DOMAIN Pages0[h] : PageShape(env.pages[h][k]) /\ env.pages[h][k].holder \in Requests \cup {0}
    /\ DOMAIN env.req = Requests
    /\ \A q \in Requests :
          ReqShape(env.req[q]) /\ env.req[q].st \in {"idle", "running", "migrating", "done"} /\ env.req[q].keep \in BOOLEAN
    /\ env.served \in DOMAIN Seed \cup {0}
    /\ IsSeq(env.exits)
    /\ \A i \in 1..Len(env.exits) :
          env.exits[i].k = "exit" /\ env.exits[i].launch \in Launches
          /\ env.eng[env.exits[i].launch].life \in {"stopped", "exited"}

EnvPage(env) ==
    \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] :
       env.pages[h][k].key # None => env.pages[h][k].content = env.pages[h][k].key

EnvReq(env) ==
    \A q \in Requests :
       env.req[q].st = "running" =>
          /\ env.req[q].engine \in Launches
          /\ env.req[q].host = Info[env.req[q].engine].host
          /\ env.req[q].epoch = Info[env.req[q].engine].epoch
          /\ env.req[q].host \in DOMAIN Pages0
          /\ env.req[q].page \in DOMAIN Pages0[env.req[q].host]
          /\ env.eng[env.req[q].engine].life \in {"serving", "draining"}
          /\ env.req[q].epoch \in env.pages[env.req[q].host][env.req[q].page].owners
          /\ env.pages[env.req[q].host][env.req[q].page].holder = q
          /\ env.pages[env.req[q].host][env.req[q].page].content =
                IF env.req[q].keep THEN Mixed ELSE Content(env.req[q].epoch)

EnvInv(env) == EnvType(env) /\ EnvPage(env) /\ EnvReq(env)

EnvGstEq(e1, e2) ==
    \A l \in Launches :
       /\ e1.eng[l].gst = e2.eng[l].gst /\ e1.eng[l].gen = e2.eng[l].gen
       /\ e1.eng[l].next = e2.eng[l].next /\ e1.eng[l].numbered = e2.eng[l].numbered
       /\ e1.eng[l].whole = e2.eng[l].whole

WorldShape(w) ==
    /\ w = [d |-> w.d, out |-> w.out, refuse |-> w.refuse]
    /\ DaemonShape(w.d)
    /\ UpdateShape(w.d.u)
    /\ IsSeq(w.out)

LEMMA DeliverEmpty ==
  \A env : Deliver(env, << >>) = env
  <1> SUFFICES ASSUME NEW env PROVE Deliver(env, << >>) = env
    OBVIOUS
  <1>0. IsSeq(<< >>) /\ Len(<< >>) = 0
    BY IsSeqEmpty
  <1>1a. \E f : /\ f = [i \in 0..Len(<< >>) |-> IF i = 0 THEN env ELSE DeliverOne(f[i - 1], << >>[i])]
                 /\ Fold(<< >>, env, DeliverOne) = f[Len(<< >>)]
    BY ONLY <1>0, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(<< >>) |-> IF i = 0 THEN env ELSE DeliverOne(f[i - 1], << >>[i])]
                 /\ Fold(<< >>, env, DeliverOne) = f[Len(<< >>)]
    BY ONLY <1>1a, IsaM("blast")
  <1>2. f[0] = env
    BY <1>0, <1>1
  <1>3. Deliver(env, << >>) = f[0]
    BY ONLY <1>0, <1>1, IsaM("auto") DEF Deliver
  <1> QED
    BY ONLY <1>2, <1>3

LEMMA DeliverAppend ==
  ASSUME NEW env, NEW out, IsSeq(out), NEW m
  PROVE  Deliver(env, Append(out, m)) = DeliverOne(Deliver(env, out), m)
  <1> DEFINE out1 == Append(out, m)
             n == Len(out)
  <1>0a. IsSeq(out)
    OBVIOUS
  <1>0. n \in Nat /\ IsSeq(out1) /\ Len(out1) = n + 1
        /\ (\A i \in 1..n : out1[i] = out[i]) /\ out1[n + 1] = m
    BY IsSeqLen, IsSeqAppend
  <1>1a. \E f1 : /\ f1 = [i \in 0..n |-> IF i = 0 THEN env ELSE DeliverOne(f1[i - 1], out[i])]
                  /\ Fold(out, env, DeliverOne) = f1[n]
    BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f1 : /\ f1 = [i \in 0..n |-> IF i = 0 THEN env ELSE DeliverOne(f1[i - 1], out[i])]
                  /\ Fold(out, env, DeliverOne) = f1[n]
    BY ONLY <1>1a, IsaM("blast")
  <1>1b. f1 = [i \in 0..n |-> IF i = 0 THEN env ELSE DeliverOne(f1[i - 1], out[i])]
    BY ONLY <1>1, IsaM("blast")
  <1>2a. \E f2 : /\ f2 = [i \in 0..Len(out1) |-> IF i = 0 THEN env ELSE DeliverOne(f2[i - 1], out1[i])]
                  /\ Fold(out1, env, DeliverOne) = f2[Len(out1)]
    BY ONLY <1>0, FoldDef, IsaM("blast")
  <1>2. PICK f2 : /\ f2 = [i \in 0..Len(out1) |-> IF i = 0 THEN env ELSE DeliverOne(f2[i - 1], out1[i])]
                  /\ Fold(out1, env, DeliverOne) = f2[Len(out1)]
    BY ONLY <1>2a, IsaM("blast")
  <1>2b. f2 = [i \in 0..(n + 1) |-> IF i = 0 THEN env ELSE DeliverOne(f2[i - 1], out1[i])]
    BY <1>0, <1>2
  <1>3. \A k \in Nat : k <= n => f1[k] = f2[k]
    <2> DEFINE Q(k) == k <= n => f1[k] = f2[k]
    <2>1. Q(0)
      BY <1>0, <1>1b, <1>2b DEF Q
    <2>2. \A k \in Nat : Q(k) => Q(k + 1)
      <3> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= n PROVE f1[k + 1] = f2[k + 1]
        BY DEF Q
      <3>1. f1[k] = f2[k] /\ out1[k + 1] = out[k + 1]
        BY <1>0 DEF Q
      <3> QED
        BY <1>0, <1>1b, <1>2b, <3>1
    <2>3. \A k \in Nat : Q(k)
      <3> HIDE DEF Q
      <3> QED
        BY ONLY <2>1, <2>2, NatInduction, IsaM("blast")
    <2> QED
      BY <2>3 DEF Q
  <1>4. f2[n] = f1[n] /\ f2[n + 1] = DeliverOne(f2[n], m)
    BY <1>0, <1>2b, <1>3
  <1>5. Deliver(env, out) = f1[n] /\ Deliver(env, out1) = f2[n + 1]
    BY ONLY <1>0, <1>1, <1>2, IsaM("auto") DEF Deliver
  <1> QED
    BY ONLY <1>4, <1>5

LEMMA SendEnv ==
  ASSUME NEW env0, NEW w, w = [d |-> w.d, out |-> w.out, refuse |-> w.refuse], IsSeq(w.out), NEW m
  PROVE  /\ IsSeq(Send(w, m).out)
         /\ Deliver(env0, Send(w, m).out) = DeliverOne(Deliver(env0, w.out), m)
  <1>1. Send(w, m).out = Append(w.out, m)
    BY DEF Send
  <1> QED
    BY <1>1, IsSeqAppend, DeliverAppend

UpdateFields ==
    {"n", "form", "digest", "se", "phase", "back", "failed", "commitAsked",
     "rollbackAsked", "trialBegan", "switchBegan", "nodes", "acked", "tmods",
     "te", "launches", "targets", "build", "parked", "tserving", "draining",
     "drained", "tdraining", "tleft", "prevStopped", "prevExited", "weightsKept",
     "relaunchDue", "claimed", "keeps", "recompute", "complete", "tlayouts",
     "retire", "bystanders"}

LEMMA UpdateShapeFromDomain ==
  ASSUME NEW u, u = [g \in UpdateFields |-> u[g]]
  PROVE  UpdateShape(u)
  <1> DEFINE r == [n |-> u.n, form |-> u.form, digest |-> u.digest, se |-> u.se, phase |-> u.phase,
                   back |-> u.back, failed |-> u.failed, commitAsked |-> u.commitAsked,
                   rollbackAsked |-> u.rollbackAsked, trialBegan |-> u.trialBegan,
                   switchBegan |-> u.switchBegan, nodes |-> u.nodes, acked |-> u.acked, tmods |-> u.tmods,
                   te |-> u.te, launches |-> u.launches, targets |-> u.targets, build |-> u.build,
                   parked |-> u.parked, tserving |-> u.tserving, draining |-> u.draining,
                   drained |-> u.drained, tdraining |-> u.tdraining, tleft |-> u.tleft,
                   prevStopped |-> u.prevStopped, prevExited |-> u.prevExited, weightsKept |-> u.weightsKept,
                   relaunchDue |-> u.relaunchDue, claimed |-> u.claimed, keeps |-> u.keeps,
                   recompute |-> u.recompute, complete |-> u.complete, tlayouts |-> u.tlayouts,
                   retire |-> u.retire, bystanders |-> u.bystanders]
  <1>1. DOMAIN r = UpdateFields
    BY DEF UpdateFields
  <1>2. \A g \in UpdateFields : r[g] = u[g]
    <2> SUFFICES ASSUME NEW g \in UpdateFields PROVE r[g] = u[g]
      OBVIOUS
    <2>1. CASE g = "n" BY <2>1, Zenon
    <2>2. CASE g = "form" BY <2>2, Zenon
    <2>3. CASE g = "digest" BY <2>3, Zenon
    <2>4. CASE g = "se" BY <2>4, Zenon
    <2>5. CASE g = "phase" BY <2>5, Zenon
    <2>6. CASE g = "back" BY <2>6, Zenon
    <2>7. CASE g = "failed" BY <2>7, Zenon
    <2>8. CASE g = "commitAsked" BY <2>8, Zenon
    <2>9. CASE g = "rollbackAsked" BY <2>9, Zenon
    <2>10. CASE g = "trialBegan" BY <2>10, Zenon
    <2>11. CASE g = "switchBegan" BY <2>11, Zenon
    <2>12. CASE g = "nodes" BY <2>12, Zenon
    <2>13. CASE g = "acked" BY <2>13, Zenon
    <2>14. CASE g = "tmods" BY <2>14, Zenon
    <2>15. CASE g = "te" BY <2>15, Zenon
    <2>16. CASE g = "launches" BY <2>16, Zenon
    <2>17. CASE g = "targets" BY <2>17, Zenon
    <2>18. CASE g = "build" BY <2>18, Zenon
    <2>19. CASE g = "parked" BY <2>19, Zenon
    <2>20. CASE g = "tserving" BY <2>20, Zenon
    <2>21. CASE g = "draining" BY <2>21, Zenon
    <2>22. CASE g = "drained" BY <2>22, Zenon
    <2>23. CASE g = "tdraining" BY <2>23, Zenon
    <2>24. CASE g = "tleft" BY <2>24, Zenon
    <2>25. CASE g = "prevStopped" BY <2>25, Zenon
    <2>26. CASE g = "prevExited" BY <2>26, Zenon
    <2>27. CASE g = "weightsKept" BY <2>27, Zenon
    <2>28. CASE g = "relaunchDue" BY <2>28, Zenon
    <2>29. CASE g = "claimed" BY <2>29, Zenon
    <2>30. CASE g = "keeps" BY <2>30, Zenon
    <2>31. CASE g = "recompute" BY <2>31, Zenon
    <2>32. CASE g = "complete" BY <2>32, Zenon
    <2>33. CASE g = "tlayouts" BY <2>33, Zenon
    <2>34. CASE g = "retire" BY <2>34, Zenon
    <2>35. CASE g = "bystanders" BY <2>35, Zenon
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10,
         <2>11, <2>12, <2>13, <2>14, <2>15, <2>16, <2>17, <2>18, <2>19, <2>20,
         <2>21, <2>22, <2>23, <2>24, <2>25, <2>26, <2>27, <2>28, <2>29, <2>30,
         <2>31, <2>32, <2>33, <2>34, <2>35 DEF UpdateFields
  <1> QED
    BY <1>1, <1>2 DEF UpdateShape

LEMMA SetUProp ==
  ASSUME NEW w, WorldShape(w), NEW f \in UpdateFields, NEW val
  PROVE  LET w1 == SetU(w, f, val)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d = [w.d EXCEPT !.u = [w.d.u EXCEPT ![f] = val]]
            /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
            /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
            /\ w1.d.u = [w.d.u EXCEPT ![f] = val]
            /\ w1.d.u[f] = val
            /\ \A g \in UpdateFields : g # f => w1.d.u[g] = w.d.u[g]
  <1> DEFINE u1 == [w.d.u EXCEPT ![f] = val]
             d1 == [w.d EXCEPT !.u = u1]
             w1 == SetU(w, f, val)
  <1>1. DOMAIN w.d.u = UpdateFields
    BY DEF WorldShape, UpdateShape, UpdateFields
  <1>2. DOMAIN u1 = UpdateFields /\ u1[f] = val /\ \A g \in UpdateFields : g # f => u1[g] = w.d.u[g]
    BY <1>1
  <1>3. UpdateShape(u1)
    <2>1. u1 = [g \in UpdateFields |-> u1[g]]
      BY <1>1, <1>2
    <2> QED
      BY <2>1, UpdateShapeFromDomain
  <1>4. DaemonShape(d1) /\ d1.active = w.d.active /\ d1.ended = w.d.ended
        /\ d1.retire = w.d.retire /\ d1.trial = w.d.trial /\ d1.recs = w.d.recs /\ d1.u = u1
    BY <1>3 DEF WorldShape, DaemonShape
  <1>5. w1 = [w EXCEPT !.d = d1]
    BY <1>1 DEF SetU, WorldShape, DaemonShape
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF WorldShape

LEMMA EnterProp ==
  ASSUME NEW w, WorldShape(w), NEW ph
  PROVE  LET w1 == Enter(w, ph)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
            /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
            /\ w1.d.u.phase = ph /\ w1.d.u.acked = {}
            /\ \A g \in UpdateFields : g \notin {"phase", "acked"} => w1.d.u[g] = w.d.u[g]
  <1> DEFINE w0 == SetU(w, "phase", ph)
             w1 == SetU(w0, "acked", {})
  <1>1. w1 = Enter(w, ph)
    BY DEF Enter, SetU
  <1>2. "phase" \in UpdateFields /\ "acked" \in UpdateFields
    BY DEF UpdateFields
  <1>3. WorldShape(w0) /\ w0.out = w.out /\ w0.refuse = w.refuse
        /\ w0.d.active = w.d.active /\ w0.d.ended = w.d.ended
        /\ w0.d.retire = w.d.retire /\ w0.d.trial = w.d.trial /\ w0.d.recs = w.d.recs
        /\ w0.d.u.phase = ph
        /\ \A g \in UpdateFields : g # "phase" => w0.d.u[g] = w.d.u[g]
    BY <1>2, SetUProp
  <1>4. WorldShape(w1) /\ w1.out = w0.out /\ w1.refuse = w0.refuse
        /\ w1.d.active = w0.d.active /\ w1.d.ended = w0.d.ended
        /\ w1.d.retire = w0.d.retire /\ w1.d.trial = w0.d.trial /\ w1.d.recs = w0.d.recs
        /\ w1.d.u.acked = {}
        /\ \A g \in UpdateFields : g # "acked" => w1.d.u[g] = w0.d.u[g]
    BY <1>2, <1>3, SetUProp
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4

LEMMA SetUAckedProp ==
  ASSUME NEW w, WorldShape(w), NEW val
  PROVE  LET w1 == SetU(w, "acked", val)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d = [w.d EXCEPT !.u.acked = val]
            /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
            /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial
            /\ w1.d.u = [w.d.u EXCEPT !.acked = val]
  <1>1. "acked" \in UpdateFields
    BY DEF UpdateFields
  <1> QED
    BY <1>1, SetUProp DEF WorldShape, DaemonShape

LEMMA SetUTargetsProp ==
  ASSUME NEW w, WorldShape(w), NEW val
  PROVE  LET w1 == SetU(w, "targets", val)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d = [w.d EXCEPT !.u.targets = val]
            /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
            /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial
            /\ w1.d.u = [w.d.u EXCEPT !.targets = val]
  <1>1. "targets" \in UpdateFields
    BY DEF UpdateFields
  <1> QED
    BY <1>1, SetUProp DEF WorldShape, DaemonShape

LEMMA SetURelaunchDueProp ==
  ASSUME NEW w, WorldShape(w), NEW val
  PROVE  LET w1 == SetU(w, "relaunchDue", val)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d = [w.d EXCEPT !.u.relaunchDue = val]
            /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
            /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial
            /\ w1.d.u = [w.d.u EXCEPT !.relaunchDue = val]
  <1>1. "relaunchDue" \in UpdateFields
    BY DEF UpdateFields
  <1> QED
    BY <1>1, SetUProp DEF WorldShape, DaemonShape

-----------------------------------------------------------------------------
(* DeliverOne preservation lemmas.                                         *)

LEMMA DeliverOneCmd ==
  ASSUME NEW env, EnvInv(env), NEW m,
         m.k \in {"prepare", "switch", "commit", "rollback", "promote", "drain", "grow", "room"},
         m.to \in Launches
  PROVE  LET e1 == DeliverOne(env, m)
         IN /\ EnvInv(e1)
            /\ EnvGstEq(env, e1)
            /\ e1.eng = env.eng /\ e1.pages = env.pages /\ e1.req = env.req
            /\ e1.served = env.served /\ e1.exits = env.exits
            /\ e1.cmds = [env.cmds EXCEPT ![m.to] = Append(@, m)]
            /\ Len(e1.cmds[m.to]) = Len(env.cmds[m.to]) + 1
            /\ \A i \in 1..Len(env.cmds[m.to]) : e1.cmds[m.to][i] = env.cmds[m.to][i]
            /\ e1.cmds[m.to][Len(env.cmds[m.to]) + 1] = m
            /\ \A l \in Launches : l # m.to => e1.cmds[l] = env.cmds[l]
  <1> DEFINE e1 == DeliverOne(env, m)
  <1>1. e1 = [env EXCEPT !.cmds[m.to] = Append(@, m)]
    BY DEF DeliverOne
  <1>2. IsSeq(env.cmds[m.to])
    BY DEF EnvInv, EnvType
  <1>3. IsSeq(Append(env.cmds[m.to], m)) /\ Len(Append(env.cmds[m.to], m)) = Len(env.cmds[m.to]) + 1
        /\ (\A i \in 1..Len(env.cmds[m.to]) : Append(env.cmds[m.to], m)[i] = env.cmds[m.to][i])
        /\ Append(env.cmds[m.to], m)[Len(env.cmds[m.to]) + 1] = m
    BY <1>2, IsSeqAppend
  <1> QED
    BY <1>1, <1>3 DEF EnvInv, EnvType, EnvShape, EnvPage, EnvReq, EnvGstEq

LEMMA DeliverOneSpawn ==
  ASSUME NEW env, EnvInv(env), NEW m,
         m.k = "spawn", m.launch \in Launches,
         env.eng[m.launch].life = "absent"
  PROVE  LET e1 == DeliverOne(env, m)
         IN /\ EnvInv(e1)
            /\ EnvGstEq(env, e1)
            /\ e1.cmds = env.cmds /\ e1.pages = env.pages /\ e1.req = env.req
            /\ e1.served = env.served /\ e1.exits = env.exits
            /\ \A l \in Launches : l # m.launch => e1.eng[l] = env.eng[l]
            /\ e1.eng[m.launch].life = IF m.refused THEN "absent" ELSE "starting"
  <1> DEFINE e1 == DeliverOne(env, m)
  <1>1. CASE m.refused
    <2>1. e1 = env
      BY <1>1 DEF DeliverOne
    <2> QED
      BY <1>1, <2>1 DEF EnvGstEq
  <1>2. CASE ~m.refused
    <2>1. e1 = [env EXCEPT !.eng[m.launch].life = "starting"]
      BY <1>2 DEF DeliverOne
    <2>2. /\ EnvShape(e1) /\ e1.cmds = env.cmds /\ e1.pages = env.pages /\ e1.req = env.req
          /\ e1.served = env.served /\ e1.exits = env.exits
          /\ DOMAIN e1.eng = Launches
          /\ \A l \in Launches : l # m.launch => e1.eng[l] = env.eng[l]
          /\ EngShape(e1.eng[m.launch]) /\ e1.eng[m.launch].life = "starting"
          /\ e1.eng[m.launch].gst = env.eng[m.launch].gst
          /\ e1.eng[m.launch].gen = env.eng[m.launch].gen
          /\ e1.eng[m.launch].next = env.eng[m.launch].next
          /\ e1.eng[m.launch].numbered = env.eng[m.launch].numbered
          /\ e1.eng[m.launch].whole = env.eng[m.launch].whole
          /\ e1.eng[m.launch].helloed = env.eng[m.launch].helloed
      BY <2>1 DEF EnvInv, EnvType, EnvShape, EngShape
    <2>3. \A i \in 1..Len(env.exits) : env.exits[i].k = "exit" => env.exits[i].launch # m.launch
      BY DEF EnvInv, EnvType
    <2>4. \A q \in Requests : env.req[q].st = "running" => env.req[q].engine # m.launch
      BY DEF EnvInv, EnvReq
    <2>5a. EnvType(e1)
      BY <2>2, <2>3 DEF EnvInv, EnvType, Lives
    <2>5b. EnvPage(e1) /\ EnvReq(e1) /\ EnvGstEq(env, e1)
      BY <2>2, <2>4 DEF EnvInv, EnvPage, EnvReq, EnvGstEq
    <2> QED
      BY <1>2, <2>2, <2>5a, <2>5b DEF EnvInv
  <1> QED
    BY <1>1, <1>2

LEMMA DeliverOneStop ==
  ASSUME NEW env, EnvInv(env), NEW m,
         m.k = "stop", m.launch \in Launches
  PROVE  LET e1 == DeliverOne(env, m)
         IN /\ EnvInv(e1)
            /\ EnvGstEq(env, e1)
            /\ e1.cmds = env.cmds /\ e1.served = env.served
            /\ \A l \in Launches : l # m.launch => e1.eng[l] = env.eng[l]
            /\ e1.eng[m.launch].life \in {"absent", "stopped", "exited"}
            /\ env.eng[m.launch].life \in {"stopped", "exited"} => e1.eng[m.launch].life \in {"stopped", "exited"}
            /\ env.eng[m.launch].life = "absent" => e1.eng[m.launch].life = "absent"
            /\ \A l \in Launches :
                  /\ (env.eng[l].life \in {"absent", "stopped", "exited"} => e1.eng[l].life \in {"absent", "stopped", "exited"})
                  /\ (env.eng[l].life \in {"stopped", "exited"} => e1.eng[l].life \in {"stopped", "exited"})
                  /\ (env.eng[l].life = "absent" => e1.eng[l].life = "absent")
                  /\ (env.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"} =>
                         e1.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"})
  <1> DEFINE e1 == DeliverOne(env, m)
             l == m.launch
  <1>1. e1 = Stopped(env, l)
    BY DEF DeliverOne
  <1>2. CASE env.eng[l].life \in {"absent", "stopped", "exited"}
    <2>1. e1 = env
      BY <1>1, <1>2 DEF Stopped
    <2> QED
      BY <1>2, <2>1 DEF EnvGstEq
  <1>3. CASE ~(env.eng[l].life \in {"absent", "stopped", "exited"})
    <2> DEFINE ex == [k |-> "exit", host |-> Info[l].host, launch |-> l]
               env1 == [env EXCEPT !.eng[l].life = "stopped", !.exits = Append(@, ex)]
               qs == {q \in Requests : env.req[q].st = "running" /\ env.req[q].engine = l}
    <2>1. e1 = EndRequests(env1, l)
      BY <1>1, <1>3 DEF Stopped
    <2>2. IsSeq(env.exits) /\ Len(env.exits) \in Nat
      BY IsSeqLen DEF EnvInv, EnvType
    <2>3. IsSeq(Append(env.exits, ex)) /\ Len(Append(env.exits, ex)) = Len(env.exits) + 1
          /\ (\A i \in 1..Len(env.exits) : Append(env.exits, ex)[i] = env.exits[i])
          /\ Append(env.exits, ex)[Len(env.exits) + 1] = ex
      BY <2>2, IsSeqAppend
    <2>4. /\ EnvShape(e1) /\ e1.cmds = env.cmds /\ e1.served = env.served /\ e1.exits = Append(env.exits, ex)
          /\ DOMAIN e1.eng = Launches /\ \A l2 \in Launches : l2 # l => e1.eng[l2] = env.eng[l2]
          /\ EngShape(e1.eng[l]) /\ e1.eng[l].life = "stopped"
          /\ e1.eng[l].gst = env.eng[l].gst /\ e1.eng[l].gen = env.eng[l].gen
          /\ e1.eng[l].next = env.eng[l].next /\ e1.eng[l].numbered = env.eng[l].numbered
          /\ e1.eng[l].whole = env.eng[l].whole /\ e1.eng[l].helloed = env.eng[l].helloed
      BY <2>1 DEF EndRequests, EnvInv, EnvType, EnvShape, EngShape
    <2>5. /\ DOMAIN e1.req = Requests
          /\ \A q \in Requests : e1.req[q] = IF q \in qs THEN [env.req[q] EXCEPT !.st = "done"] ELSE env.req[q]
          /\ DOMAIN e1.pages = DOMAIN Pages0
          /\ \A h \in DOMAIN Pages0 :
                /\ DOMAIN e1.pages[h] = DOMAIN Pages0[h]
                /\ \A k \in DOMAIN Pages0[h] :
                      e1.pages[h][k] = IF \E q \in qs : env.req[q].host = h /\ env.req[q].page = k
                                       THEN [env.pages[h][k] EXCEPT !.holder = 0]
                                       ELSE env.pages[h][k]
      BY <2>1 DEF EndRequests, EnvInv, EnvType, EnvShape
    <2>6. EnvType(e1) /\ EnvPage(e1) /\ EnvGstEq(env, e1)
      BY <2>2, <2>3, <2>4, <2>5 DEF EnvInv, EnvType, EnvPage, EnvGstEq, Lives, ReqShape, PageShape
    <2>7. EnvReq(e1)
      <3> SUFFICES ASSUME NEW q \in Requests, e1.req[q].st = "running"
                   PROVE  /\ e1.req[q].engine \in Launches
                          /\ e1.req[q].host = Info[e1.req[q].engine].host
                          /\ e1.req[q].epoch = Info[e1.req[q].engine].epoch
                          /\ e1.req[q].host \in DOMAIN Pages0
                          /\ e1.req[q].page \in DOMAIN Pages0[e1.req[q].host]
                          /\ e1.eng[e1.req[q].engine].life \in {"serving", "draining"}
                          /\ e1.req[q].epoch \in e1.pages[e1.req[q].host][e1.req[q].page].owners
                          /\ e1.pages[e1.req[q].host][e1.req[q].page].holder = q
                          /\ e1.pages[e1.req[q].host][e1.req[q].page].content =
                                IF e1.req[q].keep THEN Mixed ELSE Content(e1.req[q].epoch)
        BY DEF EnvReq
      <3>1. q \notin qs /\ e1.req[q] = env.req[q] /\ env.req[q].st = "running" /\ env.req[q].engine # l
        BY <2>5 DEF EnvInv, EnvType, ReqShape
      <3>2. /\ env.req[q].engine \in Launches /\ env.req[q].host = Info[env.req[q].engine].host
            /\ env.req[q].epoch = Info[env.req[q].engine].epoch
            /\ env.req[q].host \in DOMAIN Pages0 /\ env.req[q].page \in DOMAIN Pages0[env.req[q].host]
            /\ env.eng[env.req[q].engine].life \in {"serving", "draining"}
            /\ env.req[q].epoch \in env.pages[env.req[q].host][env.req[q].page].owners
            /\ env.pages[env.req[q].host][env.req[q].page].holder = q
            /\ env.pages[env.req[q].host][env.req[q].page].content =
                  IF env.req[q].keep THEN Mixed ELSE Content(env.req[q].epoch)
        BY <3>1 DEF EnvInv, EnvReq
      <3>3. ~\E q2 \in qs : env.req[q2].host = env.req[q].host /\ env.req[q2].page = env.req[q].page
        <4> SUFFICES ASSUME NEW q2 \in qs, env.req[q2].host = env.req[q].host, env.req[q2].page = env.req[q].page
                     PROVE  FALSE
          OBVIOUS
        <4>1. q2 # q /\ env.pages[env.req[q2].host][env.req[q2].page].holder = q2
          BY <3>1 DEF EnvInv, EnvReq
        <4> QED
          BY <3>2, <4>1
      <3>4. e1.pages[env.req[q].host][env.req[q].page] = env.pages[env.req[q].host][env.req[q].page]
        BY <3>2, <3>3, <2>5
      <3> QED
        BY <3>1, <3>2, <3>4, <2>4
    <2> QED
      BY <1>3, <2>4, <2>6, <2>7 DEF EnvInv
  <1> QED
    BY <1>2, <1>3

LEMMA DeliverOneClaim ==
  ASSUME NEW env, EnvInv(env), NEW m, m.k = "claim",
         ~m.refused =>
            \A l \in Launches :
               Info[l].host = m.host /\ Info[l].epoch \in (m.retire \cup (IF m.scopes = {} THEN {m.epoch} ELSE {}))
               => env.eng[l].life \notin {"serving", "draining"}
  PROVE  LET e1 == DeliverOne(env, m)
         IN /\ EnvInv(e1)
            /\ EnvGstEq(env, e1)
            /\ e1.cmds = env.cmds /\ e1.eng = env.eng /\ e1.req = env.req
            /\ e1.served = env.served /\ e1.exits = env.exits
  <1> DEFINE e1 == DeliverOne(env, m)
             ends == m.retire \cup (IF m.scopes = {} THEN {m.epoch} ELSE {})
  <1>0. DOMAIN env.pages = DOMAIN Pages0
    BY DEF EnvInv, EnvType
  <1>1. CASE m.refused \/ m.host \notin DOMAIN Pages0
    <2>1. e1 = env
      BY <1>0, <1>1 DEF DeliverOne, ClaimEffect
    <2> QED
      BY <2>1 DEF EnvGstEq
  <1>2. CASE ~m.refused /\ m.host \in DOMAIN Pages0
    <2>0. e1 = ClaimEffect(env, m)
      BY <1>2 DEF DeliverOne
    <2>1. e1 = [env EXCEPT !.pages[m.host] = [k \in DOMAIN env.pages[m.host] |-> GiveUp(env.pages[m.host][k], ends)]]
      BY <1>0, <1>2, <2>0 DEF ClaimEffect
    <2>2. /\ EnvShape(e1) /\ e1.cmds = env.cmds /\ e1.eng = env.eng /\ e1.req = env.req
          /\ e1.served = env.served /\ e1.exits = env.exits
          /\ DOMAIN e1.pages = DOMAIN Pages0
          /\ \A h \in DOMAIN Pages0 :
                /\ DOMAIN e1.pages[h] = DOMAIN Pages0[h]
                /\ (h # m.host => e1.pages[h] = env.pages[h])
          /\ \A k \in DOMAIN Pages0[m.host] :
                /\ e1.pages[m.host][k] = GiveUp(env.pages[m.host][k], ends)
                /\ PageShape(e1.pages[m.host][k])
                /\ e1.pages[m.host][k].holder \in Requests \cup {0}
                /\ e1.pages[m.host][k].content = env.pages[m.host][k].content
                /\ e1.pages[m.host][k].key = None \/ e1.pages[m.host][k].key = env.pages[m.host][k].key
      BY <1>2, <2>1 DEF EnvInv, EnvType, EnvShape, PageShape, GiveUp
    <2>3. EnvType(e1) /\ EnvPage(e1) /\ EnvGstEq(env, e1)
      BY <2>2 DEF EnvInv, EnvType, EnvPage, EnvGstEq
    <2>4. EnvReq(e1)
      <3> SUFFICES ASSUME NEW q \in Requests, env.req[q].st = "running"
                   PROVE  /\ env.req[q].engine \in Launches
                          /\ env.req[q].host = Info[env.req[q].engine].host
                          /\ env.req[q].epoch = Info[env.req[q].engine].epoch
                          /\ env.req[q].host \in DOMAIN Pages0
                          /\ env.req[q].page \in DOMAIN Pages0[env.req[q].host]
                          /\ env.eng[env.req[q].engine].life \in {"serving", "draining"}
                          /\ env.req[q].epoch \in e1.pages[env.req[q].host][env.req[q].page].owners
                          /\ e1.pages[env.req[q].host][env.req[q].page].holder = q
                          /\ e1.pages[env.req[q].host][env.req[q].page].content =
                                IF env.req[q].keep THEN Mixed ELSE Content(env.req[q].epoch)
        BY <2>2 DEF EnvReq
      <3>1. /\ env.req[q].engine \in Launches
            /\ env.req[q].host = Info[env.req[q].engine].host
            /\ env.req[q].epoch = Info[env.req[q].engine].epoch
            /\ env.req[q].host \in DOMAIN Pages0
            /\ env.req[q].page \in DOMAIN Pages0[env.req[q].host]
            /\ env.eng[env.req[q].engine].life \in {"serving", "draining"}
            /\ env.req[q].epoch \in env.pages[env.req[q].host][env.req[q].page].owners
            /\ env.pages[env.req[q].host][env.req[q].page].holder = q
            /\ env.pages[env.req[q].host][env.req[q].page].content =
                  IF env.req[q].keep THEN Mixed ELSE Content(env.req[q].epoch)
        BY DEF EnvInv, EnvReq
      <3>2. CASE env.req[q].host # m.host
        BY <3>1, <3>2, <2>2
      <3>3. CASE env.req[q].host = m.host
        <4>1. env.req[q].epoch \notin ends
          BY <1>2, <3>1, <3>3
        <4> DEFINE pg == env.pages[m.host][env.req[q].page]
                   ow == pg.owners \ ends
        <4>2. env.req[q].epoch \in ow /\ ow # {}
          BY <3>1, <3>3, <4>1
        <4>3. GiveUp(pg, ends) = [pg EXCEPT !.owners = ow]
          BY <4>2 DEF GiveUp
        <4> QED
          BY <3>1, <3>3, <4>2, <4>3, <2>2 DEF EnvInv, EnvType, PageShape
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <2>2, <2>3, <2>4 DEF EnvInv
  <1> QED
    BY <1>1, <1>2

LEMMA DeliverOneServe ==
  ASSUME NEW env, EnvInv(env), NEW m, m.k = "serve", m.epoch \in DOMAIN Seed
  PROVE  LET e1 == DeliverOne(env, m)
         IN /\ EnvInv(e1) /\ EnvGstEq(env, e1)
            /\ e1.cmds = env.cmds /\ e1.eng = env.eng /\ e1.pages = env.pages
            /\ e1.req = env.req /\ e1.exits = env.exits /\ e1.served = m.epoch
  <1> DEFINE e1 == DeliverOne(env, m)
  <1>1. e1 = [env EXCEPT !.served = m.epoch]
    BY DEF DeliverOne
  <1>2. /\ EnvShape(e1) /\ e1.cmds = env.cmds /\ e1.eng = env.eng /\ e1.pages = env.pages
        /\ e1.req = env.req /\ e1.exits = env.exits /\ e1.served = m.epoch
    BY <1>1 DEF EnvInv, EnvType, EnvShape
  <1>3. EnvType(e1) /\ EnvPage(e1) /\ EnvReq(e1) /\ EnvGstEq(env, e1)
    BY <1>2 DEF EnvInv, EnvType, EnvPage, EnvReq, EnvGstEq
  <1> QED
    BY <1>2, <1>3 DEF EnvInv

LEMMA DeliverOneOther ==
  ASSUME NEW env, NEW m, m.k \in {"publish", "keep", "room_wanted"}
  PROVE  DeliverOne(env, m) = env
  BY DEF DeliverOne

-----------------------------------------------------------------------------
(* Updater subroutine lemmas (part 1).                                     *)

LEMMA RecordStepProp ==
  ASSUME NEW w, WorldShape(w), NEW e, NEW r
  PROVE  LET w1 == Record(w, e, r)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d.active = w.d.active /\ w1.d.u = w.d.u /\ w1.d.ended = w.d.ended
            /\ w1.d.unavailable = w.d.unavailable /\ w1.d.retire = w.d.retire
            /\ w1.d.trial = w.d.trial /\ w1.d.cur = w.d.cur /\ w1.d.revs = w.d.revs
  BY DEF Record, WorldShape, DaemonShape

LEMMA OnRecordsProp ==
  ASSUME NEW w, WorldShape(w), NEW es, IsSeq(es), NEW op \in {"switched", "committed", "rolled_back"}
  PROVE  LET w1 == OnRecords(w, es, op)
         IN /\ WorldShape(w1)
            /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d.active = w.d.active /\ w1.d.u = w.d.u /\ w1.d.ended = w.d.ended
            /\ w1.d.unavailable = w.d.unavailable /\ w1.d.retire = w.d.retire
            /\ w1.d.trial = w.d.trial /\ w1.d.cur = w.d.cur /\ w1.d.revs = w.d.revs
  <1> DEFINE StepOp(x, e) ==
               CASE op = "switched" -> Switched(x, e)
                 [] op = "committed" -> CommittedRec(x, e)
                 [] op = "rolled_back" -> RolledBackRec(x, e)
  <1>0a. IsSeq(es)
    OBVIOUS
  <1>0. Len(es) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(es) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], es[i])]
                 /\ Fold(es, w, StepOp) = f[Len(es)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(es) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], es[i])]
                 /\ Fold(es, w, StepOp) = f[Len(es)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(es) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], es[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(es) =>
           /\ WorldShape(f[k]) /\ f[k].out = w.out /\ f[k].refuse = w.refuse
           /\ f[k].d.active = w.d.active /\ f[k].d.u = w.d.u /\ f[k].d.ended = w.d.ended
           /\ f[k].d.unavailable = w.d.unavailable /\ f[k].d.retire = w.d.retire
           /\ f[k].d.trial = w.d.trial /\ f[k].d.cur = w.d.cur /\ f[k].d.revs = w.d.revs
  <1>2. Inv(0)
    BY <1>0, <1>1b DEF Inv
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(es) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(es) /\ f[k + 1] = StepOp(f[k], es[k + 1])
      BY <1>0, <1>1b
    <2>2. WorldShape(f[k])
      BY <2>1 DEF Inv
    <2>3. CASE op = "switched"
      <3> DEFINE rec == f[k].d.recs[es[k + 1]]
                 rv == [rec EXCEPT !.prev = rec.mods, !.mods = U(f[k]).tmods,
                                   !.status = IF rec.status = "serving" THEN "trial" ELSE rec.status]
      <3>1. f[k + 1] = Record(f[k], es[k + 1], rv)
        BY <2>1, <2>3 DEF StepOp, Switched
      <3> QED
        BY <2>1, <2>2, <3>1, RecordStepProp DEF Inv
    <2>4. CASE op = "committed"
      <3> DEFINE rv == [f[k].d.recs[es[k + 1]] EXCEPT !.prev = "none", !.status = "serving"]
      <3>1. f[k + 1] = Record(f[k], es[k + 1], rv)
        BY <2>1, <2>4 DEF StepOp, CommittedRec
      <3> QED
        BY <2>1, <2>2, <3>1, RecordStepProp DEF Inv
    <2>5. CASE op = "rolled_back"
      <3> DEFINE rec == f[k].d.recs[es[k + 1]]
                 rv == [rec EXCEPT !.mods = IF rec.prev # "none" THEN rec.prev ELSE rec.mods,
                                   !.prev = "none", !.status = "serving"]
      <3>1. f[k + 1] = Record(f[k], es[k + 1], rv)
        BY <2>1, <2>5 DEF StepOp, RolledBackRec
      <3> QED
        BY <2>1, <2>2, <3>1, RecordStepProp DEF Inv
    <2> QED
      BY <2>3, <2>4, <2>5
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[Len(es)]
        IN /\ WorldShape(w1)
           /\ w1.out = w.out /\ w1.refuse = w.refuse
           /\ w1.d.active = w.d.active /\ w1.d.u = w.d.u /\ w1.d.ended = w.d.ended
           /\ w1.d.unavailable = w.d.unavailable /\ w1.d.retire = w.d.retire
           /\ w1.d.trial = w.d.trial /\ w1.d.cur = w.d.cur /\ w1.d.revs = w.d.revs
    BY <1>0, <1>4 DEF Inv
  <1>6. OnRecords(w, es, op) = f[Len(es)]
    BY ONLY <1>1, IsaM("auto") DEF OnRecords, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA PublishHostsProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), NEW hosts, IsSeq(hosts), NEW epoch
  PROVE  LET w1 == PublishHosts(w, hosts, epoch)
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ Deliver(env0, w1.out) = Deliver(env0, w.out)
  <1> DEFINE StepOp(x, h) ==
               Send(x, [k |-> "publish", host |-> h, epoch |-> epoch,
                        refused |-> [k |-> "publish", host |-> h, epoch |-> epoch] \in x.refuse])
  <1>0a. IsSeq(hosts)
    OBVIOUS
  <1>0. Len(hosts) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(hosts) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], hosts[i])]
                 /\ Fold(hosts, w, StepOp) = f[Len(hosts)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(hosts) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], hosts[i])]
                 /\ Fold(hosts, w, StepOp) = f[Len(hosts)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(hosts) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], hosts[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(hosts) =>
           /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
           /\ Deliver(env0, f[k].out) = Deliver(env0, w.out)
  <1>2. Inv(0)
    BY <1>0, <1>1b DEF Inv
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(hosts) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(hosts) /\ f[k + 1] = StepOp(f[k], hosts[k + 1])
      BY <1>0, <1>1b
    <2> DEFINE m == [k |-> "publish", host |-> hosts[k + 1], epoch |-> epoch,
                     refused |-> [k |-> "publish", host |-> hosts[k + 1], epoch |-> epoch] \in f[k].refuse]
    <2>2. WorldShape(f[k]) /\ IsSeq(f[k].out)
      BY <2>1 DEF Inv, WorldShape
    <2>3. IsSeq(Send(f[k], m).out) /\ Deliver(env0, Send(f[k], m).out) = DeliverOne(Deliver(env0, f[k].out), m)
      BY <2>2, SendEnv DEF WorldShape
    <2>4. DeliverOne(Deliver(env0, f[k].out), m) = Deliver(env0, f[k].out)
      BY DeliverOneOther
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF Inv, StepOp, WorldShape, Send
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. WorldShape(f[Len(hosts)]) /\ f[Len(hosts)].d = w.d /\ f[Len(hosts)].refuse = w.refuse
        /\ Deliver(env0, f[Len(hosts)].out) = Deliver(env0, w.out)
    BY <1>0, <1>4 DEF Inv
  <1>6. PublishHosts(w, hosts, epoch) = f[Len(hosts)]
    BY ONLY <1>1, IsaM("auto") DEF PublishHosts, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA HeadsIsSeq ==
  ASSUME NEW engines, IsSeq(engines), NEW hosts, NEW acc, IsSeq(acc)
  PROVE  IsSeq(Heads(engines, hosts, acc))
  <1> DEFINE StepOp(a, e) == IF e.host \in hosts /\ e.head \notin Range(a) THEN Append(a, e.head) ELSE a
  <1>0a. IsSeq(engines)
    OBVIOUS
  <1>0. Len(engines) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(engines) |-> IF i = 0 THEN acc ELSE StepOp(f[i - 1], engines[i])]
                 /\ Fold(engines, acc, StepOp) = f[Len(engines)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(engines) |-> IF i = 0 THEN acc ELSE StepOp(f[i - 1], engines[i])]
                 /\ Fold(engines, acc, StepOp) = f[Len(engines)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(engines) |-> IF i = 0 THEN acc ELSE StepOp(f[i - 1], engines[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) == k <= Len(engines) => IsSeq(f[k])
  <1>2. Inv(0)
    BY <1>0, <1>1b DEF Inv
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(engines) PROVE IsSeq(f[k + 1])
      BY DEF Inv
    <2>1. k <= Len(engines) /\ f[k + 1] = StepOp(f[k], engines[k + 1]) /\ IsSeq(f[k])
      BY <1>0, <1>1b DEF Inv
    <2> QED
      BY <2>1, IsSeqAppend DEF StepOp
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. IsSeq(f[Len(engines)])
    BY <1>0, <1>4 DEF Inv
  <1>6. Heads(engines, hosts, acc) = f[Len(engines)]
    BY ONLY <1>1, IsaM("auto") DEF Heads, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA GrowOnProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW hosts, NEW engines, IsSeq(engines),
         \A i \in 1..Len(engines) : engines[i].launch \in Launches
  PROVE  LET w1 == GrowOn(w, hosts, engines)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "grow")
  <1> DEFINE hs == Heads(engines, hosts, << >>)
             e0 == Deliver(env0, w.out)
             StepOp(x, h) ==
               LET k == FirstIndex(engines, LAMBDA e : e.launch = h)
               IN IF k = 0 THEN x ELSE Cmd(x, engines[k], "grow")
  <1>0. IsSeq(hs) /\ Len(hs) \in Nat /\ Len(engines) \in Nat /\ DOMAIN engines = 1..Len(engines)
    BY IsSeqEmpty, HeadsIsSeq, IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(hs) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], hs[i])]
                 /\ Fold(hs, w, StepOp) = f[Len(hs)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(hs) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], hs[i])]
                 /\ Fold(hs, w, StepOp) = f[Len(hs)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(hs) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], hs[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(hs) =>
           LET ek == Deliver(env0, f[k].out)
           IN /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                    /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                    /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "grow")
  <1>2. Inv(0)
    <2>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY <1>0, <1>1b, <2>1 DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(hs) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(hs) /\ f[k + 1] = StepOp(f[k], hs[k + 1])
      <3>1. k <= Len(hs) /\ k + 1 \in 0..Len(hs) /\ k + 1 # 0 /\ (k + 1) - 1 = k
        BY <1>0
      <3> HIDE DEF StepOp
      <3> QED
        BY <3>1, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
               idx == FirstIndex(engines, LAMBDA e : e.launch = hs[k + 1])
    <2>2. WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ \A l \in Launches :
                /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "grow")
      BY <2>1 DEF Inv
    <2>3. CASE idx = 0
      <3>1. f[k + 1] = f[k]
        BY <2>1, <2>3 DEF StepOp
      <3> QED
        BY <2>2, <3>1 DEF Inv
    <2>4. CASE idx # 0
      <3>1. idx \in DOMAIN engines /\ idx \in 1..Len(engines)
        <4> DEFINE S == {i \in 1..Len(engines) : engines[i].launch = hs[k + 1]}
        <4>1. S # {} /\ S \subseteq Nat
          BY <2>4, <1>0 DEF FirstIndex, S
        <4>2. \E m \in S : \A y \in S : m <= y
          BY <4>1, NatSetHasMin
        <4>3. \E i \in DOMAIN engines : engines[i].launch = hs[k + 1] /\ \A j \in 1..(i - 1) : ~(engines[j].launch = hs[k + 1])
          BY <1>0, <4>2 DEF S
        <4> QED
          BY <1>0, <2>4, <4>3 DEF FirstIndex
      <3>2. engines[idx].launch \in Launches
        BY <3>1
      <3> DEFINE m == [k |-> "grow", to |-> engines[idx].launch]
                 ek1 == DeliverOne(ek, m)
      <3>3. f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
        BY <2>1, <2>4, <2>2 DEF StepOp, Cmd, WorldShape
      <3>4. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
        BY <2>2, <3>3, SendEnv DEF WorldShape
      <3>5. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
            /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
            /\ ek1.served = ek.served /\ ek1.exits = ek.exits
            /\ Len(ek1.cmds[m.to]) = Len(ek.cmds[m.to]) + 1
            /\ (\A j \in 1..Len(ek.cmds[m.to]) : ek1.cmds[m.to][j] = ek.cmds[m.to][j])
            /\ ek1.cmds[m.to][Len(ek.cmds[m.to]) + 1] = m
            /\ (\A l \in Launches : l # m.to => ek1.cmds[l] = ek.cmds[l])
        BY <2>2, <3>2, DeliverOneCmd
      <3>6. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
        <4> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
          OBVIOUS
        <4> QED
          BY <2>2, IsSeqLen DEF EnvInv, EnvType
      <3> QED
        BY <2>2, <3>3, <3>4, <3>5, <3>6 DEF Inv, WorldShape, Send, EnvGstEq
    <2> QED
      BY <2>3, <2>4
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[Len(hs)]
            e1 == Deliver(env0, w1.out)
        IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches :
                 /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                 /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                 /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "grow")
    BY <1>0, <1>4 DEF Inv
  <1>6. GrowOn(w, hosts, engines) = f[Len(hs)]
    BY ONLY <1>1, IsaM("auto") DEF GrowOn, GrowHeads, hs, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA StopAllProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW engines, IsSeq(engines),
         \A i \in 1..Len(engines) : engines[i].launch \in Launches
  PROVE  LET w1 == StopAll(w, engines)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.cmds = e0.cmds /\ e1.served = e0.served
            /\ \A i \in 1..Len(engines) : e1.eng[engines[i].launch].life \in {"absent", "stopped", "exited"}
            /\ \A l \in Launches :
                  /\ ((\A i \in 1..Len(engines) : engines[i].launch # l) => e1.eng[l] = e0.eng[l])
                  /\ (e0.eng[l].life \in {"absent", "stopped", "exited"} => e1.eng[l].life \in {"absent", "stopped", "exited"})
                  /\ (e0.eng[l].life \in {"stopped", "exited"} => e1.eng[l].life \in {"stopped", "exited"})
                  /\ (e0.eng[l].life = "absent" => e1.eng[l].life = "absent")
                  /\ (e0.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"} =>
                         e1.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"})
  <1> DEFINE e0 == Deliver(env0, w.out)
             StepOp(x, e) == Stop(x, e.launch)
  <1>0a. IsSeq(engines)
    OBVIOUS
  <1>0. Len(engines) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(engines) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], engines[i])]
                 /\ Fold(engines, w, StepOp) = f[Len(engines)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(engines) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], engines[i])]
                 /\ Fold(engines, w, StepOp) = f[Len(engines)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(engines) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], engines[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(engines) =>
           LET ek == Deliver(env0, f[k].out)
           IN /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.cmds = e0.cmds /\ ek.served = e0.served
              /\ \A i \in 1..k : ek.eng[engines[i].launch].life \in {"absent", "stopped", "exited"}
              /\ \A l \in Launches :
                    /\ ((\A i \in 1..k : engines[i].launch # l) => ek.eng[l] = e0.eng[l])
                    /\ (e0.eng[l].life \in {"absent", "stopped", "exited"} => ek.eng[l].life \in {"absent", "stopped", "exited"})
                    /\ (e0.eng[l].life \in {"stopped", "exited"} => ek.eng[l].life \in {"stopped", "exited"})
                    /\ (e0.eng[l].life = "absent" => ek.eng[l].life = "absent")
                    /\ (e0.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"} =>
                           ek.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"})
  <1>2. Inv(0)
    BY <1>0, <1>1b DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(engines) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(engines) /\ f[k + 1] = StepOp(f[k], engines[k + 1])
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
               m == [k |-> "stop", launch |-> engines[k + 1].launch]
               ek1 == DeliverOne(ek, m)
    <2>2. WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek) /\ ek.cmds = e0.cmds /\ ek.served = e0.served
          /\ (\A i \in 1..k : ek.eng[engines[i].launch].life \in {"absent", "stopped", "exited"})
          /\ \A l \in Launches :
                /\ ((\A i \in 1..k : engines[i].launch # l) => ek.eng[l] = e0.eng[l])
                /\ (e0.eng[l].life \in {"absent", "stopped", "exited"} => ek.eng[l].life \in {"absent", "stopped", "exited"})
                /\ (e0.eng[l].life \in {"stopped", "exited"} => ek.eng[l].life \in {"stopped", "exited"})
                /\ (e0.eng[l].life = "absent" => ek.eng[l].life = "absent")
                /\ (e0.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"} =>
                       ek.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"})
      BY <2>1 DEF Inv
    <2>3. m.launch \in Launches /\ f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
      BY <2>1, <2>2 DEF StepOp, Stop, WorldShape
    <2>4. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
      BY <2>2, <2>3, SendEnv DEF WorldShape
    <2>5. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1) /\ ek1.cmds = ek.cmds /\ ek1.served = ek.served
          /\ ek1.eng[m.launch].life \in {"absent", "stopped", "exited"}
          /\ (\A l \in Launches : l # m.launch => ek1.eng[l] = ek.eng[l])
          /\ \A l \in Launches :
                /\ (ek.eng[l].life \in {"absent", "stopped", "exited"} => ek1.eng[l].life \in {"absent", "stopped", "exited"})
                /\ (ek.eng[l].life \in {"stopped", "exited"} => ek1.eng[l].life \in {"stopped", "exited"})
                /\ (ek.eng[l].life = "absent" => ek1.eng[l].life = "absent")
                /\ (ek.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"} =>
                       ek1.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"})
      BY <2>2, <2>3, DeliverOneStop
    <2>6. \A i \in 1..(k + 1) : ek1.eng[engines[i].launch].life \in {"absent", "stopped", "exited"}
      BY <1>0, <2>1, <2>2, <2>5
    <2>7. \A l \in Launches :
            /\ ((\A i \in 1..(k + 1) : engines[i].launch # l) => ek1.eng[l] = e0.eng[l])
            /\ (e0.eng[l].life \in {"absent", "stopped", "exited"} => ek1.eng[l].life \in {"absent", "stopped", "exited"})
            /\ (e0.eng[l].life \in {"stopped", "exited"} => ek1.eng[l].life \in {"stopped", "exited"})
            /\ (e0.eng[l].life = "absent" => ek1.eng[l].life = "absent")
            /\ (e0.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"} =>
                   ek1.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"})
      BY <2>2, <2>5
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF Inv, WorldShape, Send, EnvGstEq
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[Len(engines)]
            e1 == Deliver(env0, w1.out)
        IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.cmds = e0.cmds /\ e1.served = e0.served
           /\ \A i \in 1..Len(engines) : e1.eng[engines[i].launch].life \in {"absent", "stopped", "exited"}
           /\ \A l \in Launches :
                 /\ ((\A i \in 1..Len(engines) : engines[i].launch # l) => e1.eng[l] = e0.eng[l])
                 /\ (e0.eng[l].life \in {"absent", "stopped", "exited"} => e1.eng[l].life \in {"absent", "stopped", "exited"})
                 /\ (e0.eng[l].life \in {"stopped", "exited"} => e1.eng[l].life \in {"stopped", "exited"})
                 /\ (e0.eng[l].life = "absent" => e1.eng[l].life = "absent")
                 /\ (e0.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"} =>
                        e1.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"})
    BY <1>0, <1>4 DEF Inv
  <1>6. StopAll(w, engines) = f[Len(engines)]
    BY ONLY <1>1, IsaM("auto") DEF StopAll, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA ClaimHostsProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW hosts, IsSeq(hosts), NEW epoch, NEW keeping, NEW retire, NEW releasing,
         \A i \in 1..Len(hosts) : \A l \in Launches :
            Info[l].host = hosts[i]
            /\ Info[l].epoch \in (retire \cup (IF ScopesOn(keeping, hosts[i]) = {} THEN {epoch} ELSE {}))
            => Deliver(env0, w.out).eng[l].life \notin {"serving", "draining"}
  PROVE  LET r == ClaimHosts(w, hosts, epoch, keeping, retire, releasing)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, r.w.out)
         IN /\ WorldShape(r.w) /\ r.w.d = w.d /\ r.w.refuse = w.refuse /\ r.err \in BOOLEAN
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.cmds = e0.cmds /\ e1.eng = e0.eng /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
  <1> DEFINE e0 == Deliver(env0, w.out)
             base == [w |-> w, err |-> FALSE]
             StepOp(st, h) ==
               IF st.err THEN st
               ELSE LET scopes == ScopesOn(keeping, h)
                        released == ScopesOn(releasing, h) \ scopes
                        w1 == ClaimReq(st.w, h, epoch, scopes, retire, released)
                    IN [w |-> w1, err |-> ClaimRefused(st.w, h, epoch)]
  <1>0a. IsSeq(hosts)
    OBVIOUS
  <1>0. Len(hosts) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(hosts) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], hosts[i])]
                 /\ Fold(hosts, base, StepOp) = f[Len(hosts)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(hosts) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], hosts[i])]
                 /\ Fold(hosts, base, StepOp) = f[Len(hosts)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(hosts) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], hosts[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(hosts) =>
           LET ek == Deliver(env0, f[k].w.out)
           IN /\ WorldShape(f[k].w) /\ f[k].w.d = w.d /\ f[k].w.refuse = w.refuse /\ f[k].err \in BOOLEAN
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.cmds = e0.cmds /\ ek.eng = e0.eng /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
  <1>2. Inv(0)
    BY <1>0, <1>1b DEF Inv, base, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(hosts) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(hosts) /\ f[k + 1] = StepOp(f[k], hosts[k + 1])
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].w.out)
               h == hosts[k + 1]
               scopes == ScopesOn(keeping, h)
               released == ScopesOn(releasing, h) \ scopes
               m == [k |-> "claim", host |-> h, epoch |-> epoch, scopes |-> scopes,
                     retire |-> retire, release |-> released,
                     refused |-> [k |-> "claim", host |-> h, epoch |-> epoch] \in f[k].w.refuse]
    <2>2. WorldShape(f[k].w) /\ f[k].w.d = w.d /\ f[k].w.refuse = w.refuse /\ f[k].err \in BOOLEAN
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.cmds = e0.cmds /\ ek.eng = e0.eng /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
      BY <2>1 DEF Inv
    <2>3. CASE f[k].err
      <3>1. f[k + 1] = f[k]
        BY <2>1, <2>3 DEF StepOp
      <3> QED
        BY <2>2, <3>1 DEF Inv
    <2>4. CASE ~f[k].err
      <3>1. f[k + 1] = [w |-> Send(f[k].w, m), err |-> ClaimRefused(f[k].w, h, epoch)]
            /\ f[k + 1].w = Send(f[k].w, m) /\ f[k + 1].err \in BOOLEAN /\ IsSeq(f[k].w.out)
        BY <2>1, <2>2, <2>4 DEF StepOp, ClaimReq, ClaimRefused, WorldShape
      <3>2. IsSeq(f[k + 1].w.out) /\ Deliver(env0, f[k + 1].w.out) = DeliverOne(ek, m)
        BY <2>2, <3>1, SendEnv DEF WorldShape
      <3>3. ~m.refused =>
              \A l \in Launches :
                 Info[l].host = m.host /\ Info[l].epoch \in (m.retire \cup (IF m.scopes = {} THEN {m.epoch} ELSE {}))
                 => ek.eng[l].life \notin {"serving", "draining"}
        BY <2>2
      <3>4. LET ek1 == DeliverOne(ek, m)
            IN /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
               /\ ek1.cmds = ek.cmds /\ ek1.eng = ek.eng /\ ek1.req = ek.req
               /\ ek1.served = ek.served /\ ek1.exits = ek.exits
        BY <2>2, <3>3, DeliverOneClaim
      <3> QED
        BY <2>2, <3>1, <3>2, <3>4 DEF Inv, WorldShape, Send, EnvGstEq
    <2> QED
      BY <2>3, <2>4
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET r == f[Len(hosts)]
            e1 == Deliver(env0, r.w.out)
        IN /\ WorldShape(r.w) /\ r.w.d = w.d /\ r.w.refuse = w.refuse /\ r.err \in BOOLEAN
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.cmds = e0.cmds /\ e1.eng = e0.eng /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
    BY <1>0, <1>4 DEF Inv
  <1>6. ClaimHosts(w, hosts, epoch, keeping, retire, releasing) = f[Len(hosts)]
    BY ONLY <1>1, IsaM("auto") DEF ClaimHosts, base, StepOp
  <1> QED
    BY ONLY <1>5, <1>6
=============================================================================
