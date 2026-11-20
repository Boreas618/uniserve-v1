------------------------- MODULE ConvergenceUpdater -------------------------
(***************************************************************************)
(* Part 2 of the updater library: generation and epoch fold helpers        *)
(* (`PrepareEach`, `SwitchEach`, `CmdEach`, `GenRollBackFold`,             *)
(* `SpawnTargets`, `PromoteTargets`, `DrainNodes`, `DrainTargets`,         *)
(* `RetireEverywhere`, `ReleaseShared`, `EpochRollBackFolds`).             *)
(***************************************************************************)
EXTENDS ConvergenceUpdater1

USE Assumptions DEF Design

-----------------------------------------------------------------------------
(* Generation and epoch fold helpers.                                      *)

LEMMA PrepareEachProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW ns, IsSeq(ns),
         \A i \in 1..Len(ns) : ns[i].launch \in Launches,
         \A i, j \in 1..Len(ns) : i # j => ns[i].launch # ns[j].launch,
         \A l \in Launches : Deliver(env0, w.out).cmds[l] = << >>
  PROVE  LET w1 == PrepareEach(w, ns)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
             NS == {ns[i].launch : i \in 1..Len(ns)}
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches \ NS : e1.cmds[l] = << >>
            /\ \A l \in NS : Len(e1.cmds[l]) = 1 /\ e1.cmds[l][1].k = "prepare"
  <1> DEFINE e0 == Deliver(env0, w.out)
             StepOp(x, n) == Cmd(x, n, "prepare")
  <1>0a. IsSeq(ns)
    OBVIOUS
  <1>0. Len(ns) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
                 /\ Fold(ns, w, StepOp) = f[Len(ns)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
                 /\ Fold(ns, w, StepOp) = f[Len(ns)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(ns) =>
           LET ek == Deliver(env0, f[k].out)
               NK == {ns[i].launch : i \in 1..k}
           IN /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches \ NK : ek.cmds[l] = << >>
              /\ \A l \in NK : Len(ek.cmds[l]) = 1 /\ ek.cmds[l][1].k = "prepare"
  <1>2. Inv(0)
    BY <1>0, <1>1b DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(ns) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(ns) /\ f[k + 1] = StepOp(f[k], ns[k + 1])
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
               NK == {ns[i].launch : i \in 1..k}
               NK1 == {ns[i].launch : i \in 1..(k + 1)}
               l0 == ns[k + 1].launch
               m == [k |-> "prepare", to |-> l0]
               ek1 == DeliverOne(ek, m)
    <2>2. WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ (\A l \in Launches \ NK : ek.cmds[l] = << >>)
          /\ (\A l \in NK : Len(ek.cmds[l]) = 1 /\ ek.cmds[l][1].k = "prepare")
      BY <2>1 DEF Inv
    <2>3. l0 \in Launches /\ l0 \notin NK /\ ek.cmds[l0] = << >> /\ Len(ek.cmds[l0]) = 0
      BY <1>0, <2>2, IsSeqEmpty
    <2>4. f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
      BY <2>1, <2>2 DEF StepOp, Cmd, WorldShape
    <2>5. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
      BY <2>2, <2>4, SendEnv DEF WorldShape
    <2>6. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
          /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
          /\ ek1.served = ek.served /\ ek1.exits = ek.exits
          /\ Len(ek1.cmds[l0]) = 1 /\ ek1.cmds[l0][1] = m
          /\ \A l \in Launches : l # l0 => ek1.cmds[l] = ek.cmds[l]
      BY <2>2, <2>3, DeliverOneCmd
    <2>7. NK1 = NK \cup {l0} /\ NK \subseteq Launches
      BY <1>0
    <2>8. WorldShape(f[k + 1]) /\ f[k + 1].d = w.d /\ f[k + 1].refuse = w.refuse
      BY <2>2, <2>4, <2>5 DEF WorldShape, Send
    <2> QED
      BY <1>0, <2>2, <2>3, <2>5, <2>6, <2>7, <2>8 DEF Inv, EnvGstEq
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[Len(ns)]
            e1 == Deliver(env0, w1.out)
            NS == {ns[i].launch : i \in 1..Len(ns)}
        IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches \ NS : e1.cmds[l] = << >>
           /\ \A l \in NS : Len(e1.cmds[l]) = 1 /\ e1.cmds[l][1].k = "prepare"
    BY <1>0, <1>4 DEF Inv
  <1>6. PrepareEach(w, ns) = f[Len(ns)]
    BY ONLY <1>1, IsaM("auto") DEF PrepareEach, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA SwitchEachProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW ns, IsSeq(ns),
         \A i \in 1..Len(ns) : ns[i].launch \in Launches /\ ns[i].gen = 2,
         \A i, j \in 1..Len(ns) : i # j => ns[i].launch # ns[j].launch,
         \A l \in Launches : Deliver(env0, w.out).cmds[l] = << >>
  PROVE  LET w1 == SwitchEach(w, ns)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
             NS == {ns[i].launch : i \in 1..Len(ns)}
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches \ NS : e1.cmds[l] = << >>
            /\ \A l \in NS : Len(e1.cmds[l]) = 1 /\ e1.cmds[l][1].k = "switch" /\ e1.cmds[l][1].g = 2
  <1> DEFINE e0 == Deliver(env0, w.out)
             StepOp(x, n) == SwitchCmd(x, n, n.gen)
  <1>0a. IsSeq(ns)
    OBVIOUS
  <1>0. Len(ns) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
                 /\ Fold(ns, w, StepOp) = f[Len(ns)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
                 /\ Fold(ns, w, StepOp) = f[Len(ns)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(ns) =>
           LET ek == Deliver(env0, f[k].out)
               NK == {ns[i].launch : i \in 1..k}
           IN /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches \ NK : ek.cmds[l] = << >>
              /\ \A l \in NK : Len(ek.cmds[l]) = 1 /\ ek.cmds[l][1].k = "switch" /\ ek.cmds[l][1].g = 2
  <1>2. Inv(0)
    BY <1>0, <1>1b DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(ns) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(ns) /\ f[k + 1] = StepOp(f[k], ns[k + 1])
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
               NK == {ns[i].launch : i \in 1..k}
               NK1 == {ns[i].launch : i \in 1..(k + 1)}
               l0 == ns[k + 1].launch
               m == [k |-> "switch", to |-> l0, g |-> ns[k + 1].gen]
               ek1 == DeliverOne(ek, m)
    <2>2. WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ (\A l \in Launches \ NK : ek.cmds[l] = << >>)
          /\ (\A l \in NK : Len(ek.cmds[l]) = 1 /\ ek.cmds[l][1].k = "switch" /\ ek.cmds[l][1].g = 2)
      BY <2>1 DEF Inv
    <2>3. l0 \in Launches /\ l0 \notin NK /\ ek.cmds[l0] = << >> /\ Len(ek.cmds[l0]) = 0 /\ ns[k + 1].gen = 2
      BY <1>0, <2>2, IsSeqEmpty
    <2>4. f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
      BY <2>1, <2>2 DEF StepOp, SwitchCmd, WorldShape
    <2>5. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
      BY <2>2, <2>4, SendEnv DEF WorldShape
    <2>6. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
          /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
          /\ ek1.served = ek.served /\ ek1.exits = ek.exits
          /\ Len(ek1.cmds[l0]) = 1 /\ ek1.cmds[l0][1] = m
          /\ \A l \in Launches : l # l0 => ek1.cmds[l] = ek.cmds[l]
      BY <2>2, <2>3, DeliverOneCmd
    <2>7. NK1 = NK \cup {l0} /\ NK \subseteq Launches
      BY <1>0
    <2>8. WorldShape(f[k + 1]) /\ f[k + 1].d = w.d /\ f[k + 1].refuse = w.refuse
      BY <2>2, <2>4, <2>5 DEF WorldShape, Send
    <2> QED
      BY <1>0, <2>2, <2>3, <2>5, <2>6, <2>7, <2>8 DEF Inv, EnvGstEq
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[Len(ns)]
            e1 == Deliver(env0, w1.out)
            NS == {ns[i].launch : i \in 1..Len(ns)}
        IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches \ NS : e1.cmds[l] = << >>
           /\ \A l \in NS : Len(e1.cmds[l]) = 1 /\ e1.cmds[l][1].k = "switch" /\ e1.cmds[l][1].g = 2
    BY <1>0, <1>4 DEF Inv
  <1>6. SwitchEach(w, ns) = f[Len(ns)]
    BY ONLY <1>1, IsaM("auto") DEF SwitchEach, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA CmdEachProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW ns, IsSeq(ns), NEW kind \in {"commit", "rollback"},
         \A i \in 1..Len(ns) : ns[i].launch \in Launches
  PROVE  LET w1 == Fold(ns, w, LAMBDA x, n : Cmd(x, n, kind))
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
             NS == {ns[i].launch : i \in 1..Len(ns)}
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches \ NS : e1.cmds[l] = e0.cmds[l]
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = kind)
  <1> DEFINE e0 == Deliver(env0, w.out)
             NS == {ns[i].launch : i \in 1..Len(ns)}
             StepOp(x, n) == Cmd(x, n, kind)
  <1>0a. IsSeq(ns)
    OBVIOUS
  <1>0. Len(ns) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
                 /\ Fold(ns, w, StepOp) = f[Len(ns)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
                 /\ Fold(ns, w, StepOp) = f[Len(ns)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(ns) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ns[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(ns) =>
           LET ek == Deliver(env0, f[k].out)
           IN /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches \ NS : ek.cmds[l] = e0.cmds[l]
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                    /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                    /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = kind)
  <1>2. Inv(0)
    <2>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY <1>0, <1>1b, <2>1 DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(ns) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(ns) /\ f[k + 1] = StepOp(f[k], ns[k + 1])
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
               l0 == ns[k + 1].launch
               m == [k |-> kind, to |-> l0]
               ek1 == DeliverOne(ek, m)
    <2>2. WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ (\A l \in Launches \ NS : ek.cmds[l] = e0.cmds[l])
          /\ \A l \in Launches :
                /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = kind)
      BY <2>1 DEF Inv
    <2>3. l0 \in Launches /\ l0 \in NS /\ f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
      BY <1>0, <2>1, <2>2 DEF StepOp, Cmd, WorldShape
    <2>4. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
      BY <2>2, <2>3, SendEnv DEF WorldShape
    <2>5. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
          /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
          /\ ek1.served = ek.served /\ ek1.exits = ek.exits
          /\ Len(ek1.cmds[l0]) = Len(ek.cmds[l0]) + 1
          /\ (\A j \in 1..Len(ek.cmds[l0]) : ek1.cmds[l0][j] = ek.cmds[l0][j])
          /\ ek1.cmds[l0][Len(ek.cmds[l0]) + 1] = m
          /\ \A l \in Launches : l # l0 => ek1.cmds[l] = ek.cmds[l]
      BY <2>2, <2>3, DeliverOneCmd
    <2>6. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY <2>2, IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF Inv, WorldShape, Send, EnvGstEq
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[Len(ns)]
            e1 == Deliver(env0, w1.out)
        IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches \ NS : e1.cmds[l] = e0.cmds[l]
           /\ \A l \in Launches :
                 /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                 /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                 /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = kind)
    BY <1>0, <1>4 DEF Inv
  <1>6. Fold(ns, w, LAMBDA x, n : Cmd(x, n, kind)) = f[Len(ns)]
    BY ONLY <1>1, IsaM("auto") DEF StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA GenRollBackFoldProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW failed, IsSeq(w.d.u.nodes), w.d.u.acked = {},
         \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].launch \in Launches
  PROVE  LET u == w.d.u
             w1 == FoldRange(Len(u.nodes), w, LAMBDA x, i :
                               IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                               ELSE Cmd(x, u.nodes[i], "rollback"))
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
             NS == {u.nodes[i].launch : i \in 1..Len(u.nodes)}
         IN /\ WorldShape(w1) /\ w1.refuse = w.refuse
            /\ w1.d = [w.d EXCEPT !.u.acked = IF failed \in 1..Len(u.nodes) THEN {failed} ELSE {}]
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches \ NS : e1.cmds[l] = e0.cmds[l]
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "rollback")
  <1> DEFINE u == w.d.u
             n == Len(u.nodes)
             e0 == Deliver(env0, w.out)
             NS == {u.nodes[i].launch : i \in 1..n}
             StepOp(x, i) == IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                             ELSE Cmd(x, u.nodes[i], "rollback")
  <1>0. n \in Nat /\ IsNat(n)
    BY IsSeqLen DEF IsNat
  <1>1a. \E f : /\ f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
                 /\ FoldRange(n, w, StepOp) = f[n]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0, FoldRangeDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
                 /\ FoldRange(n, w, StepOp) = f[n]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= n =>
           LET ek == Deliver(env0, f[k].out)
           IN /\ WorldShape(f[k]) /\ f[k].refuse = w.refuse
              /\ f[k].d = [w.d EXCEPT !.u.acked = IF failed \in 1..k THEN {failed} ELSE {}]
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches \ NS : ek.cmds[l] = e0.cmds[l]
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                    /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                    /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "rollback")
  <1>2. Inv(0)
    <2>1. [w.d EXCEPT !.u.acked = {}] = w.d
      <3>1. "acked" \in UpdateFields
        BY DEF UpdateFields
      <3>2. SetU(w, "acked", {}).d = [w.d EXCEPT !.u = [w.d.u EXCEPT !.acked = {}]]
            /\ SetU(w, "acked", {}).d.u.acked = {}
            /\ \A g \in UpdateFields : g # "acked" => SetU(w, "acked", {}).d.u[g] = w.d.u[g]
        BY <3>1, SetUProp
      <3>3. DOMAIN w.d.u = UpdateFields /\ DOMAIN [w.d.u EXCEPT !.acked = {}] = UpdateFields
            /\ [w.d.u EXCEPT !.acked = {}] = w.d.u
        BY <3>1, <3>2 DEF WorldShape, UpdateShape, UpdateFields
      <3> QED
        BY <3>3 DEF WorldShape, DaemonShape
    <2>2. \A l \in Launches : Len(e0.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY <1>0, <1>1b, <2>1, <2>2 DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= n PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= n /\ f[k + 1] = StepOp(f[k], k + 1)
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
    <2>2. WorldShape(f[k]) /\ f[k].refuse = w.refuse
          /\ f[k].d = [w.d EXCEPT !.u.acked = IF failed \in 1..k THEN {failed} ELSE {}]
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ (\A l \in Launches \ NS : ek.cmds[l] = e0.cmds[l])
          /\ \A l \in Launches :
                /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "rollback")
      BY <2>1 DEF Inv
    <2>3. CASE k + 1 = failed
      <3>1. f[k + 1] = SetU(f[k], "acked", U(f[k]).acked \cup {k + 1})
        BY <2>1, <2>3 DEF StepOp
      <3>2. failed \notin 1..k /\ failed \in 1..(k + 1)
        BY <2>3
      <3>3. U(f[k]).acked = {} /\ U(f[k]).acked \cup {k + 1} = {failed} /\ f[k].d = w.d
        <4>1. [w.d EXCEPT !.u.acked = {}] = w.d
          <5>1. "acked" \in UpdateFields
            BY DEF UpdateFields
          <5>2. DOMAIN w.d.u = UpdateFields /\ [w.d.u EXCEPT !.acked = {}] = w.d.u
            BY <5>1 DEF WorldShape, UpdateShape, UpdateFields
          <5> QED
            BY <5>2 DEF WorldShape, DaemonShape
        <4> QED
          BY <2>2, <2>3, <3>2, <4>1 DEF U
      <3>4. WorldShape(f[k + 1]) /\ f[k + 1].out = f[k].out /\ f[k + 1].refuse = f[k].refuse
            /\ f[k + 1].d = [w.d EXCEPT !.u.acked = {failed}]
        BY <2>2, <3>1, <3>3, SetUAckedProp
      <3> QED
        BY <2>2, <3>2, <3>4 DEF Inv
    <2>4. CASE k + 1 # failed
      <3> DEFINE l0 == u.nodes[k + 1].launch
                 m == [k |-> "rollback", to |-> l0]
                 ek1 == DeliverOne(ek, m)
      <3>1. l0 \in Launches /\ l0 \in NS /\ f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
        BY <1>0, <2>1, <2>2, <2>4 DEF StepOp, Cmd, WorldShape
      <3>2. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
        BY <2>2, <3>1, SendEnv DEF WorldShape
      <3>3. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
            /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
            /\ ek1.served = ek.served /\ ek1.exits = ek.exits
            /\ Len(ek1.cmds[l0]) = Len(ek.cmds[l0]) + 1
            /\ (\A j \in 1..Len(ek.cmds[l0]) : ek1.cmds[l0][j] = ek.cmds[l0][j])
            /\ ek1.cmds[l0][Len(ek.cmds[l0]) + 1] = m
            /\ \A l \in Launches : l # l0 => ek1.cmds[l] = ek.cmds[l]
        BY <2>2, <3>1, DeliverOneCmd
      <3>4. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
        <4> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
          OBVIOUS
        <4> QED
          BY <2>2, IsSeqLen DEF EnvInv, EnvType
      <3>5. (failed \in 1..(k + 1)) <=> (failed \in 1..k)
        BY <2>4
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3, <3>4, <3>5 DEF Inv, WorldShape, Send, EnvGstEq
    <2> QED
      BY <2>3, <2>4
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[n]
            e1 == Deliver(env0, w1.out)
        IN /\ WorldShape(w1) /\ w1.refuse = w.refuse
           /\ w1.d = [w.d EXCEPT !.u.acked = IF failed \in 1..n THEN {failed} ELSE {}]
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches \ NS : e1.cmds[l] = e0.cmds[l]
           /\ \A l \in Launches :
                 /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                 /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                 /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "rollback")
    BY <1>0, <1>4 DEF Inv
  <1>6. FoldRange(Len(u.nodes), w, LAMBDA x, i :
                    IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                    ELSE Cmd(x, u.nodes[i], "rollback")) = f[n]
    BY ONLY <1>1, IsaM("auto") DEF StepOp, n
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA SpawnTargetsProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW ls, IsSeq(ls), w.d.u.targets = << >>,
         \A j \in 1..Len(ls) : ls[j].launch \in Launches,
         \A i, j \in 1..Len(ls) : i # j => ls[i].launch # ls[j].launch,
         \A j \in 1..Len(ls) : Deliver(env0, w.out).eng[ls[j].launch].life = "absent"
  PROVE  LET r == SpawnTargets(w, ls)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, r.w.out)
         IN /\ WorldShape(r.w) /\ r.w.refuse = w.refuse /\ r.err \in BOOLEAN
            /\ r.w.d = [w.d EXCEPT !.u.targets = r.w.d.u.targets]
            /\ IsSeq(r.w.d.u.targets) /\ Len(r.w.d.u.targets) <= Len(ls)
            /\ (~r.err => Len(r.w.d.u.targets) = Len(ls))
            /\ \A j \in 1..Len(r.w.d.u.targets) :
                  /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN r.w.d.u.targets[j]
                  /\ r.w.d.u.targets[j].launch = ls[j].launch
                  /\ r.w.d.u.targets[j].host = ls[j].host
                  /\ r.w.d.u.targets[j].epoch = ls[j].epoch
                  /\ r.w.d.u.targets[j].scopes = ls[j].scopes
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.cmds = e0.cmds /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches :
                  /\ ((\A j \in 1..Len(ls) : ls[j].launch # l) => e1.eng[l] = e0.eng[l])
                  /\ ((\E j \in 1..Len(ls) : ls[j].launch = l) => e1.eng[l].life \in {"absent", "starting"})
  <1> DEFINE e0 == Deliver(env0, w.out)
             base == [w |-> w, err |-> FALSE]
             StepOp(st, l) ==
               IF st.err THEN st
               ELSE LET refused == [k |-> "spawn", launch |-> l.launch] \in st.w.refuse
                        w1 == Send(st.w, [k |-> "spawn", launch |-> l.launch, refused |-> refused])
                    IN IF refused THEN [w |-> w1, err |-> TRUE]
                       ELSE [w |-> SetU(w1, "targets",
                                        Append(U(w1).targets,
                                               [launch |-> l.launch, host |-> l.host, head |-> l.head,
                                                layout |-> l.layout, epoch |-> l.epoch, scopes |-> l.scopes,
                                                gen |-> 0, shares |-> "none"])),
                             err |-> FALSE]
  <1>0a. IsSeq(ls)
    OBVIOUS
  <1>0. Len(ls) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(ls) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], ls[i])]
                 /\ Fold(ls, base, StepOp) = f[Len(ls)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(ls) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], ls[i])]
                 /\ Fold(ls, base, StepOp) = f[Len(ls)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(ls) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], ls[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(ls) =>
           LET ek == Deliver(env0, f[k].w.out)
               ts == f[k].w.d.u.targets
           IN /\ WorldShape(f[k].w) /\ f[k].w.refuse = w.refuse /\ f[k].err \in BOOLEAN
              /\ f[k].w.d = [w.d EXCEPT !.u = [w.d.u EXCEPT !["targets"] = ts]]
              /\ IsSeq(ts) /\ Len(ts) <= k
              /\ (~f[k].err => Len(ts) = k)
              /\ \A j \in 1..Len(ts) :
                    {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN ts[j]
                    /\ ts[j].launch = ls[j].launch /\ ts[j].host = ls[j].host
                    /\ ts[j].epoch = ls[j].epoch /\ ts[j].scopes = ls[j].scopes
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.cmds = e0.cmds /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches :
                    /\ ((\A j \in 1..k : ls[j].launch # l) => ek.eng[l] = e0.eng[l])
                    /\ ((\E j \in 1..k : ls[j].launch = l) => ek.eng[l].life \in {"absent", "starting"})
  <1>2. Inv(0)
    <2>0. f[0] = base /\ f[0].w = w /\ f[0].err = FALSE
      <3> HIDE DEF StepOp
      <3> QED
        BY <1>0, <1>1b
    <2>1. [w.d EXCEPT !.u = [w.d.u EXCEPT !["targets"] = << >>]] = w.d
      <3>1. "targets" \in UpdateFields
        BY DEF UpdateFields
      <3>2. DOMAIN w.d.u = UpdateFields /\ [w.d.u EXCEPT !["targets"] = << >>] = w.d.u
        BY <3>1 DEF WorldShape, UpdateShape, UpdateFields
      <3> QED
        BY <3>2 DEF WorldShape, DaemonShape
    <2> QED
      BY <1>0, <2>0, <2>1, IsSeqEmpty DEF Inv, base, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(ls) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(ls) /\ f[k + 1] = StepOp(f[k], ls[k + 1])
      <3>1. k <= Len(ls) /\ k + 1 \in 0..Len(ls) /\ k + 1 # 0 /\ (k + 1) - 1 = k
        BY <1>0
      <3> HIDE DEF StepOp
      <3> QED
        BY <3>1, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].w.out)
               ts == f[k].w.d.u.targets
               l == ls[k + 1]
               refused == [k |-> "spawn", launch |-> l.launch] \in f[k].w.refuse
               m == [k |-> "spawn", launch |-> l.launch, refused |-> refused]
               ek1 == DeliverOne(ek, m)
    <2>2. WorldShape(f[k].w) /\ f[k].w.refuse = w.refuse /\ f[k].err \in BOOLEAN
          /\ f[k].w.d = [w.d EXCEPT !.u = [w.d.u EXCEPT !["targets"] = ts]]
          /\ IsSeq(ts) /\ Len(ts) \in Nat /\ Len(ts) <= k /\ (~f[k].err => Len(ts) = k)
          /\ (\A j \in 1..Len(ts) :
                {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN ts[j]
                /\ ts[j].launch = ls[j].launch /\ ts[j].host = ls[j].host
                /\ ts[j].epoch = ls[j].epoch /\ ts[j].scopes = ls[j].scopes)
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.cmds = e0.cmds /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ \A l2 \in Launches :
                /\ ((\A j \in 1..k : ls[j].launch # l2) => ek.eng[l2] = e0.eng[l2])
                /\ ((\E j \in 1..k : ls[j].launch = l2) => ek.eng[l2].life \in {"absent", "starting"})
      BY <2>1, IsSeqLen DEF Inv
    <2>3. CASE f[k].err
      <3>1. f[k + 1] = f[k]
        BY <2>1, <2>3 DEF StepOp
      <3>2. \A l2 \in Launches :
              /\ ((\A j \in 1..(k + 1) : ls[j].launch # l2) => ek.eng[l2] = e0.eng[l2])
              /\ ((\E j \in 1..(k + 1) : ls[j].launch = l2) => ek.eng[l2].life \in {"absent", "starting"})
        BY <1>0, <2>2
      <3> QED
        BY <2>2, <2>3, <3>1, <3>2 DEF Inv
    <2>4. CASE ~f[k].err
      <3>1. l.launch \in Launches /\ (\A j \in 1..k : ls[j].launch # l.launch) /\ ek.eng[l.launch].life = "absent"
        BY <1>0, <2>2
      <3>2. IsSeq(f[k].w.out) /\ IsSeq(Send(f[k].w, m).out)
            /\ Deliver(env0, Send(f[k].w, m).out) = ek1
        BY <2>2, SendEnv DEF WorldShape
      <3>3. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
            /\ ek1.cmds = ek.cmds /\ ek1.pages = ek.pages /\ ek1.req = ek.req
            /\ ek1.served = ek.served /\ ek1.exits = ek.exits
            /\ (\A l2 \in Launches : l2 # l.launch => ek1.eng[l2] = ek.eng[l2])
            /\ ek1.eng[l.launch].life = IF refused THEN "absent" ELSE "starting"
        BY <2>2, <3>1, DeliverOneSpawn
      <3>4. CASE refused
        <4>1. f[k + 1] = [w |-> Send(f[k].w, m), err |-> TRUE]
              /\ f[k + 1].w = Send(f[k].w, m) /\ f[k + 1].err = TRUE
          BY <2>1, <2>4, <3>4 DEF StepOp
        <4>2. WorldShape(f[k + 1].w) /\ f[k + 1].w.d = [w.d EXCEPT !.u = [w.d.u EXCEPT !["targets"] = ts]]
              /\ f[k + 1].w.refuse = w.refuse /\ f[k + 1].w.d.u.targets = ts
              /\ Deliver(env0, f[k + 1].w.out) = ek1
          BY <2>2, <3>2, <4>1 DEF WorldShape, Send
        <4>3. \A l2 \in Launches :
                /\ ((\A j \in 1..(k + 1) : ls[j].launch # l2) => ek1.eng[l2] = e0.eng[l2])
                /\ ((\E j \in 1..(k + 1) : ls[j].launch = l2) => ek1.eng[l2].life \in {"absent", "starting"})
          BY <1>0, <2>2, <3>3, <3>4
        <4> QED
          BY <2>2, <3>3, <4>1, <4>2, <4>3 DEF Inv, EnvGstEq
      <3>5. CASE ~refused
        <4> DEFINE rec == [launch |-> l.launch, host |-> l.host, head |-> l.head,
                           layout |-> l.layout, epoch |-> l.epoch, scopes |-> l.scopes,
                           gen |-> 0, shares |-> "none"]
                   ts1 == Append(ts, rec)
                   ws == Send(f[k].w, m)
        <4>0. WorldShape(ws) /\ ws.d = f[k].w.d /\ ws.refuse = w.refuse /\ U(ws).targets = ts
          BY <2>2, <3>2 DEF WorldShape, Send, U
        <4>1. f[k + 1] = [w |-> SetU(ws, "targets", ts1), err |-> FALSE]
              /\ f[k + 1].w = SetU(ws, "targets", ts1) /\ f[k + 1].err = FALSE
          BY <2>1, <2>4, <3>5, <4>0 DEF StepOp
        <4>2. IsSeq(ts1) /\ Len(ts1) = k + 1 /\ (\A j \in 1..k : ts1[j] = ts[j]) /\ ts1[k + 1] = rec
          BY <2>2, <2>4, IsSeqAppend
        <4>2b. \A j \in 1..Len(ts1) :
                 {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN ts1[j]
                 /\ ts1[j].launch = ls[j].launch /\ ts1[j].host = ls[j].host
                 /\ ts1[j].epoch = ls[j].epoch /\ ts1[j].scopes = ls[j].scopes
          BY <2>2, <2>4, <4>2
        <4>3a. "targets" \in UpdateFields
          BY DEF UpdateFields
        <4>3b. WorldShape(ws) /\ ws.refuse = w.refuse
          BY <4>0
        <4>3. WorldShape(f[k + 1].w) /\ f[k + 1].w.out = ws.out /\ f[k + 1].w.refuse = w.refuse
              /\ f[k + 1].w.d = [ws.d EXCEPT !.u = [ws.d.u EXCEPT !["targets"] = ts1]]
              /\ f[k + 1].w.d.u = [ws.d.u EXCEPT !["targets"] = ts1]
              /\ f[k + 1].w.d.u.targets = ts1
          BY <4>1, <4>3a, <4>3b, SetUProp
        <4>3c. Deliver(env0, f[k + 1].w.out) = ek1
          BY <3>2, <4>3
        <4>4. [ws.d EXCEPT !.u = [ws.d.u EXCEPT !["targets"] = ts1]]
              = [w.d EXCEPT !.u = [w.d.u EXCEPT !["targets"] = ts1]]
          <5>1. DOMAIN w.d.u = UpdateFields
            BY DEF WorldShape, UpdateShape, UpdateFields
          <5>2. "u" \in DOMAIN w.d /\ ws.d = [w.d EXCEPT !.u = [w.d.u EXCEPT !["targets"] = ts]]
            BY <2>2, <4>0 DEF WorldShape, DaemonShape
          <5>3. ws.d.u = [w.d.u EXCEPT !["targets"] = ts]
            BY <5>2
          <5>4. [ws.d.u EXCEPT !["targets"] = ts1] = [w.d.u EXCEPT !["targets"] = ts1]
            BY <4>3a, <5>1, <5>3
          <5> QED
            BY <5>2, <5>4
        <4>5. \A l2 \in Launches :
                /\ ((\A j \in 1..(k + 1) : ls[j].launch # l2) => ek1.eng[l2] = e0.eng[l2])
                /\ ((\E j \in 1..(k + 1) : ls[j].launch = l2) => ek1.eng[l2].life \in {"absent", "starting"})
          BY <1>0, <2>2, <3>3, <3>5
        <4> QED
          BY <2>2, <3>3, <4>1, <4>2, <4>2b, <4>3, <4>3c, <4>4, <4>5 DEF Inv, EnvGstEq
      <3> QED
        BY <3>4, <3>5
    <2> QED
      BY <2>3, <2>4
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET r == f[Len(ls)]
            e1 == Deliver(env0, r.w.out)
        IN /\ WorldShape(r.w) /\ r.w.refuse = w.refuse /\ r.err \in BOOLEAN
           /\ r.w.d = [w.d EXCEPT !.u.targets = r.w.d.u.targets]
           /\ IsSeq(r.w.d.u.targets) /\ Len(r.w.d.u.targets) <= Len(ls)
           /\ (~r.err => Len(r.w.d.u.targets) = Len(ls))
           /\ \A j \in 1..Len(r.w.d.u.targets) :
                 /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN r.w.d.u.targets[j]
                 /\ r.w.d.u.targets[j].launch = ls[j].launch
                 /\ r.w.d.u.targets[j].host = ls[j].host
                 /\ r.w.d.u.targets[j].epoch = ls[j].epoch
                 /\ r.w.d.u.targets[j].scopes = ls[j].scopes
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.cmds = e0.cmds /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches :
                 /\ ((\A j \in 1..Len(ls) : ls[j].launch # l) => e1.eng[l] = e0.eng[l])
                 /\ ((\E j \in 1..Len(ls) : ls[j].launch = l) => e1.eng[l].life \in {"absent", "starting"})
    <2>1. Inv(Len(ls))
      BY <1>0, <1>4
    <2>2. [w.d EXCEPT !.u.targets = f[Len(ls)].w.d.u.targets]
          = [w.d EXCEPT !.u = [w.d.u EXCEPT !["targets"] = f[Len(ls)].w.d.u.targets]]
      BY DEF WorldShape, DaemonShape
    <2> QED
      BY <1>0, <2>1, <2>2 DEF Inv
  <1>6. SpawnTargets(w, ls) = f[Len(ls)]
    BY ONLY <1>1, IsaM("auto") DEF SpawnTargets, base, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA EpochCmdFoldProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW ts, IsSeq(ts),
         \A j \in 1..Len(ts) : ts[j].launch \in Launches
  PROVE  LET w1 == PromoteTargets(w, ts)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "promote")
  <1> DEFINE e0 == Deliver(env0, w.out)
             StepOp(x, t) == PromoteCmd(x, t, U(x).recompute, GrowsAcross(U(x), t))
  <1>0a. IsSeq(ts)
    OBVIOUS
  <1>0. Len(ts) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(ts) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ts[i])]
                 /\ Fold(ts, w, StepOp) = f[Len(ts)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(ts) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ts[i])]
                 /\ Fold(ts, w, StepOp) = f[Len(ts)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(ts) |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], ts[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(ts) =>
           LET ek == Deliver(env0, f[k].out)
           IN /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                    /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                    /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "promote")
  <1>2. Inv(0)
    <2>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY <1>0, <1>1b, <2>1 DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(ts) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(ts) /\ f[k + 1] = StepOp(f[k], ts[k + 1])
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
               t == ts[k + 1]
               m == [k |-> "promote", to |-> t.launch,
                     recompute |-> U(f[k]).recompute, grow |-> GrowsAcross(U(f[k]), t)]
               ek1 == DeliverOne(ek, m)
    <2>2. WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ \A l \in Launches :
                /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "promote")
      BY <2>1 DEF Inv
    <2>3. t.launch \in Launches /\ f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
      BY <1>0, <2>1, <2>2 DEF StepOp, PromoteCmd, WorldShape
    <2>4. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
      BY <2>2, <2>3, SendEnv DEF WorldShape
    <2>5. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
          /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
          /\ ek1.served = ek.served /\ ek1.exits = ek.exits
          /\ Len(ek1.cmds[m.to]) = Len(ek.cmds[m.to]) + 1
          /\ (\A j \in 1..Len(ek.cmds[m.to]) : ek1.cmds[m.to][j] = ek.cmds[m.to][j])
          /\ ek1.cmds[m.to][Len(ek.cmds[m.to]) + 1] = m
          /\ \A l \in Launches : l # m.to => ek1.cmds[l] = ek.cmds[l]
      BY <2>2, <2>3, DeliverOneCmd
    <2>6. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY <2>2, IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF Inv, WorldShape, Send, EnvGstEq
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[Len(ts)]
            e1 == Deliver(env0, w1.out)
        IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches :
                 /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                 /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                 /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "promote")
    BY <1>0, <1>4 DEF Inv
  <1>6. PromoteTargets(w, ts) = f[Len(ts)]
    BY ONLY <1>1, IsaM("auto") DEF PromoteTargets, StepOp
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA DrainNodesProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         IsSeq(w.d.u.nodes), \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].launch \in Launches
  PROVE  LET w1 == DrainNodes(w)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "drain")
  <1> DEFINE n == Len(w.d.u.nodes)
             e0 == Deliver(env0, w.out)
             StepOp(x, i) == IF i \in U(x).drained THEN x
                             ELSE DrainCmd(x, U(x).nodes[i], U(x).nodes[i].epoch, DrainsAcross(U(x), U(x).nodes[i]))
  <1>0. n \in Nat /\ IsNat(n)
    BY IsSeqLen DEF IsNat
  <1>1a. \E f : /\ f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
                 /\ FoldRange(n, w, StepOp) = f[n]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0, FoldRangeDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
                 /\ FoldRange(n, w, StepOp) = f[n]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= n =>
           LET ek == Deliver(env0, f[k].out)
           IN /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                    /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                    /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "drain")
  <1>2. Inv(0)
    <2>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY <1>0, <1>1b, <2>1 DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= n PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= n /\ f[k + 1] = StepOp(f[k], k + 1)
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
    <2>2. WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ \A l \in Launches :
                /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "drain")
      BY <2>1 DEF Inv
    <2>3. CASE (k + 1) \in w.d.u.drained
      BY <2>1, <2>2, <2>3 DEF Inv, StepOp, U
    <2>4. CASE (k + 1) \notin w.d.u.drained
      <3> DEFINE nd == w.d.u.nodes[k + 1]
                 m == [k |-> "drain", to |-> nd.launch, epoch |-> nd.epoch,
                       shrink |-> DrainsAcross(w.d.u, nd), complete |-> w.d.u.complete]
                 ek1 == DeliverOne(ek, m)
      <3>1. nd.launch \in Launches /\ f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
        BY <1>0, <2>1, <2>2, <2>4 DEF StepOp, DrainCmd, U, WorldShape
      <3>2. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
        BY <2>2, <3>1, SendEnv DEF WorldShape
      <3>3. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
            /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
            /\ ek1.served = ek.served /\ ek1.exits = ek.exits
            /\ Len(ek1.cmds[m.to]) = Len(ek.cmds[m.to]) + 1
            /\ (\A j \in 1..Len(ek.cmds[m.to]) : ek1.cmds[m.to][j] = ek.cmds[m.to][j])
            /\ ek1.cmds[m.to][Len(ek.cmds[m.to]) + 1] = m
            /\ \A l \in Launches : l # m.to => ek1.cmds[l] = ek.cmds[l]
        BY <2>2, <3>1, DeliverOneCmd
      <3>4. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
        <4> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
          OBVIOUS
        <4> QED
          BY <2>2, IsSeqLen DEF EnvInv, EnvType
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3, <3>4 DEF Inv, WorldShape, Send, EnvGstEq
    <2> QED
      BY <2>3, <2>4
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[n]
            e1 == Deliver(env0, w1.out)
        IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches :
                 /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                 /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                 /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "drain")
    BY <1>0, <1>4 DEF Inv
  <1>6. DrainNodes(w) = f[n]
    BY ONLY <1>1, IsaM("auto") DEF DrainNodes, U, StepOp, n
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA DrainTargetsProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         IsSeq(w.d.u.targets), \A j \in 1..Len(w.d.u.targets) : w.d.u.targets[j].launch \in Launches
  PROVE  LET w1 == DrainTargets(w)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "drain")
  <1> DEFINE n == Len(w.d.u.targets)
             e0 == Deliver(env0, w.out)
             StepOp(x, j) == IF j \in U(x).tleft THEN x
                             ELSE DrainCmd(x, U(x).targets[j], U(x).te, GrowsAcross(U(x), U(x).targets[j]))
  <1>0. n \in Nat /\ IsNat(n)
    BY IsSeqLen DEF IsNat
  <1>1a. \E f : /\ f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
                 /\ FoldRange(n, w, StepOp) = f[n]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>0, FoldRangeDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
                 /\ FoldRange(n, w, StepOp) = f[n]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..n |-> IF i = 0 THEN w ELSE StepOp(f[i - 1], i)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= n =>
           LET ek == Deliver(env0, f[k].out)
           IN /\ WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                    /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                    /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "drain")
  <1>2. Inv(0)
    <2>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY <1>0, <1>1b, <2>1 DEF Inv, EnvGstEq
  <1>3. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= n PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= n /\ f[k + 1] = StepOp(f[k], k + 1)
      BY <1>0, <1>1b
    <2> DEFINE ek == Deliver(env0, f[k].out)
    <2>2. WorldShape(f[k]) /\ f[k].d = w.d /\ f[k].refuse = w.refuse
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ \A l \in Launches :
                /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "drain")
      BY <2>1 DEF Inv
    <2>3. CASE (k + 1) \in w.d.u.tleft
      BY <2>1, <2>2, <2>3 DEF Inv, StepOp, U
    <2>4. CASE (k + 1) \notin w.d.u.tleft
      <3> DEFINE tg == w.d.u.targets[k + 1]
                 m == [k |-> "drain", to |-> tg.launch, epoch |-> w.d.u.te,
                       shrink |-> GrowsAcross(w.d.u, tg), complete |-> w.d.u.complete]
                 ek1 == DeliverOne(ek, m)
      <3>1. tg.launch \in Launches /\ f[k + 1] = Send(f[k], m) /\ IsSeq(f[k].out)
        BY <1>0, <2>1, <2>2, <2>4 DEF StepOp, DrainCmd, U, WorldShape
      <3>2. IsSeq(f[k + 1].out) /\ Deliver(env0, f[k + 1].out) = ek1
        BY <2>2, <3>1, SendEnv DEF WorldShape
      <3>3. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
            /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
            /\ ek1.served = ek.served /\ ek1.exits = ek.exits
            /\ Len(ek1.cmds[m.to]) = Len(ek.cmds[m.to]) + 1
            /\ (\A j \in 1..Len(ek.cmds[m.to]) : ek1.cmds[m.to][j] = ek.cmds[m.to][j])
            /\ ek1.cmds[m.to][Len(ek.cmds[m.to]) + 1] = m
            /\ \A l \in Launches : l # m.to => ek1.cmds[l] = ek.cmds[l]
        BY <2>2, <3>1, DeliverOneCmd
      <3>4. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
        <4> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
          OBVIOUS
        <4> QED
          BY <2>2, IsSeqLen DEF EnvInv, EnvType
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3, <3>4 DEF Inv, WorldShape, Send, EnvGstEq
    <2> QED
      BY <2>3, <2>4
  <1>4. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. LET w1 == f[n]
            e1 == Deliver(env0, w1.out)
        IN /\ WorldShape(w1) /\ w1.d = w.d /\ w1.refuse = w.refuse
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.eng = e0.eng /\ e1.pages = e0.pages /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
           /\ \A l \in Launches :
                 /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                 /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                 /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "drain")
    BY <1>0, <1>4 DEF Inv
  <1>6. DrainTargets(w) = f[n]
    BY ONLY <1>1, IsaM("auto") DEF DrainTargets, U, StepOp, n
  <1> QED
    BY ONLY <1>5, <1>6

LEMMA RetireEverywhereProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW retire,
         IsSeq(w.d.u.nodes), IsSeq(w.d.u.targets), IsSeq(w.d.u.bystanders),
         \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].host \in Nat /\ w.d.u.nodes[i].epoch \in Nat,
         \A j \in 1..Len(w.d.u.targets) : w.d.u.targets[j].host \in Nat,
         \A e \in PreviousEpochs(w.d.u) : \A h \in Hosts(w.d.u) : \A l \in Launches :
            Info[l].host = h
            /\ Info[l].epoch \in (retire \cup (IF ScopesOn(NodesOf(w.d.u, e) \o BystandersOf(w.d.u, e), h) = {} THEN {e} ELSE {}))
            => Deliver(env0, w.out).eng[l].life \notin {"serving", "draining"}
  PROVE  LET r == RetireEverywhere(w, retire)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, r.w.out)
         IN /\ WorldShape(r.w) /\ r.w.d = w.d /\ r.w.refuse = w.refuse /\ r.err \in BOOLEAN
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.cmds = e0.cmds /\ e1.eng = e0.eng /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
  <1> DEFINE u == w.d.u
             e0 == Deliver(env0, w.out)
             hs == Sorted(Hosts(u))
             prev == Sorted(PreviousEpochs(u))
             base == [w |-> w, err |-> FALSE]
             StepOp(st, e) ==
               LET c == ClaimEverywhere(st.w, e, NodesOf(U(st.w), e) \o BystandersOf(U(st.w), e), retire)
               IN [w |-> c.w, err |-> st.err \/ c.err]
  <1>0. IsFiniteSet(Hosts(u)) /\ Hosts(u) \subseteq Nat
        /\ IsFiniteSet(PreviousEpochs(u)) /\ PreviousEpochs(u) \subseteq Nat
    <2> DEFINE FH(x) == x.host
               FE(x) == x.epoch
    <2>0. IsSeq(u.nodes) /\ IsSeq(u.targets) /\ DOMAIN u.nodes = 1..Len(u.nodes) /\ DOMAIN u.targets = 1..Len(u.targets)
      BY IsSeqLen
    <2>1. IsFiniteSet({FH(u.nodes[i]) : i \in 1..Len(u.nodes)})
      <3> HIDE DEF FH
      <3> QED
        BY ONLY <2>0, FiniteRange, IsaM("blast")
    <2>2. IsFiniteSet({FH(u.targets[j]) : j \in 1..Len(u.targets)})
      <3> HIDE DEF FH
      <3> QED
        BY ONLY <2>0, FiniteRange, IsaM("blast")
    <2>3. IsFiniteSet({FE(u.nodes[i]) : i \in 1..Len(u.nodes)})
      <3> HIDE DEF FE
      <3> QED
        BY ONLY <2>0, FiniteRange, IsaM("blast")
    <2>4. Hosts(u) = {FH(u.nodes[i]) : i \in 1..Len(u.nodes)} \cup {FH(u.targets[j]) : j \in 1..Len(u.targets)}
          /\ PreviousEpochs(u) = {FE(u.nodes[i]) : i \in 1..Len(u.nodes)}
          /\ Hosts(u) \subseteq Nat /\ PreviousEpochs(u) \subseteq Nat
      BY <2>0 DEF Hosts, PreviousEpochs, FH, FE
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, FS_Union
  <1>1. IsSeq(hs) /\ (\A i \in 1..Len(hs) : hs[i] \in Hosts(u))
        /\ IsSeq(prev) /\ (\A i \in 1..Len(prev) : prev[i] \in PreviousEpochs(u))
        /\ Len(prev) \in Nat
    BY <1>0, SortedProp, IsSeqLen
  <1>2a. \E f : /\ f = [i \in 0..Len(prev) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], prev[i])]
                 /\ Fold(prev, base, StepOp) = f[Len(prev)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, FoldDef, IsaM("blast")
  <1>2. PICK f : /\ f = [i \in 0..Len(prev) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], prev[i])]
                 /\ Fold(prev, base, StepOp) = f[Len(prev)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>2a, IsaM("blast")
  <1>2b. f = [i \in 0..Len(prev) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], prev[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>2, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(prev) =>
           LET ek == Deliver(env0, f[k].w.out)
           IN /\ WorldShape(f[k].w) /\ f[k].w.d = w.d /\ f[k].w.refuse = w.refuse /\ f[k].err \in BOOLEAN
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.cmds = e0.cmds /\ ek.eng = e0.eng /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
  <1>3. Inv(0)
    BY <1>1, <1>2b DEF Inv, base, EnvGstEq
  <1>4. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(prev) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(prev) /\ f[k + 1] = StepOp(f[k], prev[k + 1])
      BY <1>1, <1>2b
    <2> DEFINE ek == Deliver(env0, f[k].w.out)
               e == prev[k + 1]
               keep == NodesOf(u, e) \o BystandersOf(u, e)
               c == ClaimHosts(f[k].w, hs, e, keep, retire, << >>)
    <2>2. WorldShape(f[k].w) /\ f[k].w.d = w.d /\ f[k].w.refuse = w.refuse /\ f[k].err \in BOOLEAN
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.cmds = e0.cmds /\ ek.eng = e0.eng /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
      BY <2>1 DEF Inv
    <2>3. e \in PreviousEpochs(u)
      BY <1>1
    <2>4. \A i \in 1..Len(hs) : \A l \in Launches :
            Info[l].host = hs[i] /\ Info[l].epoch \in (retire \cup (IF ScopesOn(keep, hs[i]) = {} THEN {e} ELSE {}))
            => ek.eng[l].life \notin {"serving", "draining"}
      BY <1>1, <2>2, <2>3
    <2>5. /\ WorldShape(c.w) /\ c.w.d = f[k].w.d /\ c.w.refuse = f[k].w.refuse /\ c.err \in BOOLEAN
          /\ EnvInv(Deliver(env0, c.w.out)) /\ EnvGstEq(ek, Deliver(env0, c.w.out))
          /\ Deliver(env0, c.w.out).cmds = ek.cmds /\ Deliver(env0, c.w.out).eng = ek.eng
          /\ Deliver(env0, c.w.out).req = ek.req /\ Deliver(env0, c.w.out).served = ek.served
          /\ Deliver(env0, c.w.out).exits = ek.exits
      BY <1>1, <2>2, <2>4, ClaimHostsProp
    <2>6. f[k + 1] = [w |-> c.w, err |-> f[k].err \/ c.err]
      BY <2>1, <2>2 DEF StepOp, ClaimEverywhere, U
    <2> QED
      BY <2>2, <2>5, <2>6 DEF Inv, EnvGstEq
  <1>5. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>3, <1>4, NatInduction, IsaM("blast")
  <1>6. LET r == f[Len(prev)]
            e1 == Deliver(env0, r.w.out)
        IN /\ WorldShape(r.w) /\ r.w.d = w.d /\ r.w.refuse = w.refuse /\ r.err \in BOOLEAN
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.cmds = e0.cmds /\ e1.eng = e0.eng /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
    BY <1>1, <1>5 DEF Inv
  <1>7. RetireEverywhere(w, retire) = f[Len(prev)]
    BY ONLY <1>2, IsaM("auto") DEF RetireEverywhere, RetireEach, U, StepOp, base, prev
  <1> QED
    BY ONLY <1>6, <1>7

LEMMA ReleaseSharedProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW shared, IsFiniteSet(shared), shared \subseteq Nat, NEW err0 \in BOOLEAN,
         IsSeq(w.d.u.nodes), IsSeq(w.d.u.targets), IsSeq(w.d.u.bystanders),
         \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].host \in Nat,
         \A j \in 1..Len(w.d.u.targets) : w.d.u.targets[j].host \in Nat,
         \A e \in shared : \A h \in Hosts(w.d.u) : \A l \in Launches :
            Info[l].host = h /\ ScopesOn(BystandersOf(w.d.u, e), h) = {} /\ Info[l].epoch = e
            => Deliver(env0, w.out).eng[l].life \notin {"serving", "draining"}
  PROVE  LET r == ReleaseShared(w, Sorted(shared), err0)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, r.w.out)
         IN /\ WorldShape(r.w) /\ r.w.d = w.d /\ r.w.refuse = w.refuse /\ r.err \in BOOLEAN
            /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
            /\ e1.cmds = e0.cmds /\ e1.eng = e0.eng /\ e1.req = e0.req
            /\ e1.served = e0.served /\ e1.exits = e0.exits
  <1> DEFINE u == w.d.u
             e0 == Deliver(env0, w.out)
             hs == Sorted(Hosts(u))
             sh == Sorted(shared)
             base == [w |-> w, err |-> err0]
             StepOp(st, e) ==
               LET c == ClaimReleasing(st.w, e, BystandersOf(U(st.w), e), {}, NodesOf(U(st.w), e))
               IN [w |-> c.w, err |-> st.err \/ c.err]
  <1>0. IsFiniteSet(Hosts(u)) /\ Hosts(u) \subseteq Nat
    <2> DEFINE FH(x) == x.host
    <2>0. IsSeq(u.nodes) /\ IsSeq(u.targets) /\ DOMAIN u.nodes = 1..Len(u.nodes) /\ DOMAIN u.targets = 1..Len(u.targets)
      BY IsSeqLen
    <2>1. IsFiniteSet({FH(u.nodes[i]) : i \in 1..Len(u.nodes)})
      <3> HIDE DEF FH
      <3> QED
        BY ONLY <2>0, FiniteRange, IsaM("blast")
    <2>2. IsFiniteSet({FH(u.targets[j]) : j \in 1..Len(u.targets)})
      <3> HIDE DEF FH
      <3> QED
        BY ONLY <2>0, FiniteRange, IsaM("blast")
    <2>3. Hosts(u) = {FH(u.nodes[i]) : i \in 1..Len(u.nodes)} \cup {FH(u.targets[j]) : j \in 1..Len(u.targets)}
          /\ Hosts(u) \subseteq Nat
      BY <2>0 DEF Hosts, FH
    <2> QED
      BY <2>1, <2>2, <2>3, FS_Union
  <1>1. IsSeq(hs) /\ (\A i \in 1..Len(hs) : hs[i] \in Hosts(u))
        /\ IsSeq(sh) /\ (\A i \in 1..Len(sh) : sh[i] \in shared) /\ Len(sh) \in Nat
    BY <1>0, SortedProp, IsSeqLen
  <1>2a. \E f : /\ f = [i \in 0..Len(sh) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], sh[i])]
                 /\ Fold(sh, base, StepOp) = f[Len(sh)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>1, FoldDef, IsaM("blast")
  <1>2. PICK f : /\ f = [i \in 0..Len(sh) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], sh[i])]
                 /\ Fold(sh, base, StepOp) = f[Len(sh)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>2a, IsaM("blast")
  <1>2b. f = [i \in 0..Len(sh) |-> IF i = 0 THEN base ELSE StepOp(f[i - 1], sh[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY <1>2, IsaM("blast")
  <1> DEFINE Inv(k) ==
        k <= Len(sh) =>
           LET ek == Deliver(env0, f[k].w.out)
           IN /\ WorldShape(f[k].w) /\ f[k].w.d = w.d /\ f[k].w.refuse = w.refuse /\ f[k].err \in BOOLEAN
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.cmds = e0.cmds /\ ek.eng = e0.eng /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
  <1>3. Inv(0)
    BY <1>1, <1>2b DEF Inv, base, EnvGstEq
  <1>4. \A k \in Nat : Inv(k) => Inv(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Inv(k), k + 1 <= Len(sh) PROVE Inv(k + 1)
      OBVIOUS
    <2>1. k <= Len(sh) /\ f[k + 1] = StepOp(f[k], sh[k + 1])
      BY <1>1, <1>2b
    <2> DEFINE ek == Deliver(env0, f[k].w.out)
               e == sh[k + 1]
               c == ClaimHosts(f[k].w, hs, e, BystandersOf(u, e), {}, NodesOf(u, e))
    <2>2. WorldShape(f[k].w) /\ f[k].w.d = w.d /\ f[k].w.refuse = w.refuse /\ f[k].err \in BOOLEAN
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.cmds = e0.cmds /\ ek.eng = e0.eng /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
      BY <2>1 DEF Inv
    <2>3. e \in shared
      BY <1>1
    <2>4. \A i \in 1..Len(hs) : \A l \in Launches :
            Info[l].host = hs[i] /\ Info[l].epoch \in ({} \cup (IF ScopesOn(BystandersOf(u, e), hs[i]) = {} THEN {e} ELSE {}))
            => ek.eng[l].life \notin {"serving", "draining"}
      BY <1>1, <2>2, <2>3
    <2>5. /\ WorldShape(c.w) /\ c.w.d = f[k].w.d /\ c.w.refuse = f[k].w.refuse /\ c.err \in BOOLEAN
          /\ EnvInv(Deliver(env0, c.w.out)) /\ EnvGstEq(ek, Deliver(env0, c.w.out))
          /\ Deliver(env0, c.w.out).cmds = ek.cmds /\ Deliver(env0, c.w.out).eng = ek.eng
          /\ Deliver(env0, c.w.out).req = ek.req /\ Deliver(env0, c.w.out).served = ek.served
          /\ Deliver(env0, c.w.out).exits = ek.exits
      BY <1>1, <2>2, <2>4, ClaimHostsProp
    <2>6. f[k + 1] = [w |-> c.w, err |-> f[k].err \/ c.err]
      BY <2>1, <2>2 DEF StepOp, ClaimReleasing, U
    <2> QED
      BY <2>2, <2>5, <2>6 DEF Inv, EnvGstEq
  <1>5. \A k \in Nat : Inv(k)
    <2> HIDE DEF Inv
    <2> QED
      BY ONLY <1>3, <1>4, NatInduction, IsaM("blast")
  <1>6. LET r == f[Len(sh)]
            e1 == Deliver(env0, r.w.out)
        IN /\ WorldShape(r.w) /\ r.w.d = w.d /\ r.w.refuse = w.refuse /\ r.err \in BOOLEAN
           /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
           /\ e1.cmds = e0.cmds /\ e1.eng = e0.eng /\ e1.req = e0.req
           /\ e1.served = e0.served /\ e1.exits = e0.exits
    BY <1>1, <1>5 DEF Inv
  <1>7. ReleaseShared(w, Sorted(shared), err0) = f[Len(sh)]
    BY ONLY <1>2, IsaM("auto") DEF ReleaseShared, U, StepOp, base, sh
  <1> QED
    BY ONLY <1>6, <1>7

LEMMA SendWorldShape ==
  ASSUME NEW w, WorldShape(w), NEW m
  PROVE  WorldShape(Send(w, m)) /\ Send(w, m).d = w.d /\ Send(w, m).refuse = w.refuse
  <1>1. IsSeq(Append(w.out, m))
    BY IsSeqAppend DEF WorldShape
  <1> QED
    BY <1>1 DEF WorldShape, Send

LEMMA EpochRollBackFoldsProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         IsSeq(w.d.u.nodes),
         \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].launch \in Launches /\ w.d.u.nodes[i].epoch \in DOMAIN Seed
  PROVE  LET u == w.d.u
             p == FoldRange(Len(u.nodes), [w |-> w, still |-> << >>], LAMBDA st, i :
                              IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
                              THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
                              ELSE IF ~U(st.w).draining
                              THEN [st EXCEPT !.still = Append(@, i)]
                              ELSE IF i \in U(st.w).drained
                              THEN [st EXCEPT !.w = PromotePrevious(@, i)]
                              ELSE st)
             w4 == Fold(p.still, p.w, LAMBDA x, i : PreviousServes(x, i))
             e0 == Deliver(env0, w.out)
             e4 == Deliver(env0, w4.out)
         IN /\ WorldShape(w4) /\ w4.refuse = w.refuse
            /\ w4.d.active = w.d.active /\ w4.d.ended = w.d.ended /\ w4.d.retire = w.d.retire
            /\ w4.d.trial = w.d.trial
            /\ w4.d.u.form = u.form /\ w4.d.u.phase = u.phase /\ w4.d.u.back = u.back
            /\ w4.d.u.te = u.te /\ w4.d.u.retire = u.retire /\ w4.d.u.n = u.n
            /\ w4.d.u.nodes = u.nodes /\ w4.d.u.targets = u.targets /\ w4.d.u.bystanders = u.bystanders
            /\ w4.d.u.launches = u.launches /\ w4.d.u.tleft = u.tleft /\ w4.d.u.tdraining = u.tdraining
            /\ EnvInv(e4) /\ EnvGstEq(e0, e4)
            /\ e4.eng = e0.eng /\ e4.pages = e0.pages /\ e4.req = e0.req /\ e4.exits = e0.exits
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e4.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e4.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e4.cmds[l]) : e4.cmds[l][j].k = "promote")
  <1> DEFINE u == w.d.u
             n == Len(u.nodes)
             e0 == Deliver(env0, w.out)
             POp(st, i) ==
               IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
               THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
               ELSE IF ~U(st.w).draining
               THEN [st EXCEPT !.still = Append(@, i)]
               ELSE IF i \in U(st.w).drained
               THEN [st EXCEPT !.w = PromotePrevious(@, i)]
               ELSE st
             SOp(x, i) == PreviousServes(x, i)
  <1>0. n \in Nat /\ IsNat(n)
    BY IsSeqLen DEF IsNat
  <1>1a. \E fp : /\ fp = [i \in 0..n |-> IF i = 0 THEN [w |-> w, still |-> << >>] ELSE POp(fp[i - 1], i)]
                  /\ FoldRange(n, [w |-> w, still |-> << >>], POp) = fp[n]
    <2> HIDE DEF POp
    <2> QED
      BY ONLY <1>0, FoldRangeDef, IsaM("blast")
  <1>1. PICK fp : /\ fp = [i \in 0..n |-> IF i = 0 THEN [w |-> w, still |-> << >>] ELSE POp(fp[i - 1], i)]
                  /\ FoldRange(n, [w |-> w, still |-> << >>], POp) = fp[n]
    <2> HIDE DEF POp
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1>1b. fp = [i \in 0..n |-> IF i = 0 THEN [w |-> w, still |-> << >>] ELSE POp(fp[i - 1], i)]
    <2> HIDE DEF POp
    <2> QED
      BY ONLY <1>1, IsaM("blast")
  <1> DEFINE InvP(k) ==
        k <= n =>
           LET xk == fp[k].w
               ek == Deliver(env0, xk.out)
           IN /\ fp[k] = [w |-> fp[k].w, still |-> fp[k].still]
              /\ WorldShape(xk) /\ xk.refuse = w.refuse
              /\ xk.d.active = w.d.active /\ xk.d.ended = w.d.ended /\ xk.d.retire = w.d.retire
              /\ xk.d.trial = w.d.trial
              /\ xk.d.u.form = u.form /\ xk.d.u.phase = u.phase /\ xk.d.u.back = u.back
              /\ xk.d.u.te = u.te /\ xk.d.u.retire = u.retire /\ xk.d.u.n = u.n
              /\ xk.d.u.nodes = u.nodes /\ xk.d.u.targets = u.targets /\ xk.d.u.bystanders = u.bystanders
              /\ xk.d.u.launches = u.launches /\ xk.d.u.tleft = u.tleft /\ xk.d.u.tdraining = u.tdraining
              /\ xk.d.u.prevStopped = u.prevStopped /\ xk.d.u.prevExited = u.prevExited
              /\ xk.d.u.draining = u.draining /\ xk.d.u.drained = u.drained
              /\ xk.d.u.recompute = u.recompute
              /\ IsSeq(fp[k].still) /\ (\A j \in 1..Len(fp[k].still) : fp[k].still[j] \in 1..n)
              /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
              /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
              /\ ek.served = e0.served /\ ek.exits = e0.exits
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                    /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                    /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "promote")
  <1>2. InvP(0)
    <2>1. fp[0] = [w |-> w, still |-> << >>]
      <3> HIDE DEF POp
      <3> QED
        BY <1>0, <1>1b
    <2>1b. fp[0].w = w /\ fp[0].still = << >> /\ fp[0] = [w |-> fp[0].w, still |-> fp[0].still]
           /\ Deliver(env0, fp[0].w.out) = e0
      BY <2>1
    <2>2. \A l \in Launches :
            /\ Len(e0.cmds[l]) <= Len(e0.cmds[l])
            /\ (\A j \in 1..Len(e0.cmds[l]) : e0.cmds[l][j] = e0.cmds[l][j])
            /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e0.cmds[l]) : e0.cmds[l][j].k = "promote")
      <3> SUFFICES ASSUME NEW l \in Launches
                   PROVE  /\ Len(e0.cmds[l]) <= Len(e0.cmds[l])
                          /\ (\A j \in 1..Len(e0.cmds[l]) : e0.cmds[l][j] = e0.cmds[l][j])
                          /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e0.cmds[l]) : e0.cmds[l][j].k = "promote")
        OBVIOUS
      <3>1. Len(e0.cmds[l]) \in Nat
        BY IsSeqLen DEF EnvInv, EnvType
      <3> QED
        BY <3>1
    <2>3. IsSeq(<< >>) /\ (\A j \in 1..Len(<< >>) : << >>[j] \in 1..n) /\ EnvGstEq(e0, e0)
      BY IsSeqEmpty DEF EnvGstEq
    <2> QED
      BY <1>0, <2>1b, <2>2, <2>3 DEF InvP
  <1>3. \A k \in Nat : InvP(k) => InvP(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, InvP(k), k + 1 <= n PROVE InvP(k + 1)
      OBVIOUS
    <2>1. k <= n /\ fp[k + 1] = POp(fp[k], k + 1)
      <3>1. k <= n /\ k + 1 \in 0..n /\ k + 1 # 0 /\ (k + 1) - 1 = k
        BY <1>0
      <3> HIDE DEF POp
      <3> QED
        BY <3>1, <1>1b
    <2> DEFINE xk == fp[k].w
               ek == Deliver(env0, xk.out)
    <2>2. fp[k] = [w |-> xk, still |-> fp[k].still]
          /\ WorldShape(xk) /\ xk.refuse = w.refuse
          /\ xk.d.active = w.d.active /\ xk.d.ended = w.d.ended /\ xk.d.retire = w.d.retire
          /\ xk.d.trial = w.d.trial
          /\ xk.d.u.form = u.form /\ xk.d.u.phase = u.phase /\ xk.d.u.back = u.back
          /\ xk.d.u.te = u.te /\ xk.d.u.retire = u.retire /\ xk.d.u.n = u.n
          /\ xk.d.u.nodes = u.nodes /\ xk.d.u.targets = u.targets /\ xk.d.u.bystanders = u.bystanders
          /\ xk.d.u.launches = u.launches /\ xk.d.u.tleft = u.tleft /\ xk.d.u.tdraining = u.tdraining
          /\ xk.d.u.prevStopped = u.prevStopped /\ xk.d.u.prevExited = u.prevExited
          /\ xk.d.u.draining = u.draining /\ xk.d.u.drained = u.drained
          /\ xk.d.u.recompute = u.recompute
          /\ IsSeq(fp[k].still) /\ (\A j \in 1..Len(fp[k].still) : fp[k].still[j] \in 1..n)
          /\ EnvInv(ek) /\ EnvGstEq(e0, ek)
          /\ ek.eng = e0.eng /\ ek.pages = e0.pages /\ ek.req = e0.req
          /\ ek.served = e0.served /\ ek.exits = e0.exits
          /\ \A l \in Launches :
                /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "promote")
      BY <2>1 DEF InvP
    <2>3. CASE U(xk).prevStopped \/ (k + 1) \in U(xk).prevExited
      <3> DEFINE rd1 == U(xk).relaunchDue \cup {k + 1}
                 w1 == SetU(xk, "relaunchDue", rd1)
      <3>1. fp[k + 1] = [w |-> w1, still |-> fp[k].still]
        BY <2>1, <2>2, <2>3 DEF POp
      <3>2a. "relaunchDue" \in UpdateFields /\ WorldShape(xk)
        BY <2>2 DEF UpdateFields
      <3>2. WorldShape(w1) /\ w1.out = xk.out /\ w1.refuse = xk.refuse
            /\ w1.d.active = xk.d.active /\ w1.d.ended = xk.d.ended
            /\ w1.d.retire = xk.d.retire /\ w1.d.trial = xk.d.trial
            /\ \A g \in UpdateFields : g # "relaunchDue" => w1.d.u[g] = xk.d.u[g]
        <4> HIDE DEF rd1
        <4> QED
          BY <3>2a, SetUProp
      <3>3. w1.d.u.form = u.form /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
            /\ w1.d.u.te = u.te /\ w1.d.u.retire = u.retire /\ w1.d.u.n = u.n
            /\ w1.d.u.nodes = u.nodes /\ w1.d.u.targets = u.targets /\ w1.d.u.bystanders = u.bystanders
            /\ w1.d.u.launches = u.launches /\ w1.d.u.tleft = u.tleft /\ w1.d.u.tdraining = u.tdraining
            /\ w1.d.u.prevStopped = u.prevStopped /\ w1.d.u.prevExited = u.prevExited
            /\ w1.d.u.draining = u.draining /\ w1.d.u.drained = u.drained
            /\ w1.d.u.recompute = u.recompute
        BY <2>2, <3>2 DEF UpdateFields
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3 DEF InvP
    <2>4. CASE ~(U(xk).prevStopped \/ (k + 1) \in U(xk).prevExited) /\ ~U(xk).draining
      <3>1. fp[k + 1] = [w |-> xk, still |-> Append(fp[k].still, k + 1)]
            /\ fp[k + 1].still = Append(fp[k].still, k + 1)
        BY <2>1, <2>2, <2>4 DEF POp
      <3>2. Len(fp[k].still) \in Nat
            /\ IsSeq(Append(fp[k].still, k + 1)) /\ Len(Append(fp[k].still, k + 1)) = Len(fp[k].still) + 1
            /\ (\A j \in 1..Len(fp[k].still) : Append(fp[k].still, k + 1)[j] = fp[k].still[j])
            /\ Append(fp[k].still, k + 1)[Len(fp[k].still) + 1] = k + 1
            /\ k + 1 \in 1..n
        BY <1>0, <2>2, IsSeqLen, IsSeqAppend
      <3>3. IsSeq(fp[k + 1].still) /\ \A j \in 1..Len(fp[k + 1].still) : fp[k + 1].still[j] \in 1..n
        BY <2>2, <3>1, <3>2
      <3> QED
        BY <2>2, <3>1, <3>3 DEF InvP
    <2>5. CASE ~(U(xk).prevStopped \/ (k + 1) \in U(xk).prevExited) /\ U(xk).draining /\ (k + 1) \in U(xk).drained
      <3> DEFINE nd == u.nodes[k + 1]
                 m == [k |-> "promote", to |-> nd.launch,
                       recompute |-> xk.d.u.recompute, grow |-> DrainsAcross(xk.d.u, nd)]
                 ek1 == DeliverOne(ek, m)
      <3>1. nd.launch \in Launches /\ m.to \in Launches /\ m.k = "promote"
            /\ fp[k + 1] = [w |-> Send(xk, m), still |-> fp[k].still]
            /\ fp[k + 1].w = Send(xk, m) /\ IsSeq(xk.out)
        <4>1. nd.launch \in Launches /\ IsSeq(xk.out)
          BY <1>0, <2>2 DEF WorldShape
        <4>2. PromotePrevious(xk, k + 1) = Send(xk, m)
          BY <2>2 DEF PromotePrevious, PromoteCmd, U
        <4> QED
          BY <2>1, <2>2, <2>5, <4>1, <4>2 DEF POp
      <3>2a. IsSeq(Send(xk, m).out) /\ Deliver(env0, Send(xk, m).out) = ek1
        <4> HIDE DEF m
        <4> QED
          BY <2>2, <3>1, SendEnv DEF WorldShape
      <3>2. IsSeq(fp[k + 1].w.out) /\ Deliver(env0, fp[k + 1].w.out) = ek1
            /\ WorldShape(fp[k + 1].w) /\ fp[k + 1].w.d = xk.d /\ fp[k + 1].w.refuse = w.refuse
        <4> HIDE DEF m
        <4> QED
          BY <2>2, <3>1, <3>2a DEF WorldShape, Send
      <3>3. /\ EnvInv(ek1) /\ EnvGstEq(ek, ek1)
            /\ ek1.eng = ek.eng /\ ek1.pages = ek.pages /\ ek1.req = ek.req
            /\ ek1.served = ek.served /\ ek1.exits = ek.exits
            /\ Len(ek1.cmds[m.to]) = Len(ek.cmds[m.to]) + 1
            /\ (\A j \in 1..Len(ek.cmds[m.to]) : ek1.cmds[m.to][j] = ek.cmds[m.to][j])
            /\ ek1.cmds[m.to][Len(ek.cmds[m.to]) + 1] = m
            /\ \A l \in Launches : l # m.to => ek1.cmds[l] = ek.cmds[l]
        <4>1. EnvInv(ek) /\ m.to \in Launches
              /\ m.k \in {"prepare", "switch", "commit", "rollback", "promote", "drain", "grow", "room"}
          BY <2>2, <3>1
        <4> QED
          BY ONLY <4>1, DeliverOneCmd DEF ek1
      <3>4. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
        <4> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat
          OBVIOUS
        <4> QED
          BY <2>2, IsSeqLen DEF EnvInv, EnvType
      <3>5. \A l \in Launches :
              /\ Len(e0.cmds[l]) <= Len(ek1.cmds[l])
              /\ (\A j \in 1..Len(e0.cmds[l]) : ek1.cmds[l][j] = e0.cmds[l][j])
              /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek1.cmds[l]) : ek1.cmds[l][j].k = "promote")
        <4> SUFFICES ASSUME NEW l \in Launches
                     PROVE  /\ Len(e0.cmds[l]) <= Len(ek1.cmds[l])
                            /\ (\A j \in 1..Len(e0.cmds[l]) : ek1.cmds[l][j] = e0.cmds[l][j])
                            /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek1.cmds[l]) : ek1.cmds[l][j].k = "promote")
          OBVIOUS
        <4> HIDE DEF m
        <4>1. CASE l = m.to
          <5>1. Len(e0.cmds[l]) \in Nat /\ Len(ek.cmds[l]) \in Nat /\ Len(e0.cmds[l]) <= Len(ek.cmds[l])
                /\ (\A j \in 1..Len(e0.cmds[l]) : ek.cmds[l][j] = e0.cmds[l][j])
                /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ek.cmds[l]) : ek.cmds[l][j].k = "promote")
            BY <2>2, <3>4
          <5>2. Len(ek1.cmds[l]) = Len(ek.cmds[l]) + 1
                /\ (\A j \in 1..Len(ek.cmds[l]) : ek1.cmds[l][j] = ek.cmds[l][j])
                /\ ek1.cmds[l][Len(ek.cmds[l]) + 1].k = "promote"
            BY <3>1, <3>3, <4>1
          <5> QED
            BY <5>1, <5>2
        <4>2. CASE l # m.to
          BY <2>2, <3>3, <4>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        <4> HIDE DEF m
        <4> QED
          BY <2>2, <3>1, <3>2, <3>3, <3>5 DEF InvP, EnvGstEq
    <2>6. CASE ~(U(xk).prevStopped \/ (k + 1) \in U(xk).prevExited) /\ U(xk).draining /\ (k + 1) \notin U(xk).drained
      BY <2>1, <2>2, <2>6 DEF InvP, POp
    <2> QED
      BY <2>3, <2>4, <2>5, <2>6
  <1>4. \A k \in Nat : InvP(k)
    <2> HIDE DEF InvP
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1> DEFINE p0 == fp[n]
             ep == Deliver(env0, p0.w.out)
  <1>5. /\ WorldShape(p0.w) /\ p0.w.refuse = w.refuse
        /\ p0.w.d.active = w.d.active /\ p0.w.d.ended = w.d.ended /\ p0.w.d.retire = w.d.retire
        /\ p0.w.d.trial = w.d.trial
        /\ p0.w.d.u.form = u.form /\ p0.w.d.u.phase = u.phase /\ p0.w.d.u.back = u.back
        /\ p0.w.d.u.te = u.te /\ p0.w.d.u.retire = u.retire /\ p0.w.d.u.n = u.n
        /\ p0.w.d.u.nodes = u.nodes /\ p0.w.d.u.targets = u.targets /\ p0.w.d.u.bystanders = u.bystanders
        /\ p0.w.d.u.launches = u.launches /\ p0.w.d.u.tleft = u.tleft /\ p0.w.d.u.tdraining = u.tdraining
        /\ IsSeq(p0.still) /\ (\A j \in 1..Len(p0.still) : p0.still[j] \in 1..n)
        /\ EnvInv(ep) /\ EnvGstEq(e0, ep)
        /\ ep.eng = e0.eng /\ ep.pages = e0.pages /\ ep.req = e0.req /\ ep.exits = e0.exits
        /\ \A l \in Launches :
              /\ Len(e0.cmds[l]) <= Len(ep.cmds[l])
              /\ (\A j \in 1..Len(e0.cmds[l]) : ep.cmds[l][j] = e0.cmds[l][j])
              /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(ep.cmds[l]) : ep.cmds[l][j].k = "promote")
    <2>1. InvP(n)
      BY <1>0, <1>4
    <2> QED
      BY <1>0, <2>1 DEF InvP
  <1>5a. IsSeq(p0.still)
    BY <1>5
  <1>6. Len(p0.still) \in Nat
    BY <1>5a, IsSeqLen
  <1>7a. \E fs : /\ fs = [i \in 0..Len(p0.still) |-> IF i = 0 THEN p0.w ELSE SOp(fs[i - 1], p0.still[i])]
                  /\ Fold(p0.still, p0.w, SOp) = fs[Len(p0.still)]
    <2> HIDE DEF SOp
    <2> QED
      BY ONLY <1>5a, FoldDef, IsaM("blast")
  <1>7. PICK fs : /\ fs = [i \in 0..Len(p0.still) |-> IF i = 0 THEN p0.w ELSE SOp(fs[i - 1], p0.still[i])]
                  /\ Fold(p0.still, p0.w, SOp) = fs[Len(p0.still)]
    <2> HIDE DEF SOp
    <2> QED
      BY ONLY <1>7a, IsaM("blast")
  <1>7b. fs = [i \in 0..Len(p0.still) |-> IF i = 0 THEN p0.w ELSE SOp(fs[i - 1], p0.still[i])]
    <2> HIDE DEF SOp
    <2> QED
      BY ONLY <1>7, IsaM("blast")
  <1> DEFINE InvS(k) ==
        k <= Len(p0.still) =>
           LET ek == Deliver(env0, fs[k].out)
           IN /\ WorldShape(fs[k]) /\ fs[k].refuse = w.refuse
              /\ fs[k].d.active = w.d.active /\ fs[k].d.ended = w.d.ended
              /\ fs[k].d.retire = w.d.retire /\ fs[k].d.trial = w.d.trial
              /\ fs[k].d.u.form = u.form /\ fs[k].d.u.phase = u.phase /\ fs[k].d.u.back = u.back
              /\ fs[k].d.u.te = u.te /\ fs[k].d.u.retire = u.retire /\ fs[k].d.u.n = u.n
              /\ fs[k].d.u.nodes = u.nodes /\ fs[k].d.u.targets = u.targets /\ fs[k].d.u.bystanders = u.bystanders
              /\ fs[k].d.u.launches = u.launches /\ fs[k].d.u.tleft = u.tleft /\ fs[k].d.u.tdraining = u.tdraining
              /\ EnvInv(ek) /\ EnvGstEq(ep, ek)
              /\ ek.cmds = ep.cmds /\ ek.eng = ep.eng /\ ek.pages = ep.pages
              /\ ek.req = ep.req /\ ek.exits = ep.exits
  <1>8. InvS(0)
    <2>1. fs[0] = p0.w
      <3> HIDE DEF SOp
      <3> QED
        BY <1>6, <1>7b
    <2> QED
      BY <1>5, <1>6, <2>1 DEF InvS, EnvGstEq
  <1>9. \A k \in Nat : InvS(k) => InvS(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, InvS(k), k + 1 <= Len(p0.still) PROVE InvS(k + 1)
      OBVIOUS
    <2>1. k <= Len(p0.still) /\ fs[k + 1] = SOp(fs[k], p0.still[k + 1])
      <3>1. k <= Len(p0.still) /\ k + 1 \in 0..Len(p0.still) /\ k + 1 # 0 /\ (k + 1) - 1 = k
        BY <1>6
      <3> HIDE DEF SOp
      <3> QED
        BY <3>1, <1>7b
    <2> DEFINE ek == Deliver(env0, fs[k].out)
               idx == p0.still[k + 1]
               epc == u.nodes[idx].epoch
               first == ~\E j \in fs[k].d.u.acked : u.nodes[j].epoch = epc
    <2>2. WorldShape(fs[k]) /\ fs[k].refuse = w.refuse
          /\ fs[k].d.active = w.d.active /\ fs[k].d.ended = w.d.ended
          /\ fs[k].d.retire = w.d.retire /\ fs[k].d.trial = w.d.trial
          /\ fs[k].d.u.form = u.form /\ fs[k].d.u.phase = u.phase /\ fs[k].d.u.back = u.back
          /\ fs[k].d.u.te = u.te /\ fs[k].d.u.retire = u.retire /\ fs[k].d.u.n = u.n
          /\ fs[k].d.u.nodes = u.nodes /\ fs[k].d.u.targets = u.targets /\ fs[k].d.u.bystanders = u.bystanders
          /\ fs[k].d.u.launches = u.launches /\ fs[k].d.u.tleft = u.tleft /\ fs[k].d.u.tdraining = u.tdraining
          /\ EnvInv(ek) /\ EnvGstEq(ep, ek)
          /\ ek.cmds = ep.cmds /\ ek.eng = ep.eng /\ ek.pages = ep.pages
          /\ ek.req = ep.req /\ ek.exits = ep.exits
      BY <2>1 DEF InvS
    <2>3. idx \in 1..n /\ epc \in DOMAIN Seed
      BY <1>0, <1>5, <1>6
    <2>4. CASE first /\ u.form = "epoch"
      <3> DEFINE m == [k |-> "serve", epoch |-> epc]
                 w1 == Send(fs[k], m)
                 ek1 == DeliverOne(ek, m)
      <3>1. fs[k + 1] = SetU(w1, "acked", fs[k].d.u.acked \cup {idx}) /\ IsSeq(fs[k].out)
        BY <2>1, <2>2, <2>4 DEF SOp, PreviousServes, Serve, U, WorldShape
      <3>2a. IsSeq(w1.out) /\ Deliver(env0, w1.out) = ek1
        BY <2>2, <3>1, SendEnv DEF WorldShape
      <3>2. WorldShape(w1) /\ w1.d = fs[k].d /\ w1.refuse = w.refuse
            /\ IsSeq(w1.out) /\ Deliver(env0, w1.out) = ek1
        BY ONLY <2>2, <3>2a, SendWorldShape DEF w1
      <3>3a. "acked" \in UpdateFields
        BY DEF UpdateFields
      <3>3. WorldShape(fs[k + 1]) /\ fs[k + 1].out = w1.out /\ fs[k + 1].refuse = w.refuse
            /\ fs[k + 1].d.active = w.d.active /\ fs[k + 1].d.ended = w.d.ended
            /\ fs[k + 1].d.retire = w.d.retire /\ fs[k + 1].d.trial = w.d.trial
            /\ \A g \in UpdateFields : g # "acked" => fs[k + 1].d.u[g] = fs[k].d.u[g]
        BY <2>2, <3>1, <3>2, <3>3a, SetUProp
      <3>4. EnvInv(ek1) /\ EnvGstEq(ek, ek1) /\ ek1.cmds = ek.cmds /\ ek1.eng = ek.eng
            /\ ek1.pages = ek.pages /\ ek1.req = ek.req /\ ek1.exits = ek.exits
        BY <2>2, <2>3, DeliverOneServe
      <3> QED
        BY <2>2, <3>2, <3>3, <3>4 DEF InvS, EnvGstEq, UpdateFields
    <2>5. CASE ~(first /\ u.form = "epoch")
      <3>1. fs[k + 1] = SetU(fs[k], "acked", fs[k].d.u.acked \cup {idx})
        BY <2>1, <2>2, <2>5 DEF SOp, PreviousServes, U
      <3>2a. "acked" \in UpdateFields
        BY DEF UpdateFields
      <3>2. WorldShape(fs[k + 1]) /\ fs[k + 1].out = fs[k].out /\ fs[k + 1].refuse = w.refuse
            /\ fs[k + 1].d.active = w.d.active /\ fs[k + 1].d.ended = w.d.ended
            /\ fs[k + 1].d.retire = w.d.retire /\ fs[k + 1].d.trial = w.d.trial
            /\ \A g \in UpdateFields : g # "acked" => fs[k + 1].d.u[g] = fs[k].d.u[g]
        BY <2>2, <3>1, <3>2a, SetUProp
      <3> QED
        BY <2>2, <3>2 DEF InvS, UpdateFields
    <2> QED
      BY <2>4, <2>5
  <1>10. \A k \in Nat : InvS(k)
    <2> HIDE DEF InvS
    <2> QED
      BY ONLY <1>8, <1>9, NatInduction, IsaM("blast")
  <1>11. LET w4 == fs[Len(p0.still)]
             e4 == Deliver(env0, w4.out)
         IN /\ WorldShape(w4) /\ w4.refuse = w.refuse
            /\ w4.d.active = w.d.active /\ w4.d.ended = w.d.ended /\ w4.d.retire = w.d.retire
            /\ w4.d.trial = w.d.trial
            /\ w4.d.u.form = u.form /\ w4.d.u.phase = u.phase /\ w4.d.u.back = u.back
            /\ w4.d.u.te = u.te /\ w4.d.u.retire = u.retire /\ w4.d.u.n = u.n
            /\ w4.d.u.nodes = u.nodes /\ w4.d.u.targets = u.targets /\ w4.d.u.bystanders = u.bystanders
            /\ w4.d.u.launches = u.launches /\ w4.d.u.tleft = u.tleft /\ w4.d.u.tdraining = u.tdraining
            /\ EnvInv(e4) /\ EnvGstEq(e0, e4)
            /\ e4.eng = e0.eng /\ e4.pages = e0.pages /\ e4.req = e0.req /\ e4.exits = e0.exits
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e4.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e4.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e4.cmds[l]) : e4.cmds[l][j].k = "promote")
    <2>1. InvS(Len(p0.still))
      BY <1>6, <1>10
    <2> QED
      BY <1>5, <1>6, <2>1 DEF InvS, EnvGstEq
  <1>12. LET p == FoldRange(Len(u.nodes), [w |-> w, still |-> << >>], LAMBDA st, i :
                              IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
                              THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
                              ELSE IF ~U(st.w).draining
                              THEN [st EXCEPT !.still = Append(@, i)]
                              ELSE IF i \in U(st.w).drained
                              THEN [st EXCEPT !.w = PromotePrevious(@, i)]
                              ELSE st)
         IN Fold(p.still, p.w, LAMBDA x, i : PreviousServes(x, i)) = fs[Len(p0.still)]
    <2>1. FoldRange(Len(u.nodes), [w |-> w, still |-> << >>], LAMBDA st, i :
                      IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
                      THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
                      ELSE IF ~U(st.w).draining
                      THEN [st EXCEPT !.still = Append(@, i)]
                      ELSE IF i \in U(st.w).drained
                      THEN [st EXCEPT !.w = PromotePrevious(@, i)]
                      ELSE st) = p0
      BY ONLY <1>1, IsaM("auto") DEF POp, n
    <2>2. Fold(p0.still, p0.w, LAMBDA x, i : PreviousServes(x, i)) = fs[Len(p0.still)]
      BY ONLY <1>7, IsaM("auto") DEF SOp
    <2> QED
      BY ONLY <2>1, <2>2, IsaM("auto")
  <1> QED
    BY ONLY <1>11, <1>12
=============================================================================
