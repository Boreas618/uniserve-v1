----------------------- MODULE ConvergenceDaemonGen1 ------------------------
(***************************************************************************)
(* Part 1 of generation-mode daemon proofs: `GenActiveInv`, monotonicity   *)
(* of rollback-only command additions, and updater subroutine preservation *)
(* lemmas (`GenAbandonProp`, `GenProgressRollbackProp`, `GenRollBackProp`, *)
(* `GenCommittedProp`, `GenSwitchProp`, `GenProgressSwitchProp`,           *)
(* `GenProgressProp`).                                                     *)
(***************************************************************************)
EXTENDS ConvergenceDaemonBase

USE Assumptions DEF Design

AliveEnv(e, l) == e.eng[l].life \in {"starting", "parked", "serving", "draining"}

GenDoneEnv(e, l) ==
    \/ ~AliveEnv(e, l)
    \/ /\ e.eng[l].gst = "steady" /\ e.eng[l].gen = 1 /\ e.eng[l].next = 0
       /\ \A j \in 1..Len(e.cmds[l]) : e.cmds[l][j].k = "rollback"

OnlyRollbackAdded(e0, e1) ==
    /\ e1.eng = e0.eng
    /\ \A l \in Launches :
          /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
          /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
          /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "rollback")

LEMMA GenDoneMono ==
  ASSUME NEW e0, NEW e1, NEW l \in Launches,
         EnvInv(e0), EnvInv(e1), OnlyRollbackAdded(e0, e1), GenDoneEnv(e0, l)
  PROVE  GenDoneEnv(e1, l)
  <1>1. Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat
    BY IsSeqLen DEF EnvInv, EnvType
  <1> QED
    BY
  <1>1 DEF OnlyRollbackAdded, GenDoneEnv, AliveEnv

LEMMA OnlyRollbackRefl ==
  ASSUME NEW e, EnvInv(e)
  PROVE  OnlyRollbackAdded(e, e)
  <1>1. \A l \in Launches : Len(e.cmds[l]) \in Nat
    <2> SUFFICES ASSUME NEW l \in Launches PROVE Len(e.cmds[l]) \in Nat
      OBVIOUS
    <2> QED
      BY IsSeqLen DEF EnvInv, EnvType
  <1> QED
    BY
  <1>1 DEF OnlyRollbackAdded

LEMMA OnlyRollbackTrans ==
  ASSUME NEW e0, NEW e1, NEW e2, EnvInv(e0), EnvInv(e1), EnvInv(e2),
         OnlyRollbackAdded(e0, e1), OnlyRollbackAdded(e1, e2)
  PROVE  OnlyRollbackAdded(e0, e2)
  <1>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat /\ Len(e2.cmds[l]) \in Nat
    <2> SUFFICES ASSUME NEW l \in Launches
                 PROVE  Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat /\ Len(e2.cmds[l]) \in Nat
      OBVIOUS
    <2> QED
      BY IsSeqLen DEF EnvInv, EnvType
  <1> QED
    BY
  <1>1 DEF OnlyRollbackAdded

(* Invariant of an active generation update in flight (before Settle).     *)
GenActiveInv(p, w, e) ==
    LET GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
        u == w.d.u
    IN /\ WorldShape(w)
       /\ EnvInv(e)
       /\ w.d.active = TRUE /\ w.d.ended = << >> /\ w.d.trial \in BOOLEAN
       /\ u.form = "generation" /\ u.relaunchDue = {} /\ u.back \in BOOLEAN /\ u.phase \in Phases
       /\ IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes)
       /\ \A i \in DOMAIN p.nodes :
             /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN u.nodes[i]
             /\ u.nodes[i].launch = p.nodes[i].launch
             /\ u.nodes[i].host = p.nodes[i].host
             /\ u.nodes[i].epoch = p.nodes[i].epoch
       /\ \A l \in Launches \ GN : e.cmds[l] = << >>
       /\ \A l \in GN :
             /\ e.eng[l].gen = 1
             /\ e.eng[l].numbered \in {1, 2}
             /\ (e.eng[l].numbered = 1 => e.eng[l].gst = "steady" /\ e.eng[l].next = 0)
             /\ (e.eng[l].numbered = 2 => \A j \in 1..Len(e.cmds[l]) : e.cmds[l][j].k # "prepare")
             /\ (\A j1, j2 \in 1..Len(e.cmds[l]) : j1 # j2 /\ e.cmds[l][j1].k = "prepare" => e.cmds[l][j2].k # "prepare")
             /\ (e.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e.eng[l].next = 2 /\ e.eng[l].numbered = 2)
       /\ (\A l \in Launches : \A j \in 1..Len(e.cmds[l]) : e.cmds[l][j].k = "commit" => u.phase = "committed")
       /\ u.phase = "preparing" =>
             /\ \A i \in u.acked : i \in DOMAIN p.nodes => u.nodes[i].gen = 2
             /\ \A l \in GN :
                   /\ Len(e.cmds[l]) <= 1
                   /\ (\A j \in 1..Len(e.cmds[l]) : e.cmds[l][j].k = "prepare")
                   /\ (e.eng[l].numbered = 2 => e.cmds[l] = << >>)
                   /\ e.eng[l].gst \in {"steady", "preparing", "prepared"}
             /\ \A i \in u.acked : i \in DOMAIN p.nodes =>
                   e.eng[p.nodes[i].launch].numbered = 2
                   /\ (AliveEnv(e, p.nodes[i].launch) => e.eng[p.nodes[i].launch].gst = "prepared")
       /\ u.phase \in {"switching", "trial"} =>
             /\ \A i \in DOMAIN p.nodes : u.nodes[i].gen = 2
             /\ \A l \in GN :
                   /\ e.eng[l].numbered = 2
                   /\ ((AliveEnv(e, l) /\ e.eng[l].gst = "prepared") =>
                         /\ e.cmds[l] # << >> /\ e.cmds[l][1].k = "switch" /\ e.cmds[l][1].g = 2
                         /\ \A j \in 2..Len(e.cmds[l]) : e.cmds[l][j].k = "rollback")
                   /\ ((AliveEnv(e, l) /\ e.eng[l].gst # "prepared") =>
                         /\ e.eng[l].gst \in {"switching", "trial", "steady"}
                         /\ \A j \in 1..Len(e.cmds[l]) : e.cmds[l][j].k = "rollback")
                   /\ (~AliveEnv(e, l) => \A j \in 1..Len(e.cmds[l]) : e.cmds[l][j].k \in {"switch", "rollback"})
             /\ u.back => \A i \in u.acked : i \in DOMAIN p.nodes => GenDoneEnv(e, p.nodes[i].launch)
       /\ u.phase = "rolled_back" =>
             /\ \A i \in DOMAIN p.nodes : u.nodes[i].gen = 2
             /\ \A l \in GN : e.eng[l].numbered = 2 /\ GenDoneEnv(e, l)

LEMMA GenSetU ==
  ASSUME NEW w, WorldShape(w),
         NEW f \in {"failed", "back", "commitAsked", "rollbackAsked", "trialBegan", "switchBegan", "nodes", "acked"},
         NEW val
  PROVE  LET w1 == SetU(w, f, val)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
            /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
            /\ w1.d.u[f] = val
            /\ (f # "form" => w1.d.u.form = w.d.u.form)
            /\ (f # "relaunchDue" => w1.d.u.relaunchDue = w.d.u.relaunchDue)
            /\ (f # "back" => w1.d.u.back = w.d.u.back)
            /\ (f # "phase" => w1.d.u.phase = w.d.u.phase)
            /\ (f # "nodes" => w1.d.u.nodes = w.d.u.nodes)
            /\ (f # "acked" => w1.d.u.acked = w.d.u.acked)
            /\ (f # "n" => w1.d.u.n = w.d.u.n)
            /\ (f # "se" => w1.d.u.se = w.d.u.se)
            /\ (f # "trialBegan" => w1.d.u.trialBegan = w.d.u.trialBegan)
            /\ (f # "rollbackAsked" => w1.d.u.rollbackAsked = w.d.u.rollbackAsked)
            /\ (f # "commitAsked" => w1.d.u.commitAsked = w.d.u.commitAsked)
            /\ (f # "switchBegan" => w1.d.u.switchBegan = w.d.u.switchBegan)
  <1>1. f \in UpdateFields
    BY DEF UpdateFields
  <1>2. /\ "form" \in UpdateFields /\ "relaunchDue" \in UpdateFields /\ "back" \in UpdateFields
        /\ "phase" \in UpdateFields /\ "nodes" \in UpdateFields /\ "acked" \in UpdateFields
        /\ "n" \in UpdateFields /\ "se" \in UpdateFields /\ "trialBegan" \in UpdateFields
        /\ "rollbackAsked" \in UpdateFields /\ "commitAsked" \in UpdateFields /\ "switchBegan" \in UpdateFields
    BY DEF UpdateFields
  <1>3. LET w1 == SetU(w, f, val)
        IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
           /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
           /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
           /\ w1.d.u[f] = val
           /\ \A g \in UpdateFields : g # f => w1.d.u[g] = w.d.u[g]
    BY <1>1, SetUProp
  <1> QED
    BY ONLY <1>2, <1>3

LEMMA GenEnter ==
  ASSUME NEW w, WorldShape(w), NEW ph
  PROVE  LET w1 == Enter(w, ph)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
            /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
            /\ w1.d.u.phase = ph /\ w1.d.u.acked = {}
            /\ w1.d.u.form = w.d.u.form /\ w1.d.u.relaunchDue = w.d.u.relaunchDue
            /\ w1.d.u.back = w.d.u.back /\ w1.d.u.nodes = w.d.u.nodes
            /\ w1.d.u.n = w.d.u.n /\ w1.d.u.se = w.d.u.se
            /\ w1.d.u.trialBegan = w.d.u.trialBegan /\ w1.d.u.rollbackAsked = w.d.u.rollbackAsked
            /\ w1.d.u.commitAsked = w.d.u.commitAsked /\ w1.d.u.switchBegan = w.d.u.switchBegan
  <1>1. /\ "form" \in UpdateFields /\ "relaunchDue" \in UpdateFields /\ "back" \in UpdateFields
        /\ "nodes" \in UpdateFields /\ "n" \in UpdateFields /\ "se" \in UpdateFields
        /\ "trialBegan" \in UpdateFields /\ "rollbackAsked" \in UpdateFields
        /\ "commitAsked" \in UpdateFields /\ "switchBegan" \in UpdateFields
    BY DEF UpdateFields
  <1>2. LET w1 == Enter(w, ph)
        IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
           /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
           /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
           /\ w1.d.u.phase = ph /\ w1.d.u.acked = {}
           /\ \A g \in UpdateFields : g \notin {"phase", "acked"} => w1.d.u[g] = w.d.u[g]
    BY EnterProp
  <1> QED
    BY ONLY <1>1, <1>2

LEMMA GenNodeLaunchProps ==
  ASSUME NEW p, PlanOk(p), NEW w, NEW e, GenActiveInv(p, w, e)
  PROVE  LET u == w.d.u
         IN /\ IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes)
            /\ DOMAIN u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
            /\ \A i \in 1..Len(u.nodes) :
                  u.nodes[i].launch \in Launches /\ u.nodes[i].launch = p.nodes[i].launch
            /\ \A i, j \in 1..Len(u.nodes) : i # j => u.nodes[i].launch # u.nodes[j].launch
  <1>1. /\ IsSeq(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ Len(p.nodes) \in Nat
        /\ \A i \in DOMAIN p.nodes : p.nodes[i].launch \in Launches
        /\ \A i, j \in 1..Len(p.nodes) : i # j => p.nodes[i].launch # p.nodes[j].launch
    BY IsSeqLen DEF PlanOk
  <1>2. /\ IsSeq(w.d.u.nodes) /\ Len(w.d.u.nodes) = Len(p.nodes)
        /\ DOMAIN w.d.u.nodes = 1..Len(w.d.u.nodes)
        /\ \A i \in DOMAIN p.nodes : w.d.u.nodes[i].launch = p.nodes[i].launch
    BY IsSeqLen DEF GenActiveInv
  <1> QED
    BY ONLY <1>1, <1>2

LEMMA GenActiveSetU ==
  ASSUME NEW p, NEW w, NEW e, GenActiveInv(p, w, e),
         NEW f \in {"failed", "commitAsked", "rollbackAsked", "trialBegan", "switchBegan"},
         NEW val
  PROVE  LET w1 == SetU(w, f, val)
         IN GenActiveInv(p, w1, e) /\ w1.out = w.out /\ w1.d.u.phase = w.d.u.phase
  <1> DEFINE w1 == SetU(w, f, val)
  <1>0. GenActiveInv(p, w, e)
    OBVIOUS
  <1>1. WorldShape(w)
    BY ONLY <1>0 DEF GenActiveInv
  <1>2. WorldShape(w1) /\ w1.out = w.out
        /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
        /\ w1.d.trial = w.d.trial /\ w1.d.retire = w.d.retire
        /\ w1.d.u.form = w.d.u.form /\ w1.d.u.relaunchDue = w.d.u.relaunchDue
        /\ w1.d.u.back = w.d.u.back /\ w1.d.u.phase = w.d.u.phase
        /\ w1.d.u.nodes = w.d.u.nodes /\ w1.d.u.acked = w.d.u.acked
    BY ONLY <1>1, GenSetU DEF w1
  <1> HIDE DEF w1
  <1>3. GenActiveInv(p, w1, e)
    BY ONLY <1>0, <1>2, IsaM("auto") DEF GenActiveInv
  <1> QED
    BY ONLY <1>2, <1>3, Zenon DEF w1

-----------------------------------------------------------------------------
(* Generation updater subroutine lemmas.                                   *)

LEMMA GenAbandonProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "generation",
         NEW w, GenActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "preparing"
  PROVE  LET w1 == Abandon(w)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ GenActiveInv(p, w1, e1)
            /\ w1.d.u.phase = "abandoned"
            /\ OnlyRollbackAdded(e0, e1)
  <1> DEFINE e0 == Deliver(env0, w.out)
             w0 == SetU(w, "failed", TRUE)
             wf == Fold(w.d.u.nodes, w0, LAMBDA x, n : Cmd(x, n, "rollback"))
             w1 == Enter(wf, "abandoned")
             e1 == Deliver(env0, w1.out)
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1> HIDE DEF w0, wf, w1, e1
  <1>0. WorldShape(w) /\ EnvInv(e0) /\ w.d.trial \in BOOLEAN /\ w.d.u.back \in BOOLEAN
    BY DEF GenActiveInv
  <1>1. WorldShape(w0) /\ w0.out = w.out /\ w0.d.active = TRUE /\ w0.d.ended = << >>
        /\ w0.d.trial = w.d.trial
        /\ w0.d.u.form = "generation" /\ w0.d.u.relaunchDue = {} /\ w0.d.u.back = w.d.u.back
        /\ w0.d.u.nodes = w.d.u.nodes
        /\ IsSeq(w.d.u.nodes) /\ Len(w.d.u.nodes) = Len(p.nodes)
        /\ DOMAIN w.d.u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
        /\ \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].launch \in Launches /\ w.d.u.nodes[i].launch = p.nodes[i].launch
    <2>1. WorldShape(w0) /\ w0.out = w.out /\ w0.d.active = w.d.active /\ w0.d.ended = w.d.ended
          /\ w0.d.trial = w.d.trial /\ w0.d.retire = w.d.retire
          /\ w0.d.u.form = w.d.u.form /\ w0.d.u.relaunchDue = w.d.u.relaunchDue
          /\ w0.d.u.back = w.d.u.back /\ w0.d.u.nodes = w.d.u.nodes
      BY ONLY <1>0, GenSetU DEF w0
    <2>2. w.d.active = TRUE /\ w.d.ended = << >>
          /\ w.d.u.form = "generation" /\ w.d.u.relaunchDue = {}
      BY DEF GenActiveInv
    <2>3. IsSeq(w.d.u.nodes) /\ Len(w.d.u.nodes) = Len(p.nodes)
          /\ DOMAIN w.d.u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
          /\ \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].launch \in Launches /\ w.d.u.nodes[i].launch = p.nodes[i].launch
      BY GenNodeLaunchProps
    <2> QED
      BY ONLY <2>1, <2>2, <2>3
  <1>2. /\ WorldShape(wf) /\ wf.d = w0.d /\ wf.refuse = w0.refuse
        /\ EnvInv(Deliver(env0, wf.out)) /\ Deliver(env0, wf.out).eng = e0.eng
        /\ (\A l \in Launches \ GN : Deliver(env0, wf.out).cmds[l] = e0.cmds[l])
        /\ OnlyRollbackAdded(e0, Deliver(env0, wf.out))
    <2>0. /\ WorldShape(w0)
          /\ EnvInv(Deliver(env0, w0.out))
          /\ IsSeq(w.d.u.nodes)
          /\ "rollback" \in {"commit", "rollback"}
          /\ \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].launch \in Launches
      BY ONLY <1>0, <1>1 DEF e0
    <2>1. {w.d.u.nodes[i].launch : i \in 1..Len(w.d.u.nodes)} = GN
      BY ONLY <1>1 DEF GN
    <2>2a. LET w1_c == Fold(w.d.u.nodes, w0, LAMBDA x, n : Cmd(x, n, "rollback"))
               e0_c == Deliver(env0, w0.out)
               e1_c == Deliver(env0, w1_c.out)
               NS_c == {w.d.u.nodes[i].launch : i \in 1..Len(w.d.u.nodes)}
           IN /\ WorldShape(w1_c) /\ w1_c.d = w0.d /\ w1_c.refuse = w0.refuse
              /\ EnvInv(e1_c) /\ EnvGstEq(e0_c, e1_c)
              /\ e1_c.eng = e0_c.eng /\ e1_c.pages = e0_c.pages /\ e1_c.req = e0_c.req
              /\ e1_c.served = e0_c.served /\ e1_c.exits = e0_c.exits
              /\ \A l \in Launches \ NS_c : e1_c.cmds[l] = e0_c.cmds[l]
              /\ \A l \in Launches :
                    /\ Len(e0_c.cmds[l]) <= Len(e1_c.cmds[l])
                    /\ (\A j \in 1..Len(e0_c.cmds[l]) : e1_c.cmds[l][j] = e0_c.cmds[l][j])
                    /\ (\A j \in (Len(e0_c.cmds[l]) + 1)..Len(e1_c.cmds[l]) : e1_c.cmds[l][j].k = "rollback")
      BY ONLY <2>0, CmdEachProp, IsaM("auto")
    <2>2b. wf = Fold(w.d.u.nodes, w0, LAMBDA x, n : Cmd(x, n, "rollback"))
      BY ONLY IsaM("auto") DEF wf
    <2> QED
      BY ONLY <1>1, <2>1, <2>2a, <2>2b DEF e0, OnlyRollbackAdded
  <1>3. Abandon(w) = w1 /\ w1.out = wf.out /\ e1 = Deliver(env0, wf.out) /\ WorldShape(w1)
        /\ w1.d.active = TRUE /\ w1.d.ended = << >> /\ w1.d.trial = w.d.trial
        /\ w1.d.u.form = "generation" /\ w1.d.u.relaunchDue = {} /\ w1.d.u.back = w.d.u.back
        /\ w1.d.u.phase = "abandoned" /\ w1.d.u.nodes = w.d.u.nodes
    <2>1. WorldShape(w1) /\ w1.out = wf.out /\ w1.d.active = wf.d.active /\ w1.d.ended = wf.d.ended
          /\ w1.d.trial = wf.d.trial /\ w1.d.retire = wf.d.retire
          /\ w1.d.u.phase = "abandoned" /\ w1.d.u.acked = {}
          /\ w1.d.u.form = wf.d.u.form /\ w1.d.u.relaunchDue = wf.d.u.relaunchDue
          /\ w1.d.u.back = wf.d.u.back /\ w1.d.u.nodes = wf.d.u.nodes
      BY ONLY <1>2, GenEnter DEF w1
    <2>2. w.d.u.form = "generation"
      BY DEF GenActiveInv
    <2>3. Abandon(w) = w1
      BY ONLY <2>2 DEF Abandon, U, w0, wf, w1
    <2> QED
      BY ONLY <1>1, <1>2, <2>1, <2>3 DEF e1
  <1>4. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat
    <2> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat
      OBVIOUS
    <2> QED
      BY <1>0, <1>2, <1>3, IsSeqLen DEF EnvInv, EnvType
  <1>5. /\ (\A l \in Launches \ GN : e1.cmds[l] = << >>)
        /\ (\A l \in GN :
              /\ e1.eng[l].gen = 1
              /\ e1.eng[l].numbered \in {1, 2}
              /\ (e1.eng[l].numbered = 1 => e1.eng[l].gst = "steady" /\ e1.eng[l].next = 0)
              /\ (e1.eng[l].numbered = 2 => \A j \in 1..Len(e1.cmds[l]) : e1.cmds[l][j].k # "prepare")
              /\ (\A j1, j2 \in 1..Len(e1.cmds[l]) : j1 # j2 /\ e1.cmds[l][j1].k = "prepare" => e1.cmds[l][j2].k # "prepare")
              /\ (e1.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e1.eng[l].next = 2 /\ e1.eng[l].numbered = 2))
        /\ (\A l \in Launches : \A j \in 1..Len(e1.cmds[l]) : e1.cmds[l][j].k = "commit" => w1.d.u.phase = "committed")
    <2>1. \A l \in Launches \ GN : e1.cmds[l] = << >>
      <3>1. \A l \in Launches \ GN : e0.cmds[l] = << >>
        BY DEF GenActiveInv
      <3> QED
        BY ONLY <1>2, <1>3, <3>1
    <2>2. \A l \in GN :
            /\ e1.eng[l].gen = 1
            /\ e1.eng[l].numbered \in {1, 2}
            /\ (e1.eng[l].numbered = 1 => e1.eng[l].gst = "steady" /\ e1.eng[l].next = 0)
            /\ (e1.eng[l].numbered = 2 => \A j \in 1..Len(e1.cmds[l]) : e1.cmds[l][j].k # "prepare")
            /\ (\A j1, j2 \in 1..Len(e1.cmds[l]) : j1 # j2 /\ e1.cmds[l][j1].k = "prepare" => e1.cmds[l][j2].k # "prepare")
            /\ (e1.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e1.eng[l].next = 2 /\ e1.eng[l].numbered = 2)
      <3> SUFFICES ASSUME NEW l \in GN
                   PROVE  /\ e1.eng[l].gen = 1
                          /\ e1.eng[l].numbered \in {1, 2}
                          /\ (e1.eng[l].numbered = 1 => e1.eng[l].gst = "steady" /\ e1.eng[l].next = 0)
                          /\ (e1.eng[l].numbered = 2 => \A j \in 1..Len(e1.cmds[l]) : e1.cmds[l][j].k # "prepare")
                          /\ (\A j1, j2 \in 1..Len(e1.cmds[l]) : j1 # j2 /\ e1.cmds[l][j1].k = "prepare" => e1.cmds[l][j2].k # "prepare")
                          /\ (e1.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e1.eng[l].next = 2 /\ e1.eng[l].numbered = 2)
        OBVIOUS
      <3>1. l \in Launches
        BY <1>1 DEF GN
      <3>2. /\ e0.eng[l].gen = 1
            /\ e0.eng[l].numbered \in {1, 2}
            /\ (e0.eng[l].numbered = 1 => e0.eng[l].gst = "steady" /\ e0.eng[l].next = 0)
            /\ (e0.eng[l].numbered = 2 => \A j \in 1..Len(e0.cmds[l]) : e0.cmds[l][j].k # "prepare")
            /\ (\A j1, j2 \in 1..Len(e0.cmds[l]) : j1 # j2 /\ e0.cmds[l][j1].k = "prepare" => e0.cmds[l][j2].k # "prepare")
            /\ (e0.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e0.eng[l].next = 2 /\ e0.eng[l].numbered = 2)
        BY DEF GenActiveInv
      <3> QED
        BY ONLY <1>2, <1>3, <1>4, <3>1, <3>2 DEF OnlyRollbackAdded
    <2>3. \A l \in Launches : \A j \in 1..Len(e1.cmds[l]) : e1.cmds[l][j].k = "commit" => w1.d.u.phase = "committed"
      <3> SUFFICES ASSUME NEW l \in Launches, NEW j \in 1..Len(e1.cmds[l]), e1.cmds[l][j].k = "commit"
                   PROVE  w1.d.u.phase = "committed"
        OBVIOUS
      <3>1. \A k \in 1..Len(e0.cmds[l]) : e0.cmds[l][k].k # "commit"
        BY DEF GenActiveInv
      <3> QED
        BY <1>2, <1>3, <1>4, <3>1 DEF OnlyRollbackAdded
    <2> QED
      BY ONLY <2>1, <2>2, <2>3
  <1>6. GenActiveInv(p, w1, e1)
    <2>1. /\ IsSeq(w.d.u.nodes) /\ Len(w.d.u.nodes) = Len(p.nodes)
          /\ \A i \in DOMAIN p.nodes :
                /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN w.d.u.nodes[i]
                /\ w.d.u.nodes[i].launch = p.nodes[i].launch
                /\ w.d.u.nodes[i].host = p.nodes[i].host
                /\ w.d.u.nodes[i].epoch = p.nodes[i].epoch
      BY DEF GenActiveInv
    <2>2. /\ w1.d.u.phase \in Phases
          /\ w1.d.u.phase # "preparing"
          /\ w1.d.u.phase \notin {"switching", "trial"}
          /\ w1.d.u.phase # "rolled_back"
      BY ONLY <1>3 DEF Phases
    <2> QED
      BY ONLY <1>0, <1>2, <1>3, <1>5, <2>1, <2>2, IsaM("auto") DEF GenActiveInv, GN
  <1> QED
    BY ONLY <1>2, <1>3, <1>6 DEF e1, e0

LEMMA GenProgressRollbackProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "generation",
         NEW w, GenActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "switching", w.d.u.back
  PROVE  LET w1 == ProgressRollback(w)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ GenActiveInv(p, w1, e1)
            /\ w1.d.u.phase \in {"switching", "rolled_back"}
            /\ OnlyRollbackAdded(e0, e1)
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>1. CASE u.acked # DOMAIN u.nodes
    <2>1. ProgressRollback(w) = w
      BY
    <1>1 DEF ProgressRollback, U
    <2> QED
      BY
    <2>1, OnlyRollbackRefl DEF GenActiveInv
  <1>2. CASE u.acked = DOMAIN u.nodes
    <2>1. DOMAIN u.nodes = DOMAIN p.nodes /\ DOMAIN p.nodes = 1..Len(p.nodes)
      BY IsSeqLen DEF GenActiveInv, PlanOk
    <2>2. \A l \in GN : e0.eng[l].numbered = 2 /\ GenDoneEnv(e0, l)
      BY
    <1>2, <2>1 DEF GenActiveInv
    <2> DEFINE wrec == IF u.trialBegan THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w
               w1 == Enter(wrec, "rolled_back")
    <2>3. IsSeq(PreviousRecords(w))
      <3> DEFINE recorded == PreviousEpochs(u) \cap DOMAIN w.d.recs
      <3>1. IsFiniteSet(PreviousEpochs(u))
        <4> DEFINE F(x) == x.epoch
        <4>1. IsSeq(u.nodes) /\ DOMAIN u.nodes = 1..Len(u.nodes)
          BY IsSeqLen DEF GenActiveInv
        <4>2. PreviousEpochs(u) = {F(u.nodes[i]) : i \in 1..Len(u.nodes)}
          BY
        <4>1 DEF PreviousEpochs, F
        <4>3. IsFiniteSet({F(u.nodes[i]) : i \in 1..Len(u.nodes)})
          <5> HIDE DEF F
          <5> QED
            BY ONLY
          <4>1, FiniteRange, IsaM("blast")
        <4> QED
          BY
        <4>2, <4>3
      <3>2. IsFiniteSet(recorded) /\ recorded \subseteq Nat
        <4>1. recorded \subseteq PreviousEpochs(u)
          BY DEF recorded
        <4>2. \A i \in DOMAIN p.nodes : u.nodes[i].epoch \in Nat
          <5> SUFFICES ASSUME NEW i \in DOMAIN p.nodes PROVE u.nodes[i].epoch \in Nat
            OBVIOUS
          <5>1. p.nodes[i].launch \in Launches /\ p.nodes[i].epoch = Info[p.nodes[i].launch].epoch
            BY DEF PlanOk
          <5>2. u.nodes[i].epoch = p.nodes[i].epoch
            BY DEF GenActiveInv
          <5>3. Info[p.nodes[i].launch].epoch \in Nat
            BY
          <5>1, Assumptions DEF Sizes
          <5> QED
            BY
          <5>1, <5>2, <5>3
        <4>3. PreviousEpochs(u) \subseteq Nat
          BY
        <2>1, <4>2 DEF PreviousEpochs
        <4> QED
          BY
        <3>1, <4>1, <4>3, FS_Subset
      <3>3. CASE recorded = {}
        <4>1. <<u.se>> = Append(<< >>, u.se)
          BY Isa
        <4> QED
          BY
        <3>3, <4>1, IsSeqEmpty, IsSeqAppend DEF PreviousRecords, U
      <3>4. CASE recorded # {}
        BY
      <3>2, <3>4, SortedProp DEF PreviousRecords, U
      <3> QED
        BY
      <3>3, <3>4
    <2>4. WorldShape(wrec) /\ wrec.out = w.out
          /\ wrec.d.active = TRUE /\ wrec.d.u = u /\ wrec.d.ended = << >>
          /\ wrec.d.trial = w.d.trial
      <3>1. CASE u.trialBegan
        BY
      <2>3, <3>1, OnRecordsProp DEF GenActiveInv
      <3>2. CASE ~u.trialBegan
        BY
      <3>2 DEF GenActiveInv
      <3> QED
        BY
      <3>1, <3>2
    <2>5. ProgressRollback(w) = w1 /\ w1.out = w.out /\ WorldShape(w1)
          /\ w1.d.active = TRUE /\ w1.d.ended = << >> /\ w1.d.trial = w.d.trial
          /\ w1.d.u.form = "generation" /\ w1.d.u.relaunchDue = {} /\ w1.d.u.back = u.back
          /\ w1.d.u.phase = "rolled_back" /\ w1.d.u.nodes = u.nodes
      <3>1. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = TRUE /\ w1.d.ended = << >>
            /\ w1.d.trial = w.d.trial /\ w1.d.u.phase = "rolled_back"
            /\ w1.d.u.form = u.form /\ w1.d.u.relaunchDue = u.relaunchDue
            /\ w1.d.u.back = u.back /\ w1.d.u.nodes = u.nodes
        BY ONLY <2>4, GenEnter DEF w1
      <3>2. u.form = "generation" /\ u.relaunchDue = {}
        BY DEF GenActiveInv
      <3> QED
        BY <1>2, <2>4, <3>1, <3>2 DEF ProgressRollback, U, wrec, w1
      <2> QED
      BY
    <2>2, <2>5, OnlyRollbackRefl DEF GenActiveInv, Phases
  <1> QED
    BY
  <1>1, <1>2

LEMMA GenRollBackProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "generation",
         NEW w, GenActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase \in {"switching", "trial"},
         NEW failed, failed \in 1..Len(p.nodes) => GenDoneEnv(Deliver(env0, w.out), p.nodes[failed].launch)
  PROVE  LET w1 == RollBack(w, failed)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ GenActiveInv(p, w1, e1)
            /\ w1.d.u.phase \in {"switching", "rolled_back"}
            /\ OnlyRollbackAdded(e0, e1)
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>0. WorldShape(w) /\ EnvInv(e0) /\ w.d.active = TRUE /\ w.d.ended = << >>
        /\ u.form = "generation" /\ u.relaunchDue = {}
    BY DEF GenActiveInv
  <1>1. CASE u.phase = "switching" /\ u.back
    <2>1. RollBack(w, failed) = w
      BY
    <1>1 DEF RollBack, U
    <2> QED
      BY
    <1>1, <2>1, OnlyRollbackRefl DEF GenActiveInv
  <1>2. CASE ~(u.phase = "switching" /\ u.back)
    <2> DEFINE w1a == SetU(w, "failed", TRUE)
               w1b == SetU(w1a, "back", TRUE)
               w1 == Enter(w1b, "switching")
               w2 == FoldRange(Len(w1.d.u.nodes), w1, LAMBDA x, i :
                                 IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                                 ELSE Cmd(x, w1.d.u.nodes[i], "rollback"))
               e2 == Deliver(env0, w2.out)
    <2> HIDE DEF w1a, w1b, w1, w2, e2
    <2>1. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = TRUE /\ w1.d.ended = << >>
          /\ w1.d.trial = w.d.trial
          /\ w1.d.u.form = "generation" /\ w1.d.u.relaunchDue = {} /\ w1.d.u.phase = "switching"
          /\ w1.d.u.back = TRUE /\ w1.d.u.acked = {} /\ w1.d.u.nodes = u.nodes
          /\ IsSeq(w1.d.u.nodes) /\ Len(w1.d.u.nodes) = Len(p.nodes)
          /\ DOMAIN p.nodes = 1..Len(p.nodes)
          /\ \A i \in 1..Len(w1.d.u.nodes) : w1.d.u.nodes[i].launch \in Launches /\ w1.d.u.nodes[i].launch = p.nodes[i].launch
      <3>1. WorldShape(w1a) /\ w1a.out = w.out /\ w1a.d.active = TRUE /\ w1a.d.ended = << >>
            /\ w1a.d.trial = w.d.trial
            /\ w1a.d.u.form = "generation" /\ w1a.d.u.relaunchDue = {} /\ w1a.d.u.nodes = u.nodes
        BY ONLY <1>0, GenSetU DEF w1a, u
      <3>2. WorldShape(w1b) /\ w1b.out = w.out /\ w1b.d.active = TRUE /\ w1b.d.ended = << >>
            /\ w1b.d.trial = w.d.trial /\ w1b.d.u.back = TRUE
            /\ w1b.d.u.form = "generation" /\ w1b.d.u.relaunchDue = {} /\ w1b.d.u.nodes = u.nodes
        BY ONLY <3>1, GenSetU DEF w1b
      <3>3. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = TRUE /\ w1.d.ended = << >>
            /\ w1.d.trial = w.d.trial
            /\ w1.d.u.phase = "switching" /\ w1.d.u.acked = {} /\ w1.d.u.back = TRUE
            /\ w1.d.u.form = "generation" /\ w1.d.u.relaunchDue = {} /\ w1.d.u.nodes = u.nodes
        BY ONLY <3>2, GenEnter DEF w1
      <3>4. IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
            /\ \A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches /\ u.nodes[i].launch = p.nodes[i].launch
        BY GenNodeLaunchProps
      <3> QED
        BY ONLY <3>3, <3>4
    <2>2. /\ WorldShape(w2) /\ w2.d = [w1.d EXCEPT !.u.acked = IF failed \in 1..Len(p.nodes) THEN {failed} ELSE {}]
          /\ EnvInv(e2) /\ e2.eng = e0.eng
          /\ (\A l \in Launches \ GN : e2.cmds[l] = e0.cmds[l])
          /\ OnlyRollbackAdded(e0, e2)
      <3>0. /\ WorldShape(w1) /\ EnvInv(Deliver(env0, w1.out))
            /\ IsSeq(w1.d.u.nodes) /\ w1.d.u.acked = {}
            /\ \A i \in 1..Len(w1.d.u.nodes) : w1.d.u.nodes[i].launch \in Launches
        BY ONLY <1>0, <2>1 DEF e0
      <3>1. {w1.d.u.nodes[i].launch : i \in 1..Len(w1.d.u.nodes)} = GN
        BY ONLY <2>1 DEF GN
      <3>2a. LET w1_f == FoldRange(Len(w1.d.u.nodes), w1, LAMBDA x, i :
                                   IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                                   ELSE Cmd(x, w1.d.u.nodes[i], "rollback"))
                 e0_f == Deliver(env0, w1.out)
                 e1_f == Deliver(env0, w1_f.out)
                 NS_f == {w1.d.u.nodes[i].launch : i \in 1..Len(w1.d.u.nodes)}
             IN /\ WorldShape(w1_f) /\ w1_f.refuse = w1.refuse
                /\ w1_f.d = [w1.d EXCEPT !.u.acked = IF failed \in 1..Len(w1.d.u.nodes) THEN {failed} ELSE {}]
                /\ EnvInv(e1_f) /\ EnvGstEq(e0_f, e1_f)
                /\ e1_f.eng = e0_f.eng /\ e1_f.pages = e0_f.pages /\ e1_f.req = e0_f.req
                /\ e1_f.served = e0_f.served /\ e1_f.exits = e0_f.exits
                /\ \A l \in Launches \ NS_f : e1_f.cmds[l] = e0_f.cmds[l]
                /\ \A l \in Launches :
                      /\ Len(e0_f.cmds[l]) <= Len(e1_f.cmds[l])
                      /\ (\A j \in 1..Len(e0_f.cmds[l]) : e1_f.cmds[l][j] = e0_f.cmds[l][j])
                      /\ (\A j \in (Len(e0_f.cmds[l]) + 1)..Len(e1_f.cmds[l]) : e1_f.cmds[l][j].k = "rollback")
        BY ONLY <3>0, GenRollBackFoldProp, IsaM("auto")
      <3>2b. w2 = FoldRange(Len(w1.d.u.nodes), w1, LAMBDA x, i :
                              IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                              ELSE Cmd(x, w1.d.u.nodes[i], "rollback"))
        BY ONLY IsaM("auto") DEF w2
      <3>2. LET e0_f == Deliver(env0, w1.out)
                e1_f == Deliver(env0, w2.out)
                NS_f == {w1.d.u.nodes[i].launch : i \in 1..Len(w1.d.u.nodes)}
            IN /\ WorldShape(w2) /\ w2.refuse = w1.refuse
               /\ w2.d = [w1.d EXCEPT !.u.acked = IF failed \in 1..Len(w1.d.u.nodes) THEN {failed} ELSE {}]
               /\ EnvInv(e1_f) /\ EnvGstEq(e0_f, e1_f)
               /\ e1_f.eng = e0_f.eng /\ e1_f.pages = e0_f.pages /\ e1_f.req = e0_f.req
               /\ e1_f.served = e0_f.served /\ e1_f.exits = e0_f.exits
               /\ \A l \in Launches \ NS_f : e1_f.cmds[l] = e0_f.cmds[l]
               /\ \A l \in Launches :
                     /\ Len(e0_f.cmds[l]) <= Len(e1_f.cmds[l])
                     /\ (\A j \in 1..Len(e0_f.cmds[l]) : e1_f.cmds[l][j] = e0_f.cmds[l][j])
                     /\ (\A j \in (Len(e0_f.cmds[l]) + 1)..Len(e1_f.cmds[l]) : e1_f.cmds[l][j].k = "rollback")
        BY ONLY <3>2a, <3>2b, IsaM("auto")
      <3> QED
        BY ONLY <2>1, <3>1, <3>2 DEF e2, e0, OnlyRollbackAdded
    <2>3. GenActiveInv(p, w2, e2) /\ w2.d.u.phase = "switching" /\ w2.d.u.back = TRUE
      <3>0. /\ w2.d.active = TRUE /\ w2.d.ended = << >> /\ w2.d.trial = w.d.trial
            /\ w2.d.u.form = "generation" /\ w2.d.u.relaunchDue = {} /\ w2.d.u.phase = "switching"
            /\ w2.d.u.back = TRUE /\ w2.d.u.nodes = u.nodes
            /\ w2.d.u.acked = IF failed \in 1..Len(p.nodes) THEN {failed} ELSE {}
        <4> DEFINE val == IF failed \in 1..Len(p.nodes) THEN {failed} ELSE {}
        <4>1. w2.d = SetU(w1, "acked", val).d
          BY ONLY <2>1, <2>2 DEF SetU, WorldShape, DaemonShape, val
        <4> QED
          BY ONLY <2>1, <4>1, GenSetU
      <3>0b. /\ w.d.trial \in BOOLEAN
             /\ IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes)
             /\ (\A i \in DOMAIN p.nodes :
                   /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN u.nodes[i]
                   /\ u.nodes[i].launch = p.nodes[i].launch
                   /\ u.nodes[i].host = p.nodes[i].host
                   /\ u.nodes[i].epoch = p.nodes[i].epoch
                   /\ u.nodes[i].gen = 2)
        BY DEF GenActiveInv
      <3>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(e2.cmds[l]) \in Nat
        <4> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(e2.cmds[l]) \in Nat
          OBVIOUS
        <4> QED
          BY <1>0, <2>2, IsSeqLen DEF EnvInv, EnvType
      <3>2. \A l \in GN :
              (AliveEnv(e2, l) /\ e2.eng[l].gst = "prepared") =>
                 /\ e2.cmds[l] # << >> /\ e2.cmds[l][1].k = "switch" /\ e2.cmds[l][1].g = 2
                 /\ \A j \in 2..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback"
        <4> SUFFICES ASSUME NEW l \in GN, AliveEnv(e2, l), e2.eng[l].gst = "prepared"
                     PROVE  /\ e2.cmds[l] # << >> /\ e2.cmds[l][1].k = "switch" /\ e2.cmds[l][1].g = 2
                            /\ \A j \in 2..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback"
          OBVIOUS
        <4>0. l \in Launches
          BY <2>1 DEF GN
        <4>1. AliveEnv(e0, l) /\ e0.eng[l].gst = "prepared" /\ e0.cmds[l] # << >>
              /\ e0.cmds[l][1].k = "switch" /\ e0.cmds[l][1].g = 2
              /\ \A j \in 2..Len(e0.cmds[l]) : e0.cmds[l][j].k = "rollback"
          BY <2>2 DEF GenActiveInv, AliveEnv
        <4>1b. IsSeq(e0.cmds[l]) /\ IsSeq(e2.cmds[l])
          BY ONLY <1>0, <2>2, <4>0 DEF EnvInv, EnvType
        <4>2. Len(e0.cmds[l]) >= 1 /\ Len(e2.cmds[l]) >= 1 /\ e2.cmds[l] # << >>
          BY ONLY <2>2, <3>1, <4>0, <4>1, <4>1b, IsSeqEmptyEquiv DEF OnlyRollbackAdded
        <4> QED
          BY ONLY <2>2, <3>1, <4>0, <4>1, <4>2 DEF OnlyRollbackAdded
      <3>3. \A i \in w2.d.u.acked : i \in DOMAIN p.nodes => GenDoneEnv(e2, p.nodes[i].launch)
        <4> SUFFICES ASSUME NEW i \in w2.d.u.acked, i \in DOMAIN p.nodes
                     PROVE  GenDoneEnv(e2, p.nodes[i].launch)
          OBVIOUS
        <4>1. i = failed /\ failed \in 1..Len(p.nodes) /\ p.nodes[i].launch \in Launches
          BY <2>1, <3>0
        <4>2. GenDoneEnv(e0, p.nodes[i].launch)
          BY <4>1
        <4> QED
          BY ONLY <1>0, <2>2, <4>1, <4>2, GenDoneMono
      <3>4. /\ (\A l \in Launches \ GN : e2.cmds[l] = << >>)
            /\ (\A l \in GN :
                  /\ e2.eng[l].gen = 1
                  /\ e2.eng[l].numbered = 2
                  /\ e2.eng[l].numbered \in {1, 2}
                  /\ (e2.eng[l].numbered = 1 => e2.eng[l].gst = "steady" /\ e2.eng[l].next = 0)
                  /\ (e2.eng[l].numbered = 2 => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "prepare")
                  /\ (\A j1, j2 \in 1..Len(e2.cmds[l]) : j1 # j2 /\ e2.cmds[l][j1].k = "prepare" => e2.cmds[l][j2].k # "prepare")
                  /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
                  /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst # "prepared") =>
                        /\ e2.eng[l].gst \in {"switching", "trial", "steady"}
                        /\ \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
                  /\ (~AliveEnv(e2, l) => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k \in {"switch", "rollback"}))
            /\ (\A l \in Launches : \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "commit" => w2.d.u.phase = "committed")
        <4>1. \A l \in Launches \ GN : e2.cmds[l] = << >>
          <5>1. \A l \in Launches \ GN : e0.cmds[l] = << >>
            BY DEF GenActiveInv
          <5> QED
            BY ONLY <2>2, <5>1
        <4>2. \A l \in GN :
                /\ e2.eng[l].gen = 1
                /\ e2.eng[l].numbered = 2
                /\ e2.eng[l].numbered \in {1, 2}
                /\ (e2.eng[l].numbered = 1 => e2.eng[l].gst = "steady" /\ e2.eng[l].next = 0)
                /\ (e2.eng[l].numbered = 2 => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "prepare")
                /\ (\A j1, j2 \in 1..Len(e2.cmds[l]) : j1 # j2 /\ e2.cmds[l][j1].k = "prepare" => e2.cmds[l][j2].k # "prepare")
                /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
                /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst # "prepared") =>
                      /\ e2.eng[l].gst \in {"switching", "trial", "steady"}
                      /\ \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
                /\ (~AliveEnv(e2, l) => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k \in {"switch", "rollback"})
          <5> SUFFICES ASSUME NEW l \in GN
                       PROVE  /\ e2.eng[l].gen = 1
                              /\ e2.eng[l].numbered = 2
                              /\ e2.eng[l].numbered \in {1, 2}
                              /\ (e2.eng[l].numbered = 1 => e2.eng[l].gst = "steady" /\ e2.eng[l].next = 0)
                              /\ (e2.eng[l].numbered = 2 => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "prepare")
                              /\ (\A j1, j2 \in 1..Len(e2.cmds[l]) : j1 # j2 /\ e2.cmds[l][j1].k = "prepare" => e2.cmds[l][j2].k # "prepare")
                              /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
                              /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst # "prepared") =>
                                    /\ e2.eng[l].gst \in {"switching", "trial", "steady"}
                                    /\ \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
                              /\ (~AliveEnv(e2, l) => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k \in {"switch", "rollback"})
            OBVIOUS
          <5>1. l \in Launches
            BY <2>1 DEF GN
          <5>2. /\ e0.eng[l].gen = 1
                /\ e0.eng[l].numbered = 2
                /\ (e0.eng[l].numbered = 2 => \A j \in 1..Len(e0.cmds[l]) : e0.cmds[l][j].k # "prepare")
                /\ (e0.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e0.eng[l].next = 2 /\ e0.eng[l].numbered = 2)
                /\ ((AliveEnv(e0, l) /\ e0.eng[l].gst # "prepared") =>
                      /\ e0.eng[l].gst \in {"switching", "trial", "steady"}
                      /\ \A j \in 1..Len(e0.cmds[l]) : e0.cmds[l][j].k = "rollback")
                /\ (~AliveEnv(e0, l) => \A j \in 1..Len(e0.cmds[l]) : e0.cmds[l][j].k \in {"switch", "rollback"})
            BY DEF GenActiveInv
          <5> QED
            BY ONLY <2>2, <3>1, <5>1, <5>2 DEF OnlyRollbackAdded, AliveEnv
        <4>3. \A l \in Launches : \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "commit" => w2.d.u.phase = "committed"
          <5> SUFFICES ASSUME NEW l \in Launches, NEW j \in 1..Len(e2.cmds[l]), e2.cmds[l][j].k = "commit"
                       PROVE  w2.d.u.phase = "committed"
            OBVIOUS
          <5>1. \A k \in 1..Len(e0.cmds[l]) : e0.cmds[l][k].k # "commit"
            BY DEF GenActiveInv
          <5> QED
            BY <2>2, <3>1, <5>1 DEF OnlyRollbackAdded
        <4> QED
          BY ONLY <4>1, <4>2, <4>3
      <3> QED
        <4>0. /\ w2.d.trial \in BOOLEAN
              /\ IsSeq(w2.d.u.nodes) /\ Len(w2.d.u.nodes) = Len(p.nodes)
              /\ (\A i \in DOMAIN p.nodes :
                    /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN w2.d.u.nodes[i]
                    /\ w2.d.u.nodes[i].launch = p.nodes[i].launch
                    /\ w2.d.u.nodes[i].host = p.nodes[i].host
                    /\ w2.d.u.nodes[i].epoch = p.nodes[i].epoch
                    /\ w2.d.u.nodes[i].gen = 2)
          BY ONLY <3>0, <3>0b
        <4>1. /\ w2.d.u.phase \in Phases
              /\ w2.d.u.phase # "preparing"
              /\ w2.d.u.phase \in {"switching", "trial"}
              /\ w2.d.u.phase # "rolled_back"
          BY ONLY <3>0 DEF Phases
        <4>2. \A l \in GN :
                /\ e2.eng[l].numbered = 2
                /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst = "prepared") =>
                      /\ e2.cmds[l] # << >> /\ e2.cmds[l][1].k = "switch" /\ e2.cmds[l][1].g = 2
                      /\ \A j \in 2..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
                /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst # "prepared") =>
                      /\ e2.eng[l].gst \in {"switching", "trial", "steady"}
                      /\ \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
                /\ (~AliveEnv(e2, l) => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k \in {"switch", "rollback"})
          BY ONLY <3>2, <3>4
        <4>3. \A l \in GN :
                /\ e2.eng[l].gen = 1
                /\ e2.eng[l].numbered \in {1, 2}
                /\ (e2.eng[l].numbered = 1 => e2.eng[l].gst = "steady" /\ e2.eng[l].next = 0)
                /\ (e2.eng[l].numbered = 2 => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "prepare")
                /\ (\A j1, j2 \in 1..Len(e2.cmds[l]) : j1 # j2 /\ e2.cmds[l][j1].k = "prepare" => e2.cmds[l][j2].k # "prepare")
                /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
          BY ONLY <3>4
        <4> QED
          BY ONLY <2>2, <3>0, <3>3, <3>4, <4>0, <4>1, <4>2, <4>3, Zenon DEF GenActiveInv, GN
    <2>4. RollBack(w, failed) = ProgressRollback(w2)
      BY <1>2, <2>1 DEF RollBack, U, w1a, w1b, w1, w2
    <2>5. /\ GenActiveInv(p, ProgressRollback(w2), Deliver(env0, ProgressRollback(w2).out))
          /\ ProgressRollback(w2).d.u.phase \in {"switching", "rolled_back"}
          /\ OnlyRollbackAdded(e2, Deliver(env0, ProgressRollback(w2).out))
      <3>1. GenActiveInv(p, w2, Deliver(env0, w2.out))
        BY ONLY <2>3 DEF e2
      <3>2. /\ GenActiveInv(p, ProgressRollback(w2), Deliver(env0, ProgressRollback(w2).out))
            /\ ProgressRollback(w2).d.u.phase \in {"switching", "rolled_back"}
            /\ OnlyRollbackAdded(Deliver(env0, w2.out), Deliver(env0, ProgressRollback(w2).out))
        BY <2>3, <3>1, GenProgressRollbackProp
      <3> QED
        BY ONLY <3>2 DEF e2
    <2>6. EnvInv(Deliver(env0, ProgressRollback(w2).out))
      BY ONLY <2>5 DEF GenActiveInv
    <2> QED
      BY ONLY <1>0, <2>2, <2>4, <2>5, <2>6, OnlyRollbackTrans DEF e0, e2
  <1> QED
    BY
  <1>1, <1>2

LEMMA CommitEachProp ==
  ASSUME NEW env0, NEW w, WorldShape(w), EnvInv(Deliver(env0, w.out)),
         NEW ns, IsSeq(ns),
         \A i \in 1..Len(ns) : ns[i].launch \in Launches
  PROVE  LET w1 == CommitEach(w, ns)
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
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "commit")
  <1>1. "commit" \in {"commit", "rollback"}
    OBVIOUS
  <1> QED
    BY <1>1, CmdEachProp, IsaM("auto") DEF CommitEach

LEMMA GenCommittedProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "generation",
         NEW w, GenActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "trial"
  PROVE  LET w1 == Committed(w)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ GenActiveInv(p, w1, e1)
            /\ w1.d.u.phase = "committed"
            /\ e1.eng = e0.eng
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
             wrec == OnRecords(w, PreviousRecords(w), "committed")
             w2 == Enter(wrec, "committed")
             w3 == CommitEach(w2, u.nodes)
             e3 == Deliver(env0, w3.out)
  <1> HIDE DEF wrec, w2, w3, e3
  <1>0. WorldShape(w) /\ EnvInv(e0) /\ w.d.trial \in BOOLEAN /\ u.back \in BOOLEAN
    BY DEF GenActiveInv
  <1>1. IsSeq(PreviousRecords(w))
    <2> DEFINE recorded == PreviousEpochs(u) \cap DOMAIN w.d.recs
    <2>1. DOMAIN u.nodes = DOMAIN p.nodes /\ DOMAIN p.nodes = 1..Len(p.nodes)
      BY IsSeqLen DEF GenActiveInv, PlanOk
    <2>2. IsFiniteSet(PreviousEpochs(u))
      <3> DEFINE F(x) == x.epoch
      <3>1. IsSeq(u.nodes) /\ DOMAIN u.nodes = 1..Len(u.nodes)
        BY IsSeqLen DEF GenActiveInv
      <3>2. PreviousEpochs(u) = {F(u.nodes[i]) : i \in 1..Len(u.nodes)}
        BY
      <3>1 DEF PreviousEpochs, F
      <3>3. IsFiniteSet({F(u.nodes[i]) : i \in 1..Len(u.nodes)})
        <4> HIDE DEF F
        <4> QED
          BY ONLY
        <3>1, FiniteRange, IsaM("blast")
      <3> QED
        BY
      <3>2, <3>3
    <2>3. IsFiniteSet(recorded) /\ recorded \subseteq Nat
      <3>1. recorded \subseteq PreviousEpochs(u)
        BY DEF recorded
      <3>2. \A i \in DOMAIN p.nodes : u.nodes[i].epoch \in Nat
        <4> SUFFICES ASSUME NEW i \in DOMAIN p.nodes PROVE u.nodes[i].epoch \in Nat
          OBVIOUS
        <4>1. p.nodes[i].launch \in Launches /\ p.nodes[i].epoch = Info[p.nodes[i].launch].epoch
          BY DEF PlanOk
        <4>2. u.nodes[i].epoch = p.nodes[i].epoch
          BY DEF GenActiveInv
        <4>3. Info[p.nodes[i].launch].epoch \in Nat
          BY
        <4>1, Assumptions DEF Sizes
        <4> QED
          BY
        <4>1, <4>2, <4>3
      <3>3. PreviousEpochs(u) \subseteq Nat
        BY
      <2>1, <3>2 DEF PreviousEpochs
      <3> QED
        BY
      <2>2, <3>1, <3>3, FS_Subset
    <2>4. CASE recorded = {}
      <3>1. <<u.se>> = Append(<< >>, u.se)
        BY Isa
      <3> QED
        BY
      <2>4, <3>1, IsSeqEmpty, IsSeqAppend DEF PreviousRecords, U
    <2>5. CASE recorded # {}
      BY
    <2>3, <2>5, SortedProp DEF PreviousRecords, U
    <2> QED
      BY
    <2>4, <2>5
  <1>2. WorldShape(wrec) /\ wrec.out = w.out
        /\ wrec.d.active = TRUE /\ wrec.d.u = u /\ wrec.d.ended = << >>
        /\ wrec.d.trial = w.d.trial
    BY <1>1, OnRecordsProp DEF GenActiveInv, wrec
  <1>3. WorldShape(w2) /\ w2.out = w.out
        /\ w2.d.active = TRUE /\ w2.d.ended = << >> /\ w2.d.trial = w.d.trial
        /\ w2.d.u.form = "generation" /\ w2.d.u.relaunchDue = {} /\ w2.d.u.back = u.back
        /\ w2.d.u.phase = "committed" /\ w2.d.u.nodes = u.nodes
        /\ IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
        /\ \A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches /\ u.nodes[i].launch = p.nodes[i].launch
    <2>1. WorldShape(w2) /\ w2.out = w.out /\ w2.d.active = TRUE /\ w2.d.ended = << >>
          /\ w2.d.trial = w.d.trial /\ w2.d.u.phase = "committed"
          /\ w2.d.u.form = u.form /\ w2.d.u.relaunchDue = u.relaunchDue
          /\ w2.d.u.back = u.back /\ w2.d.u.nodes = u.nodes
      BY ONLY <1>2, GenEnter DEF w2
    <2>2. u.form = "generation" /\ u.relaunchDue = {}
      BY DEF GenActiveInv
    <2>3. IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
          /\ \A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches /\ u.nodes[i].launch = p.nodes[i].launch
      BY GenNodeLaunchProps
    <2> QED
      BY ONLY <2>1, <2>2, <2>3
  <1>4. /\ WorldShape(w3) /\ w3.d = w2.d /\ EnvInv(e3) /\ e3.eng = e0.eng
        /\ (\A l \in Launches \ GN : e3.cmds[l] = e0.cmds[l])
        /\ (\A l \in Launches :
              /\ Len(e0.cmds[l]) <= Len(e3.cmds[l])
              /\ (\A j \in 1..Len(e0.cmds[l]) : e3.cmds[l][j] = e0.cmds[l][j])
              /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e3.cmds[l]) : e3.cmds[l][j].k = "commit"))
    <2>0. /\ WorldShape(w2) /\ EnvInv(Deliver(env0, w2.out))
          /\ IsSeq(w.d.u.nodes)
          /\ \A i \in 1..Len(w.d.u.nodes) : w.d.u.nodes[i].launch \in Launches
      BY ONLY <1>0, <1>3 DEF e0, u
    <2>1. {w.d.u.nodes[i].launch : i \in 1..Len(w.d.u.nodes)} = GN
      BY ONLY <1>3 DEF GN, u
    <2>2. LET e0_c == Deliver(env0, w2.out)
              e1_c == Deliver(env0, w3.out)
              NS_c == {w.d.u.nodes[i].launch : i \in 1..Len(w.d.u.nodes)}
          IN /\ WorldShape(w3) /\ w3.d = w2.d /\ w3.refuse = w2.refuse
             /\ EnvInv(e1_c) /\ EnvGstEq(e0_c, e1_c)
             /\ e1_c.eng = e0_c.eng /\ e1_c.pages = e0_c.pages /\ e1_c.req = e0_c.req
             /\ e1_c.served = e0_c.served /\ e1_c.exits = e0_c.exits
             /\ \A l \in Launches \ NS_c : e1_c.cmds[l] = e0_c.cmds[l]
             /\ \A l \in Launches :
                   /\ Len(e0_c.cmds[l]) <= Len(e1_c.cmds[l])
                   /\ (\A j \in 1..Len(e0_c.cmds[l]) : e1_c.cmds[l][j] = e0_c.cmds[l][j])
                   /\ (\A j \in (Len(e0_c.cmds[l]) + 1)..Len(e1_c.cmds[l]) : e1_c.cmds[l][j].k = "commit")
      <3>eq. w3 = CommitEach(w2, w.d.u.nodes) BY ONLY DEF w3, u
      <3> QED
        BY ONLY <2>0, <3>eq, CommitEachProp
    <2> QED
      BY ONLY <1>3, <2>1, <2>2 DEF e3, e0
  <1>5. Committed(w) = w3 /\ \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(e3.cmds[l]) \in Nat
    <2>1. Committed(w) = w3
      BY <1>3 DEF Committed, U, GenActiveInv, wrec, w2, w3
    <2>2. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(e3.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(e3.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY <1>0, <1>4, IsSeqLen DEF EnvInv, EnvType
    <2> QED
      BY ONLY <2>1, <2>2
  <1>6. /\ (\A l \in Launches \ GN : e3.cmds[l] = << >>)
        /\ (\A l \in GN :
              /\ e3.eng[l].gen = 1
              /\ e3.eng[l].numbered \in {1, 2}
              /\ (e3.eng[l].numbered = 1 => e3.eng[l].gst = "steady" /\ e3.eng[l].next = 0)
              /\ (e3.eng[l].numbered = 2 => \A j \in 1..Len(e3.cmds[l]) : e3.cmds[l][j].k # "prepare")
              /\ (\A j1, j2 \in 1..Len(e3.cmds[l]) : j1 # j2 /\ e3.cmds[l][j1].k = "prepare" => e3.cmds[l][j2].k # "prepare")
              /\ (e3.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e3.eng[l].next = 2 /\ e3.eng[l].numbered = 2))
    <2>1. \A l \in Launches \ GN : e3.cmds[l] = << >>
      <3>1. \A l \in Launches \ GN : e0.cmds[l] = << >>
        BY DEF GenActiveInv
      <3> QED
        BY ONLY <1>4, <3>1
    <2>2. \A l \in GN :
            /\ e3.eng[l].gen = 1
            /\ e3.eng[l].numbered \in {1, 2}
            /\ (e3.eng[l].numbered = 1 => e3.eng[l].gst = "steady" /\ e3.eng[l].next = 0)
            /\ (e3.eng[l].numbered = 2 => \A j \in 1..Len(e3.cmds[l]) : e3.cmds[l][j].k # "prepare")
            /\ (\A j1, j2 \in 1..Len(e3.cmds[l]) : j1 # j2 /\ e3.cmds[l][j1].k = "prepare" => e3.cmds[l][j2].k # "prepare")
            /\ (e3.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e3.eng[l].next = 2 /\ e3.eng[l].numbered = 2)
      <3> SUFFICES ASSUME NEW l \in GN
                   PROVE  /\ e3.eng[l].gen = 1
                          /\ e3.eng[l].numbered \in {1, 2}
                          /\ (e3.eng[l].numbered = 1 => e3.eng[l].gst = "steady" /\ e3.eng[l].next = 0)
                          /\ (e3.eng[l].numbered = 2 => \A j \in 1..Len(e3.cmds[l]) : e3.cmds[l][j].k # "prepare")
                          /\ (\A j1, j2 \in 1..Len(e3.cmds[l]) : j1 # j2 /\ e3.cmds[l][j1].k = "prepare" => e3.cmds[l][j2].k # "prepare")
                          /\ (e3.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e3.eng[l].next = 2 /\ e3.eng[l].numbered = 2)
        OBVIOUS
      <3>1. l \in Launches
        BY <1>3 DEF GN
      <3>2. /\ e0.eng[l].gen = 1
            /\ e0.eng[l].numbered \in {1, 2}
            /\ (e0.eng[l].numbered = 1 => e0.eng[l].gst = "steady" /\ e0.eng[l].next = 0)
            /\ (e0.eng[l].numbered = 2 => \A j \in 1..Len(e0.cmds[l]) : e0.cmds[l][j].k # "prepare")
            /\ (\A j1, j2 \in 1..Len(e0.cmds[l]) : j1 # j2 /\ e0.cmds[l][j1].k = "prepare" => e0.cmds[l][j2].k # "prepare")
            /\ (e0.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e0.eng[l].next = 2 /\ e0.eng[l].numbered = 2)
        BY DEF GenActiveInv
      <3> QED
        BY ONLY <1>4, <1>5, <3>1, <3>2
    <2> QED
      BY ONLY <2>1, <2>2
  <1>7. GenActiveInv(p, w3, e3)
    <2>1. \A i \in DOMAIN p.nodes :
            /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN u.nodes[i]
            /\ u.nodes[i].launch = p.nodes[i].launch
            /\ u.nodes[i].host = p.nodes[i].host
            /\ u.nodes[i].epoch = p.nodes[i].epoch
      BY DEF GenActiveInv
    <2>2. /\ w3.d.u.phase \in Phases
          /\ w3.d.u.phase # "preparing"
          /\ w3.d.u.phase \notin {"switching", "trial"}
          /\ w3.d.u.phase # "rolled_back"
          /\ w3.d.u.phase = "committed"
      BY ONLY <1>3, <1>4 DEF Phases
    <2>3. \A l \in Launches : \A j \in 1..Len(e3.cmds[l]) : e3.cmds[l][j].k = "commit" => w3.d.u.phase = "committed"
      BY ONLY <2>2
    <2> QED
      BY ONLY <1>0, <1>3, <1>4, <1>6, <2>1, <2>2, <2>3, IsaM("auto") DEF GenActiveInv, GN
  <1> QED
    BY ONLY <1>3, <1>4, <1>5, <1>7 DEF e3, e0

LEMMA GenSwitchProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "generation",
         NEW w, GenActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "preparing", w.d.u.acked = DOMAIN w.d.u.nodes
  PROVE  LET w1 == Switch(w)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ GenActiveInv(p, w1, e1)
            /\ w1.d.u.phase = "switching"
            /\ e1.eng = e0.eng
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
             w0 == Enter(w, "switching")
             w1 == SetU(w0, "switchBegan", TRUE)
             w2 == SwitchEach(w1, u.nodes)
             e2 == Deliver(env0, w2.out)
  <1> HIDE DEF w0, w1, w2, e2
  <1>0. WorldShape(w) /\ EnvInv(e0) /\ w.d.active = TRUE /\ w.d.ended = << >>
        /\ w.d.trial \in BOOLEAN /\ u.back \in BOOLEAN
        /\ u.form = "generation" /\ u.relaunchDue = {}
    BY DEF GenActiveInv
  <1>1. IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes)
        /\ DOMAIN u.nodes = DOMAIN p.nodes /\ DOMAIN p.nodes = 1..Len(p.nodes)
        /\ \A i \in 1..Len(u.nodes) :
              /\ u.nodes[i].launch \in Launches /\ u.nodes[i].launch = p.nodes[i].launch
              /\ u.nodes[i].gen = 2
              /\ e0.eng[p.nodes[i].launch].numbered = 2
              /\ (AliveEnv(e0, p.nodes[i].launch) => e0.eng[p.nodes[i].launch].gst = "prepared")
        /\ \A i, j \in 1..Len(u.nodes) : i # j => u.nodes[i].launch # u.nodes[j].launch
    <2>1. IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes)
          /\ DOMAIN u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
          /\ \A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches /\ u.nodes[i].launch = p.nodes[i].launch
          /\ \A i, j \in 1..Len(u.nodes) : i # j => u.nodes[i].launch # u.nodes[j].launch
      BY GenNodeLaunchProps
    <2>0. GenActiveInv(p, w, e0) /\ w.d.u.phase = "preparing" /\ w.d.u.acked = DOMAIN w.d.u.nodes
      BY DEF e0
    <2>2. \A i \in 1..Len(u.nodes) :
            /\ u.nodes[i].gen = 2
            /\ e0.eng[p.nodes[i].launch].numbered = 2
            /\ (AliveEnv(e0, p.nodes[i].launch) => e0.eng[p.nodes[i].launch].gst = "prepared")
      BY ONLY <2>0, <2>1 DEF GenActiveInv, u
    <2> QED
      BY ONLY <2>1, <2>2
  <1>2. \A l \in Launches : e0.cmds[l] = << >>
    <2> SUFFICES ASSUME NEW l \in Launches PROVE e0.cmds[l] = << >>
      OBVIOUS
    <2>0. l \in Launches /\ GenActiveInv(p, w, e0)
      BY DEF e0
    <2>1. CASE l \in GN
      <3>1. e0.eng[l].numbered = 2
        BY ONLY <1>1, <2>1 DEF GN
      <3> QED
        BY <2>1, <3>1 DEF GenActiveInv
    <2>2. CASE l \notin GN
      <3>1. l \in Launches \ {p.nodes[i].launch : i \in DOMAIN p.nodes}
        BY ONLY <2>0, <2>2 DEF GN
      <3>2. \A x \in Launches \ {p.nodes[i].launch : i \in DOMAIN p.nodes} : e0.cmds[x] = << >>
        BY ONLY <2>0, Zenon DEF GenActiveInv
      <3> QED
        BY ONLY <3>1, <3>2, Zenon
    <2> QED
      BY <2>1, <2>2
  <1>3. WorldShape(w1) /\ w1.out = w.out
        /\ w1.d.active = TRUE /\ w1.d.ended = << >> /\ w1.d.trial = w.d.trial
        /\ w1.d.u.form = "generation" /\ w1.d.u.relaunchDue = {} /\ w1.d.u.back = u.back
        /\ w1.d.u.phase = "switching" /\ w1.d.u.acked = {} /\ w1.d.u.nodes = u.nodes
    <2>1. WorldShape(w0) /\ w0.out = w.out /\ w0.d.active = TRUE /\ w0.d.ended = << >>
          /\ w0.d.trial = w.d.trial /\ w0.d.u.phase = "switching" /\ w0.d.u.acked = {}
          /\ w0.d.u.form = "generation" /\ w0.d.u.relaunchDue = {} /\ w0.d.u.back = u.back /\ w0.d.u.nodes = u.nodes
      BY ONLY <1>0, GenEnter DEF w0, u
    <2> QED
      BY ONLY <2>1, GenSetU DEF w1
  <1>4. /\ WorldShape(w2) /\ w2.d = w1.d /\ EnvInv(e2) /\ e2.eng = e0.eng
        /\ (\A l \in Launches \ GN : e2.cmds[l] = << >>)
        /\ (\A l \in GN : Len(e2.cmds[l]) = 1 /\ e2.cmds[l][1].k = "switch" /\ e2.cmds[l][1].g = 2)
    <2>0. /\ WorldShape(w1) /\ EnvInv(Deliver(env0, w1.out)) /\ IsSeq(u.nodes)
          /\ (\A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches /\ u.nodes[i].gen = 2)
          /\ (\A i, j \in 1..Len(u.nodes) : i # j => u.nodes[i].launch # u.nodes[j].launch)
          /\ (\A l \in Launches : Deliver(env0, w1.out).cmds[l] = << >>)
      BY ONLY <1>0, <1>1, <1>2, <1>3 DEF e0
    <2>1. {u.nodes[i].launch : i \in 1..Len(u.nodes)} = GN
      BY ONLY <1>1 DEF GN
    <2>2a. LET e0_s == Deliver(env0, w1.out)
               e1_s == Deliver(env0, w2.out)
               NS_s == {u.nodes[i].launch : i \in 1..Len(u.nodes)}
           IN /\ WorldShape(w2) /\ w2.d = w1.d /\ w2.refuse = w1.refuse
              /\ EnvInv(e1_s) /\ EnvGstEq(e0_s, e1_s)
              /\ e1_s.eng = e0_s.eng /\ e1_s.pages = e0_s.pages /\ e1_s.req = e0_s.req
              /\ e1_s.served = e0_s.served /\ e1_s.exits = e0_s.exits
              /\ \A l \in Launches \ NS_s : e1_s.cmds[l] = << >>
              /\ \A l \in NS_s : Len(e1_s.cmds[l]) = 1 /\ e1_s.cmds[l][1].k = "switch" /\ e1_s.cmds[l][1].g = 2
      BY ONLY <2>0, SwitchEachProp DEF w2
    <2> QED
      BY ONLY <1>3, <2>1, <2>2a DEF e2, e0
  <1>5. Switch(w) = w2
    BY <1>0 DEF Switch, U, w0, w1, w2
  <1>6. \A l \in GN : e2.cmds[l] # << >>
    <2> SUFFICES ASSUME NEW l \in GN PROVE e2.cmds[l] # << >>
      OBVIOUS
    <2>1. l \in Launches
      BY <1>1 DEF GN
    <2>2. IsSeq(e2.cmds[l])
      BY ONLY <1>4, <2>1 DEF EnvInv, EnvType
    <2> QED
      BY <1>4, <2>1, <2>2, IsSeqEmptyEquiv
  <1>7. /\ (\A l \in Launches \ GN : Len(e2.cmds[l]) = 0)
        /\ (\A l \in GN :
              /\ e2.eng[l].gen = 1
              /\ e2.eng[l].numbered = 2
              /\ e2.eng[l].numbered \in {1, 2}
              /\ (e2.eng[l].numbered = 1 => e2.eng[l].gst = "steady" /\ e2.eng[l].next = 0)
              /\ (e2.eng[l].numbered = 2 => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "prepare")
              /\ (\A j1, j2 \in 1..Len(e2.cmds[l]) : j1 # j2 /\ e2.cmds[l][j1].k = "prepare" => e2.cmds[l][j2].k # "prepare")
              /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
              /\ (AliveEnv(e2, l) => e2.eng[l].gst = "prepared")
              /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst = "prepared") =>
                    /\ e2.cmds[l] # << >> /\ e2.cmds[l][1].k = "switch" /\ e2.cmds[l][1].g = 2
                    /\ \A j \in 2..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
              /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst # "prepared") =>
                    /\ e2.eng[l].gst \in {"switching", "trial", "steady"}
                    /\ \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
              /\ (~AliveEnv(e2, l) => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k \in {"switch", "rollback"}))
        /\ (\A l \in Launches : \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "commit" => w2.d.u.phase = "committed")
    <2>1. \A l \in Launches \ GN : Len(e2.cmds[l]) = 0
      BY ONLY <1>4, IsSeqEmpty
    <2>2. \A l \in GN :
            /\ e2.eng[l].gen = 1
            /\ e2.eng[l].numbered = 2
            /\ e2.eng[l].numbered \in {1, 2}
            /\ (e2.eng[l].numbered = 1 => e2.eng[l].gst = "steady" /\ e2.eng[l].next = 0)
            /\ (e2.eng[l].numbered = 2 => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "prepare")
            /\ (\A j1, j2 \in 1..Len(e2.cmds[l]) : j1 # j2 /\ e2.cmds[l][j1].k = "prepare" => e2.cmds[l][j2].k # "prepare")
            /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
            /\ (AliveEnv(e2, l) => e2.eng[l].gst = "prepared")
            /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst = "prepared") =>
                  /\ e2.cmds[l] # << >> /\ e2.cmds[l][1].k = "switch" /\ e2.cmds[l][1].g = 2
                  /\ \A j \in 2..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
            /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst # "prepared") =>
                  /\ e2.eng[l].gst \in {"switching", "trial", "steady"}
                  /\ \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
            /\ (~AliveEnv(e2, l) => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k \in {"switch", "rollback"})
      <3> SUFFICES ASSUME NEW l \in GN
                   PROVE  /\ e2.eng[l].gen = 1
                          /\ e2.eng[l].numbered = 2
                          /\ e2.eng[l].numbered \in {1, 2}
                          /\ (e2.eng[l].numbered = 1 => e2.eng[l].gst = "steady" /\ e2.eng[l].next = 0)
                          /\ (e2.eng[l].numbered = 2 => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "prepare")
                          /\ (\A j1, j2 \in 1..Len(e2.cmds[l]) : j1 # j2 /\ e2.cmds[l][j1].k = "prepare" => e2.cmds[l][j2].k # "prepare")
                          /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
                          /\ (AliveEnv(e2, l) => e2.eng[l].gst = "prepared")
                          /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst = "prepared") =>
                                /\ e2.cmds[l] # << >> /\ e2.cmds[l][1].k = "switch" /\ e2.cmds[l][1].g = 2
                                /\ \A j \in 2..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
                          /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst # "prepared") =>
                                /\ e2.eng[l].gst \in {"switching", "trial", "steady"}
                                /\ \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
                          /\ (~AliveEnv(e2, l) => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k \in {"switch", "rollback"})
        OBVIOUS
      <3>1. e2.eng[l].gen = 1
            /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
        <4>1. e0.eng[l].gen = 1
              /\ (e0.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e0.eng[l].next = 2 /\ e0.eng[l].numbered = 2)
          BY DEF GenActiveInv
        <4> QED
          BY ONLY <1>4, <4>1
      <3>2. e2.eng[l].numbered = 2 /\ (AliveEnv(e2, l) => e2.eng[l].gst = "prepared")
        BY <1>1, <1>4 DEF GN, AliveEnv
      <3> QED
        BY <1>4, <1>6, <3>1, <3>2
    <2>3. \A l \in Launches : \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "commit" => w2.d.u.phase = "committed"
      BY ONLY <1>4, <2>1
    <2> QED
      BY ONLY <2>1, <2>2, <2>3
  <1>8. GenActiveInv(p, w2, e2)
    <2>1. \A i \in DOMAIN p.nodes :
            /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN u.nodes[i]
            /\ u.nodes[i].launch = p.nodes[i].launch
            /\ u.nodes[i].host = p.nodes[i].host
            /\ u.nodes[i].epoch = p.nodes[i].epoch
      BY DEF GenActiveInv
    <2>0. /\ w2.d.active = TRUE /\ w2.d.ended = << >> /\ w2.d.trial \in BOOLEAN
          /\ w2.d.u.form = "generation" /\ w2.d.u.relaunchDue = {} /\ w2.d.u.back \in BOOLEAN
          /\ IsSeq(w2.d.u.nodes) /\ Len(w2.d.u.nodes) = Len(p.nodes)
          /\ (\A i \in DOMAIN p.nodes :
                /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN w2.d.u.nodes[i]
                /\ w2.d.u.nodes[i].launch = p.nodes[i].launch
                /\ w2.d.u.nodes[i].host = p.nodes[i].host
                /\ w2.d.u.nodes[i].epoch = p.nodes[i].epoch
                /\ w2.d.u.nodes[i].gen = 2)
      BY ONLY <1>0, <1>1, <1>3, <1>4, <2>1
    <2>2. /\ w2.d.u.phase \in Phases
          /\ w2.d.u.phase # "preparing"
          /\ w2.d.u.phase \in {"switching", "trial"}
          /\ w2.d.u.phase # "rolled_back"
          /\ (w2.d.u.back => \A i \in w2.d.u.acked : i \in DOMAIN p.nodes => GenDoneEnv(e2, p.nodes[i].launch))
      BY ONLY <1>3, <1>4 DEF Phases
    <2>3. \A l \in GN :
            /\ e2.eng[l].gen = 1
            /\ e2.eng[l].numbered \in {1, 2}
            /\ (e2.eng[l].numbered = 1 => e2.eng[l].gst = "steady" /\ e2.eng[l].next = 0)
            /\ (e2.eng[l].numbered = 2 => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "prepare")
            /\ (\A j1, j2 \in 1..Len(e2.cmds[l]) : j1 # j2 /\ e2.cmds[l][j1].k = "prepare" => e2.cmds[l][j2].k # "prepare")
            /\ (e2.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => e2.eng[l].next = 2 /\ e2.eng[l].numbered = 2)
      BY ONLY <1>7
    <2>4. \A l \in GN :
            /\ e2.eng[l].numbered = 2
            /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst = "prepared") =>
                  /\ e2.cmds[l] # << >> /\ e2.cmds[l][1].k = "switch" /\ e2.cmds[l][1].g = 2
                  /\ \A j \in 2..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
            /\ ((AliveEnv(e2, l) /\ e2.eng[l].gst # "prepared") =>
                  /\ e2.eng[l].gst \in {"switching", "trial", "steady"}
                  /\ \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k = "rollback")
            /\ (~AliveEnv(e2, l) => \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k \in {"switch", "rollback"})
      BY ONLY <1>7
    <2> QED
      BY ONLY <1>4, <1>7, <2>0, <2>2, <2>3, <2>4, Zenon DEF GenActiveInv, GN
  <1> QED
    BY ONLY <1>3, <1>4, <1>5, <1>8 DEF e2, e0

LEMMA GenProgressSwitchProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "generation",
         NEW w, GenActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "switching", ~w.d.u.back
  PROVE  LET w1 == ProgressSwitch(w)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ GenActiveInv(p, w1, e1)
            /\ w1.d.u.phase \in {"switching", "trial", "committed", "rolled_back"}
            /\ e1.eng = e0.eng
            /\ (w1.d.u.phase \in {"switching", "trial"} => OnlyRollbackAdded(e0, e1))
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
  <1>1. CASE u.acked # DOMAIN u.nodes
    <2>1. ProgressSwitch(w) = w
      BY
    <1>1 DEF ProgressSwitch, U, GenActiveInv
    <2> QED
      BY
    <2>1, OnlyRollbackRefl DEF GenActiveInv
  <1>2. CASE u.acked = DOMAIN u.nodes
    <2> DEFINE w2 == OnRecords(w, PreviousRecords(w), "switched")
               w2t == SetU(w2, "trialBegan", TRUE)
               w3 == Enter(w2t, "trial")
    <2> HIDE DEF w2, w2t, w3
    <2>1. IsSeq(PreviousRecords(w))
      <3> DEFINE recorded == PreviousEpochs(u) \cap DOMAIN w.d.recs
      <3>1. DOMAIN u.nodes = DOMAIN p.nodes /\ DOMAIN p.nodes = 1..Len(p.nodes)
        BY IsSeqLen DEF GenActiveInv, PlanOk
      <3>2. IsFiniteSet(PreviousEpochs(u))
        <4> DEFINE F(x) == x.epoch
        <4>1. IsSeq(u.nodes) /\ DOMAIN u.nodes = 1..Len(u.nodes)
          BY IsSeqLen DEF GenActiveInv
        <4>2. PreviousEpochs(u) = {F(u.nodes[i]) : i \in 1..Len(u.nodes)}
          BY
        <4>1 DEF PreviousEpochs, F
        <4>3. IsFiniteSet({F(u.nodes[i]) : i \in 1..Len(u.nodes)})
          <5> HIDE DEF F
          <5> QED
            BY ONLY
          <4>1, FiniteRange, IsaM("blast")
        <4> QED
          BY
        <4>2, <4>3
      <3>3. IsFiniteSet(recorded) /\ recorded \subseteq Nat
        <4>1. recorded \subseteq PreviousEpochs(u)
          BY DEF recorded
        <4>2. \A i \in DOMAIN p.nodes : u.nodes[i].epoch \in Nat
          <5> SUFFICES ASSUME NEW i \in DOMAIN p.nodes PROVE u.nodes[i].epoch \in Nat
            OBVIOUS
          <5>1. p.nodes[i].launch \in Launches /\ p.nodes[i].epoch = Info[p.nodes[i].launch].epoch
            BY DEF PlanOk
          <5>2. u.nodes[i].epoch = p.nodes[i].epoch
            BY DEF GenActiveInv
          <5>3. Info[p.nodes[i].launch].epoch \in Nat
            BY
          <5>1, Assumptions DEF Sizes
          <5> QED
            BY
          <5>1, <5>2, <5>3
        <4>3. PreviousEpochs(u) \subseteq Nat
          BY
        <3>1, <4>2 DEF PreviousEpochs
        <4> QED
          BY
        <3>2, <4>1, <4>3, FS_Subset
      <3>4. CASE recorded = {}
        <4>1. <<u.se>> = Append(<< >>, u.se)
          BY Isa
        <4> QED
          BY
        <3>4, <4>1, IsSeqEmpty, IsSeqAppend DEF PreviousRecords, U
      <3>5. CASE recorded # {}
        BY
      <3>3, <3>5, SortedProp DEF PreviousRecords, U
      <3> QED
        BY
      <3>4, <3>5
    <2>2. WorldShape(w2) /\ w2.out = w.out
          /\ w2.d.active = TRUE /\ w2.d.u = u /\ w2.d.ended = << >>
          /\ w2.d.trial = w.d.trial
      BY <2>1, OnRecordsProp DEF GenActiveInv, w2
    <2>3. GenActiveInv(p, w3, e0) /\ w3.out = w.out /\ w3.d.u.phase = "trial"
          /\ ~w3.d.u.back /\ w3.d.u.rollbackAsked = u.rollbackAsked /\ w3.d.u.commitAsked = u.commitAsked
      <3>1. WorldShape(w2t) /\ w2t.out = w.out /\ w2t.d.active = TRUE /\ w2t.d.ended = << >>
            /\ w2t.d.trial = w.d.trial
            /\ w2t.d.u.form = u.form /\ w2t.d.u.relaunchDue = u.relaunchDue
            /\ w2t.d.u.back = u.back /\ w2t.d.u.nodes = u.nodes
            /\ w2t.d.u.rollbackAsked = u.rollbackAsked /\ w2t.d.u.commitAsked = u.commitAsked
        BY ONLY <2>2, GenSetU DEF w2t
      <3>2. WorldShape(w3) /\ w3.out = w.out /\ w3.d.active = TRUE /\ w3.d.ended = << >>
            /\ w3.d.trial = w.d.trial /\ w3.d.u.phase = "trial"
            /\ w3.d.u.form = u.form /\ w3.d.u.relaunchDue = u.relaunchDue
            /\ w3.d.u.back = u.back /\ w3.d.u.nodes = u.nodes
            /\ w3.d.u.rollbackAsked = u.rollbackAsked /\ w3.d.u.commitAsked = u.commitAsked
        BY ONLY <3>1, GenEnter DEF w3
      <3>0. GenActiveInv(p, w, e0) /\ w.d.u.phase = "switching" /\ ~w.d.u.back
        BY DEF e0
      <3>3. /\ w3.d.u.phase \in Phases
            /\ w3.d.u.phase # "preparing"
            /\ w3.d.u.phase \in {"switching", "trial"}
            /\ w3.d.u.phase # "rolled_back"
            /\ w3.d.u.phase # "committed"
            /\ w.d.u.phase \in {"switching", "trial"}
            /\ w.d.u.phase # "committed"
        BY ONLY <3>0, <3>2 DEF Phases
      <3>4. GenActiveInv(p, w3, e0)
        BY ONLY <3>0, <3>2, <3>3, IsaM("auto") DEF GenActiveInv, u
      <3> QED
        BY ONLY <3>0, <3>2, <3>4 DEF u
    <2>4. CASE u.rollbackAsked
      <3> DEFINE w3r == SetU(w3, "rollbackAsked", FALSE)
      <3> HIDE DEF w3r
      <3>1. ProgressSwitch(w) = RollBack(w3r, 0)
        BY <1>2, <2>3, <2>4 DEF ProgressSwitch, U, GenActiveInv, w2, w2t, w3, w3r
      <3>2. GenActiveInv(p, w3r, Deliver(env0, w3r.out)) /\ w3r.out = w.out /\ w3r.d.u.phase = "trial"
        <4>1. GenActiveInv(p, w3r, e0) /\ w3r.out = w3.out /\ w3r.d.u.phase = w3.d.u.phase
          BY ONLY <2>3, GenActiveSetU DEF w3r
        <4> QED
          BY ONLY <2>3, <4>1 DEF e0
      <3>3. 0 \notin 1..Len(p.nodes)
        BY IsSeqLen DEF PlanOk
      <3>4. /\ GenActiveInv(p, RollBack(w3r, 0), Deliver(env0, RollBack(w3r, 0).out))
            /\ RollBack(w3r, 0).d.u.phase \in {"switching", "rolled_back"}
            /\ OnlyRollbackAdded(Deliver(env0, w3r.out), Deliver(env0, RollBack(w3r, 0).out))
        BY <3>2, <3>3, GenRollBackProp
      <3>5. Deliver(env0, RollBack(w3r, 0).out).eng = Deliver(env0, w.out).eng
        BY ONLY <3>2, <3>4 DEF OnlyRollbackAdded
      <3> QED
        BY ONLY <3>1, <3>2, <3>4, <3>5
    <2>5. CASE ~u.rollbackAsked /\ u.commitAsked
      <3> DEFINE w3c == SetU(w3, "commitAsked", FALSE)
      <3> HIDE DEF w3c
      <3>1. ProgressSwitch(w) = Committed(w3c)
        BY <1>2, <2>3, <2>5 DEF ProgressSwitch, U, GenActiveInv, w2, w2t, w3, w3c
      <3>2. GenActiveInv(p, w3c, Deliver(env0, w3c.out)) /\ w3c.out = w.out /\ w3c.d.u.phase = "trial"
        <4>1. GenActiveInv(p, w3c, e0) /\ w3c.out = w3.out /\ w3c.d.u.phase = w3.d.u.phase
          BY ONLY <2>3, GenActiveSetU DEF w3c
        <4> QED
          BY ONLY <2>3, <4>1 DEF e0
      <3>3. /\ GenActiveInv(p, Committed(w3c), Deliver(env0, Committed(w3c).out))
            /\ Committed(w3c).d.u.phase = "committed"
            /\ Deliver(env0, Committed(w3c).out).eng = Deliver(env0, w3c.out).eng
        BY <3>2, GenCommittedProp
      <3> QED
        BY ONLY <3>1, <3>2, <3>3 DEF e0
    <2>6. CASE ~u.rollbackAsked /\ ~u.commitAsked
      <3>1. ProgressSwitch(w) = w3
        BY <1>2, <2>3, <2>6 DEF ProgressSwitch, U, GenActiveInv, w2, w2t, w3
      <3>2. EnvInv(e0)
        BY DEF GenActiveInv
      <3>3. OnlyRollbackAdded(e0, e0)
        BY ONLY <3>2, OnlyRollbackRefl
      <3> QED
        BY ONLY <2>3, <3>1, <3>3 DEF e0
    <2> QED
      BY
    <2>4, <2>5, <2>6
  <1> QED
    BY
  <1>1, <1>2

LEMMA GenProgressProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "generation",
         NEW w, GenActiveInv(p, w, Deliver(env0, w.out)),
         ~Ended(w.d.u.phase)
  PROVE  LET w1 == Progress(w)
             e0 == Deliver(env0, w.out)
             e1 == Deliver(env0, w1.out)
         IN /\ GenActiveInv(p, w1, e1)
            /\ e1.eng = e0.eng
            /\ (w.d.u.phase = "preparing" => w1.d.u.phase \in {"preparing", "switching"})
            /\ (w.d.u.phase \in {"switching", "trial"} => w1.d.u.phase # "preparing")
            /\ (w.d.u.phase \in {"switching", "trial"} /\ w1.d.u.phase \in {"switching", "trial"}
                => OnlyRollbackAdded(e0, e1))
  <1>1. CASE w.d.u.phase = "preparing" /\ w.d.u.acked = DOMAIN w.d.u.nodes
    <2>1. Progress(w) = Switch(w)
      BY
    <1>1 DEF Progress, Prepared, U, GenActiveInv
    <2> QED
      BY
    <1>1, <2>1, GenSwitchProp
  <1>2. CASE w.d.u.phase = "preparing" /\ w.d.u.acked # DOMAIN w.d.u.nodes
    <2>1. Progress(w) = w
      BY
    <1>2 DEF Progress, Prepared, U, GenActiveInv
    <2> QED
      BY
    <1>2, <2>1 DEF GenActiveInv
  <1>3. CASE w.d.u.phase = "switching" /\ ~w.d.u.back
    <2>1. Progress(w) = ProgressSwitch(w)
      BY
    <1>3 DEF Progress, U
    <2> QED
      BY
    <1>3, <2>1, GenProgressSwitchProp
  <1>4. CASE w.d.u.phase = "switching" /\ w.d.u.back
    <2>1. Progress(w) = ProgressRollback(w)
      BY
    <1>4 DEF Progress, U
    <2> QED
      BY
    <1>4, <2>1, GenProgressRollbackProp DEF OnlyRollbackAdded
  <1>5. CASE w.d.u.phase = "trial"
    <2>1. Progress(w) = w
      BY
    <1>5 DEF Progress, U
    <2> QED
      BY
    <1>5, <2>1, OnlyRollbackRefl DEF GenActiveInv
  <1> QED
    BY
  <1>1, <1>2, <1>3, <1>4, <1>5 DEF GenActiveInv, Phases, Ended
=============================================================================
