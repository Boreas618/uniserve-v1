---------------------- MODULE ConvergenceDaemonEpoch2 -----------------------
(***************************************************************************)
(* Part 2 of epoch-mode daemon proofs: updater subroutine preservation     *)
(* lemmas (`EpochAbandonProp`, `EpochProgressRollbackProp`,                *)
(* `EpochRollBackProp`, `EpochCommittedProp`, `EpochSwitchProp`,           *)
(* `EpochProgressSwitchProp`, `EpochProgressProp`).                        *)
(***************************************************************************)
EXTENDS ConvergenceDaemonEpoch1

USE Assumptions DEF Design

LEMMA EpochSetU ==
  ASSUME NEW w, WorldShape(w), NEW f \in UpdateFields, NEW val,
         NEW w1, w1 = SetU(w, f, val)
  PROVE  /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
         /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
         /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
         /\ w1.d.u[f] = val
         /\ (f # "form" => w1.d.u.form = w.d.u.form)
         /\ (f # "phase" => w1.d.u.phase = w.d.u.phase)
         /\ (f # "back" => w1.d.u.back = w.d.u.back)
         /\ (f # "te" => w1.d.u.te = w.d.u.te)
         /\ (f # "retire" => w1.d.u.retire = w.d.u.retire)
         /\ (f # "nodes" => w1.d.u.nodes = w.d.u.nodes)
         /\ (f # "targets" => w1.d.u.targets = w.d.u.targets)
         /\ (f # "bystanders" => w1.d.u.bystanders = w.d.u.bystanders)
         /\ (f # "launches" => w1.d.u.launches = w.d.u.launches)
         /\ (f # "relaunchDue" => w1.d.u.relaunchDue = w.d.u.relaunchDue)
         /\ (f # "n" => w1.d.u.n = w.d.u.n)
         /\ (f # "claimed" => w1.d.u.claimed = w.d.u.claimed)
         /\ (f # "tleft" => w1.d.u.tleft = w.d.u.tleft)
         /\ (f # "tdraining" => w1.d.u.tdraining = w.d.u.tdraining)
         /\ (f # "draining" => w1.d.u.draining = w.d.u.draining)
         /\ (f # "drained" => w1.d.u.drained = w.d.u.drained)
         /\ (f # "tserving" => w1.d.u.tserving = w.d.u.tserving)
         /\ (f # "keeps" => w1.d.u.keeps = w.d.u.keeps)
         /\ (f # "commitAsked" => w1.d.u.commitAsked = w.d.u.commitAsked)
         /\ (f # "rollbackAsked" => w1.d.u.rollbackAsked = w.d.u.rollbackAsked)
         /\ (f # "prevStopped" => w1.d.u.prevStopped = w.d.u.prevStopped)
         /\ (f # "prevExited" => w1.d.u.prevExited = w.d.u.prevExited)
         /\ (f # "weightsKept" => w1.d.u.weightsKept = w.d.u.weightsKept)
         /\ (f # "recompute" => w1.d.u.recompute = w.d.u.recompute)
         /\ (f # "acked" => w1.d.u.acked = w.d.u.acked)
  <1>1. /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
        /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
        /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
        /\ w1.d.u[f] = val
        /\ \A g \in UpdateFields : g # f => w1.d.u[g] = w.d.u[g]
    BY SetUProp
  <1>2a. /\ (f # "form" => w1.d.u.form = w.d.u.form)
         /\ (f # "phase" => w1.d.u.phase = w.d.u.phase)
         /\ (f # "back" => w1.d.u.back = w.d.u.back)
         /\ (f # "te" => w1.d.u.te = w.d.u.te)
         /\ (f # "retire" => w1.d.u.retire = w.d.u.retire)
         /\ (f # "nodes" => w1.d.u.nodes = w.d.u.nodes)
         /\ (f # "targets" => w1.d.u.targets = w.d.u.targets)
         /\ (f # "bystanders" => w1.d.u.bystanders = w.d.u.bystanders)
         /\ (f # "launches" => w1.d.u.launches = w.d.u.launches)
         /\ (f # "relaunchDue" => w1.d.u.relaunchDue = w.d.u.relaunchDue)
         /\ (f # "n" => w1.d.u.n = w.d.u.n)
    BY ONLY <1>1, UpdateFieldsMem, Zenon
  <1>2b. /\ (f # "claimed" => w1.d.u.claimed = w.d.u.claimed)
         /\ (f # "tleft" => w1.d.u.tleft = w.d.u.tleft)
         /\ (f # "tdraining" => w1.d.u.tdraining = w.d.u.tdraining)
         /\ (f # "draining" => w1.d.u.draining = w.d.u.draining)
         /\ (f # "drained" => w1.d.u.drained = w.d.u.drained)
         /\ (f # "tserving" => w1.d.u.tserving = w.d.u.tserving)
         /\ (f # "keeps" => w1.d.u.keeps = w.d.u.keeps)
         /\ (f # "commitAsked" => w1.d.u.commitAsked = w.d.u.commitAsked)
         /\ (f # "rollbackAsked" => w1.d.u.rollbackAsked = w.d.u.rollbackAsked)
         /\ (f # "prevStopped" => w1.d.u.prevStopped = w.d.u.prevStopped)
         /\ (f # "prevExited" => w1.d.u.prevExited = w.d.u.prevExited)
         /\ (f # "weightsKept" => w1.d.u.weightsKept = w.d.u.weightsKept)
         /\ (f # "recompute" => w1.d.u.recompute = w.d.u.recompute)
         /\ (f # "acked" => w1.d.u.acked = w.d.u.acked)
    BY ONLY <1>1, UpdateFieldsMem, Zenon
  <1> QED
    BY ONLY <1>1, <1>2a, <1>2b, Zenon

LEMMA EpochEnter ==
  ASSUME NEW w, WorldShape(w), NEW ph,
         NEW w1, w1 = Enter(w, ph)
  PROVE  /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
         /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
         /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
         /\ w1.d.u.phase = ph /\ w1.d.u.acked = {}
         /\ w1.d.u.form = w.d.u.form /\ w1.d.u.back = w.d.u.back /\ w1.d.u.te = w.d.u.te
         /\ w1.d.u.retire = w.d.u.retire /\ w1.d.u.nodes = w.d.u.nodes
         /\ w1.d.u.targets = w.d.u.targets /\ w1.d.u.bystanders = w.d.u.bystanders
         /\ w1.d.u.launches = w.d.u.launches /\ w1.d.u.relaunchDue = w.d.u.relaunchDue
         /\ w1.d.u.n = w.d.u.n /\ w1.d.u.claimed = w.d.u.claimed
         /\ w1.d.u.tleft = w.d.u.tleft /\ w1.d.u.tdraining = w.d.u.tdraining
         /\ w1.d.u.draining = w.d.u.draining /\ w1.d.u.drained = w.d.u.drained
         /\ w1.d.u.tserving = w.d.u.tserving /\ w1.d.u.keeps = w.d.u.keeps
         /\ w1.d.u.commitAsked = w.d.u.commitAsked /\ w1.d.u.rollbackAsked = w.d.u.rollbackAsked
         /\ w1.d.u.prevStopped = w.d.u.prevStopped /\ w1.d.u.prevExited = w.d.u.prevExited
         /\ w1.d.u.weightsKept = w.d.u.weightsKept /\ w1.d.u.recompute = w.d.u.recompute
  <1>1. /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
        /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
        /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
        /\ w1.d.u.phase = ph /\ w1.d.u.acked = {}
        /\ \A g \in UpdateFields : g \notin {"phase", "acked"} => w1.d.u[g] = w.d.u[g]
    BY EnterProp
  <1>2a. /\ w1.d.u.form = w.d.u.form /\ w1.d.u.back = w.d.u.back /\ w1.d.u.te = w.d.u.te
         /\ w1.d.u.retire = w.d.u.retire /\ w1.d.u.nodes = w.d.u.nodes
         /\ w1.d.u.targets = w.d.u.targets /\ w1.d.u.bystanders = w.d.u.bystanders
         /\ w1.d.u.launches = w.d.u.launches /\ w1.d.u.relaunchDue = w.d.u.relaunchDue
         /\ w1.d.u.n = w.d.u.n /\ w1.d.u.claimed = w.d.u.claimed
    BY ONLY <1>1, UpdateFieldsMem, Zenon
  <1>2b. /\ w1.d.u.tleft = w.d.u.tleft /\ w1.d.u.tdraining = w.d.u.tdraining
         /\ w1.d.u.draining = w.d.u.draining /\ w1.d.u.drained = w.d.u.drained
         /\ w1.d.u.tserving = w.d.u.tserving /\ w1.d.u.keeps = w.d.u.keeps
         /\ w1.d.u.commitAsked = w.d.u.commitAsked /\ w1.d.u.rollbackAsked = w.d.u.rollbackAsked
         /\ w1.d.u.prevStopped = w.d.u.prevStopped /\ w1.d.u.prevExited = w.d.u.prevExited
         /\ w1.d.u.weightsKept = w.d.u.weightsKept /\ w1.d.u.recompute = w.d.u.recompute
    BY ONLY <1>1, UpdateFieldsMem, Zenon
  <1> QED
    BY ONLY <1>1, <1>2a, <1>2b, Zenon

LEMMA EpochActiveSetU ==
  ASSUME NEW env0, NEW p, NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         NEW f \in UpdateFields,
         f # "form", f # "phase", f # "back", f # "te", f # "retire",
         f # "nodes", f # "targets", f # "bystanders", f # "launches", f # "relaunchDue",
         NEW val, NEW w1, w1 = SetU(w, f, val)
  PROVE  /\ EpochActiveInv(p, w1, Deliver(env0, w1.out))
         /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
         /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
         /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
         /\ w1.d.u[f] = val
         /\ w1.d.u.form = w.d.u.form /\ w1.d.u.phase = w.d.u.phase /\ w1.d.u.back = w.d.u.back
         /\ w1.d.u.te = w.d.u.te /\ w1.d.u.retire = w.d.u.retire /\ w1.d.u.nodes = w.d.u.nodes
         /\ w1.d.u.targets = w.d.u.targets /\ w1.d.u.bystanders = w.d.u.bystanders
         /\ w1.d.u.launches = w.d.u.launches /\ w1.d.u.relaunchDue = w.d.u.relaunchDue
         /\ (f # "claimed" => w1.d.u.claimed = w.d.u.claimed)
         /\ (f # "tleft" => w1.d.u.tleft = w.d.u.tleft)
         /\ (f # "tdraining" => w1.d.u.tdraining = w.d.u.tdraining)
         /\ (f # "draining" => w1.d.u.draining = w.d.u.draining)
         /\ (f # "drained" => w1.d.u.drained = w.d.u.drained)
         /\ (f # "tserving" => w1.d.u.tserving = w.d.u.tserving)
         /\ (f # "keeps" => w1.d.u.keeps = w.d.u.keeps)
         /\ (f # "commitAsked" => w1.d.u.commitAsked = w.d.u.commitAsked)
         /\ (f # "rollbackAsked" => w1.d.u.rollbackAsked = w.d.u.rollbackAsked)
         /\ (f # "prevStopped" => w1.d.u.prevStopped = w.d.u.prevStopped)
         /\ (f # "prevExited" => w1.d.u.prevExited = w.d.u.prevExited)
         /\ (f # "weightsKept" => w1.d.u.weightsKept = w.d.u.weightsKept)
         /\ (f # "recompute" => w1.d.u.recompute = w.d.u.recompute)
         /\ (f # "acked" => w1.d.u.acked = w.d.u.acked)
  <1>0. /\ f \in UpdateFields /\ w1 = SetU(w, f, val)
        /\ f # "form" /\ f # "phase" /\ f # "back" /\ f # "te" /\ f # "retire"
        /\ f # "nodes" /\ f # "targets" /\ f # "bystanders" /\ f # "launches" /\ f # "relaunchDue"
    OBVIOUS
  <1>1. WorldShape(w)
    BY DEF EpochActiveInv
  <1>2. /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
        /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
        /\ w1.d.retire = w.d.retire /\ w1.d.trial = w.d.trial /\ w1.d.recs = w.d.recs
        /\ w1.d.u[f] = val
        /\ w1.d.u.form = w.d.u.form /\ w1.d.u.phase = w.d.u.phase /\ w1.d.u.back = w.d.u.back
        /\ w1.d.u.te = w.d.u.te /\ w1.d.u.retire = w.d.u.retire /\ w1.d.u.nodes = w.d.u.nodes
        /\ w1.d.u.targets = w.d.u.targets /\ w1.d.u.bystanders = w.d.u.bystanders
        /\ w1.d.u.launches = w.d.u.launches /\ w1.d.u.relaunchDue = w.d.u.relaunchDue
        /\ (f # "claimed" => w1.d.u.claimed = w.d.u.claimed)
        /\ (f # "tleft" => w1.d.u.tleft = w.d.u.tleft)
        /\ (f # "tdraining" => w1.d.u.tdraining = w.d.u.tdraining)
        /\ (f # "draining" => w1.d.u.draining = w.d.u.draining)
        /\ (f # "drained" => w1.d.u.drained = w.d.u.drained)
        /\ (f # "tserving" => w1.d.u.tserving = w.d.u.tserving)
        /\ (f # "keeps" => w1.d.u.keeps = w.d.u.keeps)
        /\ (f # "commitAsked" => w1.d.u.commitAsked = w.d.u.commitAsked)
        /\ (f # "rollbackAsked" => w1.d.u.rollbackAsked = w.d.u.rollbackAsked)
        /\ (f # "prevStopped" => w1.d.u.prevStopped = w.d.u.prevStopped)
        /\ (f # "prevExited" => w1.d.u.prevExited = w.d.u.prevExited)
        /\ (f # "weightsKept" => w1.d.u.weightsKept = w.d.u.weightsKept)
        /\ (f # "recompute" => w1.d.u.recompute = w.d.u.recompute)
        /\ (f # "acked" => w1.d.u.acked = w.d.u.acked)
    BY ONLY <1>0, <1>1, EpochSetU
  <1>0b. EpochActiveInv(p, w, Deliver(env0, w.out))
    OBVIOUS
  <1>2c. /\ WorldShape(w1) /\ w1.out = w.out
         /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended /\ w1.d.trial = w.d.trial
         /\ w1.d.u.form = w.d.u.form /\ w1.d.u.phase = w.d.u.phase /\ w1.d.u.back = w.d.u.back
         /\ w1.d.u.te = w.d.u.te /\ w1.d.u.retire = w.d.u.retire /\ w1.d.u.nodes = w.d.u.nodes
         /\ w1.d.u.targets = w.d.u.targets /\ w1.d.u.bystanders = w.d.u.bystanders
         /\ w1.d.u.launches = w.d.u.launches /\ w1.d.u.relaunchDue = w.d.u.relaunchDue
    BY ONLY <1>2, Zenon
  <1>3. EpochActiveInv(p, w1, Deliver(env0, w1.out))
    BY ONLY <1>0b, <1>2c DEF EpochActiveInv
  <1> QED
    BY ONLY <1>2, <1>3, Zenon

LEMMA EpochActiveSameDEng ==
  ASSUME NEW p, NEW w1, NEW e1, NEW w2, NEW e2,
         EpochActiveInv(p, w1, e1),
         WorldShape(w2), w2.d = w1.d,
         EpochEnv(p, e2), e2.eng = e1.eng,
         w1.d.u.phase # "preparing"
  PROVE  EpochActiveInv(p, w2, e2)
  <1>1. w2.d.active = w1.d.active /\ w2.d.ended = w1.d.ended /\ w2.d.trial = w1.d.trial
        /\ w2.d.u = w1.d.u
    OBVIOUS
  <1>2. (~w2.d.u.back => \A l \in Launches : Info[l].kind = "relaunch" => e2.eng[l].life = "absent")
        /\ (w2.d.u.phase = "rolled_back" =>
              \A l \in Launches : Info[l].kind = "target" => e2.eng[l].life \in {"absent", "stopped", "exited"})
    BY DEF EpochActiveInv
  <1> QED
    BY <1>1, <1>2 DEF EpochActiveInv

LEMMA EpochActiveSameDStop ==
  ASSUME NEW p, NEW w1, NEW e1, NEW w2, NEW e2,
         EpochActiveInv(p, w1, e1),
         WorldShape(w2), w2.d = w1.d,
         EpochEnv(p, e2),
         w1.d.u.phase \notin {"preparing", "rolled_back"},
         \A l \in Launches : e1.eng[l].life = "absent" => e2.eng[l].life = "absent"
  PROVE  EpochActiveInv(p, w2, e2)
  BY DEF EpochActiveInv

LEMMA EpochActiveChange ==
  ASSUME NEW p, NEW w1, NEW e1, NEW w2, NEW e2,
         EpochActiveInv(p, w1, e1),
         WorldShape(w2), EpochEnv(p, e2),
         w2.d.active = TRUE, w2.d.ended = << >>, w2.d.trial \in BOOLEAN,
         w2.d.u.form = "epoch", w2.d.u.te = p.te,
         w2.d.u.bystanders = w1.d.u.bystanders, w2.d.u.launches = w1.d.u.launches,
         w2.d.u.nodes = w1.d.u.nodes, w2.d.u.targets = w1.d.u.targets,
         w2.d.u.relaunchDue \subseteq DOMAIN p.nodes,
         w2.d.u.phase \in Phases, w2.d.u.back \in BOOLEAN,
         ~Ended(w2.d.u.phase) => w2.d.u.retire = {},
         (~Ended(w2.d.u.phase) /\ w2.d.u.back) => w2.d.u.phase = "switching",
         w2.d.u.phase # "preparing",
         ~w2.d.u.back => (~w1.d.u.back /\ \A l \in Launches : Info[l].kind = "relaunch" => e2.eng[l].life = "absent"),
         w2.d.u.phase = "rolled_back" =>
            \A l \in Launches : Info[l].kind = "target" => e2.eng[l].life \in {"absent", "stopped", "exited"}
  PROVE  EpochActiveInv(p, w2, e2)
  BY DEF EpochActiveInv

LEMMA EpochAbandonProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "preparing"
  PROVE  LET w1 == Abandon(w)
             e1 == Deliver(env0, w1.out)
         IN EpochActiveInv(p, w1, e1) /\ w1.d.u.phase = "abandoned"
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             w0 == SetU(w, "failed", TRUE)
             wr == SetRec(w0, u.te, "status", "released")
             w1 == StopAll(wr, u.targets)
             w2 == Enter(w1, "abandoned")
             e1 == Deliver(env0, w1.out)
             hosts == {u.targets[j].host : j \in DOMAIN u.targets}
  <1> HIDE DEF w0, wr, w1, w2, e1, hosts
  <1>eq1. w0 = SetU(w, "failed", TRUE) BY ONLY DEF w0
  <1>eq2. wr = SetRec(w0, u.te, "status", "released") BY ONLY DEF wr
  <1>eq3. w1 = StopAll(wr, u.targets) BY ONLY DEF w1
  <1>eq4. w2 = Enter(w1, "abandoned") BY ONLY DEF w2
  <1>eq5. e1 = Deliver(env0, w1.out) BY ONLY DEF e1
  <1>eq6. hosts = {u.targets[j].host : j \in DOMAIN u.targets} BY ONLY DEF hosts
  <1>0. ~u.back /\ WorldShape(w) /\ w.d.active = TRUE /\ w.d.ended = << >> /\ u.form = "epoch"
    BY DEF EpochActiveInv, Ended
  <1>1. WorldShape(wr) /\ wr.out = w.out
        /\ wr.d.active = TRUE /\ wr.d.ended = << >> /\ wr.d.trial = w.d.trial
        /\ wr.d.u = w0.d.u /\ wr.d.u.failed = TRUE
        /\ wr.d.u.form = u.form /\ wr.d.u.phase = u.phase /\ wr.d.u.back = u.back
        /\ wr.d.u.te = u.te /\ wr.d.u.retire = u.retire /\ wr.d.u.nodes = u.nodes
        /\ wr.d.u.targets = u.targets /\ wr.d.u.bystanders = u.bystanders
        /\ wr.d.u.launches = u.launches /\ wr.d.u.relaunchDue = u.relaunchDue
        /\ wr.d.u.claimed = u.claimed
    <2>1. WorldShape(w0) /\ w0.out = w.out /\ w0.d.active = TRUE /\ w0.d.ended = << >>
          /\ w0.d.trial = w.d.trial /\ w0.d.u.failed = TRUE
          /\ w0.d.u.form = u.form /\ w0.d.u.phase = u.phase /\ w0.d.u.back = u.back
          /\ w0.d.u.te = u.te /\ w0.d.u.retire = u.retire /\ w0.d.u.nodes = u.nodes
          /\ w0.d.u.targets = u.targets /\ w0.d.u.bystanders = u.bystanders
          /\ w0.d.u.launches = u.launches /\ w0.d.u.relaunchDue = u.relaunchDue
          /\ w0.d.u.claimed = u.claimed
      <3>0a. /\ "failed" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
             /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "retire" \in UpdateFields
             /\ "nodes" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
             /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
             /\ "claimed" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1. WorldShape(w0) /\ w0.out = w.out /\ w0.d.active = TRUE /\ w0.d.ended = << >>
            /\ w0.d.trial = w.d.trial /\ w0.d.u.failed = TRUE
            /\ w0.d.u.form = u.form /\ w0.d.u.phase = u.phase /\ w0.d.u.back = u.back
            /\ w0.d.u.te = u.te /\ w0.d.u.retire = u.retire /\ w0.d.u.nodes = u.nodes
        BY ONLY <1>0, <1>eq1, <3>0a, SetUProp DEF u
      <3>2. w0.d.u.targets = u.targets /\ w0.d.u.bystanders = u.bystanders
            /\ w0.d.u.launches = u.launches /\ w0.d.u.relaunchDue = u.relaunchDue
            /\ w0.d.u.claimed = u.claimed
        BY ONLY <1>0, <1>eq1, <3>0a, <3>0b, SetUProp DEF u
      <3> QED
        BY ONLY <3>1, <3>2
    <2> QED
      BY ONLY <2>1, <1>eq2, SetRecProp
  <1>2. /\ WorldShape(w1) /\ w1.d = wr.d /\ EnvInv(e1) /\ EnvGstEq(e0, e1)
        /\ e1.cmds = e0.cmds /\ e1.served = e0.served
        /\ (\A j \in 1..Len(u.targets) : e1.eng[u.targets[j].launch].life \in {"absent", "stopped", "exited"})
        /\ \A l \in Launches :
              /\ (e0.eng[l].life = "absent" => e1.eng[l].life = "absent")
              /\ (e0.eng[l].life \in {"absent", "stopped", "exited"} => e1.eng[l].life \in {"absent", "stopped", "exited"})
    <2>1. EnvInv(e0) /\ IsSeq(u.targets) /\ \A j \in 1..Len(u.targets) : u.targets[j].launch \in Launches
      BY EpochNodeLaunchProps DEF EpochActiveInv, EpochEnv
    <2> QED
      BY ONLY <1>1, <1>eq3, <1>eq5, <2>1, StopAllProp DEF e0
  <1>3. EpochActiveInv(p, w2, e1) /\ w2.out = w1.out /\ w2.d.u.phase = "abandoned"
        /\ w2.d.u.claimed = u.claimed /\ w2.d.u.te = u.te /\ w2.d.u.targets = u.targets /\ w2.d.u.nodes = u.nodes
        /\ \A l \in Launches : Info[l].kind = "target" => e1.eng[l].life \notin {"serving", "draining"}
    <2>1. \A l \in Launches : Info[l].kind = "target" => e1.eng[l].life \in {"absent", "stopped", "exited"}
      <3> SUFFICES ASSUME NEW l \in Launches, Info[l].kind = "target"
                   PROVE  e1.eng[l].life \in {"absent", "stopped", "exited"}
        OBVIOUS
      <3>1. PICK j \in DOMAIN p.launches : p.launches[j].launch = l
        BY DEF PlanOk
      <3>2a. DOMAIN p.launches = 1..Len(p.launches)
        BY IsSeqLen DEF PlanOk
      <3>2b. Len(u.targets) = Len(p.launches) /\ u.targets[j].launch = p.launches[j].launch
        BY <3>1 DEF EpochActiveInv
      <3>2. j \in 1..Len(u.targets) /\ u.targets[j].launch = l
        BY ONLY <3>1, <3>2a, <3>2b
      <3> QED
        BY ONLY <1>2, <3>2
    <2>2. EpochEnv(p, e1)
      <3>1. EpochEnv(p, e0)
        BY DEF EpochActiveInv
      <3> QED
        BY ONLY <1>2, <3>1 DEF EpochEnv, EnvGstEq, EpochNoGenCmds
    <2>3. WorldShape(w2) /\ w2.out = w1.out /\ w2.d.active = TRUE /\ w2.d.ended = << >>
          /\ w2.d.trial = w.d.trial /\ w2.d.u.phase = "abandoned"
          /\ w2.d.u.form = u.form /\ w2.d.u.back = u.back /\ w2.d.u.te = u.te
          /\ w2.d.u.retire = u.retire /\ w2.d.u.nodes = u.nodes /\ w2.d.u.targets = u.targets
          /\ w2.d.u.bystanders = u.bystanders /\ w2.d.u.launches = u.launches
          /\ w2.d.u.relaunchDue = u.relaunchDue /\ w2.d.u.claimed = u.claimed
      <3>0a. /\ "form" \in UpdateFields /\ "back" \in UpdateFields /\ "te" \in UpdateFields
             /\ "retire" \in UpdateFields /\ "nodes" \in UpdateFields /\ "targets" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>0b. /\ "bystanders" \in UpdateFields /\ "launches" \in UpdateFields
             /\ "relaunchDue" \in UpdateFields /\ "claimed" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1. WorldShape(w2) /\ w2.out = w1.out /\ w2.d.active = TRUE /\ w2.d.ended = << >>
            /\ w2.d.trial = w.d.trial /\ w2.d.u.phase = "abandoned"
            /\ w2.d.u.form = u.form /\ w2.d.u.back = u.back /\ w2.d.u.te = u.te
            /\ w2.d.u.retire = u.retire /\ w2.d.u.nodes = u.nodes /\ w2.d.u.targets = u.targets
        BY ONLY <1>1, <1>2, <1>eq4, <3>0a, EnterProp
      <3>2. w2.d.u.bystanders = u.bystanders /\ w2.d.u.launches = u.launches
            /\ w2.d.u.relaunchDue = u.relaunchDue /\ w2.d.u.claimed = u.claimed
        BY ONLY <1>1, <1>2, <1>eq4, <3>0b, EnterProp
      <3> QED
        BY ONLY <3>1, <3>2
    <2>4. EpochActiveInv(p, w2, e1)
      <3>0. "abandoned" \in Phases /\ Ended("abandoned")
        BY DEF Phases, Ended
      <3>1. EpochActiveInv(p, w, e0)
        OBVIOUS
      <3>2. /\ w.d.trial \in BOOLEAN /\ u.back \in BOOLEAN /\ u.te = p.te /\ u.relaunchDue \subseteq DOMAIN p.nodes
            /\ \A l \in Launches : Info[l].kind = "relaunch" => e0.eng[l].life = "absent"
        BY ONLY <1>0, <3>1 DEF EpochActiveInv, u
      <3>3. \A l \in Launches : Info[l].kind = "relaunch" => e1.eng[l].life = "absent"
        BY ONLY <1>2, <3>2
      <3> QED
        BY ONLY <1>0, <2>2, <2>3, <3>0, <3>1, <3>2, <3>3, EpochActiveChange DEF u
    <2> QED
      BY ONLY <2>1, <2>3, <2>4
  <1>4. CASE u.claimed
    <2> DEFINE r == RetireEverywhere(w2, {u.te})
               er == Deliver(env0, r.w.out)
    <2> HIDE DEF r, er
    <2>eq1. r = RetireEverywhere(w2, {u.te}) BY ONLY DEF r
    <2>eq2. er = Deliver(env0, r.w.out) BY ONLY DEF er
    <2>1. /\ WorldShape(r.w) /\ r.w.d = w2.d /\ r.err \in BOOLEAN
          /\ EnvInv(er) /\ EnvGstEq(e1, er) /\ er.cmds = e1.cmds /\ er.eng = e1.eng
      <3>1. \A ep \in PreviousEpochs(w2.d.u) : \A h \in Hosts(w2.d.u) : \A l \in Launches :
              Info[l].host = h
              /\ Info[l].epoch \in ({p.te} \cup (IF ScopesOn(NodesOf(w2.d.u, ep) \o BystandersOf(w2.d.u, ep), h) = {} THEN {ep} ELSE {}))
              => e1.eng[l].life \notin {"serving", "draining"}
        BY <1>3, EpochRetireClaimSafe
      <3>2a. /\ \A i \in 1..Len(w2.d.u.nodes) : w2.d.u.nodes[i].host \in Nat /\ w2.d.u.nodes[i].epoch \in Nat
             /\ \A j \in 1..Len(w2.d.u.targets) : w2.d.u.targets[j].host \in Nat
             /\ \A k \in 1..Len(w2.d.u.bystanders) : w2.d.u.bystanders[k].host \in Nat /\ w2.d.u.bystanders[k].epoch \in Nat
        BY <1>3, EpochNodeLaunchProps
      <3>2c. IsSeq(p.bystanders)
        BY DEF PlanOk
      <3>2b. /\ WorldShape(w2) /\ EnvInv(e1) /\ w2.d.u.te = p.te /\ w2.d.u.form = "epoch"
             /\ w2.d.u.bystanders = p.bystanders
             /\ IsSeq(w2.d.u.nodes) /\ IsSeq(w2.d.u.targets) /\ IsSeq(w2.d.u.bystanders)
        BY ONLY <1>3, <3>2c DEF EpochActiveInv, EpochEnv
      <3>2. WorldShape(w2) /\ EnvInv(Deliver(env0, w2.out)) /\ w2.d.u.te = p.te /\ w2.d.u.form = "epoch"
            /\ w2.d.u.nodes = u.nodes /\ w2.d.u.targets = u.targets /\ w2.d.u.bystanders = p.bystanders
            /\ IsSeq(w2.d.u.nodes) /\ IsSeq(w2.d.u.targets) /\ IsSeq(w2.d.u.bystanders)
            /\ (\A i \in 1..Len(w2.d.u.nodes) : w2.d.u.nodes[i].host \in Nat /\ w2.d.u.nodes[i].epoch \in Nat)
            /\ (\A j \in 1..Len(w2.d.u.targets) : w2.d.u.targets[j].host \in Nat)
            /\ (\A k \in 1..Len(w2.d.u.bystanders) : w2.d.u.bystanders[k].host \in Nat /\ w2.d.u.bystanders[k].epoch \in Nat)
            /\ u.te = p.te
        BY ONLY <1>3, <1>eq5, <3>2a, <3>2b
      <3> QED
        BY ONLY <1>3, <1>eq5, <2>eq1, <2>eq2, <3>1, <3>2, RetireEverywhereProp
    <2>2. EpochActiveInv(p, r.w, er) /\ r.w.d.u.phase = "abandoned"
      <3>0. EpochEnv(p, e1)
        BY ONLY <1>3, Zenon DEF EpochActiveInv
      <3>1. EpochEnv(p, er)
        BY ONLY <2>1, <3>0 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
      <3> QED
        BY ONLY <1>3, <2>1, <3>1, EpochActiveSameDEng
    <2>3. CASE ~r.err
      <3> DEFINE wg == GrowOn(r.w, hosts, u.nodes)
                 eg == Deliver(env0, wg.out)
      <3> HIDE DEF wg, eg
      <3>eq1. wg = GrowOn(r.w, hosts, u.nodes) BY ONLY DEF wg
      <3>eq2. eg = Deliver(env0, wg.out) BY ONLY DEF eg
      <3>1. Abandon(w) = wg
        <4>1. u.form = "epoch" /\ w1.d.u.te = u.te /\ w1.d.u.targets = u.targets /\ w1.d.u.nodes = u.nodes
              /\ w2.d.u.te = u.te /\ w2.d.u.targets = u.targets /\ w2.d.u.nodes = u.nodes
              /\ w2.d.u.claimed = u.claimed /\ wr.d.u.targets = u.targets /\ w0.d.u.te = u.te
          BY ONLY <1>0, <1>1, <1>2, <1>3
        <4> QED
          BY ONLY <1>4, <1>eq1, <1>eq2, <1>eq3, <1>eq4, <1>eq6, <2>eq1, <2>3, <3>eq1, <4>1 DEF Abandon, U, u
      <3>2. /\ WorldShape(wg) /\ wg.d = r.w.d /\ EnvInv(eg) /\ EnvGstEq(er, eg) /\ eg.eng = er.eng
            /\ \A l \in Launches :
                  /\ Len(er.cmds[l]) <= Len(eg.cmds[l])
                  /\ (\A j \in 1..Len(er.cmds[l]) : eg.cmds[l][j] = er.cmds[l][j])
                  /\ (\A j \in (Len(er.cmds[l]) + 1)..Len(eg.cmds[l]) : eg.cmds[l][j].k = "grow")
        <4>1. IsSeq(u.nodes) /\ \A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches
          BY EpochNodeLaunchProps DEF EpochActiveInv
        <4> QED
          BY ONLY <2>1, <2>eq2, <3>eq1, <3>eq2, <4>1, GrowOnProp
      <3>3. EpochNoGenCmds(eg)
        <4>0. EpochNoGenCmds(er)
          BY ONLY <2>2 DEF EpochActiveInv, EpochEnv
        <4>1. \A l \in Launches : Len(er.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
          <5> SUFFICES ASSUME NEW l \in Launches PROVE Len(er.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
            OBVIOUS
          <5> QED
            BY ONLY <2>1, <3>2, IsSeqLen DEF EnvInv, EnvType
        <4> QED
          BY ONLY <3>2, <4>0, <4>1 DEF EpochNoGenCmds
      <3>4. EpochActiveInv(p, wg, eg)
        <4>0. EpochEnv(p, er)
          BY ONLY <2>2, Zenon DEF EpochActiveInv
        <4>1. EpochEnv(p, eg)
          BY ONLY <3>2, <3>3, <4>0 DEF EpochEnv, EnvGstEq
        <4> QED
          BY ONLY <2>2, <3>2, <4>1, EpochActiveSameDEng
      <3> QED
        BY ONLY <2>2, <3>1, <3>2, <3>4, <3>eq2
    <2>4. CASE r.err
      <3> DEFINE ws == SetU(r.w, "retire", r.w.d.u.retire \cup {u.te})
      <3> HIDE DEF ws
      <3>eq1. ws = SetU(r.w, "retire", r.w.d.u.retire \cup {u.te}) BY ONLY DEF ws
      <3>1. Abandon(w) = ws
        <4>1. u.form = "epoch" /\ w2.d.u.te = u.te /\ w2.d.u.claimed = u.claimed
              /\ wr.d.u.targets = u.targets /\ w0.d.u.te = u.te
          BY ONLY <1>0, <1>1, <1>2, <1>3
        <4> QED
          BY ONLY <1>4, <1>eq1, <1>eq2, <1>eq3, <1>eq4, <2>eq1, <2>4, <3>eq1, <4>1 DEF Abandon, U, u
      <3>2. WorldShape(ws) /\ ws.out = r.w.out /\ ws.d.active = r.w.d.active /\ ws.d.ended = r.w.d.ended
            /\ ws.d.trial = r.w.d.trial /\ ws.d.u.form = r.w.d.u.form /\ ws.d.u.phase = r.w.d.u.phase
            /\ ws.d.u.back = r.w.d.u.back /\ ws.d.u.te = r.w.d.u.te /\ ws.d.u.nodes = r.w.d.u.nodes
            /\ ws.d.u.targets = r.w.d.u.targets /\ ws.d.u.bystanders = r.w.d.u.bystanders
            /\ ws.d.u.launches = r.w.d.u.launches /\ ws.d.u.relaunchDue = r.w.d.u.relaunchDue
        <4>0a. /\ "retire" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
               /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "nodes" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
               /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1. WorldShape(ws) /\ ws.out = r.w.out /\ ws.d.active = r.w.d.active /\ ws.d.ended = r.w.d.ended
              /\ ws.d.trial = r.w.d.trial /\ ws.d.u.form = r.w.d.u.form /\ ws.d.u.phase = r.w.d.u.phase
              /\ ws.d.u.back = r.w.d.u.back /\ ws.d.u.te = r.w.d.u.te /\ ws.d.u.nodes = r.w.d.u.nodes
          BY ONLY <2>1, <3>eq1, <4>0a, SetUProp
        <4>2. ws.d.u.targets = r.w.d.u.targets /\ ws.d.u.bystanders = r.w.d.u.bystanders
              /\ ws.d.u.launches = r.w.d.u.launches /\ ws.d.u.relaunchDue = r.w.d.u.relaunchDue
          BY ONLY <2>1, <3>eq1, <4>0a, <4>0b, SetUProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3>3. EpochActiveInv(p, ws, er)
        <4>1. Ended(ws.d.u.phase)
          BY ONLY <2>2, <3>2 DEF Ended
        <4> QED
          BY ONLY <2>2, <3>2, <4>1 DEF EpochActiveInv
      <3> QED
        BY ONLY <2>2, <2>eq2, <3>1, <3>2, <3>3
    <2> QED
      BY <2>3, <2>4
  <1>5. CASE ~u.claimed
    <2> DEFINE ws == SetU(w2, "retire", w2.d.u.retire \cup {u.te})
    <2> HIDE DEF ws
    <2>eq1. ws = SetU(w2, "retire", w2.d.u.retire \cup {u.te}) BY ONLY DEF ws
    <2>0. WorldShape(w2)
      BY ONLY <1>3 DEF EpochActiveInv
    <2>1. Abandon(w) = ws
      <3>1. u.form = "epoch" /\ w2.d.u.te = u.te /\ w2.d.u.claimed = u.claimed
            /\ wr.d.u.targets = u.targets /\ w0.d.u.te = u.te
        BY ONLY <1>0, <1>1, <1>2, <1>3
      <3> QED
        BY ONLY <1>5, <1>eq1, <1>eq2, <1>eq3, <1>eq4, <2>eq1, <3>1 DEF Abandon, U, u
    <2>2. WorldShape(ws) /\ ws.out = w2.out /\ ws.d.active = w2.d.active /\ ws.d.ended = w2.d.ended
          /\ ws.d.trial = w2.d.trial /\ ws.d.u.form = w2.d.u.form /\ ws.d.u.phase = w2.d.u.phase
          /\ ws.d.u.back = w2.d.u.back /\ ws.d.u.te = w2.d.u.te /\ ws.d.u.nodes = w2.d.u.nodes
          /\ ws.d.u.targets = w2.d.u.targets /\ ws.d.u.bystanders = w2.d.u.bystanders
          /\ ws.d.u.launches = w2.d.u.launches /\ ws.d.u.relaunchDue = w2.d.u.relaunchDue
      <3>0a. /\ "retire" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
             /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "nodes" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
             /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1. WorldShape(ws) /\ ws.out = w2.out /\ ws.d.active = w2.d.active /\ ws.d.ended = w2.d.ended
            /\ ws.d.trial = w2.d.trial /\ ws.d.u.form = w2.d.u.form /\ ws.d.u.phase = w2.d.u.phase
            /\ ws.d.u.back = w2.d.u.back /\ ws.d.u.te = w2.d.u.te /\ ws.d.u.nodes = w2.d.u.nodes
        BY ONLY <2>0, <2>eq1, <3>0a, SetUProp
      <3>2. ws.d.u.targets = w2.d.u.targets /\ ws.d.u.bystanders = w2.d.u.bystanders
            /\ ws.d.u.launches = w2.d.u.launches /\ ws.d.u.relaunchDue = w2.d.u.relaunchDue
        BY ONLY <2>0, <2>eq1, <3>0a, <3>0b, SetUProp
      <3> QED
        BY ONLY <3>1, <3>2
    <2>3. EpochActiveInv(p, ws, e1)
      <3>1. Ended(ws.d.u.phase)
        BY ONLY <1>3, <2>2 DEF Ended
      <3> QED
        BY ONLY <1>3, <2>2, <3>1 DEF EpochActiveInv
    <2> QED
      BY ONLY <1>3, <1>eq5, <2>1, <2>2, <2>3
  <1> QED
    BY <1>4, <1>5

LEMMA EpochProgressRollbackProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "switching", w.d.u.back
  PROVE  LET w1 == ProgressRollback(w)
             e1 == Deliver(env0, w1.out)
         IN EpochActiveInv(p, w1, e1) /\ w1.d.u.phase \in {"switching", "rolled_back"}
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
  <1>0. WorldShape(w)
    BY DEF EpochActiveInv
  <1>1. CASE u.acked # DOMAIN u.nodes
    <2>1. ProgressRollback(w) = w
      BY
    <1>1 DEF ProgressRollback, U
    <2> QED
      BY
    <2>1
  <1>2. CASE u.acked = DOMAIN u.nodes
    <2> DEFINE w1 == IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE)) ELSE w
               e1 == Deliver(env0, w1.out)
    <2> HIDE DEF w1, e1
    <2>eq1. w1 = (IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE)) ELSE w) BY ONLY DEF w1
    <2>eq2. e1 = Deliver(env0, w1.out) BY ONLY DEF e1
    <2>1. EpochActiveInv(p, w1, e1) /\ w1.d.u.phase = "switching" /\ w1.d.u.back = TRUE
          /\ w1.d.u.nodes = u.nodes /\ w1.d.u.targets = u.targets /\ w1.d.u.retire = {}
      <3>1. CASE u.tdraining
        <4>0. EpochActiveInv(p, w, e0) /\ u.retire = {} /\ w.d.u.phase = "switching" /\ w.d.u.back = TRUE
          BY DEF EpochActiveInv, Ended, u, e0
        <4>1. w1 = w /\ e1 = e0
          BY ONLY <2>eq1, <2>eq2, <3>1 DEF e0
        <4> QED
          BY ONLY <4>0, <4>1 DEF u
      <3>2. CASE ~u.tdraining
        <4> DEFINE wd == SetU(w, "tdraining", TRUE)
        <4> HIDE DEF wd
        <4>eq. wd = SetU(w, "tdraining", TRUE) BY ONLY DEF wd
        <4>1. WorldShape(wd) /\ wd.out = w.out /\ EpochActiveInv(p, wd, e0)
              /\ wd.d.u.nodes = u.nodes /\ wd.d.u.targets = u.targets
              /\ wd.d.u.phase = "switching" /\ wd.d.u.back = TRUE /\ wd.d.u.retire = {}
          <5>0. /\ "tdraining" \in UpdateFields /\ "nodes" \in UpdateFields /\ "targets" \in UpdateFields
                /\ "phase" \in UpdateFields /\ "back" \in UpdateFields /\ "retire" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>1. EpochActiveInv(p, w, Deliver(env0, w.out)) /\ u.retire = {} /\ u.phase = "switching" /\ u.back = TRUE
            BY DEF EpochActiveInv, Ended, u
          <5>2. EpochActiveInv(p, wd, Deliver(env0, wd.out))
            BY ONLY <4>eq, <5>0, <5>1, EpochActiveSetU
          <5>3. WorldShape(wd) /\ wd.out = w.out /\ wd.d.u.nodes = u.nodes /\ wd.d.u.targets = u.targets
                /\ wd.d.u.phase = u.phase /\ wd.d.u.back = u.back /\ wd.d.u.retire = u.retire
            BY ONLY <1>0, <4>eq, <5>0, SetUProp DEF u
          <5> QED
            BY ONLY <5>1, <5>2, <5>3 DEF e0
        <4>2. /\ WorldShape(w1) /\ w1.d = wd.d /\ EnvInv(e1) /\ EnvGstEq(e0, e1) /\ e1.eng = e0.eng
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                    /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                    /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "drain")
          <5>1a. w1 = DrainTargets(wd)
            BY ONLY <2>eq1, <3>2, <4>eq
          <5>1b. EnvInv(e0)
            BY DEF EpochActiveInv, EpochEnv
          <5>1c. IsSeq(wd.d.u.targets) /\ \A j \in 1..Len(wd.d.u.targets) : wd.d.u.targets[j].launch \in Launches
            <6>1. IsSeq(wd.d.u.targets)
              BY ONLY <4>1 DEF EpochActiveInv
            <6>2. \A j \in 1..Len(wd.d.u.targets) : wd.d.u.targets[j].launch \in Launches
              BY <4>1, EpochNodeLaunchProps
            <6> QED
              BY ONLY <6>1, <6>2
          <5>1. w1 = DrainTargets(wd) /\ EnvInv(e0) /\ IsSeq(wd.d.u.targets)
                /\ \A j \in 1..Len(wd.d.u.targets) : wd.d.u.targets[j].launch \in Launches
            BY ONLY <5>1a, <5>1b, <5>1c
          <5> QED
            BY ONLY <2>eq2, <4>1, <5>1, DrainTargetsProp DEF e0
        <4>3. EpochNoGenCmds(e1)
          <5>0. EnvInv(e0) /\ EpochNoGenCmds(e0)
            BY DEF EpochActiveInv, EpochEnv
          <5>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat
            <6> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat
              OBVIOUS
            <6> QED
              BY ONLY <4>2, <5>0, IsSeqLen DEF EnvInv, EnvType
          <5> QED
            BY ONLY <4>2, <5>0, <5>1 DEF EpochNoGenCmds
        <4>4. EpochEnv(p, e1)
          <5>1. EpochEnv(p, e0)
            BY DEF EpochActiveInv
          <5> QED
            BY ONLY <4>2, <4>3, <5>1 DEF EpochEnv, EnvGstEq
        <4> QED
          BY ONLY <4>1, <4>2, <4>4, EpochActiveSameDEng
      <3> QED
        BY <3>1, <3>2
    <2>2. CASE w1.d.u.tleft # DOMAIN u.targets
      <3>1. ProgressRollback(w) = w1
        <4>1. u.form = "epoch"
          BY DEF EpochActiveInv
        <4> QED
          BY ONLY <1>2, <2>eq1, <2>2, <4>1, Assumptions DEF ProgressRollback, U, u, Design
      <3> QED
        BY ONLY <2>1, <2>eq2, <3>1
    <2>3. CASE w1.d.u.tleft = DOMAIN u.targets
      <3> DEFINE w2 == StopAll(w1, u.targets)
                 e2 == Deliver(env0, w2.out)
                 w2r == SetU(w2, "retire", {})
                 r == RetireEverywhere(w2r, {u.te})
                 er == Deliver(env0, r.w.out)
                 hosts == {u.targets[j].host : j \in DOMAIN u.targets}
                 wg == GrowOn(r.w, hosts, u.nodes)
                 eg == Deliver(env0, wg.out)
                 wf == Enter(wg, "rolled_back")
      <3> HIDE DEF w2, e2, w2r, r, er, hosts, wg, eg, wf
      <3>eq1. w2 = StopAll(w1, u.targets) BY ONLY DEF w2
      <3>eq2. e2 = Deliver(env0, w2.out) BY ONLY DEF e2
      <3>eq3. w2r = SetU(w2, "retire", {}) BY ONLY DEF w2r
      <3>eq4. r = RetireEverywhere(w2r, {u.te}) BY ONLY DEF r
      <3>eq5. er = Deliver(env0, r.w.out) BY ONLY DEF er
      <3>eq6. hosts = {u.targets[j].host : j \in DOMAIN u.targets} BY ONLY DEF hosts
      <3>eq7. wg = GrowOn(r.w, hosts, u.nodes) BY ONLY DEF wg
      <3>eq8. eg = Deliver(env0, wg.out) BY ONLY DEF eg
      <3>eq9. wf = Enter(wg, "rolled_back") BY ONLY DEF wf
      <3>1. /\ WorldShape(w2) /\ w2.d = w1.d /\ EnvInv(e2) /\ EnvGstEq(e1, e2) /\ e2.cmds = e1.cmds
            /\ (\A j \in 1..Len(u.targets) : e2.eng[u.targets[j].launch].life \in {"absent", "stopped", "exited"})
            /\ (\A l \in Launches : e1.eng[l].life = "absent" => e2.eng[l].life = "absent")
        <4>1. WorldShape(w1) /\ EnvInv(e1) /\ IsSeq(u.targets)
              /\ \A j \in 1..Len(u.targets) : u.targets[j].launch \in Launches
          BY <2>1, EpochNodeLaunchProps DEF EpochActiveInv, EpochEnv
        <4> QED
          BY ONLY <2>eq2, <3>eq1, <3>eq2, <4>1, StopAllProp
      <3>2. \A l \in Launches : Info[l].kind = "target" => e2.eng[l].life \in {"absent", "stopped", "exited"}
        <4> SUFFICES ASSUME NEW l \in Launches, Info[l].kind = "target"
                     PROVE  e2.eng[l].life \in {"absent", "stopped", "exited"}
          OBVIOUS
        <4>1. PICK j \in DOMAIN p.launches : p.launches[j].launch = l
          BY DEF PlanOk
        <4>2a. DOMAIN p.launches = 1..Len(p.launches)
          BY IsSeqLen DEF PlanOk
        <4>2b. Len(u.targets) = Len(p.launches) /\ u.targets[j].launch = p.launches[j].launch
          BY <4>1 DEF EpochActiveInv
        <4>2. j \in 1..Len(u.targets) /\ u.targets[j].launch = l
          BY ONLY <4>1, <4>2a, <4>2b
        <4> QED
          BY ONLY <3>1, <4>2
      <3>3. EpochActiveInv(p, w2r, e2) /\ w2r.out = w2.out
            /\ w2r.d.u.nodes = u.nodes /\ w2r.d.u.targets = u.targets
            /\ w2r.d.u.te = u.te /\ w2r.d.u.bystanders = p.bystanders
            /\ w2r.d.u.launches = p.launches /\ w2r.d.u.relaunchDue = w1.d.u.relaunchDue
            /\ w2r.d.u.back = TRUE /\ w2r.d.u.form = "epoch" /\ w2r.d.u.phase = "switching"
            /\ w2r.d.u.retire = {}
        <4>1. WorldShape(w2r) /\ w2r.out = w2.out /\ w2r.d.active = w2.d.active /\ w2r.d.ended = w2.d.ended
              /\ w2r.d.trial = w2.d.trial /\ w2r.d.u.retire = {}
              /\ w2r.d.u.form = w2.d.u.form /\ w2r.d.u.phase = w2.d.u.phase /\ w2r.d.u.back = w2.d.u.back
              /\ w2r.d.u.te = w2.d.u.te /\ w2r.d.u.nodes = w2.d.u.nodes /\ w2r.d.u.targets = w2.d.u.targets
              /\ w2r.d.u.bystanders = w2.d.u.bystanders /\ w2r.d.u.launches = w2.d.u.launches
              /\ w2r.d.u.relaunchDue = w2.d.u.relaunchDue
          <5>0a. /\ "retire" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
                 /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "nodes" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
                 /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>1. WorldShape(w2r) /\ w2r.out = w2.out /\ w2r.d.active = w2.d.active /\ w2r.d.ended = w2.d.ended
                /\ w2r.d.trial = w2.d.trial /\ w2r.d.u.retire = {}
                /\ w2r.d.u.form = w2.d.u.form /\ w2r.d.u.phase = w2.d.u.phase /\ w2r.d.u.back = w2.d.u.back
                /\ w2r.d.u.te = w2.d.u.te /\ w2r.d.u.nodes = w2.d.u.nodes
            BY ONLY <3>1, <3>eq3, <5>0a, SetUProp
          <5>2. w2r.d.u.targets = w2.d.u.targets /\ w2r.d.u.bystanders = w2.d.u.bystanders
                /\ w2r.d.u.launches = w2.d.u.launches /\ w2r.d.u.relaunchDue = w2.d.u.relaunchDue
            BY ONLY <3>1, <3>eq3, <5>0a, <5>0b, SetUProp
          <5> QED
            BY ONLY <5>1, <5>2
        <4>2. EpochEnv(p, e2)
          <5>0. EpochEnv(p, e1)
            BY ONLY <2>1, Zenon DEF EpochActiveInv
          <5> QED
            BY ONLY <3>1, <5>0 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
        <4>3. EpochActiveInv(p, w2r, e2)
          <5>0. /\ w1.d.active = TRUE /\ w1.d.ended = << >> /\ w1.d.trial \in BOOLEAN
                /\ w1.d.u.form = "epoch" /\ w1.d.u.te = p.te /\ w1.d.u.relaunchDue \subseteq DOMAIN p.nodes
                /\ "switching" \in Phases /\ ~Ended("switching")
            BY ONLY <2>1 DEF EpochActiveInv, Phases, Ended
          <5> QED
            BY ONLY <2>1, <3>1, <4>1, <4>2, <5>0, EpochActiveChange
        <4>4. w2r.d.u.bystanders = p.bystanders /\ w2r.d.u.launches = p.launches
              /\ w2r.d.u.form = "epoch" /\ w2r.d.u.te = p.te /\ u.te = p.te
          <5>1. w2r.d.u.bystanders = p.bystanders /\ w2r.d.u.launches = p.launches
                /\ w2r.d.u.form = "epoch" /\ w2r.d.u.te = p.te
            BY ONLY <4>3 DEF EpochActiveInv
          <5>2. u.te = p.te
            BY DEF EpochActiveInv
          <5> QED
            BY ONLY <5>1, <5>2
        <4> QED
          BY ONLY <2>1, <3>1, <4>1, <4>3, <4>4
      <3>4. /\ WorldShape(r.w) /\ r.w.d = w2r.d /\ EnvInv(er) /\ EnvGstEq(e2, er)
            /\ er.cmds = e2.cmds /\ er.eng = e2.eng
        <4>1. \A ep \in PreviousEpochs(w2r.d.u) : \A h \in Hosts(w2r.d.u) : \A l \in Launches :
                Info[l].host = h
                /\ Info[l].epoch \in ({p.te} \cup (IF ScopesOn(NodesOf(w2r.d.u, ep) \o BystandersOf(w2r.d.u, ep), h) = {} THEN {ep} ELSE {}))
                => e2.eng[l].life \notin {"serving", "draining"}
          BY <3>2, <3>3, EpochRetireClaimSafe
        <4>2a. /\ \A i \in 1..Len(w2r.d.u.nodes) : w2r.d.u.nodes[i].host \in Nat /\ w2r.d.u.nodes[i].epoch \in Nat
               /\ \A j \in 1..Len(w2r.d.u.targets) : w2r.d.u.targets[j].host \in Nat
               /\ \A k \in 1..Len(w2r.d.u.bystanders) : w2r.d.u.bystanders[k].host \in Nat /\ w2r.d.u.bystanders[k].epoch \in Nat
          BY <3>3, EpochNodeLaunchProps
        <4>2c. IsSeq(p.bystanders)
          BY DEF PlanOk
        <4>2b. /\ WorldShape(w2r) /\ EnvInv(e2) /\ w2r.d.u.te = p.te /\ w2r.d.u.form = "epoch"
               /\ IsSeq(w2r.d.u.nodes) /\ IsSeq(w2r.d.u.targets) /\ IsSeq(w2r.d.u.bystanders)
          BY ONLY <3>3, <4>2c DEF EpochActiveInv, EpochEnv
        <4>2. WorldShape(w2r) /\ EnvInv(Deliver(env0, w2r.out)) /\ w2r.d.u.te = p.te /\ w2r.d.u.form = "epoch"
              /\ IsSeq(w2r.d.u.nodes) /\ IsSeq(w2r.d.u.targets) /\ IsSeq(w2r.d.u.bystanders)
              /\ (\A i \in 1..Len(w2r.d.u.nodes) : w2r.d.u.nodes[i].host \in Nat /\ w2r.d.u.nodes[i].epoch \in Nat)
              /\ (\A j \in 1..Len(w2r.d.u.targets) : w2r.d.u.targets[j].host \in Nat)
              /\ (\A k \in 1..Len(w2r.d.u.bystanders) : w2r.d.u.bystanders[k].host \in Nat /\ w2r.d.u.bystanders[k].epoch \in Nat)
              /\ u.te = p.te
          BY ONLY <3>3, <3>eq2, <4>2a, <4>2b
        <4> QED
          BY ONLY <3>3, <3>eq2, <3>eq4, <3>eq5, <4>1, <4>2, RetireEverywhereProp
      <3>5. /\ WorldShape(wg) /\ wg.d = r.w.d /\ EnvInv(eg) /\ EnvGstEq(er, eg) /\ eg.eng = er.eng
            /\ \A l \in Launches :
                  /\ Len(er.cmds[l]) <= Len(eg.cmds[l])
                  /\ (\A j \in 1..Len(er.cmds[l]) : eg.cmds[l][j] = er.cmds[l][j])
                  /\ (\A j \in (Len(er.cmds[l]) + 1)..Len(eg.cmds[l]) : eg.cmds[l][j].k = "grow")
        <4>1. IsSeq(u.nodes) /\ \A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches
          BY EpochNodeLaunchProps DEF EpochActiveInv
        <4> QED
          BY ONLY <3>4, <3>eq5, <3>eq7, <3>eq8, <4>1, GrowOnProp
      <3>6. EpochNoGenCmds(eg)
        <4>0. EpochNoGenCmds(er)
          <5>1. EpochEnv(p, e2)
            BY ONLY <3>3, Zenon DEF EpochActiveInv
          <5> QED
            BY ONLY <3>4, <5>1 DEF EpochEnv, EpochNoGenCmds
        <4>1. \A l \in Launches : Len(er.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
          <5> SUFFICES ASSUME NEW l \in Launches PROVE Len(er.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
            OBVIOUS
          <5> QED
            BY ONLY <3>4, <3>5, IsSeqLen DEF EnvInv, EnvType
        <4> QED
          BY ONLY <3>5, <4>0, <4>1 DEF EpochNoGenCmds
      <3>7. ProgressRollback(w) = wf /\ wf.out = wg.out
        <4>1. WorldShape(wf) /\ wf.out = wg.out
          BY ONLY <3>5, <3>eq9, EnterProp
        <4>2a. u.form = "epoch" /\ w1.d.u.retire = {}
          BY <2>1 DEF EpochActiveInv, Ended
        <4>2. u.form = "epoch" /\ w2.d.u.retire = {} /\ w2.d.u.retire \cup {u.te} = {u.te}
          BY ONLY <3>1, <4>2a
        <4> QED
          BY ONLY <1>2, <2>eq1, <2>3, <3>eq1, <3>eq3, <3>eq4, <3>eq6, <3>eq7, <3>eq9, <4>1, <4>2, Assumptions
             DEF ProgressRollback, U, u, Design
      <3>8. WorldShape(wf) /\ wf.d.active = wg.d.active /\ wf.d.ended = wg.d.ended
            /\ wf.d.trial = wg.d.trial /\ wf.d.u.phase = "rolled_back"
            /\ wf.d.u.form = wg.d.u.form /\ wf.d.u.back = wg.d.u.back /\ wf.d.u.te = wg.d.u.te
            /\ wf.d.u.retire = wg.d.u.retire /\ wf.d.u.nodes = wg.d.u.nodes /\ wf.d.u.targets = wg.d.u.targets
            /\ wf.d.u.bystanders = wg.d.u.bystanders /\ wf.d.u.launches = wg.d.u.launches
            /\ wf.d.u.relaunchDue = wg.d.u.relaunchDue
        <4>0a. /\ "form" \in UpdateFields /\ "back" \in UpdateFields /\ "te" \in UpdateFields
               /\ "retire" \in UpdateFields /\ "nodes" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
               /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1. WorldShape(wf) /\ wf.d.active = wg.d.active /\ wf.d.ended = wg.d.ended
              /\ wf.d.trial = wg.d.trial /\ wf.d.u.phase = "rolled_back"
              /\ wf.d.u.form = wg.d.u.form /\ wf.d.u.back = wg.d.u.back /\ wf.d.u.te = wg.d.u.te
              /\ wf.d.u.retire = wg.d.u.retire /\ wf.d.u.nodes = wg.d.u.nodes
          BY ONLY <3>5, <3>eq9, <4>0a, EnterProp
        <4>2. wf.d.u.targets = wg.d.u.targets /\ wf.d.u.bystanders = wg.d.u.bystanders
              /\ wf.d.u.launches = wg.d.u.launches /\ wf.d.u.relaunchDue = wg.d.u.relaunchDue
          BY ONLY <3>5, <3>eq9, <4>0b, EnterProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3>9. EpochActiveInv(p, wf, eg)
        <4>0. EpochEnv(p, e2)
          BY ONLY <3>3, Zenon DEF EpochActiveInv
        <4>1. EpochEnv(p, eg)
          BY ONLY <3>4, <3>5, <3>6, <4>0 DEF EpochEnv, EnvGstEq
        <4>2. "rolled_back" \in Phases /\ Ended("rolled_back")
          BY DEF Phases, Ended
        <4>3. \A l \in Launches : Info[l].kind = "target" => eg.eng[l].life \in {"absent", "stopped", "exited"}
          BY ONLY <3>2, <3>4, <3>5
        <4>4. w2r.d.active = TRUE /\ w2r.d.ended = << >> /\ w2r.d.trial \in BOOLEAN
              /\ w2r.d.u.form = "epoch" /\ w2r.d.u.te = p.te /\ w2r.d.u.relaunchDue \subseteq DOMAIN p.nodes
          BY ONLY <3>3 DEF EpochActiveInv
        <4> QED
          BY ONLY <3>3, <3>4, <3>5, <3>8, <4>1, <4>2, <4>3, <4>4, EpochActiveChange
      <3> QED
        BY ONLY <3>7, <3>8, <3>9, <3>eq8
      <2> QED
      BY
    <2>2, <2>3
  <1> QED
    BY
  <1>1, <1>2

LEMMA EpochRollBackProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase \in {"switching", "trial"},
         NEW failed \in 0..Len(p.launches)
  PROVE  LET w1 == RollBack(w, failed)
             e1 == Deliver(env0, w1.out)
         IN EpochActiveInv(p, w1, e1) /\ w1.d.u.phase \in {"switching", "rolled_back"}
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
  <1>0. WorldShape(w)
    BY DEF EpochActiveInv
  <1>1. CASE u.phase = "switching" /\ u.back
    <2>1. RollBack(w, failed) = w
      BY
    <1>1 DEF RollBack, U
    <2> QED
      BY
    <1>1, <2>1
  <1>2. CASE ~(u.phase = "switching" /\ u.back)
    <2> DEFINE w1a == SetU(w, "failed", TRUE)
               w1b == SetU(w1a, "back", TRUE)
               w1 == Enter(w1b, "switching")
               w2 == SetRec(w1, u.te, "status", "released")
               w3 == IF failed # 0 /\ failed \notin w1.d.u.tleft
                     THEN Stop(SetU(w2, "tleft", w1.d.u.tleft \cup {failed}), w1.d.u.targets[failed].launch)
                     ELSE w2
               e3 == Deliver(env0, w3.out)
               pf == FoldRange(Len(w1.d.u.nodes), [w |-> w3, still |-> << >>], LAMBDA st, i :
                                 IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
                                 THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
                                 ELSE IF ~U(st.w).draining
                                 THEN [st EXCEPT !.still = Append(@, i)]
                                 ELSE IF i \in U(st.w).drained
                                 THEN [st EXCEPT !.w = PromotePrevious(@, i)]
                                 ELSE st)
               w4 == Fold(pf.still, pf.w, LAMBDA x, i : PreviousServes(x, i))
               e4 == Deliver(env0, w4.out)
    <2> HIDE DEF w1a, w1b, w1, w2, w3, e3, pf, w4, e4
    <2>eq1a. w1a = SetU(w, "failed", TRUE) BY ONLY DEF w1a
    <2>eq1b. w1b = SetU(w1a, "back", TRUE) BY ONLY DEF w1b
    <2>eq1. w1 = Enter(w1b, "switching") BY ONLY DEF w1
    <2>eq2. w2 = SetRec(w1, u.te, "status", "released") BY ONLY DEF w2
    <2>eq3. w3 = (IF failed # 0 /\ failed \notin w1.d.u.tleft
                  THEN Stop(SetU(w2, "tleft", w1.d.u.tleft \cup {failed}), w1.d.u.targets[failed].launch)
                  ELSE w2) BY ONLY DEF w3
    <2>eqe3. e3 = Deliver(env0, w3.out) BY ONLY DEF e3
    <2>eqe4. e4 = Deliver(env0, w4.out) BY ONLY DEF e4
    <2>0. w.d.active = TRUE /\ w.d.ended = << >> /\ PlanOk(p) /\ p.form = "epoch"
          /\ u.retire = {} /\ w.d.trial \in BOOLEAN /\ u.form = "epoch" /\ u.te = p.te
          /\ u.relaunchDue \subseteq DOMAIN p.nodes
      BY DEF EpochActiveInv, Ended
    <2>1. WorldShape(w2) /\ w2.out = w.out
          /\ w2.d.active = TRUE /\ w2.d.ended = << >> /\ w2.d.trial = w.d.trial
          /\ w2.d.u = w1.d.u /\ w1.d.u.failed = TRUE /\ w1.d.u.back = TRUE
          /\ w1.d.u.phase = "switching" /\ w1.d.u.acked = {}
          /\ w1.d.u.form = u.form /\ w1.d.u.te = u.te /\ w1.d.u.retire = u.retire
          /\ w1.d.u.nodes = u.nodes /\ w1.d.u.targets = u.targets /\ w1.d.u.bystanders = u.bystanders
          /\ w1.d.u.launches = u.launches /\ w1.d.u.relaunchDue = u.relaunchDue
          /\ w1.d.u.tleft = u.tleft
      <3>0a. /\ "failed" \in UpdateFields /\ "back" \in UpdateFields /\ "form" \in UpdateFields
             /\ "te" \in UpdateFields /\ "retire" \in UpdateFields /\ "nodes" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
             /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
             /\ "tleft" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1. WorldShape(w1a) /\ w1a.out = w.out /\ w1a.d.active = TRUE /\ w1a.d.ended = << >>
            /\ w1a.d.trial = w.d.trial /\ w1a.d.u.failed = TRUE
            /\ w1a.d.u.form = u.form /\ w1a.d.u.te = u.te /\ w1a.d.u.retire = u.retire
            /\ w1a.d.u.nodes = u.nodes /\ w1a.d.u.targets = u.targets /\ w1a.d.u.bystanders = u.bystanders
            /\ w1a.d.u.launches = u.launches /\ w1a.d.u.relaunchDue = u.relaunchDue /\ w1a.d.u.tleft = u.tleft
        <4>1. WorldShape(w1a) /\ w1a.out = w.out /\ w1a.d.active = TRUE /\ w1a.d.ended = << >>
              /\ w1a.d.trial = w.d.trial /\ w1a.d.u.failed = TRUE
              /\ w1a.d.u.form = u.form /\ w1a.d.u.te = u.te /\ w1a.d.u.retire = u.retire
              /\ w1a.d.u.nodes = u.nodes
          BY ONLY <1>0, <2>0, <2>eq1a, <3>0a, SetUProp DEF u
        <4>2. w1a.d.u.targets = u.targets /\ w1a.d.u.bystanders = u.bystanders
              /\ w1a.d.u.launches = u.launches /\ w1a.d.u.relaunchDue = u.relaunchDue /\ w1a.d.u.tleft = u.tleft
          BY ONLY <1>0, <2>0, <2>eq1a, <3>0a, <3>0b, SetUProp DEF u
        <4> QED
          BY ONLY <4>1, <4>2
      <3>2. WorldShape(w1b) /\ w1b.out = w.out /\ w1b.d.active = TRUE /\ w1b.d.ended = << >>
            /\ w1b.d.trial = w.d.trial /\ w1b.d.u.back = TRUE /\ w1b.d.u.failed = TRUE
            /\ w1b.d.u.form = u.form /\ w1b.d.u.te = u.te /\ w1b.d.u.retire = u.retire
            /\ w1b.d.u.nodes = u.nodes /\ w1b.d.u.targets = u.targets /\ w1b.d.u.bystanders = u.bystanders
            /\ w1b.d.u.launches = u.launches /\ w1b.d.u.relaunchDue = u.relaunchDue /\ w1b.d.u.tleft = u.tleft
        <4>1. WorldShape(w1b) /\ w1b.out = w.out /\ w1b.d.active = TRUE /\ w1b.d.ended = << >>
              /\ w1b.d.trial = w.d.trial /\ w1b.d.u.back = TRUE /\ w1b.d.u.failed = TRUE
              /\ w1b.d.u.form = u.form /\ w1b.d.u.te = u.te /\ w1b.d.u.retire = u.retire
              /\ w1b.d.u.nodes = u.nodes
          BY ONLY <3>1, <2>eq1b, <3>0a, SetUProp
        <4>2. w1b.d.u.targets = u.targets /\ w1b.d.u.bystanders = u.bystanders
              /\ w1b.d.u.launches = u.launches /\ w1b.d.u.relaunchDue = u.relaunchDue /\ w1b.d.u.tleft = u.tleft
          BY ONLY <3>1, <2>eq1b, <3>0a, <3>0b, SetUProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3>3. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = TRUE /\ w1.d.ended = << >>
            /\ w1.d.trial = w.d.trial /\ w1.d.u.phase = "switching" /\ w1.d.u.acked = {} /\ w1.d.u.back = TRUE
            /\ w1.d.u.failed = TRUE /\ w1.d.u.form = u.form /\ w1.d.u.te = u.te /\ w1.d.u.retire = u.retire
            /\ w1.d.u.nodes = u.nodes /\ w1.d.u.targets = u.targets /\ w1.d.u.bystanders = u.bystanders
            /\ w1.d.u.launches = u.launches /\ w1.d.u.relaunchDue = u.relaunchDue /\ w1.d.u.tleft = u.tleft
        <4>1. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = TRUE /\ w1.d.ended = << >>
              /\ w1.d.trial = w.d.trial /\ w1.d.u.phase = "switching" /\ w1.d.u.acked = {} /\ w1.d.u.back = TRUE
              /\ w1.d.u.failed = TRUE /\ w1.d.u.form = u.form /\ w1.d.u.te = u.te /\ w1.d.u.retire = u.retire
              /\ w1.d.u.nodes = u.nodes
          BY ONLY <3>2, <2>eq1, <3>0a, EnterProp
        <4>2. w1.d.u.targets = u.targets /\ w1.d.u.bystanders = u.bystanders
              /\ w1.d.u.launches = u.launches /\ w1.d.u.relaunchDue = u.relaunchDue /\ w1.d.u.tleft = u.tleft
          BY ONLY <3>2, <2>eq1, <3>0b, EnterProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3> QED
        BY ONLY <3>3, <2>eq2, SetRecProp
    <2>2. EpochActiveInv(p, w3, e3) /\ w3.d.u.phase = "switching" /\ w3.d.u.back = TRUE
          /\ w3.d.u.nodes = u.nodes /\ w3.d.u.targets = u.targets /\ w3.d.trial = w.d.trial
      <3>1. CASE failed # 0 /\ failed \notin w1.d.u.tleft
        <4> DEFINE ws == SetU(w2, "tleft", w1.d.u.tleft \cup {failed})
                   m == [k |-> "stop", launch |-> u.targets[failed].launch]
        <4> HIDE DEF ws, m
        <4>eqws. ws = SetU(w2, "tleft", w1.d.u.tleft \cup {failed}) BY ONLY DEF ws
        <4>eqm. m = [k |-> "stop", launch |-> u.targets[failed].launch] BY ONLY DEF m
        <4>1. failed \in 1..Len(p.launches) /\ u.targets[failed].launch \in Launches
          <5>1. DOMAIN p.launches = 1..Len(p.launches) /\ failed \in 1..Len(p.launches)
            BY <3>1, IsSeqLen DEF PlanOk
          <5>2a. u.targets[failed].launch = p.launches[failed].launch
            BY <5>1 DEF EpochActiveInv
          <5>2b. p.launches[failed].launch \in Launches
            BY <5>1 DEF PlanOk
          <5>2. u.targets[failed].launch = p.launches[failed].launch /\ p.launches[failed].launch \in Launches
            BY ONLY <5>2a, <5>2b
          <5> QED
            BY ONLY <5>1, <5>2
        <4>1b. WorldShape(ws) /\ ws.out = w.out /\ ws.d.active = TRUE /\ ws.d.ended = << >>
               /\ ws.d.trial = w.d.trial /\ ws.d.u.form = u.form /\ ws.d.u.phase = "switching"
               /\ ws.d.u.back = TRUE /\ ws.d.u.te = u.te /\ ws.d.u.retire = u.retire
               /\ ws.d.u.nodes = u.nodes /\ ws.d.u.targets = u.targets /\ ws.d.u.bystanders = u.bystanders
               /\ ws.d.u.launches = u.launches /\ ws.d.u.relaunchDue = u.relaunchDue
          <5>0a. /\ "tleft" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
                 /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "retire" \in UpdateFields
                 /\ "nodes" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
                 /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>1. WorldShape(ws) /\ ws.out = w.out /\ ws.d.active = TRUE /\ ws.d.ended = << >>
                /\ ws.d.trial = w.d.trial /\ ws.d.u.form = u.form /\ ws.d.u.phase = "switching"
                /\ ws.d.u.back = TRUE /\ ws.d.u.te = u.te /\ ws.d.u.retire = u.retire /\ ws.d.u.nodes = u.nodes
            BY ONLY <2>1, <4>eqws, <5>0a, SetUProp
          <5>2. ws.d.u.targets = u.targets /\ ws.d.u.bystanders = u.bystanders
                /\ ws.d.u.launches = u.launches /\ ws.d.u.relaunchDue = u.relaunchDue
            BY ONLY <2>1, <4>eqws, <5>0a, <5>0b, SetUProp
          <5> QED
            BY ONLY <5>1, <5>2
        <4>2. w3 = Send(ws, m) /\ ws.out = w.out /\ IsSeq(ws.out) /\ e3 = DeliverOne(e0, m)
          BY ONLY <2>1, <2>eq3, <2>eqe3, <3>1, <4>1b, <4>eqws, <4>eqm, SendEnv DEF Stop, WorldShape, e0
        <4>3. EnvInv(e3) /\ EnvGstEq(e0, e3) /\ e3.cmds = e0.cmds
              /\ \A l \in Launches : e0.eng[l].life = "absent" => e3.eng[l].life = "absent"
          <5>1. EnvInv(e0)
            BY DEF EpochActiveInv, EpochEnv
          <5> QED
            BY ONLY <4>1, <4>2, <4>eqm, <5>1, DeliverOneStop
        <4>4. WorldShape(w3) /\ w3.d = ws.d
          BY ONLY <4>1b, <4>2, IsSeqAppend DEF Send, WorldShape
        <4>5. EpochEnv(p, e3)
          <5>1. EpochEnv(p, e0)
            BY DEF EpochActiveInv
          <5> QED
            BY ONLY <4>3, <5>1 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
        <4> QED
          <5>0. "switching" \in Phases /\ ~Ended("switching")
            BY DEF Phases, Ended
          <5>1. EpochActiveInv(p, w, e0)
            OBVIOUS
          <5> QED
            BY ONLY <2>0, <4>1b, <4>4, <4>5, <5>0, <5>1, EpochActiveChange DEF u
      <3>2. CASE ~(failed # 0 /\ failed \notin w1.d.u.tleft)
        <4>1. w3 = w2 /\ e3 = e0
          BY ONLY <2>1, <2>eq3, <2>eqe3, <3>2 DEF e0
        <4>2. "switching" \in Phases /\ ~Ended("switching")
          BY DEF Phases, Ended
        <4>3. EpochActiveInv(p, w, e0) /\ EpochEnv(p, e0)
          BY DEF EpochActiveInv
        <4> QED
          BY ONLY <2>0, <2>1, <4>1, <4>2, <4>3, EpochActiveChange DEF u
      <3> QED
        BY <3>1, <3>2
    <2>3. /\ WorldShape(w4) /\ w4.d.active = TRUE /\ w4.d.ended = << >> /\ w4.d.trial = w.d.trial
          /\ w4.d.u.form = "epoch" /\ w4.d.u.phase = "switching" /\ w4.d.u.back = TRUE
          /\ w4.d.u.te = p.te /\ w4.d.u.retire = {}
          /\ w4.d.u.nodes = u.nodes /\ w4.d.u.targets = u.targets
          /\ w4.d.u.bystanders = p.bystanders /\ w4.d.u.launches = p.launches
          /\ EnvInv(e4) /\ EnvGstEq(e3, e4) /\ e4.eng = e3.eng
          /\ \A l \in Launches :
                /\ Len(e3.cmds[l]) <= Len(e4.cmds[l])
                /\ (\A j \in 1..Len(e3.cmds[l]) : e4.cmds[l][j] = e3.cmds[l][j])
                /\ (\A j \in (Len(e3.cmds[l]) + 1)..Len(e4.cmds[l]) : e4.cmds[l][j].k = "promote")
      <3>0. /\ WorldShape(w3) /\ EnvInv(Deliver(env0, w3.out))
            /\ IsSeq(w3.d.u.nodes)
            /\ \A i \in 1..Len(w3.d.u.nodes) : w3.d.u.nodes[i].launch \in Launches /\ w3.d.u.nodes[i].epoch \in DOMAIN Seed
        BY <2>2, <2>eqe3, EpochNodeLaunchProps DEF EpochActiveInv, EpochEnv
      <3>1. LET u_f == w3.d.u
                p_f == FoldRange(Len(u_f.nodes), [w |-> w3, still |-> << >>], LAMBDA st, i :
                                   IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
                                   THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
                                   ELSE IF ~U(st.w).draining
                                   THEN [st EXCEPT !.still = Append(@, i)]
                                   ELSE IF i \in U(st.w).drained
                                   THEN [st EXCEPT !.w = PromotePrevious(@, i)]
                                   ELSE st)
                w4_f == Fold(p_f.still, p_f.w, LAMBDA x, i : PreviousServes(x, i))
                e0_f == Deliver(env0, w3.out)
                e4_f == Deliver(env0, w4_f.out)
            IN /\ WorldShape(w4_f) /\ w4_f.refuse = w3.refuse
               /\ w4_f.d.active = w3.d.active /\ w4_f.d.ended = w3.d.ended /\ w4_f.d.retire = w3.d.retire
               /\ w4_f.d.trial = w3.d.trial
               /\ w4_f.d.u.form = u_f.form /\ w4_f.d.u.phase = u_f.phase /\ w4_f.d.u.back = u_f.back
               /\ w4_f.d.u.te = u_f.te /\ w4_f.d.u.retire = u_f.retire /\ w4_f.d.u.n = u_f.n
               /\ w4_f.d.u.nodes = u_f.nodes /\ w4_f.d.u.targets = u_f.targets /\ w4_f.d.u.bystanders = u_f.bystanders
               /\ w4_f.d.u.launches = u_f.launches /\ w4_f.d.u.tleft = u_f.tleft /\ w4_f.d.u.tdraining = u_f.tdraining
               /\ EnvInv(e4_f) /\ EnvGstEq(e0_f, e4_f)
               /\ e4_f.eng = e0_f.eng /\ e4_f.pages = e0_f.pages /\ e4_f.req = e0_f.req /\ e4_f.exits = e0_f.exits
               /\ \A l \in Launches :
                     /\ Len(e0_f.cmds[l]) <= Len(e4_f.cmds[l])
                     /\ (\A j \in 1..Len(e0_f.cmds[l]) : e4_f.cmds[l][j] = e0_f.cmds[l][j])
                     /\ (\A j \in (Len(e0_f.cmds[l]) + 1)..Len(e4_f.cmds[l]) : e4_f.cmds[l][j].k = "promote")
        BY ONLY <3>0, EpochRollBackFoldsProp, IsaM("auto")
      <3>2a. w3.d.u.nodes = w1.d.u.nodes
        BY ONLY <2>1, <2>2
      <3>2. LET p_f == FoldRange(Len(w3.d.u.nodes), [w |-> w3, still |-> << >>], LAMBDA st, i :
                                   IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
                                   THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
                                   ELSE IF ~U(st.w).draining
                                   THEN [st EXCEPT !.still = Append(@, i)]
                                   ELSE IF i \in U(st.w).drained
                                   THEN [st EXCEPT !.w = PromotePrevious(@, i)]
                                   ELSE st)
            IN pf = p_f /\ w4 = Fold(p_f.still, p_f.w, LAMBDA x, i : PreviousServes(x, i))
        BY ONLY <3>2a, IsaM("auto") DEF pf, w4
      <3>3. /\ WorldShape(w4) /\ w4.refuse = w3.refuse
            /\ w4.d.active = w3.d.active /\ w4.d.ended = w3.d.ended /\ w4.d.retire = w3.d.retire
            /\ w4.d.trial = w3.d.trial
            /\ w4.d.u.form = w3.d.u.form /\ w4.d.u.phase = w3.d.u.phase /\ w4.d.u.back = w3.d.u.back
            /\ w4.d.u.te = w3.d.u.te /\ w4.d.u.retire = w3.d.u.retire /\ w4.d.u.n = w3.d.u.n
            /\ w4.d.u.nodes = w3.d.u.nodes /\ w4.d.u.targets = w3.d.u.targets /\ w4.d.u.bystanders = w3.d.u.bystanders
            /\ w4.d.u.launches = w3.d.u.launches /\ w4.d.u.tleft = w3.d.u.tleft /\ w4.d.u.tdraining = w3.d.u.tdraining
            /\ EnvInv(e4) /\ EnvGstEq(e3, e4)
            /\ e4.eng = e3.eng /\ e4.pages = e3.pages /\ e4.req = e3.req /\ e4.exits = e3.exits
            /\ \A l \in Launches :
                  /\ Len(e3.cmds[l]) <= Len(e4.cmds[l])
                  /\ (\A j \in 1..Len(e3.cmds[l]) : e4.cmds[l][j] = e3.cmds[l][j])
                  /\ (\A j \in (Len(e3.cmds[l]) + 1)..Len(e4.cmds[l]) : e4.cmds[l][j].k = "promote")
        BY ONLY <2>eqe3, <2>eqe4, <3>1, <3>2, IsaM("auto")
      <3>4. w3.d.active = TRUE /\ w3.d.ended = << >> /\ w3.d.u.form = "epoch" /\ w3.d.u.te = p.te
            /\ w3.d.u.retire = {} /\ w3.d.u.bystanders = p.bystanders /\ w3.d.u.launches = p.launches
        BY ONLY <2>2 DEF EpochActiveInv, Ended
      <3> QED
        BY ONLY <2>2, <3>3, <3>4
    <2>4. w4.d.u.relaunchDue \subseteq DOMAIN p.nodes
      <3> DEFINE n == Len(u.nodes)
                 POp(st, i) ==
                   IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
                   THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
                   ELSE IF ~U(st.w).draining
                   THEN [st EXCEPT !.still = Append(@, i)]
                   ELSE IF i \in U(st.w).drained
                   THEN [st EXCEPT !.w = PromotePrevious(@, i)]
                   ELSE st
                 SOp(x, i) == PreviousServes(x, i)
      <3>0. n \in Nat /\ IsNat(n) /\ DOMAIN p.nodes = 1..n /\ Len(w1.d.u.nodes) = n
        <4>1. IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes) /\ IsSeq(p.nodes)
          BY DEF EpochActiveInv, PlanOk
        <4> QED
          BY ONLY <2>1, <4>1, IsSeqLen DEF n, IsNat
      <3>1a. \E fp : /\ fp = [i \in 0..n |-> IF i = 0 THEN [w |-> w3, still |-> << >>] ELSE POp(fp[i - 1], i)]
                     /\ FoldRange(n, [w |-> w3, still |-> << >>], POp) = fp[n]
        <4> HIDE DEF POp
        <4> QED
          BY ONLY <3>0, FoldRangeDef, IsaM("blast")
      <3>1. PICK fp : /\ fp = [i \in 0..n |-> IF i = 0 THEN [w |-> w3, still |-> << >>] ELSE POp(fp[i - 1], i)]
                      /\ FoldRange(n, [w |-> w3, still |-> << >>], POp) = fp[n]
        <4> HIDE DEF POp
        <4> QED
          BY ONLY <3>1a, IsaM("blast")
      <3>1b. fp = [i \in 0..n |-> IF i = 0 THEN [w |-> w3, still |-> << >>] ELSE POp(fp[i - 1], i)]
        <4> HIDE DEF POp
        <4> QED
          BY ONLY <3>1, IsaM("blast")
      <3> DEFINE Qp(k) == k <= n => /\ fp[k] = [w |-> fp[k].w, still |-> fp[k].still]
                                    /\ WorldShape(fp[k].w) /\ fp[k].w.d.u.relaunchDue \subseteq 1..n /\ IsSeq(fp[k].still)
      <3>2. Qp(0)
        <4>1. WorldShape(w3) /\ w3.d.u.relaunchDue \subseteq 1..n
          BY <2>2, <3>0 DEF EpochActiveInv
        <4> HIDE DEF POp
        <4> QED
          BY ONLY <3>0, <3>1b, <4>1, IsSeqEmpty DEF Qp
      <3>3. \A k \in Nat : Qp(k) => Qp(k + 1)
        <4> SUFFICES ASSUME NEW k \in Nat, Qp(k), k + 1 <= n PROVE Qp(k + 1)
          OBVIOUS
        <4>1. k <= n /\ fp[k + 1] = POp(fp[k], k + 1)
          <5>1. k <= n /\ k + 1 \in 0..n /\ k + 1 # 0 /\ (k + 1) - 1 = k
            BY <3>0
          <5> HIDE DEF POp
          <5> QED
            BY ONLY <3>1b, <5>1
        <4>2. fp[k] = [w |-> fp[k].w, still |-> fp[k].still]
              /\ WorldShape(fp[k].w) /\ fp[k].w.d.u.relaunchDue \subseteq 1..n /\ IsSeq(fp[k].still)
          BY <4>1 DEF Qp
        <4>3. CASE U(fp[k].w).prevStopped \/ (k + 1) \in U(fp[k].w).prevExited
          <5> DEFINE nw == SetU(fp[k].w, "relaunchDue", U(fp[k].w).relaunchDue \cup {k + 1})
          <5> HIDE DEF nw
          <5>eq. nw = SetU(fp[k].w, "relaunchDue", U(fp[k].w).relaunchDue \cup {k + 1}) BY ONLY DEF nw
          <5>1f. "relaunchDue" \in UpdateFields BY ONLY UpdateFieldsMem, Zenon
          <5>1. WorldShape(nw) /\ nw.d.u.relaunchDue = fp[k].w.d.u.relaunchDue \cup {k + 1}
            BY ONLY <4>2, <5>eq, <5>1f, SetUProp DEF U
          <5> QED
            BY <3>0, <4>1, <4>2, <4>3, <5>eq, <5>1 DEF Qp, POp
        <4>4. CASE ~(U(fp[k].w).prevStopped \/ (k + 1) \in U(fp[k].w).prevExited) /\ ~U(fp[k].w).draining
          BY <4>1, <4>2, <4>4, IsSeqAppend DEF Qp, POp
        <4>5. CASE ~(U(fp[k].w).prevStopped \/ (k + 1) \in U(fp[k].w).prevExited) /\ U(fp[k].w).draining /\ (k + 1) \in U(fp[k].w).drained
          <5> DEFINE nw == PromotePrevious(fp[k].w, k + 1)
          <5> HIDE DEF nw
          <5>eq. nw = PromotePrevious(fp[k].w, k + 1) BY ONLY DEF nw
          <5>1. WorldShape(nw) /\ nw.d = fp[k].w.d
            BY ONLY <4>2, <5>eq, IsSeqAppend DEF PromotePrevious, PromoteCmd, Send, WorldShape
          <5> QED
            BY <4>1, <4>2, <4>5, <5>eq, <5>1 DEF Qp, POp
        <4>6. CASE ~(U(fp[k].w).prevStopped \/ (k + 1) \in U(fp[k].w).prevExited) /\ U(fp[k].w).draining /\ (k + 1) \notin U(fp[k].w).drained
          BY <4>1, <4>2, <4>6 DEF Qp, POp
        <4> QED
          BY <4>3, <4>4, <4>5, <4>6
      <3>4. \A k \in Nat : Qp(k)
        <4> HIDE DEF Qp
        <4> QED
          BY ONLY <3>2, <3>3, NatInduction, IsaM("blast")
      <3>5a. pf = fp[n]
        BY ONLY <3>0, <3>1, IsaM("auto") DEF pf, n, POp
      <3>5. WorldShape(pf.w) /\ pf.w.d.u.relaunchDue \subseteq 1..n /\ IsSeq(pf.still) /\ Len(pf.still) \in Nat
        BY <3>0, <3>4, <3>5a, IsSeqLen DEF Qp
      <3>6a. \E fs : /\ fs = [i \in 0..Len(pf.still) |-> IF i = 0 THEN pf.w ELSE SOp(fs[i - 1], pf.still[i])]
                     /\ Fold(pf.still, pf.w, SOp) = fs[Len(pf.still)]
        <4> HIDE DEF SOp
        <4> QED
          BY ONLY <3>5, FoldDef, IsaM("blast")
      <3>6. PICK fs : /\ fs = [i \in 0..Len(pf.still) |-> IF i = 0 THEN pf.w ELSE SOp(fs[i - 1], pf.still[i])]
                      /\ Fold(pf.still, pf.w, SOp) = fs[Len(pf.still)]
        <4> HIDE DEF SOp
        <4> QED
          BY ONLY <3>6a, IsaM("blast")
      <3>6b. fs = [i \in 0..Len(pf.still) |-> IF i = 0 THEN pf.w ELSE SOp(fs[i - 1], pf.still[i])]
        <4> HIDE DEF SOp
        <4> QED
          BY ONLY <3>6, IsaM("blast")
      <3> DEFINE Qs(k) == k <= Len(pf.still) => WorldShape(fs[k]) /\ fs[k].d.u.relaunchDue = pf.w.d.u.relaunchDue
      <3>7. Qs(0)
        <4> HIDE DEF SOp
        <4> QED
          BY <3>5, <3>6b DEF Qs
      <3>8. \A k \in Nat : Qs(k) => Qs(k + 1)
        <4> SUFFICES ASSUME NEW k \in Nat, Qs(k), k + 1 <= Len(pf.still) PROVE Qs(k + 1)
          OBVIOUS
        <4>1. k <= Len(pf.still) /\ fs[k + 1] = SOp(fs[k], pf.still[k + 1])
          <5>1. k <= Len(pf.still) /\ k + 1 \in 0..Len(pf.still) /\ k + 1 # 0 /\ (k + 1) - 1 = k
            BY <3>5
          <5> HIDE DEF SOp
          <5> QED
            BY ONLY <3>6b, <5>1
        <4>2. WorldShape(fs[k]) /\ fs[k].d.u.relaunchDue = pf.w.d.u.relaunchDue
          BY <4>1 DEF Qs
        <4> DEFINE ep == fs[k].d.u.nodes[pf.still[k + 1]].epoch
                   first == ~\E j \in fs[k].d.u.acked : fs[k].d.u.nodes[j].epoch = ep
                   ws == IF first /\ fs[k].d.u.form = "epoch" THEN Serve(fs[k], ep) ELSE fs[k]
        <4> HIDE DEF ep, first, ws
        <4>eqws. ws = (IF first /\ fs[k].d.u.form = "epoch" THEN Serve(fs[k], ep) ELSE fs[k]) BY ONLY DEF ws
        <4>3. WorldShape(ws) /\ ws.d = fs[k].d
          BY ONLY <4>2, <4>eqws, IsSeqAppend DEF Serve, Send, WorldShape
        <4>4. fs[k + 1] = SetU(ws, "acked", ws.d.u.acked \cup {pf.still[k + 1]})
          BY ONLY <4>1, <4>3, <4>eqws DEF SOp, PreviousServes, U, ep, first
        <4>5f. "acked" \in UpdateFields /\ "relaunchDue" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4> QED
          BY ONLY <4>2, <4>3, <4>4, <4>5f, SetUProp DEF Qs
      <3>9. \A k \in Nat : Qs(k)
        <4> HIDE DEF Qs
        <4> QED
          BY ONLY <3>7, <3>8, NatInduction, IsaM("blast")
      <3>9a. w4 = fs[Len(pf.still)]
        BY ONLY <3>6, IsaM("auto") DEF w4, SOp
      <3> QED
        BY ONLY <3>0, <3>5, <3>9, <3>9a DEF Qs
    <2>5. EpochActiveInv(p, w4, e4) /\ w4.d.u.phase = "switching" /\ w4.d.u.back = TRUE
      <3>1. EpochNoGenCmds(e4)
        <4>0. EnvInv(e3) /\ EpochNoGenCmds(e3)
          BY ONLY <2>2 DEF EpochActiveInv, EpochEnv
        <4>1. \A l \in Launches : Len(e3.cmds[l]) \in Nat /\ Len(e4.cmds[l]) \in Nat
          <5> SUFFICES ASSUME NEW l \in Launches PROVE Len(e3.cmds[l]) \in Nat /\ Len(e4.cmds[l]) \in Nat
            OBVIOUS
          <5> QED
            BY ONLY <2>3, <4>0, IsSeqLen DEF EnvInv, EnvType
        <4> QED
          BY ONLY <2>3, <4>0, <4>1 DEF EpochNoGenCmds
      <3>2. EpochEnv(p, e4)
        <4>0. EpochEnv(p, e3)
          BY ONLY <2>2, Zenon DEF EpochActiveInv
        <4> QED
          BY ONLY <2>3, <3>1, <4>0 DEF EpochEnv, EnvGstEq
      <3>3. "switching" \in Phases /\ ~Ended("switching")
        BY DEF Phases, Ended
      <3>4. w4.d.u.bystanders = w3.d.u.bystanders /\ w4.d.u.launches = w3.d.u.launches
        BY ONLY <2>2, <2>3 DEF EpochActiveInv
      <3> QED
        BY ONLY <2>0, <2>2, <2>3, <2>4, <3>2, <3>3, <3>4, EpochActiveChange
    <2>6. RollBack(w, failed) = ProgressRollback(w4)
      <3>1. w1.d.u.form = "epoch" /\ w1.d.u.te = u.te /\ w1.d.u.nodes = u.nodes /\ w1.d.u.targets = u.targets
        BY ONLY <2>0, <2>1
      <3>2. w4 = Fold(pf.still, pf.w, LAMBDA x, i : PreviousServes(x, i))
            /\ pf = FoldRange(Len(w1.d.u.nodes), [w |-> w3, still |-> << >>], LAMBDA st, i :
                              IF U(st.w).prevStopped \/ i \in U(st.w).prevExited
                              THEN [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i})]
                              ELSE IF ~U(st.w).draining
                              THEN [st EXCEPT !.still = Append(@, i)]
                              ELSE IF i \in U(st.w).drained
                              THEN [st EXCEPT !.w = PromotePrevious(@, i)]
                              ELSE st)
        BY ONLY IsaM("auto") DEF pf, w4
      <3> QED
        BY ONLY <1>2, <2>eq1a, <2>eq1b, <2>eq1, <2>eq2, <2>eq3, <3>1, <3>2, Assumptions
           DEF RollBack, U, u, Design
    <2> QED
      BY ONLY <2>0, <2>5, <2>6, <2>eqe4, EpochProgressRollbackProp
  <1> QED
    BY <1>1, <1>2

LEMMA EpochCommittedProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "trial"
  PROVE  LET w1 == Committed(w)
             e1 == Deliver(env0, w1.out)
         IN EpochActiveInv(p, w1, e1) /\ w1.d.u.phase = "committed"
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             w1 == SetRec(w, u.te, "status", "serving")
             w2 == Enter(w1, "committed")
             w3 == PublishHosts(w2, Sorted(Hosts(u)), u.te)
             w4 == StopAll(w3, u.nodes)
             e4 == Deliver(env0, w4.out)
             retired == {ep \in PreviousEpochs(u) : BystandersOf(u, ep) = << >>}
             shared == PreviousEpochs(u) \ retired
             c == ClaimEverywhere(w4, u.te, u.targets, retired)
             ec == Deliver(env0, c.w.out)
             s == ReleaseShared(c.w, Sorted(shared), c.err)
             es == Deliver(env0, s.w.out)
             wg == GrowOn(s.w, {u.nodes[i].host : i \in DOMAIN u.nodes}, u.targets)
             eg == Deliver(env0, wg.out)
  <1> HIDE DEF w1, w2, w3, w4, e4, retired, shared, c, ec, s, es, wg, eg
  <1>eq1. w1 = SetRec(w, u.te, "status", "serving") BY ONLY DEF w1
  <1>eq2. w2 = Enter(w1, "committed") BY ONLY DEF w2
  <1>eq3. w3 = PublishHosts(w2, Sorted(Hosts(u)), u.te) BY ONLY DEF w3
  <1>eq4. w4 = StopAll(w3, u.nodes) BY ONLY DEF w4
  <1>eqe4. e4 = Deliver(env0, w4.out) BY ONLY DEF e4
  <1>eqret. retired = {ep \in PreviousEpochs(u) : BystandersOf(u, ep) = << >>} BY ONLY DEF retired
  <1>eqsh. shared = PreviousEpochs(u) \ retired BY ONLY DEF shared
  <1>eqc. c = ClaimEverywhere(w4, u.te, u.targets, retired) BY ONLY DEF c
  <1>eqec. ec = Deliver(env0, c.w.out) BY ONLY DEF ec
  <1>eqs. s = ReleaseShared(c.w, Sorted(shared), c.err) BY ONLY DEF s
  <1>eqes. es = Deliver(env0, s.w.out) BY ONLY DEF es
  <1>eqwg. wg = GrowOn(s.w, {u.nodes[i].host : i \in DOMAIN u.nodes}, u.targets) BY ONLY DEF wg
  <1>eqeg. eg = Deliver(env0, wg.out) BY ONLY DEF eg
  <1>0. ~u.back /\ WorldShape(w) /\ w.d.active = TRUE /\ w.d.ended = << >>
    BY DEF EpochActiveInv, Ended
  <1>1. IsSeq(Sorted(Hosts(u))) /\ (\A i \in 1..Len(Sorted(Hosts(u))) : Sorted(Hosts(u))[i] \in Hosts(u))
        /\ IsFiniteSet(shared) /\ shared \subseteq Nat
    <2>1. IsFiniteSet(Hosts(u)) /\ Hosts(u) \subseteq Nat
      BY EpochNodeLaunchProps, EpochHostsFinite DEF EpochActiveInv
    <2>2. IsFiniteSet(PreviousEpochs(u)) /\ PreviousEpochs(u) \subseteq Nat
      BY EpochNodeLaunchProps, EpochPrevFinite DEF EpochActiveInv
    <2>3. shared \subseteq PreviousEpochs(u)
      BY ONLY <1>eqsh
    <2> QED
      BY <2>1, <2>2, <2>3, SortedProp, FS_Subset
  <1>2. WorldShape(w3) /\ w3.d = w2.d /\ Deliver(env0, w3.out) = e0
        /\ w2.d.active = TRUE /\ w2.d.ended = << >> /\ w2.d.trial = w.d.trial
        /\ w2.d.u.phase = "committed" /\ w2.d.u.acked = {}
        /\ w2.d.u.nodes = u.nodes /\ w2.d.u.targets = u.targets /\ w2.d.u.te = u.te
        /\ w2.d.u.bystanders = u.bystanders /\ w2.d.u.launches = u.launches
        /\ w2.d.u.relaunchDue = u.relaunchDue /\ w2.d.u.form = u.form
        /\ w2.d.u.retire = u.retire /\ w2.d.u.back = u.back
    <2>1. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = TRUE /\ w1.d.u = u
          /\ w1.d.ended = << >> /\ w1.d.trial = w.d.trial
      BY ONLY <1>0, <1>eq1, SetRecProp DEF u
    <2>2. WorldShape(w2) /\ w2.out = w.out /\ w2.d.active = TRUE /\ w2.d.ended = << >>
          /\ w2.d.trial = w.d.trial /\ w2.d.u.phase = "committed" /\ w2.d.u.acked = {}
          /\ w2.d.u.nodes = u.nodes /\ w2.d.u.targets = u.targets /\ w2.d.u.te = u.te
          /\ w2.d.u.bystanders = u.bystanders /\ w2.d.u.launches = u.launches
          /\ w2.d.u.relaunchDue = u.relaunchDue /\ w2.d.u.form = u.form
          /\ w2.d.u.retire = u.retire /\ w2.d.u.back = u.back
      <3>0a. /\ "nodes" \in UpdateFields /\ "targets" \in UpdateFields /\ "te" \in UpdateFields
             /\ "bystanders" \in UpdateFields /\ "launches" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>0b. /\ "relaunchDue" \in UpdateFields /\ "form" \in UpdateFields
             /\ "retire" \in UpdateFields /\ "back" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1. WorldShape(w2) /\ w2.out = w.out /\ w2.d.active = TRUE /\ w2.d.ended = << >>
            /\ w2.d.trial = w.d.trial /\ w2.d.u.phase = "committed" /\ w2.d.u.acked = {}
            /\ w2.d.u.nodes = u.nodes /\ w2.d.u.targets = u.targets /\ w2.d.u.te = u.te
            /\ w2.d.u.bystanders = u.bystanders /\ w2.d.u.launches = u.launches
        BY ONLY <2>1, <1>eq2, <3>0a, EnterProp
      <3>2. w2.d.u.relaunchDue = u.relaunchDue /\ w2.d.u.form = u.form
            /\ w2.d.u.retire = u.retire /\ w2.d.u.back = u.back
        BY ONLY <2>1, <1>eq2, <3>0b, EnterProp
      <3> QED
        BY ONLY <3>1, <3>2
    <2> QED
      BY ONLY <1>1, <1>eq3, <2>2, PublishHostsProp DEF e0
  <1>2b. w2.d.u.nodes = u.nodes /\ w2.d.u.targets = u.targets /\ w2.d.u.te = u.te
         /\ w2.d.u.bystanders = u.bystanders /\ w2.d.u.launches = u.launches
         /\ w2.d.u.relaunchDue = u.relaunchDue /\ w2.d.u.form = "epoch"
         /\ w2.d.u.retire = u.retire /\ ~w2.d.u.back /\ u.form = "epoch"
    BY <1>0, <1>2 DEF EpochActiveInv
  <1>3. /\ WorldShape(w4) /\ w4.d = w2.d /\ EnvInv(e4) /\ EnvGstEq(e0, e4) /\ e4.cmds = e0.cmds
        /\ (\A i \in 1..Len(u.nodes) : e4.eng[u.nodes[i].launch].life \in {"absent", "stopped", "exited"})
        /\ (\A l \in Launches : e0.eng[l].life = "absent" => e4.eng[l].life = "absent")
    <2>1. EnvInv(e0) /\ IsSeq(u.nodes) /\ \A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches
      BY EpochNodeLaunchProps DEF EpochActiveInv, EpochEnv
    <2> QED
      BY ONLY <1>2, <1>eq4, <1>eqe4, <2>1, StopAllProp DEF e0
  <1>4. EpochActiveInv(p, w4, e4) /\ ~w4.d.u.back
    <2>1. EpochEnv(p, e4)
      <3>1. EpochEnv(p, e0)
        BY DEF EpochActiveInv
      <3> QED
        BY ONLY <1>3, <3>1 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
    <2>2. "committed" \in Phases /\ Ended("committed")
      BY DEF Phases, Ended
    <2>3. EpochActiveInv(p, w, e0)
      OBVIOUS
    <2>4. /\ w.d.trial \in BOOLEAN /\ u.back \in BOOLEAN /\ u.te = p.te /\ u.relaunchDue \subseteq DOMAIN p.nodes
          /\ \A l \in Launches : Info[l].kind = "relaunch" => e0.eng[l].life = "absent"
      BY ONLY <1>0, <2>3 DEF EpochActiveInv, u
    <2>5. \A l \in Launches : Info[l].kind = "relaunch" => e4.eng[l].life = "absent"
      BY ONLY <1>3, <2>4
    <2> QED
      BY ONLY <1>0, <1>2, <1>2b, <1>3, <2>1, <2>2, <2>3, <2>4, <2>5, EpochActiveChange DEF u
  <1>5. /\ WorldShape(c.w) /\ c.w.d = w4.d /\ c.err \in BOOLEAN
        /\ EnvInv(ec) /\ EnvGstEq(e4, ec) /\ ec.cmds = e4.cmds /\ ec.eng = e4.eng
    <2>1. \A h \in Hosts(u) : \A l \in Launches :
            Info[l].host = h /\ Info[l].epoch \in (retired \cup (IF ScopesOn(u.targets, h) = {} THEN {u.te} ELSE {}))
            => e4.eng[l].life \notin {"serving", "draining"}
      <3>1. \A i \in 1..Len(w4.d.u.nodes) : e4.eng[w4.d.u.nodes[i].launch].life \in {"absent", "stopped", "exited"}
        BY ONLY <1>2, <1>3
      <3>2. w4.d.u.nodes = u.nodes /\ w4.d.u.targets = u.targets /\ w4.d.u.te = u.te /\ w4.d.u.bystanders = u.bystanders
        BY ONLY <1>2, <1>3
      <3>3. \A h \in Hosts(w4.d.u) : \A l \in Launches :
              Info[l].host = h /\ Info[l].epoch \in ({ep \in PreviousEpochs(w4.d.u) : BystandersOf(w4.d.u, ep) = << >>} \cup (IF ScopesOn(w4.d.u.targets, h) = {} THEN {w4.d.u.te} ELSE {}))
              => e4.eng[l].life \notin {"serving", "draining"}
        BY <1>4, <3>1, EpochCommitClaimSafe
      <3> QED
        BY ONLY <1>eqret, <3>2, <3>3 DEF Hosts, PreviousEpochs, BystandersOf
    <2>2. \A i \in 1..Len(Sorted(Hosts(u))) : \A l \in Launches :
            Info[l].host = Sorted(Hosts(u))[i]
            /\ Info[l].epoch \in (retired \cup (IF ScopesOn(u.targets, Sorted(Hosts(u))[i]) = {} THEN {u.te} ELSE {}))
            => e4.eng[l].life \notin {"serving", "draining"}
      BY ONLY <1>1, <2>1
    <2>3. c = ClaimHosts(w4, Sorted(Hosts(u)), u.te, u.targets, retired, << >>)
      BY ONLY <1>2, <1>3, <1>eqc DEF ClaimEverywhere, U, Hosts
    <2> QED
      BY ONLY <1>1, <1>3, <1>eqe4, <1>eqec, <2>2, <2>3, ClaimHostsProp
  <1>6. /\ WorldShape(s.w) /\ s.w.d = c.w.d /\ s.err \in BOOLEAN
        /\ EnvInv(es) /\ EnvGstEq(ec, es) /\ es.cmds = ec.cmds /\ es.eng = ec.eng
    <2>1. \A ep \in shared : \A h \in Hosts(u) : \A l \in Launches :
            Info[l].host = h /\ ScopesOn(BystandersOf(u, ep), h) = {} /\ Info[l].epoch = ep
            => ec.eng[l].life \notin {"serving", "draining"}
      <3>1. \A i \in 1..Len(w4.d.u.nodes) : e4.eng[w4.d.u.nodes[i].launch].life \in {"absent", "stopped", "exited"}
        BY ONLY <1>2, <1>3
      <3>2. w4.d.u.nodes = u.nodes /\ w4.d.u.targets = u.targets /\ w4.d.u.te = u.te /\ w4.d.u.bystanders = u.bystanders
        BY ONLY <1>2, <1>3
      <3>3. \A ep \in (PreviousEpochs(w4.d.u) \ {ep0 \in PreviousEpochs(w4.d.u) : BystandersOf(w4.d.u, ep0) = << >>}) :
              \A h \in Hosts(w4.d.u) : \A l \in Launches :
                Info[l].host = h /\ ScopesOn(BystandersOf(w4.d.u, ep), h) = {} /\ Info[l].epoch = ep
                => e4.eng[l].life \notin {"serving", "draining"}
        BY <1>4, <3>1, EpochCommitClaimSafe
      <3> QED
        BY ONLY <1>5, <1>eqret, <1>eqsh, <3>2, <3>3 DEF Hosts, PreviousEpochs, BystandersOf
    <2>2. /\ IsSeq(c.w.d.u.nodes) /\ IsSeq(c.w.d.u.targets) /\ IsSeq(c.w.d.u.bystanders)
          /\ (\A i \in 1..Len(c.w.d.u.nodes) : c.w.d.u.nodes[i].host \in Nat)
          /\ (\A j \in 1..Len(c.w.d.u.targets) : c.w.d.u.targets[j].host \in Nat)
          /\ (\A k \in 1..Len(c.w.d.u.bystanders) : c.w.d.u.bystanders[k].host \in Nat)
          /\ Hosts(c.w.d.u) = Hosts(u) /\ \A ep : BystandersOf(c.w.d.u, ep) = BystandersOf(u, ep)
      <3>1. /\ \A i \in 1..Len(u.nodes) : u.nodes[i].host \in Nat
            /\ \A j \in 1..Len(u.targets) : u.targets[j].host \in Nat
            /\ \A k \in 1..Len(u.bystanders) : u.bystanders[k].host \in Nat
        BY EpochNodeLaunchProps
      <3>2. IsSeq(u.nodes) /\ IsSeq(u.targets) /\ IsSeq(u.bystanders)
        BY DEF EpochActiveInv, PlanOk
      <3>3. c.w.d.u.nodes = u.nodes /\ c.w.d.u.targets = u.targets /\ c.w.d.u.bystanders = u.bystanders
        BY ONLY <1>2, <1>3, <1>5
      <3> QED
        BY ONLY <3>1, <3>2, <3>3 DEF Hosts, BystandersOf
    <2> QED
      BY ONLY <1>1, <1>5, <1>eqec, <1>eqs, <1>eqes, <2>1, <2>2, ReleaseSharedProp
  <1>7. /\ WorldShape(wg) /\ wg.d = s.w.d /\ EnvInv(eg) /\ EnvGstEq(es, eg) /\ eg.eng = es.eng
        /\ \A l \in Launches :
              /\ Len(es.cmds[l]) <= Len(eg.cmds[l])
              /\ (\A j \in 1..Len(es.cmds[l]) : eg.cmds[l][j] = es.cmds[l][j])
              /\ (\A j \in (Len(es.cmds[l]) + 1)..Len(eg.cmds[l]) : eg.cmds[l][j].k = "grow")
    <2>1. IsSeq(u.targets) /\ \A j \in 1..Len(u.targets) : u.targets[j].launch \in Launches
      BY EpochNodeLaunchProps DEF EpochActiveInv
    <2> QED
      BY ONLY <1>6, <1>eqes, <1>eqwg, <1>eqeg, <2>1, GrowOnProp
  <1>8. EpochNoGenCmds(eg) /\ Committed(w) = wg
    <2>0. EpochNoGenCmds(es)
      <3>1. EpochEnv(p, e4)
        BY ONLY <1>4, Zenon DEF EpochActiveInv
      <3> QED
        BY ONLY <1>5, <1>6, <3>1 DEF EpochEnv, EpochNoGenCmds
    <2>1. \A l \in Launches : Len(es.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(es.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY ONLY <1>6, <1>7, IsSeqLen DEF EnvInv, EnvType
    <2>2. EpochNoGenCmds(eg)
      BY ONLY <1>7, <2>0, <2>1 DEF EpochNoGenCmds
    <2>3. Committed(w) = wg
      BY ONLY <1>2b, <1>eq1, <1>eq2, <1>eq3, <1>eq4, <1>eqret, <1>eqsh, <1>eqc, <1>eqs, <1>eqwg DEF Committed, U, u
    <2> QED
      BY ONLY <2>2, <2>3
  <1>9. EpochActiveInv(p, wg, eg)
    <2>0. EpochEnv(p, e4)
      BY ONLY <1>4, Zenon DEF EpochActiveInv
    <2>1. EpochEnv(p, eg)
      BY ONLY <1>5, <1>6, <1>7, <1>8, <2>0 DEF EpochEnv, EnvGstEq
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <2>1, EpochActiveSameDEng
  <1> QED
    BY ONLY <1>2, <1>3, <1>5, <1>6, <1>7, <1>8, <1>9, <1>eqeg

LEMMA EpochSwitchProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "preparing"
  PROVE  LET w1 == Switch(w)
             e1 == Deliver(env0, w1.out)
         IN EpochActiveInv(p, w1, e1) /\ w1.d.u.phase = "switching"
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             w0 == Enter(w, "switching")
             w1 == SetU(w0, "switchBegan", TRUE)
             w2 == PromoteTargets(w1, u.targets)
             e2 == Deliver(env0, w2.out)
  <1> HIDE DEF w0, w1, w2, e2
  <1>eq0. w0 = Enter(w, "switching") BY ONLY DEF w0
  <1>eq1. w1 = SetU(w0, "switchBegan", TRUE) BY ONLY DEF w1
  <1>eq2. w2 = PromoteTargets(w1, u.targets) BY ONLY DEF w2
  <1>eqe2. e2 = Deliver(env0, w2.out) BY ONLY DEF e2
  <1>0. WorldShape(w) /\ w.d.active = TRUE /\ w.d.ended = << >>
        /\ ~u.back /\ u.back \in BOOLEAN /\ u.form = "epoch" /\ u.te = p.te /\ u.retire = {}
        /\ w.d.trial \in BOOLEAN /\ u.relaunchDue \subseteq DOMAIN p.nodes
    BY DEF EpochActiveInv, Ended
  <1>1. WorldShape(w1) /\ w1.out = w.out
        /\ w1.d.active = TRUE /\ w1.d.ended = << >> /\ w1.d.trial = w.d.trial
        /\ w1.d.u.phase = "switching" /\ w1.d.u.acked = {} /\ w1.d.u.switchBegan = TRUE
        /\ w1.d.u.form = u.form /\ w1.d.u.back = u.back /\ w1.d.u.te = u.te
        /\ w1.d.u.retire = u.retire /\ w1.d.u.nodes = u.nodes /\ w1.d.u.targets = u.targets
        /\ w1.d.u.bystanders = u.bystanders /\ w1.d.u.launches = u.launches
        /\ w1.d.u.relaunchDue = u.relaunchDue
    <2>0a. /\ "switchBegan" \in UpdateFields /\ "form" \in UpdateFields /\ "back" \in UpdateFields
           /\ "te" \in UpdateFields /\ "retire" \in UpdateFields /\ "nodes" \in UpdateFields
      BY ONLY UpdateFieldsMem, Zenon
    <2>0b. /\ "phase" \in UpdateFields /\ "acked" \in UpdateFields /\ "targets" \in UpdateFields
           /\ "bystanders" \in UpdateFields /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
      BY ONLY UpdateFieldsMem, Zenon
    <2>1. WorldShape(w0) /\ w0.out = w.out /\ w0.d.active = TRUE /\ w0.d.ended = << >>
          /\ w0.d.trial = w.d.trial /\ w0.d.u.phase = "switching" /\ w0.d.u.acked = {}
          /\ w0.d.u.form = u.form /\ w0.d.u.back = u.back /\ w0.d.u.te = u.te
          /\ w0.d.u.retire = u.retire /\ w0.d.u.nodes = u.nodes /\ w0.d.u.targets = u.targets
          /\ w0.d.u.bystanders = u.bystanders /\ w0.d.u.launches = u.launches
          /\ w0.d.u.relaunchDue = u.relaunchDue
      <3>1. WorldShape(w0) /\ w0.out = w.out /\ w0.d.active = TRUE /\ w0.d.ended = << >>
            /\ w0.d.trial = w.d.trial /\ w0.d.u.phase = "switching" /\ w0.d.u.acked = {}
            /\ w0.d.u.form = u.form /\ w0.d.u.back = u.back /\ w0.d.u.te = u.te
            /\ w0.d.u.retire = u.retire /\ w0.d.u.nodes = u.nodes
        BY ONLY <1>0, <1>eq0, <2>0a, EnterProp DEF u
      <3>2. w0.d.u.targets = u.targets /\ w0.d.u.bystanders = u.bystanders
            /\ w0.d.u.launches = u.launches /\ w0.d.u.relaunchDue = u.relaunchDue
        BY ONLY <1>0, <1>eq0, <2>0b, EnterProp DEF u
      <3> QED
        BY ONLY <3>1, <3>2
    <2>2. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = TRUE /\ w1.d.ended = << >>
          /\ w1.d.trial = w.d.trial /\ w1.d.u.switchBegan = TRUE
          /\ w1.d.u.form = u.form /\ w1.d.u.back = u.back /\ w1.d.u.te = u.te
          /\ w1.d.u.retire = u.retire /\ w1.d.u.nodes = u.nodes
      BY ONLY <2>1, <1>eq1, <2>0a, SetUProp
    <2>3. w1.d.u.phase = "switching" /\ w1.d.u.acked = {} /\ w1.d.u.targets = u.targets
          /\ w1.d.u.bystanders = u.bystanders /\ w1.d.u.launches = u.launches
          /\ w1.d.u.relaunchDue = u.relaunchDue
      BY ONLY <2>1, <1>eq1, <2>0a, <2>0b, SetUProp
    <2> QED
      BY ONLY <2>2, <2>3
  <1>2. /\ WorldShape(w2) /\ w2.d = w1.d /\ EnvInv(e2) /\ EnvGstEq(e0, e2) /\ e2.eng = e0.eng
        /\ \A l \in Launches :
              /\ Len(e0.cmds[l]) <= Len(e2.cmds[l])
              /\ (\A j \in 1..Len(e0.cmds[l]) : e2.cmds[l][j] = e0.cmds[l][j])
              /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e2.cmds[l]) : e2.cmds[l][j].k = "promote")
    <2>1. EnvInv(e0) /\ IsSeq(u.targets) /\ \A j \in 1..Len(u.targets) : u.targets[j].launch \in Launches
      BY EpochNodeLaunchProps DEF EpochActiveInv, EpochEnv
    <2> QED
      BY ONLY <1>1, <1>eq2, <1>eqe2, <2>1, EpochCmdFoldProp DEF e0
  <1>3. EpochNoGenCmds(e2) /\ Switch(w) = w2
    <2>0. EnvInv(e0) /\ EpochNoGenCmds(e0) /\ u.form = "epoch"
      BY DEF EpochActiveInv, EpochEnv
    <2>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(e2.cmds[l]) \in Nat
      <3> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(e2.cmds[l]) \in Nat
        OBVIOUS
      <3> QED
        BY ONLY <1>2, <2>0, IsSeqLen DEF EnvInv, EnvType
    <2>2. EpochNoGenCmds(e2)
      BY ONLY <1>2, <2>0, <2>1 DEF EpochNoGenCmds
    <2>3. Switch(w) = w2
      BY ONLY <1>eq0, <1>eq1, <1>eq2, <2>0 DEF Switch, U, u
    <2> QED
      BY ONLY <2>2, <2>3
  <1>4. EpochActiveInv(p, w2, e2)
    <2>1. EpochEnv(p, e2)
      <3>1. EpochEnv(p, e0)
        BY DEF EpochActiveInv
      <3> QED
        BY ONLY <1>2, <1>3, <3>1 DEF EpochEnv, EnvGstEq
    <2>2. "switching" \in Phases /\ ~Ended("switching")
      BY DEF Phases, Ended
    <2>3. EpochActiveInv(p, w, e0)
      OBVIOUS
    <2>4. \A l \in Launches : Info[l].kind = "relaunch" => e2.eng[l].life = "absent"
      BY ONLY <1>0, <1>2, <2>3 DEF EpochActiveInv, u
    <2> QED
      BY ONLY <1>0, <1>1, <1>2, <2>1, <2>2, <2>3, <2>4, EpochActiveChange DEF u
  <1> QED
    BY ONLY <1>1, <1>2, <1>3, <1>4, <1>eqe2

LEMMA EpochProgressSwitchProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         w.d.u.phase = "switching", ~w.d.u.back
  PROVE  LET w1 == ProgressSwitch(w)
             e1 == Deliver(env0, w1.out)
         IN EpochActiveInv(p, w1, e1)
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             w1 == IF ~u.draining /\ u.tserving = DOMAIN u.targets
                   THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
             e1 == Deliver(env0, w1.out)
  <1> HIDE DEF w1, e1
  <1>eq1. w1 = (IF ~u.draining /\ u.tserving = DOMAIN u.targets
                THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w) BY ONLY DEF w1
  <1>eqe1. e1 = Deliver(env0, w1.out) BY ONLY DEF e1
  <1>0. WorldShape(w) /\ u.form = "epoch" /\ PlanOk(p) /\ p.form = "epoch"
    BY DEF EpochActiveInv
  <1>1. EpochActiveInv(p, w1, e1) /\ w1.d.u.phase = "switching" /\ ~w1.d.u.back /\ w1.d.u.keeps = u.keeps
    <2>1. CASE ~u.draining /\ u.tserving = DOMAIN u.targets
      <3> DEFINE wd == SetU(w, "draining", TRUE)
      <3> HIDE DEF wd
      <3>eq. wd = SetU(w, "draining", TRUE) BY ONLY DEF wd
      <3>1. WorldShape(wd) /\ wd.out = w.out /\ EpochActiveInv(p, wd, e0)
            /\ wd.d.u.phase = "switching" /\ ~wd.d.u.back /\ wd.d.u.nodes = u.nodes /\ wd.d.u.keeps = u.keeps
        <4>0. /\ "draining" \in UpdateFields /\ "phase" \in UpdateFields /\ "back" \in UpdateFields
              /\ "nodes" \in UpdateFields /\ "keeps" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1. EpochActiveInv(p, w, Deliver(env0, w.out)) /\ u.phase = "switching" /\ ~u.back
          OBVIOUS
        <4>2. EpochActiveInv(p, wd, Deliver(env0, wd.out))
          BY ONLY <3>eq, <4>0, <4>1, EpochActiveSetU
        <4>3. WorldShape(wd) /\ wd.out = w.out /\ wd.d.u.phase = u.phase /\ wd.d.u.back = u.back
              /\ wd.d.u.nodes = u.nodes /\ wd.d.u.keeps = u.keeps
          BY ONLY <1>0, <3>eq, <4>0, SetUProp DEF u
        <4> QED
          BY ONLY <4>1, <4>2, <4>3 DEF e0
      <3>2. /\ WorldShape(w1) /\ w1.d = wd.d /\ EnvInv(e1) /\ EnvGstEq(e0, e1) /\ e1.eng = e0.eng
            /\ \A l \in Launches :
                  /\ Len(e0.cmds[l]) <= Len(e1.cmds[l])
                  /\ (\A j \in 1..Len(e0.cmds[l]) : e1.cmds[l][j] = e0.cmds[l][j])
                  /\ (\A j \in (Len(e0.cmds[l]) + 1)..Len(e1.cmds[l]) : e1.cmds[l][j].k = "drain")
        <4>1a. w1 = DrainNodes(wd)
          BY ONLY <1>eq1, <2>1, <3>eq
        <4>1b. EnvInv(e0)
          BY DEF EpochActiveInv, EpochEnv
        <4>1c. IsSeq(wd.d.u.nodes) /\ \A i \in 1..Len(wd.d.u.nodes) : wd.d.u.nodes[i].launch \in Launches
          <5>1. IsSeq(wd.d.u.nodes)
            BY ONLY <3>1 DEF EpochActiveInv
          <5>2. \A i \in 1..Len(wd.d.u.nodes) : wd.d.u.nodes[i].launch \in Launches
            BY <3>1, EpochNodeLaunchProps
          <5> QED
            BY ONLY <5>1, <5>2
        <4>1. w1 = DrainNodes(wd) /\ EnvInv(e0) /\ IsSeq(wd.d.u.nodes)
              /\ \A i \in 1..Len(wd.d.u.nodes) : wd.d.u.nodes[i].launch \in Launches
          BY ONLY <4>1a, <4>1b, <4>1c
        <4> QED
          BY ONLY <1>eqe1, <3>1, <4>1, DrainNodesProp DEF e0
      <3>3. EpochNoGenCmds(e1)
        <4>0. EnvInv(e0) /\ EpochNoGenCmds(e0)
          BY DEF EpochActiveInv, EpochEnv
        <4>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat
          <5> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(e1.cmds[l]) \in Nat
            OBVIOUS
          <5> QED
            BY ONLY <3>2, <4>0, IsSeqLen DEF EnvInv, EnvType
        <4> QED
          BY ONLY <3>2, <4>0, <4>1 DEF EpochNoGenCmds
      <3>4. EpochEnv(p, e1)
        <4>1. EpochEnv(p, e0)
          BY DEF EpochActiveInv
        <4> QED
          BY ONLY <3>2, <3>3, <4>1 DEF EpochEnv, EnvGstEq
      <3> QED
        BY ONLY <3>1, <3>2, <3>4, EpochActiveSameDEng
    <2>2. CASE ~(~u.draining /\ u.tserving = DOMAIN u.targets)
      <3>1. w1 = w /\ e1 = e0
        BY ONLY <1>eq1, <1>eqe1, <2>2 DEF e0
      <3> QED
        BY <3>1 DEF e0
    <2> QED
      BY <2>1, <2>2
  <1>2. CASE ~(w1.d.u.draining /\ w1.d.u.drained = DOMAIN w1.d.u.nodes)
    <2>1. ProgressSwitch(w) = w1
      BY ONLY <1>0, <1>eq1, <1>2 DEF ProgressSwitch, U, u
    <2> QED
      BY ONLY <1>1, <1>eqe1, <2>1
  <1>3. CASE w1.d.u.draining /\ w1.d.u.drained = DOMAIN w1.d.u.nodes
    <2> DEFINE w2 == SetRec(w1, u.te, "status", "trial")
               w2t == SetU(w2, "trialBegan", TRUE)
               w3 == Enter(w2t, "trial")
    <2> HIDE DEF w2, w2t, w3
    <2>eq2. w2 = SetRec(w1, u.te, "status", "trial") BY ONLY DEF w2
    <2>eq2t. w2t = SetU(w2, "trialBegan", TRUE) BY ONLY DEF w2t
    <2>eq3. w3 = Enter(w2t, "trial") BY ONLY DEF w3
    <2>1. EpochActiveInv(p, w3, e1) /\ w3.out = w1.out /\ w3.d.u.phase = "trial" /\ ~w3.d.u.back
          /\ w3.d.u.keeps = w1.d.u.keeps /\ w3.d.u.commitAsked = w1.d.u.commitAsked
          /\ w3.d.u.rollbackAsked = w1.d.u.rollbackAsked /\ w3.d.u.nodes = w1.d.u.nodes
      <3>0. /\ WorldShape(w1) /\ EpochEnv(p, e1) /\ w1.d.active = TRUE /\ w1.d.ended = << >>
            /\ w1.d.trial \in BOOLEAN /\ w1.d.u.back \in BOOLEAN /\ w1.d.u.form = "epoch" /\ w1.d.u.te = p.te
            /\ w1.d.u.retire = {} /\ w1.d.u.relaunchDue \subseteq DOMAIN p.nodes
            /\ \A l \in Launches : Info[l].kind = "relaunch" => e1.eng[l].life = "absent"
        BY ONLY <1>1 DEF EpochActiveInv, Ended
      <3>0a. /\ "trialBegan" \in UpdateFields /\ "form" \in UpdateFields /\ "back" \in UpdateFields
             /\ "te" \in UpdateFields /\ "retire" \in UpdateFields /\ "nodes" \in UpdateFields
             /\ "targets" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>0b. /\ "bystanders" \in UpdateFields /\ "launches" \in UpdateFields
             /\ "relaunchDue" \in UpdateFields /\ "keeps" \in UpdateFields
             /\ "commitAsked" \in UpdateFields /\ "rollbackAsked" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1. WorldShape(w2) /\ w2.out = w1.out /\ w2.d.active = w1.d.active /\ w2.d.ended = w1.d.ended
            /\ w2.d.trial = w1.d.trial /\ w2.d.u = w1.d.u
        BY ONLY <3>0, <2>eq2, SetRecProp
      <3>2. WorldShape(w2t) /\ w2t.out = w1.out /\ w2t.d.active = w1.d.active /\ w2t.d.ended = w1.d.ended
            /\ w2t.d.trial = w1.d.trial /\ w2t.d.u.form = w1.d.u.form /\ w2t.d.u.back = w1.d.u.back
            /\ w2t.d.u.te = w1.d.u.te /\ w2t.d.u.retire = w1.d.u.retire /\ w2t.d.u.nodes = w1.d.u.nodes
            /\ w2t.d.u.targets = w1.d.u.targets /\ w2t.d.u.bystanders = w1.d.u.bystanders
            /\ w2t.d.u.launches = w1.d.u.launches /\ w2t.d.u.relaunchDue = w1.d.u.relaunchDue
            /\ w2t.d.u.keeps = w1.d.u.keeps /\ w2t.d.u.commitAsked = w1.d.u.commitAsked
            /\ w2t.d.u.rollbackAsked = w1.d.u.rollbackAsked
        <4>1. WorldShape(w2t) /\ w2t.out = w1.out /\ w2t.d.active = w1.d.active /\ w2t.d.ended = w1.d.ended
              /\ w2t.d.trial = w1.d.trial /\ w2t.d.u.form = w1.d.u.form /\ w2t.d.u.back = w1.d.u.back
              /\ w2t.d.u.te = w1.d.u.te /\ w2t.d.u.retire = w1.d.u.retire /\ w2t.d.u.nodes = w1.d.u.nodes
              /\ w2t.d.u.targets = w1.d.u.targets
          BY ONLY <3>1, <2>eq2t, <3>0a, SetUProp
        <4>2. w2t.d.u.bystanders = w1.d.u.bystanders /\ w2t.d.u.launches = w1.d.u.launches
              /\ w2t.d.u.relaunchDue = w1.d.u.relaunchDue /\ w2t.d.u.keeps = w1.d.u.keeps
              /\ w2t.d.u.commitAsked = w1.d.u.commitAsked /\ w2t.d.u.rollbackAsked = w1.d.u.rollbackAsked
          BY ONLY <3>1, <2>eq2t, <3>0a, <3>0b, SetUProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3>3. WorldShape(w3) /\ w3.out = w1.out /\ w3.d.active = w1.d.active /\ w3.d.ended = w1.d.ended
            /\ w3.d.trial = w1.d.trial /\ w3.d.u.phase = "trial" /\ w3.d.u.acked = {}
            /\ w3.d.u.form = w1.d.u.form /\ w3.d.u.back = w1.d.u.back
            /\ w3.d.u.te = w1.d.u.te /\ w3.d.u.retire = w1.d.u.retire /\ w3.d.u.nodes = w1.d.u.nodes
            /\ w3.d.u.targets = w1.d.u.targets /\ w3.d.u.bystanders = w1.d.u.bystanders
            /\ w3.d.u.launches = w1.d.u.launches /\ w3.d.u.relaunchDue = w1.d.u.relaunchDue
            /\ w3.d.u.keeps = w1.d.u.keeps /\ w3.d.u.commitAsked = w1.d.u.commitAsked
            /\ w3.d.u.rollbackAsked = w1.d.u.rollbackAsked
        <4>1. WorldShape(w3) /\ w3.out = w1.out /\ w3.d.active = w1.d.active /\ w3.d.ended = w1.d.ended
              /\ w3.d.trial = w1.d.trial /\ w3.d.u.phase = "trial" /\ w3.d.u.acked = {}
              /\ w3.d.u.form = w1.d.u.form /\ w3.d.u.back = w1.d.u.back
              /\ w3.d.u.te = w1.d.u.te /\ w3.d.u.retire = w1.d.u.retire /\ w3.d.u.nodes = w1.d.u.nodes
              /\ w3.d.u.targets = w1.d.u.targets
          BY ONLY <3>2, <2>eq3, <3>0a, EnterProp
        <4>2. w3.d.u.bystanders = w1.d.u.bystanders /\ w3.d.u.launches = w1.d.u.launches
              /\ w3.d.u.relaunchDue = w1.d.u.relaunchDue /\ w3.d.u.keeps = w1.d.u.keeps
              /\ w3.d.u.commitAsked = w1.d.u.commitAsked /\ w3.d.u.rollbackAsked = w1.d.u.rollbackAsked
          BY ONLY <3>2, <2>eq3, <3>0b, EnterProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3>4. "trial" \in Phases /\ ~Ended("trial")
        BY DEF Phases, Ended
      <3> QED
        BY ONLY <1>1, <3>0, <3>3, <3>4, EpochActiveChange
    <2>2. CASE w3.d.u.rollbackAsked
      <3> DEFINE w3r == SetU(w3, "rollbackAsked", FALSE)
      <3> HIDE DEF w3r
      <3>eq. w3r = SetU(w3, "rollbackAsked", FALSE) BY ONLY DEF w3r
      <3>1. ProgressSwitch(w) = RollBack(w3r, 0) /\ 0 \in 0..Len(p.launches)
        <4>1. 0 \in 0..Len(p.launches)
          BY IsSeqLen DEF PlanOk
        <4> QED
          BY ONLY <1>0, <1>eq1, <1>3, <2>eq2, <2>eq2t, <2>eq3, <2>2, <3>eq, <4>1 DEF ProgressSwitch, U, u
      <3>2. EpochActiveInv(p, w3r, e1) /\ w3r.out = w1.out /\ w3r.d.u.phase = "trial"
        <4>0. "rollbackAsked" \in UpdateFields /\ "phase" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1. WorldShape(w3)
          BY ONLY <2>1 DEF EpochActiveInv
        <4>2. EpochActiveInv(p, w3r, Deliver(env0, w3r.out))
          BY ONLY <1>eqe1, <2>1, <3>eq, <4>0, EpochActiveSetU
        <4>3. w3r.out = w1.out /\ w3r.d.u.phase = "trial"
          BY ONLY <2>1, <3>eq, <4>0, <4>1, SetUProp
        <4> QED
          BY ONLY <1>eqe1, <4>2, <4>3
      <3> QED
        BY ONLY <1>0, <1>eqe1, <3>1, <3>2, EpochRollBackProp
    <2>3. CASE ~w3.d.u.rollbackAsked
      <3> DEFINE w4 == IF w3.d.u.keeps # "parked" THEN StopAll(SetU(w3, "prevStopped", TRUE), w3.d.u.nodes) ELSE w3
                 e4 == Deliver(env0, w4.out)
      <3> HIDE DEF w4, e4
      <3>eq4. w4 = (IF w3.d.u.keeps # "parked" THEN StopAll(SetU(w3, "prevStopped", TRUE), w3.d.u.nodes) ELSE w3) BY ONLY DEF w4
      <3>eqe4. e4 = Deliver(env0, w4.out) BY ONLY DEF e4
      <3>1. EpochActiveInv(p, w4, e4) /\ w4.d.u.phase = "trial" /\ ~w4.d.u.back
            /\ w4.d.u.commitAsked = w3.d.u.commitAsked
        <4>1. CASE w3.d.u.keeps # "parked"
          <5> DEFINE ws == SetU(w3, "prevStopped", TRUE)
          <5> HIDE DEF ws
          <5>eq. ws = SetU(w3, "prevStopped", TRUE) BY ONLY DEF ws
          <5>1. WorldShape(ws) /\ ws.out = w3.out /\ EpochActiveInv(p, ws, e1)
                /\ ws.d.u.commitAsked = w3.d.u.commitAsked /\ ws.d.u.nodes = w3.d.u.nodes
                /\ ws.d.u.phase = "trial" /\ ~ws.d.u.back
            <6>0. /\ "prevStopped" \in UpdateFields /\ "commitAsked" \in UpdateFields
                  /\ "nodes" \in UpdateFields /\ "phase" \in UpdateFields /\ "back" \in UpdateFields
              BY ONLY UpdateFieldsMem, Zenon
            <6>1. WorldShape(w3)
              BY ONLY <2>1 DEF EpochActiveInv
            <6>2. EpochActiveInv(p, ws, Deliver(env0, ws.out))
              BY ONLY <1>eqe1, <2>1, <5>eq, <6>0, EpochActiveSetU
            <6>3. WorldShape(ws) /\ ws.out = w3.out /\ ws.d.u.commitAsked = w3.d.u.commitAsked
                  /\ ws.d.u.nodes = w3.d.u.nodes /\ ws.d.u.phase = "trial" /\ ~ws.d.u.back
              BY ONLY <2>1, <5>eq, <6>0, <6>1, SetUProp
            <6> QED
              BY ONLY <1>eqe1, <2>1, <6>2, <6>3
          <5>2. /\ WorldShape(w4) /\ w4.d = ws.d /\ EnvInv(e4) /\ EnvGstEq(e1, e4) /\ e4.cmds = e1.cmds
                /\ (\A l \in Launches : e1.eng[l].life = "absent" => e4.eng[l].life = "absent")
            <6>1. w4 = StopAll(ws, w3.d.u.nodes) /\ EnvInv(e1) /\ IsSeq(w3.d.u.nodes)
                  /\ \A i \in 1..Len(w3.d.u.nodes) : w3.d.u.nodes[i].launch \in Launches
              BY <2>1, <3>eq4, <4>1, <5>eq, EpochNodeLaunchProps DEF EpochActiveInv, EpochEnv
            <6> QED
              BY ONLY <1>eqe1, <2>1, <3>eqe4, <5>1, <6>1, StopAllProp
          <5>3. EpochEnv(p, e4)
            <6>0. EpochEnv(p, e1)
              BY ONLY <5>1, Zenon DEF EpochActiveInv
            <6> QED
              BY ONLY <5>2, <6>0 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
          <5> QED
            BY ONLY <5>1, <5>2, <5>3, EpochActiveSameDStop
        <4>2. CASE w3.d.u.keeps = "parked"
          <5>1. w4 = w3 /\ e4 = e1
            BY ONLY <1>eqe1, <2>1, <3>eq4, <3>eqe4, <4>2
          <5> QED
            BY ONLY <2>1, <5>1
        <4> QED
          BY <4>1, <4>2
      <3>2. CASE w4.d.u.commitAsked
        <4> DEFINE w4c == SetU(w4, "commitAsked", FALSE)
        <4> HIDE DEF w4c
        <4>eq. w4c = SetU(w4, "commitAsked", FALSE) BY ONLY DEF w4c
        <4>1. ProgressSwitch(w) = Committed(w4c)
          BY ONLY <1>0, <1>1, <1>eq1, <1>3, <2>eq2, <2>eq2t, <2>eq3, <2>1, <2>3, <3>eq4, <3>2, <4>eq
             DEF ProgressSwitch, U, u
        <4>2. EpochActiveInv(p, w4c, e4) /\ w4c.out = w4.out /\ w4c.d.u.phase = "trial"
          <5>0. "commitAsked" \in UpdateFields /\ "phase" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>1. WorldShape(w4)
            BY ONLY <3>1 DEF EpochActiveInv
          <5>2. EpochActiveInv(p, w4c, Deliver(env0, w4c.out))
            BY ONLY <3>eqe4, <3>1, <4>eq, <5>0, EpochActiveSetU
          <5>3. w4c.out = w4.out /\ w4c.d.u.phase = "trial"
            BY ONLY <3>1, <4>eq, <5>0, <5>1, SetUProp
          <5> QED
            BY ONLY <3>eqe4, <5>2, <5>3
        <4> QED
          BY ONLY <1>0, <3>eqe4, <4>1, <4>2, EpochCommittedProp
      <3>3. CASE ~w4.d.u.commitAsked
        <4>1. ProgressSwitch(w) = w4
          BY ONLY <1>0, <1>1, <1>eq1, <1>3, <2>eq2, <2>eq2t, <2>eq3, <2>1, <2>3, <3>eq4, <3>3
             DEF ProgressSwitch, U, u
        <4> QED
          BY ONLY <3>1, <3>eqe4, <4>1
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <2>2, <2>3
  <1> QED
    BY <1>2, <1>3

LEMMA EpochProgressProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         ~Ended(w.d.u.phase)
  PROVE  EpochActiveInv(p, Progress(w), Deliver(env0, Progress(w).out))
  <1>1. CASE w.d.u.phase = "preparing" /\ Prepared(w.d.u)
    <2>1. Progress(w) = Switch(w)
      BY
    <1>1 DEF Progress, U
    <2> QED
      BY
    <1>1, <2>1, EpochSwitchProp
  <1>2. CASE w.d.u.phase = "preparing" /\ ~Prepared(w.d.u)
    <2>1. Progress(w) = w
      BY
    <1>2 DEF Progress, U
    <2> QED
      BY
    <2>1
  <1>3. CASE w.d.u.phase = "switching" /\ ~w.d.u.back
    <2>1. Progress(w) = ProgressSwitch(w)
      BY
    <1>3 DEF Progress, U
    <2> QED
      BY
    <1>3, <2>1, EpochProgressSwitchProp
  <1>4. CASE w.d.u.phase = "switching" /\ w.d.u.back
    <2>1. Progress(w) = ProgressRollback(w)
      BY
    <1>4 DEF Progress, U
    <2> QED
      BY
    <1>4, <2>1, EpochProgressRollbackProp
  <1>5. CASE w.d.u.phase = "trial"
    <2>1. Progress(w) = w
      BY
    <1>5 DEF Progress, U
    <2> QED
      BY
    <2>1
  <1> QED
    BY
  <1>1, <1>2, <1>3, <1>4, <1>5 DEF EpochActiveInv, Phases, Ended
=============================================================================
