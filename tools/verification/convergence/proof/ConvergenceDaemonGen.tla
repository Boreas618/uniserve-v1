------------------------ MODULE ConvergenceDaemonGen -------------------------
(***************************************************************************)
(* Part 2 of generation-mode daemon proofs: `Wake` event handling,         *)
(* `GenSettleToIndInv`, and the step theorems (`StepApplyGen`,             *)
(* `StepDecideGen`, `StepWakeGen`, `StepRelaunchGen`).                     *)
(***************************************************************************)
EXTENDS ConvergenceDaemonGen1

USE Assumptions DEF Design

-----------------------------------------------------------------------------
(* Generation event processing in Wake.                                    *)

GenEventOk(p, p0, e0, ev) ==
    LET GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
    IN /\ ev.k \in {"hello", "report", "exit"}
       /\ ev.launch \in Launches
       /\ ev.k = "report" =>
             /\ ev.r.k # "room_wanted"
             /\ (ev.r.k = "prepared" => ev.r.g = 2)
             /\ (p0 = "preparing" =>
                   /\ ev.r.k # "rolled_back"
                   /\ (ev.launch \in GN /\ ev.r.k = "prepared" =>
                         e0.eng[ev.launch].numbered = 2
                         /\ (AliveEnv(e0, ev.launch) => e0.eng[ev.launch].gst = "prepared")))
             /\ (p0 \in {"switching", "trial"} =>
                   (ev.launch \in GN /\ ev.r.k = "rolled_back" => GenDoneEnv(e0, ev.launch)))
       /\ ev.k = "exit" => ~AliveEnv(e0, ev.launch)

GenStepOp(w, ev) ==
    IF Ended(U(w).phase) THEN w
    ELSE CASE ev.k = "hello" -> Hello(w, ev.host, ev.launch, ev.build)
           [] ev.k = "report" -> ReportArrived(w, ev.host, ev.launch, ev.r)
           [] ev.k = "exit" -> Exit(w, ev.host, ev.launch)

LEMMA GenOneEventProp ==
  ASSUME NEW env0, EnvInv(env0), NEW p, PlanOk(p), p.form = "generation",
         NEW p0 \in {"preparing", "switching", "trial"},
         NEW w, GenActiveInv(p, w, Deliver(env0, w.out)), Deliver(env0, w.out).eng = env0.eng,
         NEW ev, GenEventOk(p, p0, env0, ev),
         p0 = "preparing" => w.d.u.phase \in {"preparing", "abandoned"},
         p0 \in {"switching", "trial"} =>
            w.d.u.phase \in {"switching", "trial", "rolled_back"} /\ OnlyRollbackAdded(env0, Deliver(env0, w.out))
  PROVE  /\ GenActiveInv(p, GenStepOp(w, ev), Deliver(env0, GenStepOp(w, ev).out))
         /\ Deliver(env0, GenStepOp(w, ev).out).eng = Deliver(env0, w.out).eng
         /\ (p0 = "preparing" => GenStepOp(w, ev).d.u.phase \in {"preparing", "abandoned"})
         /\ (p0 \in {"switching", "trial"} =>
               GenStepOp(w, ev).d.u.phase \in {"switching", "trial", "rolled_back"}
               /\ OnlyRollbackAdded(env0, Deliver(env0, GenStepOp(w, ev).out)))
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
             step ==
               IF Ended(U(w).phase) THEN w
               ELSE CASE ev.k = "hello" -> Hello(w, ev.host, ev.launch, ev.build)
                      [] ev.k = "report" -> ReportArrived(w, ev.host, ev.launch, ev.r)
                      [] ev.k = "exit" -> Exit(w, ev.host, ev.launch)
             e1 == Deliver(env0, step.out)
  <1> HIDE DEF step, e1
  <1> SUFFICES /\ GenActiveInv(p, step, e1)
               /\ e1.eng = e0.eng
               /\ (p0 = "preparing" => step.d.u.phase \in {"preparing", "abandoned"})
               /\ (p0 \in {"switching", "trial"} =>
                     step.d.u.phase \in {"switching", "trial", "rolled_back"} /\ OnlyRollbackAdded(env0, e1))
    BY Zenon DEF step, GenStepOp, e1, e0
  <1>0. WorldShape(w)
    BY DEF GenActiveInv
  <1>0inv. GenActiveInv(p, w, e0)
    BY DEF e0
  <1>0g. /\ EnvInv(env0) /\ PlanOk(p) /\ p.form = "generation"
         /\ p0 \in {"preparing", "switching", "trial"}
         /\ GenActiveInv(p, w, e0) /\ e0.eng = env0.eng /\ GenEventOk(p, p0, env0, ev)
         /\ (p0 = "preparing" => u.phase \in {"preparing", "abandoned"})
         /\ (p0 \in {"switching", "trial"} =>
               u.phase \in {"switching", "trial", "rolled_back"} /\ OnlyRollbackAdded(env0, e0))
    BY DEF e0, u
  <1>1. CASE Ended(u.phase)
    <2>1. step = w /\ e1 = e0
      BY ONLY <1>1 DEF step, e1, e0, U, u
    <2> QED
      BY <2>1 DEF e0
  <1>2. CASE ~Ended(u.phase) /\ ev.k = "hello"
    <2>0. step = Hello(w, ev.host, ev.launch, ev.build)
      BY ONLY <1>2, Zenon DEF step, U, u
    <2>1. step = w /\ e1 = e0
      BY <2>0 DEF Hello, U, GenActiveInv, e1, e0
    <2> QED
      BY <2>1 DEF e0
  <1>3. CASE ~Ended(u.phase) /\ ev.k = "report"
    <2>0a. step = ReportArrived(w, ev.host, ev.launch, ev.r)
      BY ONLY <1>3, Zenon DEF step, U, u
    <2> DEFINE at == NodeOf(u, ev.host, ev.launch)
    <2>0. /\ ~at.target /\ at.i \in 0..Len(u.nodes)
          /\ (at.i # 0 => at.i \in DOMAIN p.nodes /\ u.nodes[at.i].launch = ev.launch
                          /\ p.nodes[at.i].launch = ev.launch /\ ev.launch \in GN)
      <3>1a. IsSeq(u.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ Len(u.nodes) = Len(p.nodes)
             /\ \A k \in 1..Len(u.nodes) : u.nodes[k].launch = p.nodes[k].launch
        BY GenNodeLaunchProps
      <3>1b. u.form = "generation"
        BY ONLY <1>0inv DEF GenActiveInv, u
      <3>1. IsSeq(u.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ Len(u.nodes) = Len(p.nodes)
            /\ u.form = "generation" /\ \A k \in DOMAIN p.nodes : u.nodes[k].launch = p.nodes[k].launch
        BY ONLY <3>1a, <3>1b
      <3>2. ~at.target /\ at.i \in 0..Len(u.nodes) /\ (at.i # 0 => u.nodes[at.i].launch = ev.launch)
        BY ONLY <3>1, NodeOfProp DEF at, u
      <3> QED
        BY ONLY <3>1, <3>2 DEF GN
    <2>0b. ev.r.k # "room_wanted" /\ u.form = "generation" /\ at = NodeOf(w.d.u, ev.host, ev.launch)
      BY <1>3 DEF GenEventOk, GenActiveInv, at, u
    <2> HIDE DEF at
    <2>1. CASE at.i = 0
      <3>1. step = w /\ e1 = e0
        BY ONLY <2>0a, <2>0b, <2>1 DEF ReportArrived, RefuseRoom, U, e1, e0
      <3> QED
        BY <3>1 DEF e0
    <2>2. CASE at.i # 0
      <3> DEFINE i == at.i
      <3>0. step = GenerationReport(w, i, ev.r)
        BY ONLY <2>0a, <2>0b, <2>0, <2>2 DEF ReportArrived, AsksRoom, U, i
      <3>1. CASE u.phase = "preparing"
        <4>0. p0 = "preparing"
          BY <3>1
        <4>1. CASE ev.r.k = "prepared"
          <5> DEFINE ns1 == [u.nodes EXCEPT ![i].gen = ev.r.g]
                     w1a == SetU(w, "nodes", ns1)
                     w1 == SetU(w1a, "acked", u.acked \cup {i})
          <5> HIDE DEF ns1, w1a, w1
          <5>0. ev.r.g = 2
            BY <1>3, <4>1 DEF GenEventOk
          <5>1a. WorldShape(w1a) /\ w1a.out = w.out /\ w1a.d.active = w.d.active
                 /\ w1a.d.ended = w.d.ended /\ w1a.d.trial = w.d.trial /\ w1a.d.retire = w.d.retire
                 /\ w1a.d.u.nodes = ns1 /\ w1a.d.u.form = u.form /\ w1a.d.u.relaunchDue = u.relaunchDue
                 /\ w1a.d.u.back = u.back /\ w1a.d.u.phase = u.phase /\ w1a.d.u.acked = u.acked
            BY ONLY <1>0, GenSetU DEF w1a, u
          <5>1b. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = w.d.active
                 /\ w1.d.ended = w.d.ended /\ w1.d.trial = w.d.trial /\ w1.d.retire = w.d.retire
                 /\ w1.d.u.acked = u.acked \cup {i} /\ w1.d.u.nodes = ns1
                 /\ w1.d.u.form = u.form /\ w1.d.u.relaunchDue = u.relaunchDue
                 /\ w1.d.u.back = u.back /\ w1.d.u.phase = u.phase
            BY ONLY <5>1a, GenSetU DEF w1
          <5>1. step = w1 /\ w1.out = w.out /\ e1 = e0 /\ ev.r.g = 2
            <6>1. w1a = SetU(w, "nodes", ns1) /\ w1 = SetU(w1a, "acked", u.acked \cup {i})
              BY ONLY DEF w1a, w1
            <6> QED
              BY ONLY <3>0, <3>1, <4>1, <5>0, <5>1b, <6>1 DEF GenerationReport, U, u, ns1, e1, e0
          <5>2. IsSeq(ns1) /\ Len(ns1) = Len(p.nodes)
                /\ \A k \in 1..Len(p.nodes) : ns1[k] = IF k = i THEN [u.nodes[i] EXCEPT !.gen = 2] ELSE u.nodes[k]
            <6>1. IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes) /\ i \in 1..Len(u.nodes)
              BY <2>0, <2>2, GenNodeLaunchProps
            <6> QED
              BY ONLY <5>0, <6>1, IsSeqExcept DEF ns1
          <5>3. \A k \in DOMAIN p.nodes :
                  /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN ns1[k]
                  /\ ns1[k].launch = p.nodes[k].launch
                  /\ ns1[k].host = p.nodes[k].host
                  /\ ns1[k].epoch = p.nodes[k].epoch
                  /\ (k = i => ns1[k].gen = 2)
                  /\ (k # i => ns1[k] = u.nodes[k])
            <6>1. DOMAIN p.nodes = 1..Len(p.nodes)
              BY IsSeqLen DEF PlanOk
            <6>2. \A k \in DOMAIN p.nodes :
                    /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN u.nodes[k]
                    /\ u.nodes[k].launch = p.nodes[k].launch
                    /\ u.nodes[k].host = p.nodes[k].host
                    /\ u.nodes[k].epoch = p.nodes[k].epoch
              BY DEF GenActiveInv
            <6> QED
              BY ONLY <2>0, <2>2, <5>2, <6>1, <6>2
          <5>4. e0.eng[p.nodes[i].launch].numbered = 2
                /\ (AliveEnv(e0, p.nodes[i].launch) => e0.eng[p.nodes[i].launch].gst = "prepared")
            BY ONLY <1>0g, <1>3, <2>0, <2>2, <4>0, <4>1 DEF GenEventOk, AliveEnv, GN
          <5>5. GenActiveInv(p, w1, e0)
            <6>0. /\ (\A k \in u.acked : k \in DOMAIN p.nodes => u.nodes[k].gen = 2)
                  /\ (\A k \in u.acked : k \in DOMAIN p.nodes =>
                        e0.eng[p.nodes[k].launch].numbered = 2
                        /\ (AliveEnv(e0, p.nodes[k].launch) => e0.eng[p.nodes[k].launch].gst = "prepared"))
              BY ONLY <1>0inv, <3>1, Zenon DEF GenActiveInv, u
            <6>1. /\ (\A k \in w1.d.u.acked : k \in DOMAIN p.nodes => w1.d.u.nodes[k].gen = 2)
                  /\ (\A k \in w1.d.u.acked : k \in DOMAIN p.nodes =>
                        e0.eng[p.nodes[k].launch].numbered = 2
                        /\ (AliveEnv(e0, p.nodes[k].launch) => e0.eng[p.nodes[k].launch].gst = "prepared"))
              BY ONLY <2>0, <2>2, <5>1b, <5>3, <5>4, <6>0
            <6> QED
              BY ONLY <1>0inv, <3>1, <5>1b, <5>2, <5>3, <6>1 DEF GenActiveInv, u
          <5> QED
            BY ONLY <3>1, <4>0, <5>1, <5>1b, <5>5 DEF u
        <4>2. CASE ev.r.k = "prepare_failed" \/ IsFailure(ev.r)
          <5>1. step = Abandon(w) /\ e1 = Deliver(env0, Abandon(w).out)
            BY ONLY <3>0, <3>1, <4>2 DEF GenerationReport, U, u, IsFailure, e1
          <5> QED
            BY <3>1, <4>0, <5>1, GenAbandonProp DEF OnlyRollbackAdded, e0
        <4>3. CASE ev.r.k # "prepared" /\ ev.r.k # "prepare_failed" /\ ~IsFailure(ev.r)
          <5>1. step = w /\ e1 = e0
            BY ONLY <3>0, <3>1, <4>3 DEF GenerationReport, U, u, e1, e0
          <5> QED
            BY <5>1 DEF e0
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>2. CASE u.phase \in {"switching", "trial"}
        <4>0. p0 \in {"switching", "trial"} /\ EnvInv(env0)
          BY <3>2 DEF GenActiveInv
        <4>1. CASE u.phase = "switching" /\ ~u.back /\ ev.r.k = "switched"
          <5>1. step = SetU(w, "acked", u.acked \cup {i})
            BY ONLY <3>0, <4>1 DEF GenerationReport, U, u
          <5>2. WorldShape(step) /\ step.out = w.out /\ e1 = e0 /\ step.d.active = w.d.active
                /\ step.d.ended = w.d.ended /\ step.d.trial = w.d.trial /\ step.d.retire = w.d.retire
                /\ step.d.u.form = u.form /\ step.d.u.relaunchDue = u.relaunchDue
                /\ step.d.u.back = u.back /\ step.d.u.phase = u.phase /\ step.d.u.nodes = u.nodes
            BY ONLY <1>0, <5>1, GenSetU DEF u, e1, e0
          <5>3. GenActiveInv(p, step, e1)
            BY ONLY <1>0inv, <4>1, <5>2 DEF GenActiveInv, u
          <5> QED
            BY ONLY <1>0g, <3>2, <4>0, <5>2, <5>3 DEF u
        <4>2. CASE ((u.phase = "switching" /\ ~u.back) \/ u.phase = "trial") /\ ev.r.k = "rolled_back"
          <5>1. step = RollBack(w, i) /\ e1 = Deliver(env0, RollBack(w, i).out)
            BY ONLY <3>0, <4>2 DEF GenerationReport, U, u, e1
          <5>2. GenDoneEnv(env0, p.nodes[i].launch)
            BY ONLY <1>0g, <1>3, <2>0, <2>2, <4>0, <4>2 DEF GenEventOk, GN
          <5>2b. p.nodes[i].launch \in Launches /\ EnvInv(e0)
            BY ONLY <1>0g, <2>0, <2>2 DEF GenActiveInv, GenEventOk
          <5>3. GenDoneEnv(e0, p.nodes[i].launch)
            BY ONLY <1>0g, <4>0, <5>2, <5>2b, GenDoneMono
          <5>4. /\ GenActiveInv(p, step, e1) /\ step.d.u.phase \in {"switching", "rolled_back"}
                /\ OnlyRollbackAdded(e0, e1)
            BY <2>0, <2>2, <3>2, <5>1, <5>3, GenRollBackProp DEF e0
          <5>5. EnvInv(e0) /\ EnvInv(e1)
            BY <5>4 DEF GenActiveInv
          <5> QED
            BY <4>0, <5>4, <5>5, OnlyRollbackTrans DEF OnlyRollbackAdded, e0
        <4>3. CASE u.phase = "switching" /\ u.back /\ ev.r.k = "rolled_back"
          <5>1. step = SetU(w, "acked", u.acked \cup {i})
            BY ONLY <3>0, <4>3 DEF GenerationReport, U, u
          <5>1b. WorldShape(step) /\ step.out = w.out /\ e1 = e0 /\ step.d.active = w.d.active
                 /\ step.d.ended = w.d.ended /\ step.d.trial = w.d.trial /\ step.d.retire = w.d.retire
                 /\ step.d.u.acked = u.acked \cup {i}
                 /\ step.d.u.form = u.form /\ step.d.u.relaunchDue = u.relaunchDue
                 /\ step.d.u.back = u.back /\ step.d.u.phase = u.phase /\ step.d.u.nodes = u.nodes
            BY ONLY <1>0, <5>1, GenSetU DEF u, e1, e0
          <5>2. GenDoneEnv(env0, p.nodes[i].launch)
            BY ONLY <1>0g, <1>3, <2>0, <2>2, <4>0, <4>3 DEF GenEventOk, GN
          <5>2b. p.nodes[i].launch \in Launches /\ EnvInv(e0)
            BY ONLY <1>0g, <2>0, <2>2 DEF GenActiveInv, GenEventOk
          <5>3. GenDoneEnv(e0, p.nodes[i].launch)
            BY ONLY <1>0g, <4>0, <5>2, <5>2b, GenDoneMono
          <5>4. GenActiveInv(p, step, e1)
            BY ONLY <1>0inv, <2>0, <2>2, <4>3, <5>1b, <5>3 DEF GenActiveInv, u
          <5> QED
            BY ONLY <1>0g, <3>2, <4>0, <5>1b, <5>4 DEF u
        <4>4. CASE ((u.phase = "switching" /\ ~u.back) \/ u.phase = "trial") /\ IsFailure(ev.r)
          <5>1. step = RollBack(w, 0) /\ e1 = Deliver(env0, RollBack(w, 0).out)
            BY ONLY <3>0, <4>4 DEF GenerationReport, U, u, IsFailure, e1
          <5>2. 0 \notin 1..Len(p.nodes)
            BY IsSeqLen DEF PlanOk
          <5>3. /\ GenActiveInv(p, step, e1) /\ step.d.u.phase \in {"switching", "rolled_back"}
                /\ OnlyRollbackAdded(e0, e1)
            BY <3>2, <5>1, <5>2, GenRollBackProp DEF e0
          <5>4. EnvInv(e0) /\ EnvInv(e1)
            BY <5>3 DEF GenActiveInv
          <5> QED
            BY <4>0, <5>3, <5>4, OnlyRollbackTrans DEF OnlyRollbackAdded, e0
        <4>5. CASE ~(u.phase = "switching" /\ ~u.back /\ ev.r.k = "switched")
                   /\ ~(((u.phase = "switching" /\ ~u.back) \/ u.phase = "trial") /\ ev.r.k = "rolled_back")
                   /\ ~(u.phase = "switching" /\ u.back /\ ev.r.k = "rolled_back")
                   /\ ~(((u.phase = "switching" /\ ~u.back) \/ u.phase = "trial") /\ IsFailure(ev.r))
          <5>1. step = w /\ e1 = e0
            BY ONLY <3>0, <3>2, <4>5 DEF GenerationReport, U, u, e1, e0
          <5> QED
            BY <5>1 DEF e0
        <4> QED
          BY <4>1, <4>2, <4>3, <4>4, <4>5
      <3> QED
        BY <1>3, <3>1, <3>2 DEF GenActiveInv, Phases, Ended
    <2> QED
      BY <2>1, <2>2
  <1>4. CASE ~Ended(u.phase) /\ ev.k = "exit"
    <2>0a. step = Exit(w, ev.host, ev.launch)
      BY ONLY <1>4, Zenon DEF step, U, u
    <2> DEFINE at == NodeOf(u, ev.host, ev.launch)
    <2>0. /\ ~at.target /\ at.i \in 0..Len(u.nodes)
          /\ (at.i # 0 => at.i \in DOMAIN p.nodes /\ u.nodes[at.i].launch = ev.launch
                          /\ p.nodes[at.i].launch = ev.launch /\ ev.launch \in GN)
      <3>1a. IsSeq(u.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ Len(u.nodes) = Len(p.nodes)
             /\ \A k \in 1..Len(u.nodes) : u.nodes[k].launch = p.nodes[k].launch
        BY GenNodeLaunchProps
      <3>1b. u.form = "generation"
        BY ONLY <1>0inv DEF GenActiveInv, u
      <3>1. IsSeq(u.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ Len(u.nodes) = Len(p.nodes)
            /\ u.form = "generation" /\ \A k \in DOMAIN p.nodes : u.nodes[k].launch = p.nodes[k].launch
        BY ONLY <3>1a, <3>1b
      <3>2. ~at.target /\ at.i \in 0..Len(u.nodes) /\ (at.i # 0 => u.nodes[at.i].launch = ev.launch)
        BY ONLY <3>1, NodeOfProp DEF at, u
      <3> QED
        BY ONLY <3>1, <3>2 DEF GN
    <2>0b. u.form = "generation" /\ at = NodeOf(w.d.u, ev.host, ev.launch)
      BY DEF GenActiveInv, at, u
    <2> HIDE DEF at
    <2>1. CASE at.i = 0
      <3>1. step = w /\ e1 = e0
        BY ONLY <2>0a, <2>0b, <2>1 DEF Exit, U, e1, e0
      <3> QED
        BY <3>1 DEF e0
    <2>2. CASE at.i # 0
      <3>1. CASE u.phase = "preparing"
        <4>1. step = Abandon(w) /\ e1 = Deliver(env0, Abandon(w).out)
          BY ONLY <2>0a, <2>0b, <2>2, <3>1 DEF Exit, U, u, e1
        <4> QED
          BY <3>1, <4>1, GenAbandonProp DEF OnlyRollbackAdded, e0
      <3>2. CASE u.phase \in {"switching", "trial"}
        <4>0. p0 \in {"switching", "trial"}
          BY <3>2
        <4>1. step = RollBack(w, at.i) /\ e1 = Deliver(env0, RollBack(w, at.i).out)
          BY ONLY <2>0a, <2>0b, <2>2, <3>2 DEF Exit, U, u, e1
        <4>2. ~AliveEnv(e0, p.nodes[at.i].launch) /\ GenDoneEnv(e0, p.nodes[at.i].launch)
          BY ONLY <1>0g, <1>4, <2>0, <2>2 DEF GenEventOk, GenDoneEnv, AliveEnv
        <4>3. /\ GenActiveInv(p, step, e1) /\ step.d.u.phase \in {"switching", "rolled_back"}
              /\ OnlyRollbackAdded(e0, e1)
          BY <2>0, <2>2, <3>2, <4>1, <4>2, GenRollBackProp DEF e0
        <4>4. EnvInv(e0) /\ EnvInv(e1)
          BY <4>3 DEF GenActiveInv
        <4> QED
          BY <4>0, <4>3, <4>4, OnlyRollbackTrans DEF OnlyRollbackAdded, e0
      <3> QED
        BY <1>4, <3>1, <3>2 DEF GenActiveInv, Phases, Ended
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF GenEventOk

LEMMA GenEventsProp ==
  ASSUME NEW env0, EnvInv(env0), NEW p, PlanOk(p), p.form = "generation",
         NEW w0, w0.out = << >>, GenActiveInv(p, w0, env0),
         w0.d.u.phase \in {"preparing", "switching", "trial"},
         NEW es, IsSeq(es),
         \A i \in 1..Len(es) : GenEventOk(p, w0.d.u.phase, env0, es[i])
  PROVE  LET wf == Events(w0, es)
             ef == Deliver(env0, wf.out)
             p0 == w0.d.u.phase
         IN /\ GenActiveInv(p, wf, ef)
            /\ ef.eng = env0.eng
            /\ (p0 = "preparing" => wf.d.u.phase \in {"preparing", "abandoned"})
            /\ (p0 \in {"switching", "trial"} =>
                  wf.d.u.phase \in {"switching", "trial", "rolled_back"} /\ OnlyRollbackAdded(env0, ef))
  <1> DEFINE p0 == w0.d.u.phase
             StepOp(x, e) == GenStepOp(x, e)
  <1>0. IsSeq(es) /\ Len(es) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(es) |-> IF i = 0 THEN w0 ELSE StepOp(f[i - 1], es[i])]
                 /\ Fold(es, w0, StepOp) = f[Len(es)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY
    <1>0, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(es) |-> IF i = 0 THEN w0 ELSE StepOp(f[i - 1], es[i])]
                 /\ Fold(es, w0, StepOp) = f[Len(es)]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY
    <1>1a, IsaM("blast")
  <1>1b. f = [i \in 0..Len(es) |-> IF i = 0 THEN w0 ELSE StepOp(f[i - 1], es[i])]
    <2> HIDE DEF StepOp
    <2> QED
      BY ONLY
    <1>1, IsaM("blast")
  <1> DEFINE Q(k) ==
        k <= Len(es) =>
           LET ek == Deliver(env0, f[k].out)
           IN /\ GenActiveInv(p, f[k], ek)
              /\ ek.eng = env0.eng
              /\ (p0 = "preparing" => f[k].d.u.phase \in {"preparing", "abandoned"})
              /\ (p0 \in {"switching", "trial"} =>
                    f[k].d.u.phase \in {"switching", "trial", "rolled_back"} /\ OnlyRollbackAdded(env0, ek))
  <1>2. Q(0)
    <2>1. f[0] = w0
      <3> HIDE DEF StepOp
      <3> QED
        BY
      <1>0, <1>1b
    <2> QED
      BY
    <1>0, <2>1, DeliverEmpty, OnlyRollbackRefl DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(es) PROVE Q(k + 1)
      OBVIOUS
    <2>1. k <= Len(es) /\ f[k + 1] = StepOp(f[k], es[k + 1])
      <3>1. k <= Len(es) /\ k + 1 \in 0..Len(es) /\ k + 1 # 0 /\ (k + 1) - 1 = k
        BY
      <1>0
      <3> HIDE DEF StepOp
      <3> QED
        BY
      <3>1, <1>1b
    <2>2. /\ EnvInv(env0) /\ PlanOk(p) /\ p.form = "generation"
          /\ p0 \in {"preparing", "switching", "trial"}
          /\ GenEventOk(p, p0, env0, es[k + 1])
          /\ GenActiveInv(p, f[k], Deliver(env0, f[k].out))
          /\ Deliver(env0, f[k].out).eng = env0.eng
          /\ (p0 = "preparing" => f[k].d.u.phase \in {"preparing", "abandoned"})
          /\ (p0 \in {"switching", "trial"} =>
                f[k].d.u.phase \in {"switching", "trial", "rolled_back"}
                /\ OnlyRollbackAdded(env0, Deliver(env0, f[k].out)))
      BY <1>0, <2>1 DEF Q, p0
    <2>3. /\ GenActiveInv(p, StepOp(f[k], es[k + 1]), Deliver(env0, StepOp(f[k], es[k + 1]).out))
          /\ Deliver(env0, StepOp(f[k], es[k + 1]).out).eng = Deliver(env0, f[k].out).eng
          /\ (p0 = "preparing" => StepOp(f[k], es[k + 1]).d.u.phase \in {"preparing", "abandoned"})
          /\ (p0 \in {"switching", "trial"} =>
                StepOp(f[k], es[k + 1]).d.u.phase \in {"switching", "trial", "rolled_back"}
                /\ OnlyRollbackAdded(env0, Deliver(env0, StepOp(f[k], es[k + 1]).out)))
      <3> HIDE DEF p0
      <3> QED
        BY ONLY <2>2, GenOneEventProp DEF StepOp
    <2> QED
      BY ONLY <2>1, <2>2, <2>3 DEF Q
  <1>4. \A k \in Nat : Q(k)
    <2> HIDE DEF Q
    <2> QED
      BY ONLY
    <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. Events(w0, es) = f[Len(es)]
    BY ONLY
  <1>1, IsaM("auto") DEF Events, StepOp, GenStepOp
  <1> QED
    BY ONLY
  <1>0, <1>4, <1>5 DEF Q

-----------------------------------------------------------------------------
(* Restoring IndInv' and KeptEpochAct after Settle for a generation update.*)

LEMMA GenSettleToIndInv ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "generation",
         NEW env0, EnvInv(env0), env0.eng = eng, env0.cmds = cmds, env0.req = req,
         NEW w, GenActiveInv(Plan[1], w, Deliver(env0, w.out)),
         Deliver(env0, w.out).eng = eng,
         NEW xs, IsSeq(xs), env0.exits = xs,
         d.active =>
            /\ (w.d.u.phase = "preparing" => d.u.phase = "preparing")
            /\ (w.d.u.phase = "rolled_back" => d.u.phase \in {"switching", "trial"})
            /\ (d.u.phase \in {"switching", "trial"} /\ w.d.u.phase \in {"switching", "trial"}
                => OnlyRollbackAdded(env0, Deliver(env0, w.out))),
         ~d.active => (next = 1 /\ ~Ended(w.d.u.phase)),
         NEW a, a = Settle(w),
         NEW env, env = Deliver(env0, a.out),
         NEW ended,
         ended = (d.active /\ ~a.d.active /\ a.d.ended # << >>
                  /\ a.d.ended[Len(a.d.ended)] = <<d.u.n, "rolled_back">>),
         d' = a.d, cmds' = env.cmds, eng' = env.eng, pages' = env.pages,
         req' = env.req, served' = env.served, exits' = env.exits,
         rolledAt' = IF ended THEN [wd \in Worlds |-> Len(stream[wd])] ELSE rolledAt,
         rolledGens' = IF ended /\ d.u.form = "generation"
                       THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                       ELSE rolledGens,
         rolled' = IF ended /\ d.u.form = "epoch"
                   THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                   ELSE rolled,
         next' = 2,
         IsSeq(hellos'), IsSeq(reports'),
         \A i \in 1..Len(hellos') : \E j \in 1..Len(hellos) : hellos'[i] = hellos[j],
         \A i \in 1..Len(reports') : \E j \in 1..Len(reports) : reports'[i] = reports[j],
         OutsideDaemon
  PROVE  IndInv' /\ KeptEpochAct
  <1> DEFINE p == Plan[1]
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>0. PlanOk(p) /\ p.form = "generation"
    BY Assumptions DEF Sizes
  <1>i0. TypeInv /\ StreamInv /\ PageInv /\ ReqInv /\ CommitInv /\ DaemonInv
    BY Zenon DEF IndInv
  <1>d0. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv
    BY ONLY <1>i0, Zenon DEF DaemonInv
  <1>e0. /\ d' = a.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
         /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
         /\ next' = 2 /\ OutsideDaemon /\ env0.eng = eng /\ env0.cmds = cmds /\ env0.req = req
         /\ EnvInv(env0) /\ IsSeq(xs) /\ env0.exits = xs
         /\ a = Settle(w) /\ env = Deliver(env0, a.out)
         /\ ended = (d.active /\ ~a.d.active /\ a.d.ended # << >>
                     /\ a.d.ended[Len(a.d.ended)] = <<d.u.n, "rolled_back">>)
         /\ Len(Plan) = 1 /\ Plan[1].form = "generation"
         /\ Deliver(env0, w.out).eng = eng
    OBVIOUS
  <1>r0. /\ rolledAt' = (IF ended THEN [wd \in Worlds |-> Len(stream[wd])] ELSE rolledAt)
         /\ rolledGens' = (IF ended /\ d.u.form = "generation"
                           THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                           ELSE rolledGens)
         /\ rolled' = (IF ended /\ d.u.form = "epoch"
                       THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                       ELSE rolled)
    OBVIOUS
  <1>h0. /\ IsSeq(hellos') /\ IsSeq(reports')
         /\ (\A i \in 1..Len(hellos') : \E j \in 1..Len(hellos) : hellos'[i] = hellos[j])
         /\ (\A i \in 1..Len(reports') : \E j \in 1..Len(reports) : reports'[i] = reports[j])
    OBVIOUS
  <1>w0. GenActiveInv(p, w, Deliver(env0, w.out))
    OBVIOUS
  <1>g0. /\ (d.active =>
               /\ (w.d.u.phase = "preparing" => d.u.phase = "preparing")
               /\ (w.d.u.phase = "rolled_back" => d.u.phase \in {"switching", "trial"})
               /\ (d.u.phase \in {"switching", "trial"} /\ w.d.u.phase \in {"switching", "trial"}
                   => OnlyRollbackAdded(env0, Deliver(env0, w.out))))
         /\ (~d.active => (next = 1 /\ ~Ended(w.d.u.phase)))
    OBVIOUS
  <1>1. /\ WorldShape(a) /\ a.out = w.out /\ env = Deliver(env0, w.out)
        /\ IsSeq(a.d.ended) /\ env.eng = eng /\ EnvInv(env)
        /\ (~Ended(w.d.u.phase) => a = w)
        /\ (Ended(w.d.u.phase) =>
              /\ ~a.d.active /\ ~a.d.trial /\ a.d.u = NoUpdate
              /\ Len(a.d.ended) = 1 /\ a.d.ended[1] = <<w.d.u.n, w.d.u.phase>>
              /\ a.d.ended # << >> /\ a.d.retire = w.d.retire \cup w.d.u.retire)
    <2>1. WorldShape(w) /\ IsSeq(w.d.ended) /\ (w.d.active => Len(w.d.ended) = 0)
      BY ONLY <1>w0, IsSeqEmpty DEF GenActiveInv
    <2>2. w.d.active = TRUE /\ EnvInv(Deliver(env0, w.out))
      BY ONLY <1>w0 DEF GenActiveInv
    <2> QED
      BY ONLY <1>e0, <2>1, <2>2, SettleProp
  <1>2. /\ a.d.active \in BOOLEAN /\ a.d.trial \in BOOLEAN
        /\ a.d.u.phase \in Phases /\ a.d.u.back \in BOOLEAN /\ a.d.u.form \in {"generation", "epoch"}
    <2>1. WorldShape(w) /\ w.d.active = TRUE /\ w.d.active \in BOOLEAN /\ w.d.trial \in BOOLEAN
          /\ w.d.u.phase \in Phases /\ w.d.u.back \in BOOLEAN /\ w.d.u.form \in {"generation", "epoch"}
      BY ONLY <1>w0 DEF GenActiveInv
    <2>2. CASE Ended(w.d.u.phase)
      <3>1. a.d.active = FALSE /\ a.d.trial = FALSE
        BY ONLY <1>e0, <2>1, <2>2 DEF Settle, U, WorldShape, DaemonShape
      <3> QED
        BY ONLY <1>1, <2>2, <3>1, NoUpdateProps
    <2>3. CASE ~Ended(w.d.u.phase)
      BY ONLY <1>1, <2>1, <2>3
    <2> QED
      BY <2>2, <2>3
  <1>3. DOMAIN rolledAt' = Worlds /\ \A wd \in Worlds : rolledAt'[wd] \in 0..Len(stream[wd])
    <2>1. DOMAIN stream = Worlds /\ (\A wd \in Worlds : IsSeq(stream[wd]))
          /\ DOMAIN rolledAt = Worlds /\ (\A wd \in Worlds : rolledAt[wd] \in 0..Len(stream[wd]))
      BY ONLY <1>i0, Zenon DEF TypeInv
    <2> QED
      BY ONLY <1>r0, <2>1, IsSeqLen
  <1>4. rolled' = rolled /\ rolled' \subseteq Launches
    <2>1. rolled \subseteq Launches
      BY ONLY <1>i0, Zenon DEF TypeInv
    <2>2. d.active => d.u.form = "generation"
      BY ONLY <1>d0, <1>e0 DEF GenPlanInv
    <2> QED
      BY ONLY <1>e0, <1>r0, <2>1, <2>2
  <1>5. TypeInv'
    BY ONLY <1>i0, <1>e0, <1>h0, <1>1, <1>2, <1>3, <1>4, DaemonTypeInv DEF EnvInv, WorldShape
  <1>6. StreamInv'
    BY ONLY <1>i0, <1>e0, <1>1, StreamFromEnvGstEq DEF OutsideDaemon
  <1>7. PageInv' /\ ReqInv'
    BY ONLY <1>i0, <1>e0, <1>1 DEF PageInv, ReqInv, EnvInv, EnvPage, EnvReq, Expected, OutsideDaemon
  <1>8. CommitInv'
    <2>1. ~CommitDecided
      <3>1. CASE d.active
        <4>1. IsSeq(d.ended)
          BY ONLY <1>i0, Zenon DEF TypeInv
        <4>2. Len(d.ended) = 0 /\ ~Ended(d.u.phase)
          BY ONLY <1>d0, <3>1 DEF ExitInv
        <4>3. DOMAIN d.ended = 1..0
          BY ONLY <4>1, <4>2, IsSeqLen
        <4> QED
          BY ONLY <4>2, <4>3 DEF CommitDecided, Ended
      <3>2. CASE ~d.active
        BY ONLY <1>d0, <1>g0, <3>2, IsSeqEmpty, IsSeqLen DEF PreApplyInv, CommitDecided
      <3> QED
        BY <3>1, <3>2
    <2>2. \A wd \in Worlds : \A i \in 1..Len(stream[wd]) : stream[wd][i].k # "release"
      BY ONLY <1>i0, <2>1 DEF CommitInv
    <2>3. w.d.u.phase = "committed" => CommitDecided'
      <3>1. w.d.u.phase = "committed" => Ended(w.d.u.phase)
        BY DEF Ended
      <3>2. w.d.u.phase = "committed" => Len(d'.ended) = 1 /\ 1 \in DOMAIN d'.ended /\ d'.ended[1] = <<w.d.u.n, "committed">>
        BY ONLY <1>1, <1>e0, <3>1, IsSeqLen
      <3> QED
        BY ONLY <3>2 DEF CommitDecided
    <2>4. \A l \in Launches : \A j \in 1..Len(env.cmds[l]) : env.cmds[l][j].k = "commit" => w.d.u.phase = "committed"
      BY ONLY <1>1, <1>w0 DEF GenActiveInv
    <2> QED
      BY ONLY <1>e0, <2>2, <2>3, <2>4 DEF CommitInv, OutsideDaemon
  <1>9. DaemonInv'
    <2>0. next' # 1 /\ Plan[1].form # "epoch" /\ Len(Plan) # 0
      BY ONLY <1>e0
    <2>1. PreApplyInv' /\ NoGenInv' /\ EpochPlanInv'
      BY ONLY <2>0, Zenon DEF PreApplyInv, NoGenInv, EpochPlanInv
    <2>2. ExitInv'
      <3>1. ~late' /\ \A l \in rolled' : Dead(l)'
        BY ONLY <1>1, <1>4, <1>d0, <1>e0 DEF ExitInv, Dead, OutsideDaemon
      <3>2. \A i \in 1..Len(hellos') : hellos'[i].k = "hello" /\ hellos'[i].launch \in Launches
        BY ONLY <1>d0, <1>h0 DEF ExitInv
      <3>3. \A i \in 1..Len(reports') : reports'[i].k = "report" /\ reports'[i].launch \in Launches /\ reports'[i].r.k # "room_wanted"
        BY ONLY <1>d0, <1>h0 DEF ExitInv
      <3>4. \A i \in 1..Len(exits') : exits'[i].k = "exit" /\ exits'[i].launch \in Launches
                                       /\ eng'[exits'[i].launch].life \in {"stopped", "exited"}
        BY ONLY <1>1, <1>e0 DEF EnvInv, EnvType
      <3>5. d'.active => Len(d'.ended) = 0 /\ ~Ended(d'.u.phase)
        <4>1. w.d.ended = << >>
          BY ONLY <1>w0 DEF GenActiveInv
        <4> QED
          BY ONLY <1>1, <1>e0, <4>1, IsSeqEmpty
      <3> QED
        BY ONLY <1>e0, <3>1, <3>2, <3>3, <3>4, <3>5 DEF ExitInv, ExitedLife
    <2>3. GenPlanInv'
      <3>1. ended => w.d.u.phase = "rolled_back" /\ d.active /\ d.u.phase \in {"switching", "trial"}
        <4>1. w.d.active = TRUE
          BY ONLY <1>w0 DEF GenActiveInv
        <4> QED
          BY ONLY <1>1, <1>e0, <1>g0, <4>1 DEF Ended
      <3>2. ended => \A i \in DOMAIN d.u.nodes : d.u.nodes[i].gen = 2
        <4>1. d.active => DOMAIN d.u.nodes = DOMAIN p.nodes
          BY ONLY <1>0, <1>d0, <1>e0, IsSeqLen DEF GenPlanInv, PlanOk
        <4>2. ended => \A i \in DOMAIN p.nodes : d.u.nodes[i].gen = 2
          BY ONLY <1>d0, <1>e0, <3>1 DEF GenPlanInv
        <4> QED
          BY ONLY <3>1, <4>1, <4>2
      <3>3. rolled' = {} /\ 1 \notin rolledGens'
        <4>1. rolled = {} /\ 1 \notin rolledGens
          BY ONLY <1>d0, <1>e0 DEF GenPlanInv
        <4> QED
          BY ONLY <1>4, <1>r0, <3>2, <4>1
      <3>4. \A l \in Launches \ GN :
              /\ cmds'[l] = << >>
              /\ eng'[l].gst = "steady" /\ eng'[l].gen = 1 /\ eng'[l].next = 0 /\ eng'[l].numbered = 1
              /\ (l \in Worlds => \A k \in 0..Len(stream'[l]) : \A b \in Buckets : GraphAt(stream'[l], k)[b] = 1)
        <4>1. \A l \in Launches \ GN : env.cmds[l] = << >>
          BY ONLY <1>1, <1>w0 DEF GenActiveInv
        <4>2. \A l \in Launches \ GN :
                /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
                /\ (l \in Worlds => \A k \in 0..Len(stream[l]) : \A b \in Buckets : GraphAt(stream[l], k)[b] = 1)
          BY ONLY <1>d0, <1>e0 DEF GenPlanInv
        <4> QED
          BY ONLY <1>1, <1>e0, <4>1, <4>2 DEF OutsideDaemon
      <3>5. \A i \in 1..Len(reports') :
              reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2
        <4>1. \A j \in 1..Len(reports) :
                reports[j].k = "report" /\ reports[j].r.k = "prepared" => reports[j].r.g = 2
          BY ONLY <1>d0, <1>e0 DEF GenPlanInv
        <4> QED
          BY ONLY <1>h0, <4>1
      <3>6. \A l \in GN :
              /\ eng'[l].numbered \in {1, 2}
              /\ (eng'[l].numbered = 1 => eng'[l].gst = "steady" /\ eng'[l].gen = 1 /\ eng'[l].next = 0)
              /\ (eng'[l].numbered = 2 => \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k # "prepare")
              /\ (\A j1, j2 \in 1..Len(cmds'[l]) : j1 # j2 /\ cmds'[l][j1].k = "prepare" => cmds'[l][j2].k # "prepare")
              /\ (eng'[l].gst \in {"preparing", "prepared", "switching", "trial"} => eng'[l].next = 2 /\ eng'[l].numbered = 2)
        <4>1. GenActiveInv(p, w, env)
          BY ONLY <1>1, <1>w0
        <4>2. \A l \in GN :
                /\ env.eng[l].numbered \in {1, 2}
                /\ (env.eng[l].numbered = 1 => env.eng[l].gst = "steady" /\ env.eng[l].gen = 1 /\ env.eng[l].next = 0)
                /\ (env.eng[l].numbered = 2 => \A j \in 1..Len(env.cmds[l]) : env.cmds[l][j].k # "prepare")
                /\ (\A j1, j2 \in 1..Len(env.cmds[l]) : j1 # j2 /\ env.cmds[l][j1].k = "prepare" => env.cmds[l][j2].k # "prepare")
                /\ (env.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => env.eng[l].next = 2 /\ env.eng[l].numbered = 2)
          BY ONLY <4>1, Zenon DEF GenActiveInv, GN
        <4> QED
          BY ONLY <1>e0, <4>2
      <3>7. d'.active =>
              /\ next' = 2 /\ d'.ended = << >> /\ ~Ended(d'.u.phase) /\ rolledGens' = {}
              /\ d'.u.form = "generation" /\ d'.u.relaunchDue = {}
              /\ IsSeq(d'.u.nodes) /\ Len(d'.u.nodes) = Len(p.nodes)
              /\ (\A i \in DOMAIN p.nodes :
                    /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d'.u.nodes[i]
                    /\ d'.u.nodes[i].launch = p.nodes[i].launch
                    /\ d'.u.nodes[i].host = p.nodes[i].host
                    /\ d'.u.nodes[i].epoch = p.nodes[i].epoch)
              /\ (\A l \in GN : eng'[l].gen = 1)
              /\ (d'.u.phase = "preparing" =>
                    /\ (\A i \in d'.u.acked : i \in DOMAIN p.nodes => d'.u.nodes[i].gen = 2)
                    /\ (\A l \in GN :
                          /\ Len(cmds'[l]) <= 1
                          /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "prepare")
                          /\ (eng'[l].numbered = 2 => cmds'[l] = << >>)
                          /\ eng'[l].gst \in {"steady", "preparing", "prepared"})
                    /\ (\A i \in 1..Len(reports') : reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
                    /\ (\A i \in 1..Len(reports') :
                          reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared" =>
                             eng'[reports'[i].launch].numbered = 2
                             /\ (eng'[reports'[i].launch].life \in {"starting", "parked", "serving", "draining"}
                                 => eng'[reports'[i].launch].gst = "prepared"))
                    /\ (\A i \in d'.u.acked : i \in DOMAIN p.nodes =>
                          eng'[p.nodes[i].launch].numbered = 2
                          /\ (Alive(p.nodes[i].launch)' => eng'[p.nodes[i].launch].gst = "prepared")))
              /\ (d'.u.phase \in {"switching", "trial"} =>
                    /\ (\A i \in DOMAIN p.nodes : d'.u.nodes[i].gen = 2)
                    /\ (\A l \in GN :
                          /\ eng'[l].numbered = 2
                          /\ ((Alive(l)' /\ eng'[l].gst = "prepared") =>
                                /\ cmds'[l] # << >> /\ cmds'[l][1].k = "switch" /\ cmds'[l][1].g = 2
                                /\ \A j \in 2..Len(cmds'[l]) : cmds'[l][j].k = "rollback")
                          /\ ((Alive(l)' /\ eng'[l].gst # "prepared") =>
                                /\ eng'[l].gst \in {"switching", "trial", "steady"}
                                /\ \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "rollback")
                          /\ (~Alive(l)' => \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k \in {"switch", "rollback"}))
                    /\ (\A i \in 1..Len(reports) :
                          reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "rolled_back" =>
                             GenDone(reports[i].launch))'
                    /\ (d'.u.back => \A i \in d'.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'))
        <4>0. d'.active => ~ended /\ rolledGens' = {}
          <5>1. CASE d.active
            BY ONLY <1>d0, <1>e0, <1>r0, <5>1 DEF GenPlanInv
          <5>2. CASE ~d.active
            BY ONLY <1>d0, <1>e0, <1>g0, <1>r0, <5>2 DEF PreApplyInv
          <5> QED
            BY <5>1, <5>2
        <4>0b. GenActiveInv(p, w, env)
          BY ONLY <1>1, <1>w0
        <4>0c. d'.active => ~Ended(w.d.u.phase) /\ d' = w.d
          BY ONLY <1>1, <1>e0
        <4> SUFFICES ASSUME d'.active
                     PROVE  /\ d'.u.phase = "preparing" =>
                                  /\ (\A i \in 1..Len(reports') : reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
                                  /\ (\A i \in 1..Len(reports') :
                                        reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared" =>
                                           eng'[reports'[i].launch].numbered = 2
                                           /\ (eng'[reports'[i].launch].life \in {"starting", "parked", "serving", "draining"}
                                               => eng'[reports'[i].launch].gst = "prepared"))
                            /\ d'.u.phase \in {"switching", "trial"} =>
                                  (\A i \in 1..Len(reports) :
                                     reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "rolled_back" =>
                                        GenDone(reports[i].launch))'
          <5> SUFFICES ASSUME d'.active,
                              d'.u.phase = "preparing" =>
                                 /\ (\A i \in 1..Len(reports') : reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
                                 /\ (\A i \in 1..Len(reports') :
                                       reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared" =>
                                          eng'[reports'[i].launch].numbered = 2
                                          /\ (eng'[reports'[i].launch].life \in {"starting", "parked", "serving", "draining"}
                                              => eng'[reports'[i].launch].gst = "prepared")),
                              d'.u.phase \in {"switching", "trial"} =>
                                 (\A i \in 1..Len(reports) :
                                    reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "rolled_back" =>
                                       GenDone(reports[i].launch))'
                       PROVE  /\ next' = 2 /\ d'.ended = << >> /\ ~Ended(d'.u.phase) /\ rolledGens' = {}
                              /\ d'.u.form = "generation" /\ d'.u.relaunchDue = {}
                              /\ IsSeq(d'.u.nodes) /\ Len(d'.u.nodes) = Len(p.nodes)
                              /\ (\A i \in DOMAIN p.nodes :
                                    /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d'.u.nodes[i]
                                    /\ d'.u.nodes[i].launch = p.nodes[i].launch
                                    /\ d'.u.nodes[i].host = p.nodes[i].host
                                    /\ d'.u.nodes[i].epoch = p.nodes[i].epoch)
                              /\ (\A l \in GN : eng'[l].gen = 1)
                              /\ (d'.u.phase = "preparing" =>
                                    /\ (\A i \in d'.u.acked : i \in DOMAIN p.nodes => d'.u.nodes[i].gen = 2)
                                    /\ (\A l \in GN :
                                          /\ Len(cmds'[l]) <= 1
                                          /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "prepare")
                                          /\ (eng'[l].numbered = 2 => cmds'[l] = << >>)
                                          /\ eng'[l].gst \in {"steady", "preparing", "prepared"})
                                    /\ (\A i \in 1..Len(reports') : reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
                                    /\ (\A i \in 1..Len(reports') :
                                          reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared" =>
                                             eng'[reports'[i].launch].numbered = 2
                                             /\ (eng'[reports'[i].launch].life \in {"starting", "parked", "serving", "draining"}
                                                 => eng'[reports'[i].launch].gst = "prepared"))
                                    /\ (\A i \in d'.u.acked : i \in DOMAIN p.nodes =>
                                          eng'[p.nodes[i].launch].numbered = 2
                                          /\ (Alive(p.nodes[i].launch)' => eng'[p.nodes[i].launch].gst = "prepared")))
                              /\ (d'.u.phase \in {"switching", "trial"} =>
                                    /\ (\A i \in DOMAIN p.nodes : d'.u.nodes[i].gen = 2)
                                    /\ (\A l \in GN :
                                          /\ eng'[l].numbered = 2
                                          /\ ((Alive(l)' /\ eng'[l].gst = "prepared") =>
                                                /\ cmds'[l] # << >> /\ cmds'[l][1].k = "switch" /\ cmds'[l][1].g = 2
                                                /\ \A j \in 2..Len(cmds'[l]) : cmds'[l][j].k = "rollback")
                                          /\ ((Alive(l)' /\ eng'[l].gst # "prepared") =>
                                                /\ eng'[l].gst \in {"switching", "trial", "steady"}
                                                /\ \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "rollback")
                                          /\ (~Alive(l)' => \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k \in {"switch", "rollback"}))
                                    /\ (\A i \in 1..Len(reports) :
                                          reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "rolled_back" =>
                                             GenDone(reports[i].launch))'
                                    /\ (d'.u.back => \A i \in d'.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'))
            OBVIOUS
          <5>0a. d'.active
            OBVIOUS
          <5>0b. /\ d'.u.phase = "preparing" =>
                      /\ (\A i \in 1..Len(reports') : reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
                      /\ (\A i \in 1..Len(reports') :
                            reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared" =>
                               eng'[reports'[i].launch].numbered = 2
                               /\ (eng'[reports'[i].launch].life \in {"starting", "parked", "serving", "draining"}
                                   => eng'[reports'[i].launch].gst = "prepared"))
                 /\ d'.u.phase \in {"switching", "trial"} =>
                      (\A i \in 1..Len(reports) :
                         reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "rolled_back" =>
                            GenDone(reports[i].launch))'
            OBVIOUS
          <5>0. ~Ended(w.d.u.phase) /\ d' = w.d /\ rolledGens' = {}
                /\ next' = 2 /\ eng' = env.eng /\ cmds' = env.cmds
            BY ONLY <1>e0, <4>0, <4>0c, <5>0a
          <5>1a. /\ w.d.ended = << >> /\ w.d.u.form = "generation" /\ w.d.u.relaunchDue = {}
                 /\ IsSeq(w.d.u.nodes) /\ Len(w.d.u.nodes) = Len(p.nodes)
                 /\ (\A i \in DOMAIN p.nodes :
                       /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN w.d.u.nodes[i]
                       /\ w.d.u.nodes[i].launch = p.nodes[i].launch
                       /\ w.d.u.nodes[i].host = p.nodes[i].host
                       /\ w.d.u.nodes[i].epoch = p.nodes[i].epoch)
                 /\ (\A l \in GN : env.eng[l].gen = 1)
            BY ONLY <4>0b, Zenon DEF GenActiveInv, GN
          <5>1. /\ next' = 2 /\ d'.ended = << >> /\ ~Ended(d'.u.phase) /\ rolledGens' = {}
                /\ d'.u.form = "generation" /\ d'.u.relaunchDue = {}
                /\ IsSeq(d'.u.nodes) /\ Len(d'.u.nodes) = Len(p.nodes)
                /\ (\A i \in DOMAIN p.nodes :
                      /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d'.u.nodes[i]
                      /\ d'.u.nodes[i].launch = p.nodes[i].launch
                      /\ d'.u.nodes[i].host = p.nodes[i].host
                      /\ d'.u.nodes[i].epoch = p.nodes[i].epoch)
                /\ (\A l \in GN : eng'[l].gen = 1)
            BY ONLY <5>0, <5>1a
          <5>2a. w.d.u.phase = "preparing" =>
                   /\ (\A i \in w.d.u.acked : i \in DOMAIN p.nodes => w.d.u.nodes[i].gen = 2)
                   /\ (\A l \in GN :
                         /\ Len(env.cmds[l]) <= 1
                         /\ (\A j \in 1..Len(env.cmds[l]) : env.cmds[l][j].k = "prepare")
                         /\ (env.eng[l].numbered = 2 => env.cmds[l] = << >>)
                         /\ env.eng[l].gst \in {"steady", "preparing", "prepared"})
                   /\ (\A i \in w.d.u.acked : i \in DOMAIN p.nodes =>
                         env.eng[p.nodes[i].launch].numbered = 2
                         /\ (AliveEnv(env, p.nodes[i].launch) => env.eng[p.nodes[i].launch].gst = "prepared"))
            BY ONLY <4>0b, Zenon DEF GenActiveInv, GN
          <5>2. d'.u.phase = "preparing" =>
                  /\ (\A i \in d'.u.acked : i \in DOMAIN p.nodes => d'.u.nodes[i].gen = 2)
                  /\ (\A l \in GN :
                        /\ Len(cmds'[l]) <= 1
                        /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "prepare")
                        /\ (eng'[l].numbered = 2 => cmds'[l] = << >>)
                        /\ eng'[l].gst \in {"steady", "preparing", "prepared"})
                  /\ (\A i \in d'.u.acked : i \in DOMAIN p.nodes =>
                        eng'[p.nodes[i].launch].numbered = 2
                        /\ (Alive(p.nodes[i].launch)' => eng'[p.nodes[i].launch].gst = "prepared"))
            BY ONLY <5>0, <5>2a DEF Alive, AliveEnv
          <5>3a. w.d.u.phase \in {"switching", "trial"} =>
                   /\ (\A i \in DOMAIN p.nodes : w.d.u.nodes[i].gen = 2)
                   /\ (\A l \in GN :
                         /\ env.eng[l].numbered = 2
                         /\ ((AliveEnv(env, l) /\ env.eng[l].gst = "prepared") =>
                               /\ env.cmds[l] # << >> /\ env.cmds[l][1].k = "switch" /\ env.cmds[l][1].g = 2
                               /\ \A j \in 2..Len(env.cmds[l]) : env.cmds[l][j].k = "rollback")
                         /\ ((AliveEnv(env, l) /\ env.eng[l].gst # "prepared") =>
                               /\ env.eng[l].gst \in {"switching", "trial", "steady"}
                               /\ \A j \in 1..Len(env.cmds[l]) : env.cmds[l][j].k = "rollback")
                         /\ (~AliveEnv(env, l) => \A j \in 1..Len(env.cmds[l]) : env.cmds[l][j].k \in {"switch", "rollback"}))
                   /\ (w.d.u.back => \A i \in w.d.u.acked : i \in DOMAIN p.nodes => GenDoneEnv(env, p.nodes[i].launch))
            BY ONLY <4>0b, Zenon DEF GenActiveInv, GN
          <5>3. d'.u.phase \in {"switching", "trial"} =>
                  /\ (\A i \in DOMAIN p.nodes : d'.u.nodes[i].gen = 2)
                  /\ (\A l \in GN :
                        /\ eng'[l].numbered = 2
                        /\ ((Alive(l)' /\ eng'[l].gst = "prepared") =>
                              /\ cmds'[l] # << >> /\ cmds'[l][1].k = "switch" /\ cmds'[l][1].g = 2
                              /\ \A j \in 2..Len(cmds'[l]) : cmds'[l][j].k = "rollback")
                        /\ ((Alive(l)' /\ eng'[l].gst # "prepared") =>
                              /\ eng'[l].gst \in {"switching", "trial", "steady"}
                              /\ \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "rollback")
                        /\ (~Alive(l)' => \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k \in {"switch", "rollback"}))
                  /\ (d'.u.back => \A i \in d'.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)')
            BY ONLY <5>0, <5>3a DEF Alive, AliveEnv, GenDone, GenDoneEnv
          <5> QED
            BY ONLY <5>0b, <5>1, <5>2, <5>3, Zenon
        <4>0a. d'.active
          OBVIOUS
        <4>1. ~Ended(w.d.u.phase) /\ a = w
          BY ONLY <1>1, <1>e0, <4>0a
        <4>2. CASE d'.u.phase = "preparing"
          <5>1. CASE ~d.active
            <6>1. \A j \in 1..Len(reports) : reports[j].k = "report" => reports[j].r.k \notin {"prepared", "rolled_back"}
              BY ONLY <1>d0, <1>g0, <5>1 DEF PreApplyInv
            <6> QED
              BY ONLY <1>h0, <4>2, <6>1
          <5>2. CASE d.active
            <6>1. d.u.phase = "preparing"
              BY ONLY <1>e0, <1>g0, <4>1, <4>2, <5>2
            <6>2. /\ (\A j \in 1..Len(reports) : reports[j].k = "report" => reports[j].r.k # "rolled_back")
                  /\ (\A j \in 1..Len(reports) :
                        reports[j].k = "report" /\ reports[j].launch \in GN /\ reports[j].r.k = "prepared" =>
                           eng[reports[j].launch].numbered = 2
                           /\ (eng[reports[j].launch].life \in {"starting", "parked", "serving", "draining"}
                               => eng[reports[j].launch].gst = "prepared"))
              BY ONLY <1>d0, <1>e0, <5>2, <6>1 DEF GenPlanInv, GN, Alive
            <6> QED
              BY ONLY <1>1, <1>e0, <1>h0, <4>2, <6>2
          <5> QED
            BY <5>1, <5>2
        <4>3. CASE d'.u.phase \in {"switching", "trial"}
          <5>0. d.u.phase \in Phases
            BY ONLY <1>i0, Zenon DEF TypeInv
          <5>1. CASE ~d.active
            <6>1. \A j \in 1..Len(reports) : reports[j].k = "report" => reports[j].r.k \notin {"prepared", "rolled_back"}
              BY ONLY <1>d0, <1>g0, <5>1 DEF PreApplyInv
            <6> QED
              BY ONLY <1>h0, <4>3, <6>1
          <5>2. CASE d.active /\ d.u.phase = "preparing"
            <6>1. \A j \in 1..Len(reports) : reports[j].k = "report" => reports[j].r.k # "rolled_back"
              BY ONLY <1>d0, <1>e0, <5>2 DEF GenPlanInv
            <6> QED
              BY ONLY <1>h0, <4>3, <6>1
          <5>3. CASE d.active /\ d.u.phase \in {"switching", "trial"}
            <6>1. OnlyRollbackAdded(env0, env)
              BY ONLY <1>1, <1>e0, <1>g0, <4>1, <4>3, <5>3
            <6>2. \A i \in 1..Len(reports') :
                    reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back" =>
                       GenDoneEnv(env, reports'[i].launch)
              <7> SUFFICES ASSUME NEW i \in 1..Len(reports'),
                                  reports'[i].k = "report", reports'[i].launch \in GN, reports'[i].r.k = "rolled_back"
                           PROVE  GenDoneEnv(env, reports'[i].launch)
                OBVIOUS
              <7>0. i \in 1..Len(reports') /\ reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back"
                OBVIOUS
              <7>1. PICK j \in 1..Len(reports) : reports'[i] = reports[j]
                BY ONLY <1>h0, <7>0
              <7>2. reports[j].launch \in Launches /\ GenDone(reports[j].launch)
                <8>1. reports[j].launch \in Launches
                  BY ONLY <1>d0, <7>0, <7>1 DEF ExitInv
                <8>2. GenDone(reports[j].launch)
                  <9>1. \A k \in 1..Len(reports) :
                          reports[k].k = "report" /\ reports[k].launch \in GN /\ reports[k].r.k = "rolled_back" =>
                             GenDone(reports[k].launch)
                    BY ONLY <1>d0, <1>e0, <5>3, Zenon DEF GenPlanInv, GN
                  <9> QED
                    BY ONLY <7>0, <7>1, <9>1
                <8> QED
                  BY ONLY <8>1, <8>2
              <7>3. GenDoneEnv(env0, reports[j].launch)
                BY ONLY <1>e0, <7>2 DEF GenDone, GenDoneEnv, Alive, AliveEnv
              <7> QED
                BY ONLY <1>1, <1>e0, <6>1, <7>1, <7>2, <7>3, GenDoneMono
            <6> QED
              BY ONLY <1>1, <1>e0, <4>3, <6>2 DEF GenDone, GenDoneEnv, Alive, AliveEnv
          <5> QED
            BY ONLY <1>d0, <5>0, <5>1, <5>2, <5>3 DEF ExitInv, Phases, Ended
        <4> QED
          BY <4>2, <4>3
      <3>8. (next' = 2 /\ ~d'.active /\ rolledGens' # {}) =>
              /\ (\A l \in GN : eng'[l].numbered = 2 /\ (Alive(l)' => \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "rollback"))
              /\ \A wd \in Worlds :
                    /\ (\A k \in rolledAt'[wd]..(Len(stream'[wd]) - 1) : \A b \in Buckets : GraphAt(stream'[wd], k)[b] = 1)
                    /\ (Alive(wd)' =>
                          /\ eng'[wd].gst = "steady" /\ eng'[wd].gen = 1 /\ eng'[wd].next = 0
                          /\ (\A j \in 1..Len(cmds'[wd]) : cmds'[wd][j].k = "rollback")
                          /\ \A b \in Buckets : GraphAt(stream'[wd], Len(stream'[wd]))[b] = 1)
        <4> SUFFICES ASSUME next' = 2, ~d'.active, rolledGens' # {}
                     PROVE  /\ (\A l \in GN : eng'[l].numbered = 2 /\ (Alive(l)' => \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "rollback"))
                            /\ \A wd \in Worlds :
                                  /\ (\A k \in rolledAt'[wd]..(Len(stream'[wd]) - 1) : \A b \in Buckets : GraphAt(stream'[wd], k)[b] = 1)
                                  /\ (Alive(wd)' =>
                                        /\ eng'[wd].gst = "steady" /\ eng'[wd].gen = 1 /\ eng'[wd].next = 0
                                        /\ (\A j \in 1..Len(cmds'[wd]) : cmds'[wd][j].k = "rollback")
                                        /\ \A b \in Buckets : GraphAt(stream'[wd], Len(stream'[wd]))[b] = 1)
          OBVIOUS
        <4>0. next' = 2 /\ ~d'.active /\ rolledGens' # {}
          OBVIOUS
        <4>1. ended /\ w.d.u.phase = "rolled_back"
          <5>1. CASE ~d.active
            BY ONLY <1>d0, <1>e0, <1>g0, <1>r0, <4>0, <5>1 DEF PreApplyInv
          <5>2. CASE d.active
            BY ONLY <1>d0, <1>e0, <1>r0, <3>1, <4>0, <5>2 DEF GenPlanInv
          <5> QED
            BY <5>1, <5>2
        <4>2. \A l \in GN : eng'[l].numbered = 2 /\ GenDone(l)'
          <5>1. GenActiveInv(p, w, env)
            BY ONLY <1>1, <1>w0
          <5> QED
            BY ONLY <1>e0, <4>1, <5>1 DEF GenActiveInv, GenDone, GenDoneEnv, Alive, AliveEnv
        <4>3. \A wd \in Worlds :
                /\ (\A k \in rolledAt'[wd]..(Len(stream'[wd]) - 1) : \A b \in Buckets : GraphAt(stream'[wd], k)[b] = 1)
                /\ (Alive(wd)' =>
                      /\ eng'[wd].gst = "steady" /\ eng'[wd].gen = 1 /\ eng'[wd].next = 0
                      /\ (\A j \in 1..Len(cmds'[wd]) : cmds'[wd][j].k = "rollback")
                      /\ \A b \in Buckets : GraphAt(stream'[wd], Len(stream'[wd]))[b] = 1)
          <5> SUFFICES ASSUME NEW wd \in Worlds
                       PROVE  /\ (\A k \in rolledAt'[wd]..(Len(stream'[wd]) - 1) : \A b \in Buckets : GraphAt(stream'[wd], k)[b] = 1)
                              /\ (Alive(wd)' =>
                                    /\ eng'[wd].gst = "steady" /\ eng'[wd].gen = 1 /\ eng'[wd].next = 0
                                    /\ (\A j \in 1..Len(cmds'[wd]) : cmds'[wd][j].k = "rollback")
                                    /\ \A b \in Buckets : GraphAt(stream'[wd], Len(stream'[wd]))[b] = 1)
            OBVIOUS
          <5>0b. wd \in Worlds
            OBVIOUS
          <5>0. DOMAIN stream = Worlds /\ IsSeq(stream[wd])
            BY ONLY <1>i0, <5>0b, Zenon DEF TypeInv
          <5>1. rolledAt'[wd] = Len(stream[wd]) /\ Len(stream[wd]) \in Nat /\ stream'[wd] = stream[wd]
            BY ONLY <1>e0, <1>r0, <4>1, <5>0, <5>0b, IsSeqLen DEF OutsideDaemon
          <5>2. \A k \in rolledAt'[wd]..(Len(stream'[wd]) - 1) : \A b \in Buckets : GraphAt(stream'[wd], k)[b] = 1
            BY ONLY <5>1
          <5>3. CASE wd \in GN
            <6>1. Alive(wd)' => eng'[wd].gst = "steady" /\ eng'[wd].gen = 1 /\ eng'[wd].next = 0
                                /\ \A j \in 1..Len(cmds'[wd]) : cmds'[wd][j].k = "rollback"
              BY ONLY <4>2, <5>3 DEF GenDone
            <6>2a. eng'[wd] = eng[wd] /\ WorldStreamInv(wd)
              BY ONLY <1>1, <1>e0, <1>i0, <5>0b DEF StreamInv
            <6>2. Alive(wd)' => \A b \in Buckets : GraphAt(stream'[wd], Len(stream'[wd]))[b] = 1
              BY ONLY <5>1, <6>1, <6>2a DEF WorldStreamInv
            <6> QED
              BY ONLY <5>2, <6>1, <6>2
          <5>4. CASE wd \notin GN
            <6>1. wd \in Launches \ GN
              BY ONLY <5>0b, <5>4 DEF Worlds
            <6>2. cmds'[wd] = << >> /\ Len(cmds'[wd]) = 0
                  /\ eng'[wd].gst = "steady" /\ eng'[wd].gen = 1 /\ eng'[wd].next = 0
                  /\ \A b \in Buckets : GraphAt(stream'[wd], Len(stream'[wd]))[b] = 1
              BY ONLY <3>4, <5>0b, <5>1, <6>1, IsSeqEmpty
            <6> QED
              BY ONLY <5>2, <6>2
          <5> QED
            BY <5>3, <5>4
        <4> QED
          BY ONLY <4>2, <4>3 DEF GenDone
      <3>9. \A x \in ran' : rolledAt'[x[1]] # 0 /\ x[2] > rolledAt'[x[1]] => x[4] \notin rolledGens'
        <4> SUFFICES ASSUME NEW x \in ran', rolledAt'[x[1]] # 0, x[2] > rolledAt'[x[1]]
                     PROVE  x[4] \notin rolledGens'
          OBVIOUS
        <4>0. x \in ran' /\ rolledAt'[x[1]] # 0 /\ x[2] > rolledAt'[x[1]]
          OBVIOUS
        <4>1. CASE ended
          <5>0. DOMAIN stream = Worlds /\ \A wd \in Worlds : IsSeq(stream[wd])
            BY ONLY <1>i0, Zenon DEF TypeInv
          <5>1. x[1] \in Worlds /\ x[2] \in 1..Len(stream[x[1]]) /\ Len(stream[x[1]]) \in Nat
            BY ONLY <1>e0, <1>i0, <4>0, <5>0, IsSeqLen DEF StreamInv, OutsideDaemon
          <5>2. rolledAt'[x[1]] = Len(stream[x[1]])
            BY ONLY <1>r0, <4>1, <5>1
          <5> QED
            BY ONLY <4>0, <5>1, <5>2
        <4>2. CASE ~ended
          BY ONLY <1>d0, <1>e0, <1>r0, <4>0, <4>2 DEF GenPlanInv, OutsideDaemon
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY ONLY <1>e0, <3>3, <3>4, <3>5, <3>6, <3>7, <3>8, <3>9 DEF GenPlanInv, Alive
    <2> QED
      BY ONLY <2>1, <2>2, <2>3 DEF DaemonInv
  <1>10. KeptEpochAct
    <2>1. IsSeq(w.out)
      BY ONLY <1>w0 DEF GenActiveInv, WorldShape
    <2>2. DOMAIN env0.req = Requests /\ (\A q \in Requests : ReqShape(env0.req[q])) /\ EnvShape(env0)
      BY ONLY <1>e0 DEF EnvInv, EnvType
    <2> QED
      BY ONLY <1>1, <1>e0, <2>1, <2>2, DeliverKeptEpoch DEF EnvShape, KeptEpochAct
  <1> QED
    BY ONLY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

-----------------------------------------------------------------------------
(* Active generation state from GenPlanInv.                                *)

LEMMA GenPlanToActive ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "generation", d.active,
         NEW env0, EnvInv(env0), env0.eng = eng, env0.cmds = cmds,
         NEW w0, WorldShape(w0), w0.d = d, w0.out = << >>
  PROVE  GenActiveInv(Plan[1], w0, env0) /\ next = 2
         /\ d.u.phase \in {"preparing", "switching", "trial"}
  <1> DEFINE p == Plan[1]
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>0. Len(Plan) = 1 /\ Plan[1].form = "generation" /\ d.active
        /\ EnvInv(env0) /\ env0.eng = eng /\ env0.cmds = cmds
        /\ WorldShape(w0) /\ w0.d = d /\ w0.out = << >>
    OBVIOUS
  <1>i0. TypeInv /\ CommitInv /\ DaemonInv
    BY Zenon DEF IndInv
  <1>d0. GenPlanInv /\ ExitInv
    BY ONLY <1>i0, Zenon DEF DaemonInv
  <1>1. /\ d.active = TRUE /\ d.ended = << >> /\ ~Ended(d.u.phase)
        /\ d.trial \in BOOLEAN /\ d.u.back \in BOOLEAN /\ d.u.phase \in Phases
        /\ d.u.phase \in {"preparing", "switching", "trial"}
        /\ next = 2 /\ d.u.form = "generation" /\ d.u.relaunchDue = {}
        /\ IsSeq(d.u.nodes) /\ Len(d.u.nodes) = Len(p.nodes)
        /\ (\A i \in DOMAIN p.nodes :
              /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d.u.nodes[i]
              /\ d.u.nodes[i].launch = p.nodes[i].launch
              /\ d.u.nodes[i].host = p.nodes[i].host
              /\ d.u.nodes[i].epoch = p.nodes[i].epoch)
    <2>1. d.active \in BOOLEAN /\ d.trial \in BOOLEAN /\ d.u.back \in BOOLEAN /\ d.u.phase \in Phases
      BY ONLY <1>i0, Zenon DEF TypeInv
    <2>2. /\ next = 2 /\ d.ended = << >> /\ ~Ended(d.u.phase)
          /\ d.u.form = "generation" /\ d.u.relaunchDue = {}
          /\ IsSeq(d.u.nodes) /\ Len(d.u.nodes) = Len(p.nodes)
          /\ (\A i \in DOMAIN p.nodes :
                /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d.u.nodes[i]
                /\ d.u.nodes[i].launch = p.nodes[i].launch
                /\ d.u.nodes[i].host = p.nodes[i].host
                /\ d.u.nodes[i].epoch = p.nodes[i].epoch)
      BY ONLY <1>0, <1>d0, Zenon DEF GenPlanInv
    <2> QED
      BY ONLY <1>0, <2>1, <2>2 DEF Phases, Ended
  <1>2. /\ (\A l \in Launches \ GN : env0.cmds[l] = << >>)
        /\ (\A l \in GN :
              /\ env0.eng[l].gen = 1
              /\ env0.eng[l].numbered \in {1, 2}
              /\ (env0.eng[l].numbered = 1 => env0.eng[l].gst = "steady" /\ env0.eng[l].gen = 1 /\ env0.eng[l].next = 0)
              /\ (env0.eng[l].numbered = 2 => \A j \in 1..Len(env0.cmds[l]) : env0.cmds[l][j].k # "prepare")
              /\ (\A j1, j2 \in 1..Len(env0.cmds[l]) : j1 # j2 /\ env0.cmds[l][j1].k = "prepare" => env0.cmds[l][j2].k # "prepare")
              /\ (env0.eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => env0.eng[l].next = 2 /\ env0.eng[l].numbered = 2))
    <2>1a. \A l \in Launches \ GN :
             /\ cmds[l] = << >>
             /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
             /\ (l \in Worlds => \A k \in 0..Len(stream[l]) : \A b \in Buckets : GraphAt(stream[l], k)[b] = 1)
      BY ONLY <1>0, <1>d0, Zenon DEF GenPlanInv, GN
    <2>1c. \A l \in GN :
             /\ eng[l].numbered \in {1, 2}
             /\ (eng[l].numbered = 1 => eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0)
             /\ (eng[l].numbered = 2 => \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "prepare")
             /\ (\A j1, j2 \in 1..Len(cmds[l]) : j1 # j2 /\ cmds[l][j1].k = "prepare" => cmds[l][j2].k # "prepare")
             /\ (eng[l].gst \in {"preparing", "prepared", "switching", "trial"} => eng[l].next = 2 /\ eng[l].numbered = 2)
      BY ONLY <1>0, <1>d0, Zenon DEF GenPlanInv, GN
    <2>1b. \A l \in GN : eng[l].gen = 1
      BY ONLY <1>0, <1>d0, Zenon DEF GenPlanInv, GN
    <2> QED
      BY ONLY <1>0, <2>1a, <2>1b, <2>1c
  <1>3. \A l \in Launches : \A j \in 1..Len(env0.cmds[l]) : env0.cmds[l][j].k = "commit" => d.u.phase = "committed"
    <2>1. DOMAIN d.ended = 1..0
      BY ONLY <1>1, IsSeqEmpty, IsSeqLen
    <2>2. ~CommitDecided
      BY ONLY <1>1, <2>1 DEF CommitDecided, Ended
    <2>3. \A l \in Launches : \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "commit"
      BY ONLY <1>i0, <2>2 DEF CommitInv
    <2> QED
      BY ONLY <1>0, <2>3
  <1>4. d.u.phase = "preparing" =>
          /\ (\A i \in d.u.acked : i \in DOMAIN p.nodes => d.u.nodes[i].gen = 2)
          /\ (\A l \in GN :
                /\ Len(env0.cmds[l]) <= 1
                /\ (\A j \in 1..Len(env0.cmds[l]) : env0.cmds[l][j].k = "prepare")
                /\ (env0.eng[l].numbered = 2 => env0.cmds[l] = << >>)
                /\ env0.eng[l].gst \in {"steady", "preparing", "prepared"})
          /\ (\A i \in d.u.acked : i \in DOMAIN p.nodes =>
                env0.eng[p.nodes[i].launch].numbered = 2
                /\ (AliveEnv(env0, p.nodes[i].launch) => env0.eng[p.nodes[i].launch].gst = "prepared"))
    <2>1. d.u.phase = "preparing" =>
            /\ (\A i \in d.u.acked : i \in DOMAIN p.nodes => d.u.nodes[i].gen = 2)
            /\ (\A l \in GN :
                  /\ Len(cmds[l]) <= 1
                  /\ (\A j \in 1..Len(cmds[l]) : cmds[l][j].k = "prepare")
                  /\ (eng[l].numbered = 2 => cmds[l] = << >>)
                  /\ eng[l].gst \in {"steady", "preparing", "prepared"})
            /\ (\A i \in d.u.acked : i \in DOMAIN p.nodes =>
                  eng[p.nodes[i].launch].numbered = 2
                  /\ (Alive(p.nodes[i].launch) => eng[p.nodes[i].launch].gst = "prepared"))
      BY ONLY <1>0, <1>d0, Zenon DEF GenPlanInv, GN
    <2> QED
      BY ONLY <1>0, <2>1 DEF Alive, AliveEnv
  <1>5. d.u.phase \in {"switching", "trial"} =>
          /\ (\A i \in DOMAIN p.nodes : d.u.nodes[i].gen = 2)
          /\ (\A l \in GN :
                /\ env0.eng[l].numbered = 2
                /\ ((AliveEnv(env0, l) /\ env0.eng[l].gst = "prepared") =>
                      /\ env0.cmds[l] # << >> /\ env0.cmds[l][1].k = "switch" /\ env0.cmds[l][1].g = 2
                      /\ \A j \in 2..Len(env0.cmds[l]) : env0.cmds[l][j].k = "rollback")
                /\ ((AliveEnv(env0, l) /\ env0.eng[l].gst # "prepared") =>
                      /\ env0.eng[l].gst \in {"switching", "trial", "steady"}
                      /\ \A j \in 1..Len(env0.cmds[l]) : env0.cmds[l][j].k = "rollback")
                /\ (~AliveEnv(env0, l) => \A j \in 1..Len(env0.cmds[l]) : env0.cmds[l][j].k \in {"switch", "rollback"}))
          /\ (d.u.back => \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDoneEnv(env0, p.nodes[i].launch))
    <2>1. d.u.phase \in {"switching", "trial"} =>
            /\ (\A i \in DOMAIN p.nodes : d.u.nodes[i].gen = 2)
            /\ (\A l \in GN :
                  /\ eng[l].numbered = 2
                  /\ ((Alive(l) /\ eng[l].gst = "prepared") =>
                        /\ cmds[l] # << >> /\ cmds[l][1].k = "switch" /\ cmds[l][1].g = 2
                        /\ \A j \in 2..Len(cmds[l]) : cmds[l][j].k = "rollback")
                  /\ ((Alive(l) /\ eng[l].gst # "prepared") =>
                        /\ eng[l].gst \in {"switching", "trial", "steady"}
                        /\ \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback")
                  /\ (~Alive(l) => \A j \in 1..Len(cmds[l]) : cmds[l][j].k \in {"switch", "rollback"}))
            /\ (d.u.back => \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch))
      BY ONLY <1>0, <1>d0, Zenon DEF GenPlanInv, GN
    <2> QED
      BY ONLY <1>0, <2>1 DEF Alive, AliveEnv, GenDone, GenDoneEnv
  <1>6. d.u.phase # "rolled_back"
    BY ONLY <1>1 DEF Ended
  <1> QED
    BY ONLY <1>0, <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, Zenon DEF GenActiveInv, GN

LEMMA GenActiveTrial ==
  ASSUME NEW p, NEW w0, NEW w1, NEW e,
         GenActiveInv(p, w0, e),
         WorldShape(w1), w1.d.active = w0.d.active, w1.d.ended = w0.d.ended,
         w1.d.trial \in BOOLEAN, w1.d.u = w0.d.u
  PROVE  GenActiveInv(p, w1, e)
  BY DEF GenActiveInv

-----------------------------------------------------------------------------
(* Generation daemon action step theorems.                                 *)

THEOREM StepApplyGen ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "generation", Apply
  PROVE  IndInv' /\ KeptEpochAct
  <1> DEFINE p == Plan[1]
             GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>0. PlanOk(p) /\ p.form = "generation"
    BY Assumptions DEF Sizes
  <1>i0. TypeInv /\ StreamInv /\ PageInv /\ ReqInv /\ CommitInv /\ DaemonInv
    BY Zenon DEF IndInv
  <1>d0. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv
    BY ONLY <1>i0, Zenon DEF DaemonInv
  <1>1. next = 1 /\ ~d.active /\ next' = 2 /\ DaemonActs(p, exits)
        /\ UNCHANGED <<hellos, reports>> /\ OutsideDaemon
    BY DEF Apply, IndInv, TypeInv, TypeOK
  <1>2. PICK refuse \in SUBSET Refusals :
          LET act == Act(d, p, refuse)
              env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
              env == Deliver(env0, act.out)
              ended == d.active /\ ~act.d.active /\ act.d.ended # << >>
                       /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>
          IN /\ d' = act.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
             /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
             /\ rolledAt' = IF ended THEN [wd \in Worlds |-> Len(stream[wd])] ELSE rolledAt
             /\ rolledGens' = IF ended /\ d.u.form = "generation"
                              THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                              ELSE rolledGens
             /\ rolled' = IF ended /\ d.u.form = "epoch"
                          THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                          ELSE rolled
    BY ONLY <1>1 DEF DaemonActs, DaemonActsOn
  <1> DEFINE env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
             act == Act(d, p, refuse)
             env == Deliver(env0, act.out)
             ended == d.active /\ ~act.d.active /\ act.d.ended # << >>
                      /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>
             d1 == [d EXCEPT !.active = TRUE, !.u = NewUpdate(p, d), !.trial = FALSE, !.retire = d.retire]
             w1 == [d |-> d1, out |-> << >>, refuse |-> refuse]
             w2 == PrepareEach(w1, p.nodes)
             e2 == Deliver(env0, w2.out)
  <1>2a. /\ act = Act(d, p, refuse) /\ env = Deliver(env0, act.out)
         /\ ended = (d.active /\ ~act.d.active /\ act.d.ended # << >>
                     /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>)
         /\ d' = act.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
         /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
         /\ rolledAt' = IF ended THEN [wd \in Worlds |-> Len(stream[wd])] ELSE rolledAt
         /\ rolledGens' = IF ended /\ d.u.form = "generation"
                          THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                          ELSE rolledGens
         /\ rolled' = IF ended /\ d.u.form = "epoch"
                      THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                      ELSE rolled
    BY ONLY <1>2, Zenon DEF act, env0, env, ended
  <1> HIDE DEF act, env, ended, d1, w1, w2, e2
  <1>eqa. act = Act(d, p, refuse) BY ONLY DEF act
  <1>eqd1. d1 = [d EXCEPT !.active = TRUE, !.u = NewUpdate(p, d), !.trial = FALSE, !.retire = d.retire] BY ONLY DEF d1
  <1>eqw1. w1 = [d |-> d1, out |-> << >>, refuse |-> refuse] BY ONLY DEF w1
  <1>eqw2. w2 = PrepareEach(w1, p.nodes) BY ONLY DEF w2
  <1>eqe2. e2 = Deliver(env0, w2.out) BY ONLY DEF e2
  <1>3. EnvInv(env0)
    BY Env0FromIndInv DEF IndInv, TypeInv, DaemonInv, ExitInv
  <1>4. act = Settle(w2)
    <2>1. NewUpdate(p, d).form = p.form /\ NewUpdate(p, d).nodes = p.nodes
      BY ONLY Zenon DEF NewUpdate
    <2>2. ~d.active /\ p.form = "generation" /\ p.k = "apply" /\ DaemonShape(d)
      BY ONLY <1>0, <1>1, <1>i0 DEF PlanOk, TypeInv
    <2> QED
      BY ONLY <1>eqa, <1>eqd1, <1>eqw1, <1>eqw2, <2>1, <2>2 DEF Act, ApplyUpdate, Start, U, RevisionInputs, DaemonShape
  <1>5. WorldShape(w1) /\ w1.out = << >> /\ Deliver(env0, w1.out) = env0
        /\ d1.active = TRUE /\ d1.ended = << >> /\ d1.trial = FALSE
        /\ d1.u.form = "generation" /\ d1.u.phase = "preparing" /\ d1.u.back = FALSE
        /\ d1.u.acked = {} /\ d1.u.relaunchDue = {} /\ d1.u.nodes = p.nodes
    <2>0. UpdateShape(NewUpdate(p, d))
      BY DEF UpdateShape, NewUpdate
    <2>1. DaemonShape(d)
      BY ONLY <1>i0, Zenon DEF TypeInv
    <2> QED
      BY ONLY <1>0, <1>1, <1>d0, <1>eqd1, <1>eqw1, <2>0, <2>1, IsSeqEmpty, DeliverEmpty
         DEF PreApplyInv, WorldShape, DaemonShape, NewUpdate
  <1>6. /\ WorldShape(w2) /\ w2.d = d1 /\ EnvInv(e2) /\ e2.eng = eng
        /\ (\A l \in Launches \ GN : e2.cmds[l] = << >>)
        /\ (\A l \in GN : Len(e2.cmds[l]) = 1 /\ e2.cmds[l][1].k = "prepare")
    <2>1a. DOMAIN p.nodes = 1..Len(p.nodes)
           /\ (\A i \in 1..Len(p.nodes) : p.nodes[i].launch \in Launches)
           /\ \A i, j \in 1..Len(p.nodes) : i # j => p.nodes[i].launch # p.nodes[j].launch
      BY ONLY <1>0, IsSeqLen DEF PlanOk
    <2>1b. \A l \in Launches : env0.cmds[l] = << >>
      BY ONLY <1>1, <1>d0 DEF PreApplyInv, env0
    <2>2. {p.nodes[i].launch : i \in 1..Len(p.nodes)} = GN
      BY ONLY <2>1a DEF GN
    <2>3. IsSeq(p.nodes)
      BY ONLY <1>0 DEF PlanOk
    <2> QED
      BY ONLY <1>3, <1>5, <1>eqw1, <1>eqw2, <1>eqe2, <2>1a, <2>1b, <2>2, <2>3, PrepareEachProp DEF env0
  <1>7. GenActiveInv(p, w2, e2) /\ ~Ended(w2.d.u.phase)
    <2>1. \A l \in Launches : eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
      BY ONLY <1>1, <1>d0 DEF PreApplyInv
    <2>2. \A i \in DOMAIN p.nodes : p.nodes[i].launch \in Launches
      BY ONLY <1>0 DEF PlanOk
    <2>3. IsSeq(p.nodes) /\ FALSE \in BOOLEAN /\ "preparing" \in Phases
          /\ \A i \in DOMAIN p.nodes :
               {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN p.nodes[i]
      BY ONLY <1>0 DEF PlanOk, Phases
    <2>4. \A l \in Launches : \A j \in 1..Len(e2.cmds[l]) : e2.cmds[l][j].k # "commit"
      BY ONLY <1>6, IsSeqEmpty
    <2> QED
      BY ONLY <1>5, <1>6, <2>1, <2>2, <2>3, <2>4 DEF GenActiveInv, GN, Phases, Ended
  <1>8. IsSeq(exits) /\ IsSeq(hellos) /\ IsSeq(reports)
    BY ONLY <1>i0, Zenon DEF TypeInv
  <1>t0. IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "generation"
    OBVIOUS
  <1> QED
    BY ONLY <1>1, <1>2a, <1>3, <1>4, <1>6, <1>7, <1>8, <1>t0, <1>eqe2, GenSettleToIndInv DEF env0

THEOREM StepDecideGen ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "generation",
         NEW kind \in {"commit", "rollback", "threshold", "begin_trial"}, Decide(kind)
  PROVE  IndInv' /\ KeptEpochAct
  <1> DEFINE p == Plan[1]
             inp == [k |-> kind]
  <1>0. PlanOk(p) /\ p.form = "generation"
    BY Assumptions DEF Sizes
  <1>i0. TypeInv /\ StreamInv /\ PageInv /\ ReqInv /\ CommitInv /\ DaemonInv
    BY Zenon DEF IndInv
  <1>d0. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv
    BY ONLY <1>i0, Zenon DEF DaemonInv
  <1>1. d.active /\ DaemonActs(inp, exits) /\ UNCHANGED <<next, hellos, reports>> /\ OutsideDaemon
    BY DEF Decide
  <1>2. PICK refuse \in SUBSET Refusals :
          LET act == Act(d, inp, refuse)
              env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
              env == Deliver(env0, act.out)
              ended == d.active /\ ~act.d.active /\ act.d.ended # << >>
                       /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>
          IN /\ d' = act.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
             /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
             /\ rolledAt' = IF ended THEN [wd \in Worlds |-> Len(stream[wd])] ELSE rolledAt
             /\ rolledGens' = IF ended /\ d.u.form = "generation"
                              THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                              ELSE rolledGens
             /\ rolled' = IF ended /\ d.u.form = "epoch"
                          THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                          ELSE rolled
    BY ONLY <1>1 DEF DaemonActs, DaemonActsOn
  <1> DEFINE env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
             act == Act(d, inp, refuse)
             env == Deliver(env0, act.out)
             ended == d.active /\ ~act.d.active /\ act.d.ended # << >>
                      /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>
             w0 == [d |-> d, out |-> << >>, refuse |-> refuse]
  <1>2a. /\ act = Act(d, inp, refuse) /\ env = Deliver(env0, act.out)
         /\ ended = (d.active /\ ~act.d.active /\ act.d.ended # << >>
                     /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>)
         /\ d' = act.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
         /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
         /\ rolledAt' = IF ended THEN [wd \in Worlds |-> Len(stream[wd])] ELSE rolledAt
         /\ rolledGens' = IF ended /\ d.u.form = "generation"
                          THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                          ELSE rolledGens
         /\ rolled' = IF ended /\ d.u.form = "epoch"
                      THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                      ELSE rolled
    BY ONLY <1>2, Zenon DEF act, env0, env, ended
  <1> HIDE DEF act, env, ended, w0
  <1>eqa. act = Act(d, inp, refuse) BY ONLY DEF act
  <1>eqw0. w0 = [d |-> d, out |-> << >>, refuse |-> refuse] BY ONLY DEF w0
  <1>t0a. IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "generation"
    OBVIOUS
  <1>t0b. IsSeq(exits) /\ IsSeq(hellos) /\ IsSeq(reports)
    BY ONLY <1>i0, Zenon DEF TypeInv
  <1>t0. IsSeq(exits) /\ IsSeq(hellos) /\ IsSeq(reports) /\ IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "generation"
    BY ONLY <1>t0a, <1>t0b
  <1>3. EnvInv(env0) /\ GenActiveInv(p, w0, env0) /\ next = 2
        /\ d.u.phase \in {"preparing", "switching", "trial"} /\ w0.out = << >> /\ Deliver(env0, w0.out) = env0
    <2>1. EnvInv(env0)
      BY Env0FromIndInv DEF IndInv, TypeInv, DaemonInv, ExitInv
    <2>2. WorldShape(w0) /\ w0.d = d /\ w0.out = << >> /\ Deliver(env0, w0.out) = env0
      <3>1. DaemonShape(d) /\ UpdateShape(d.u)
        BY ONLY <1>i0, Zenon DEF TypeInv
      <3> QED
        BY ONLY <1>eqw0, <3>1, IsSeqEmpty, DeliverEmpty DEF WorldShape
    <2> QED
      BY ONLY <1>1, <1>t0, <2>1, <2>2, GenPlanToActive DEF env0
  <1>4. CASE kind = "commit"
    <2> DEFINE w1 == CommitUpdate(w0)
    <2> HIDE DEF w1
    <2>eqw1. w1 = CommitUpdate(w0) BY ONLY DEF w1
    <2>1. act = Settle(w1)
      BY ONLY <1>1, <1>4, <1>eqa, <1>eqw0, <2>eqw1 DEF Act, OnUpdate, inp, RevisionInputs
    <2>2. CASE d.u.phase = "preparing" \/ (d.u.phase = "switching" /\ ~d.u.back)
      <3>1. w1 = SetU(w0, "commitAsked", TRUE)
        BY ONLY <1>eqw0, <2>eqw1, <2>2 DEF CommitUpdate, U
      <3>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ Deliver(env0, w1.out).eng = eng
            /\ w1.d.u.phase = d.u.phase /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out))
        <4>1. GenActiveInv(p, SetU(w0, "commitAsked", TRUE), env0)
              /\ SetU(w0, "commitAsked", TRUE).out = w0.out
              /\ SetU(w0, "commitAsked", TRUE).d.u.phase = w0.d.u.phase
          BY ONLY <1>3, GenActiveSetU
        <4>2. Deliver(env0, w1.out) = env0
          BY ONLY <1>3, <3>1, <4>1, DeliverEmpty
        <4> QED
          BY ONLY <1>3, <1>eqw0, <3>1, <4>1, <4>2, OnlyRollbackRefl DEF env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>2, <3>2, GenSettleToIndInv DEF env0
    <2>3. CASE d.u.phase = "trial"
      <3>1. w1 = Committed(w0)
        BY ONLY <1>eqw0, <2>eqw1, <2>3 DEF CommitUpdate, U
      <3>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ w1.d.u.phase = "committed" /\ Deliver(env0, w1.out).eng = eng
        BY ONLY <1>0, <1>3, <1>eqw0, <2>3, <3>1, DeliverEmpty, GenCommittedProp DEF env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>3, <3>2, GenSettleToIndInv DEF env0
    <2>4. CASE d.u.phase = "switching" /\ d.u.back
      <3>1. w1 = w0
        BY ONLY <1>eqw0, <2>eqw1, <2>4 DEF CommitUpdate, U
      <3>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ Deliver(env0, w1.out).eng = eng
            /\ w1.d.u.phase = d.u.phase /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out))
        BY ONLY <1>3, <1>eqw0, <3>1, OnlyRollbackRefl DEF env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>4, <3>2, GenSettleToIndInv DEF env0
    <2> QED
      BY ONLY <1>3, <2>2, <2>3, <2>4
  <1>5. CASE kind = "rollback"
    <2> DEFINE w1 == RollbackUpdate(w0)
    <2> HIDE DEF w1
    <2>eqw1. w1 = RollbackUpdate(w0) BY ONLY DEF w1
    <2>1. act = Settle(w1)
      BY ONLY <1>1, <1>5, <1>eqa, <1>eqw0, <2>eqw1 DEF Act, OnUpdate, inp, RevisionInputs
    <2>2. CASE d.u.phase = "preparing"
      <3>1. w1 = Abandon(w0)
        BY ONLY <1>eqw0, <2>eqw1, <2>2 DEF RollbackUpdate, U
      <3>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ w1.d.u.phase = "abandoned" /\ Deliver(env0, w1.out).eng = eng
        BY ONLY <1>0, <1>3, <1>eqw0, <2>2, <3>1, GenAbandonProp DEF OnlyRollbackAdded, env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>2, <3>2, GenSettleToIndInv DEF env0
    <2>3. CASE d.u.phase = "switching" /\ ~d.u.back
      <3>1. w1 = SetU(w0, "rollbackAsked", TRUE)
        BY ONLY <1>eqw0, <2>eqw1, <2>3 DEF RollbackUpdate, U
      <3>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ Deliver(env0, w1.out).eng = eng
            /\ w1.d.u.phase = d.u.phase /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out))
        <4>1. GenActiveInv(p, SetU(w0, "rollbackAsked", TRUE), env0)
              /\ SetU(w0, "rollbackAsked", TRUE).out = w0.out
              /\ SetU(w0, "rollbackAsked", TRUE).d.u.phase = w0.d.u.phase
          BY ONLY <1>3, GenActiveSetU
        <4>2. Deliver(env0, w1.out) = env0
          BY ONLY <1>3, <3>1, <4>1, DeliverEmpty
        <4> QED
          BY ONLY <1>3, <1>eqw0, <3>1, <4>1, <4>2, OnlyRollbackRefl DEF env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>3, <3>2, GenSettleToIndInv DEF env0
    <2>4. CASE d.u.phase = "trial"
      <3>1. w1 = RollBack(w0, 0) /\ 0 \notin 1..Len(p.nodes)
        <4>1. w1 = RollBack(w0, 0)
          BY ONLY <1>eqw0, <2>eqw1, <2>4 DEF RollbackUpdate, U
        <4>2. 0 \notin 1..Len(p.nodes)
          BY ONLY <1>0, IsSeqLen DEF PlanOk
        <4> QED
          BY ONLY <4>1, <4>2
      <3>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ w1.d.u.phase \in {"switching", "rolled_back"}
            /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out)) /\ Deliver(env0, w1.out).eng = eng
        <4>1. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ w1.d.u.phase \in {"switching", "rolled_back"}
              /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out))
          BY ONLY <1>0, <1>3, <1>eqw0, <2>4, <3>1, GenRollBackProp
        <4> QED
          BY ONLY <4>1 DEF OnlyRollbackAdded, env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>4, <3>2, GenSettleToIndInv DEF env0
    <2>5. CASE d.u.phase = "switching" /\ d.u.back
      <3>1. w1 = w0
        BY ONLY <1>eqw0, <2>eqw1, <2>5 DEF RollbackUpdate, U
      <3>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ Deliver(env0, w1.out).eng = eng
            /\ w1.d.u.phase = d.u.phase /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out))
        BY ONLY <1>3, <1>eqw0, <3>1, OnlyRollbackRefl DEF env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>5, <3>2, GenSettleToIndInv DEF env0
    <2> QED
      BY ONLY <1>3, <2>2, <2>3, <2>4, <2>5
  <1>6. CASE kind = "threshold"
    <2>1. CASE d.u.phase = "trial" /\ d.trial
      <3> DEFINE w1 == RollBack(w0, 0)
      <3> HIDE DEF w1
      <3>eqw1. w1 = RollBack(w0, 0) BY ONLY DEF w1
      <3>1. act = Settle(w1) /\ 0 \notin 1..Len(p.nodes)
        <4>1. act = Settle(w1)
          BY ONLY <1>1, <1>6, <1>eqa, <1>eqw0, <2>1, <3>eqw1 DEF Act, U, inp, RevisionInputs
        <4>2. 0 \notin 1..Len(p.nodes)
          BY ONLY <1>0, IsSeqLen DEF PlanOk
        <4> QED
          BY ONLY <4>1, <4>2
      <3>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ w1.d.u.phase \in {"switching", "rolled_back"}
            /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out)) /\ Deliver(env0, w1.out).eng = eng
        <4>1. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ w1.d.u.phase \in {"switching", "rolled_back"}
              /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out))
          BY ONLY <1>0, <1>3, <1>eqw0, <2>1, <3>1, <3>eqw1, GenRollBackProp
        <4> QED
          BY ONLY <4>1 DEF OnlyRollbackAdded, env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <3>1, <3>2, GenSettleToIndInv DEF env0
    <2>2. CASE ~(d.u.phase = "trial" /\ d.trial)
      <3>1. act = Settle(w0)
        BY ONLY <1>1, <1>3, <1>6, <1>eqa, <1>eqw0, <2>2 DEF Act, U, Settle, Ended, inp, RevisionInputs
      <3>2. GenActiveInv(p, w0, Deliver(env0, w0.out)) /\ Deliver(env0, w0.out).eng = eng
            /\ w0.d.u.phase = d.u.phase /\ OnlyRollbackAdded(env0, Deliver(env0, w0.out))
        BY ONLY <1>3, <1>eqw0, OnlyRollbackRefl DEF env0
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <3>1, <3>2, GenSettleToIndInv DEF env0
    <2> QED
      BY <2>1, <2>2
  <1>7. CASE kind = "begin_trial"
    <2> DEFINE w1 == IF d.u.phase = "trial" /\ d.u.switchBegan THEN [w0 EXCEPT !.d.trial = TRUE] ELSE w0
    <2> HIDE DEF w1
    <2>eqw1. w1 = (IF d.u.phase = "trial" /\ d.u.switchBegan THEN [w0 EXCEPT !.d.trial = TRUE] ELSE w0) BY ONLY DEF w1
    <2>1. act = Settle(w1) /\ w1.out = << >>
      <3>1. DaemonShape(d)
        BY ONLY <1>i0, Zenon DEF TypeInv
      <3> QED
        BY ONLY <1>1, <1>3, <1>7, <1>eqa, <1>eqw0, <2>eqw1, <3>1 DEF Act, U, Settle, Ended, inp, RevisionInputs, DaemonShape
    <2>2. GenActiveInv(p, w1, Deliver(env0, w1.out)) /\ Deliver(env0, w1.out).eng = eng
          /\ w1.d.u.phase = d.u.phase /\ OnlyRollbackAdded(env0, Deliver(env0, w1.out))
      <3>0. Deliver(env0, w1.out) = env0
        BY ONLY <2>1, DeliverEmpty
      <3>1. CASE d.u.phase = "trial" /\ d.u.switchBegan
        <4>0. GenActiveInv(p, w0, env0)
          BY ONLY <1>3, Zenon
        <4>1. w1 = [w0 EXCEPT !.d.trial = TRUE]
          BY ONLY <2>eqw1, <3>1
        <4>2. WorldShape(w1) /\ w1.out = w0.out /\ w1.d.active = w0.d.active /\ w1.d.ended = w0.d.ended
              /\ w1.d.u = w0.d.u /\ w1.d.trial = TRUE /\ TRUE \in BOOLEAN
          BY ONLY <4>0, <4>1 DEF GenActiveInv, WorldShape, DaemonShape
        <4>3. GenActiveInv(p, w1, env0)
          BY ONLY <4>0, <4>2, GenActiveTrial
        <4> QED
          BY ONLY <1>3, <1>eqw0, <3>0, <4>2, <4>3, OnlyRollbackRefl DEF env0
      <3>2. CASE ~(d.u.phase = "trial" /\ d.u.switchBegan)
        BY ONLY <1>3, <1>eqw0, <2>eqw1, <3>0, <3>2, OnlyRollbackRefl DEF env0
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>2, GenSettleToIndInv DEF env0
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7

THEOREM StepWakeGen ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "generation", Wake
  PROVE  IndInv' /\ KeptEpochAct
  <1>1. CASE ~d.active
    BY <1>1, StepWakeInactive
  <1>2. CASE d.active
    <2> DEFINE p == Plan[1]
    <2>0. PlanOk(p) /\ p.form = "generation"
      BY Assumptions DEF Sizes
    <2>i0. TypeInv /\ StreamInv /\ PageInv /\ ReqInv /\ CommitInv /\ DaemonInv
      BY Zenon DEF IndInv
    <2>d0. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv
      BY ONLY <2>i0, Zenon DEF DaemonInv
    <2>t0. IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "generation"
      OBVIOUS
    <2>1. PICK a \in 0..Len(hellos), b \in 0..Len(reports), c \in 0..Len(exits) :
            /\ a + b + c \in 1..MaxEvents
            /\ DaemonActs([k |-> "advance",
                           events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)],
                          SubSeq(exits, c + 1, Len(exits)))
            /\ hellos' = SubSeq(hellos, a + 1, Len(hellos))
            /\ reports' = SubSeq(reports, b + 1, Len(reports))
            /\ UNCHANGED next /\ OutsideDaemon
      BY DEF Wake
    <2> DEFINE es == SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)
               xs == SubSeq(exits, c + 1, Len(exits))
               inp == [k |-> "advance", events |-> es]
    <2>2. /\ IsSeq(es) /\ IsSeq(hellos') /\ IsSeq(reports') /\ IsSeq(xs)
          /\ (\A i \in 1..Len(hellos') : \E j \in 1..Len(hellos) : hellos'[i] = hellos[j])
          /\ (\A i \in 1..Len(reports') : \E j \in 1..Len(reports) : reports'[i] = reports[j])
          /\ (\A i \in 1..Len(xs) : \E j \in 1..Len(exits) : xs[i] = exits[j])
          /\ (\A i \in 1..Len(es) :
                \/ (\E j \in 1..Len(hellos) : es[i] = hellos[j])
                \/ (\E j \in 1..Len(reports) : es[i] = reports[j])
                \/ (\E j \in 1..Len(exits) : es[i] = exits[j]))
      BY <2>1, WakeSliceProp
    <2>3. PICK refuse \in SUBSET Refusals :
            LET act == Act(d, inp, refuse)
                env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> xs]
                env == Deliver(env0, act.out)
                ended == d.active /\ ~act.d.active /\ act.d.ended # << >>
                         /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>
            IN /\ d' = act.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
               /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
               /\ rolledAt' = IF ended THEN [wd \in Worlds |-> Len(stream[wd])] ELSE rolledAt
               /\ rolledGens' = IF ended /\ d.u.form = "generation"
                                THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                                ELSE rolledGens
               /\ rolled' = IF ended /\ d.u.form = "epoch"
                            THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                            ELSE rolled
      BY ONLY <2>1 DEF DaemonActs, DaemonActsOn
    <2> DEFINE env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> xs]
               act == Act(d, inp, refuse)
               env == Deliver(env0, act.out)
               ended == d.active /\ ~act.d.active /\ act.d.ended # << >>
                        /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>
               w0 == [d |-> d, out |-> << >>, refuse |-> refuse]
               we == Events(w0, es)
               wa == Advance(w0, es)
    <2>3a. /\ act = Act(d, inp, refuse) /\ env = Deliver(env0, act.out)
           /\ ended = (d.active /\ ~act.d.active /\ act.d.ended # << >>
                       /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>)
           /\ d' = act.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
           /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
           /\ rolledAt' = IF ended THEN [wd \in Worlds |-> Len(stream[wd])] ELSE rolledAt
           /\ rolledGens' = IF ended /\ d.u.form = "generation"
                            THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                            ELSE rolledGens
           /\ rolled' = IF ended /\ d.u.form = "epoch"
                        THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                        ELSE rolled
      BY ONLY <2>3, Zenon DEF act, env0, env, ended
    <2> HIDE DEF es, xs, inp, act, env, ended, w0, we, wa
    <2>eqa. act = Act(d, inp, refuse) BY ONLY DEF act
    <2>eqi. inp = [k |-> "advance", events |-> es] BY ONLY DEF inp
    <2>eqw0. w0 = [d |-> d, out |-> << >>, refuse |-> refuse] BY ONLY DEF w0
    <2>eqwe. we = Events(w0, es) BY ONLY DEF we
    <2>eqwa. wa = Advance(w0, es) BY ONLY DEF wa
    <2>4. EnvInv(env0) /\ GenActiveInv(p, w0, env0) /\ next = 2
          /\ d.u.phase \in {"preparing", "switching", "trial"} /\ w0.out = << >>
      <3>1. \A i \in 1..Len(xs) : xs[i].k = "exit" /\ xs[i].launch \in Launches /\ ExitedLife(xs[i].launch)
        BY ONLY <2>2, <2>d0 DEF ExitInv
      <3>2. EnvInv(env0)
        BY ONLY <2>2, <2>t0, <3>1, Env0FromIndInv
      <3>3. WorldShape(w0) /\ w0.d = d /\ w0.out = << >> /\ Deliver(env0, w0.out) = env0
        <4>1. DaemonShape(d) /\ UpdateShape(d.u)
          BY ONLY <2>i0, Zenon DEF TypeInv
        <4> QED
          BY ONLY <2>eqw0, <4>1, IsSeqEmpty, DeliverEmpty DEF WorldShape
      <3> QED
        BY ONLY <1>2, <2>t0, <3>2, <3>3, GenPlanToActive DEF env0
    <2>5. \A i \in 1..Len(es) : GenEventOk(p, d.u.phase, env0, es[i])
      <3> SUFFICES ASSUME NEW i \in 1..Len(es) PROVE GenEventOk(p, d.u.phase, env0, es[i])
        OBVIOUS
      <3>0. i \in 1..Len(es)
        OBVIOUS
      <3>1. CASE \E j \in 1..Len(hellos) : es[i] = hellos[j]
        BY ONLY <2>d0, <3>1 DEF ExitInv, GenEventOk
      <3>2. CASE \E j \in 1..Len(reports) : es[i] = reports[j]
        <4>1. PICK j \in 1..Len(reports) : es[i] = reports[j]
          BY ONLY <3>2
        <4>2. reports[j].k = "report" /\ reports[j].launch \in Launches /\ reports[j].r.k # "room_wanted"
          BY ONLY <2>d0, <4>1 DEF ExitInv
        <4>3. reports[j].r.k = "prepared" => reports[j].r.g = 2
          BY ONLY <2>d0, <2>t0, <4>1, <4>2 DEF GenPlanInv
        <4>4. d.u.phase = "preparing" =>
                /\ reports[j].r.k # "rolled_back"
                /\ (reports[j].launch \in {p.nodes[k].launch : k \in DOMAIN p.nodes} /\ reports[j].r.k = "prepared" =>
                      env0.eng[reports[j].launch].numbered = 2
                      /\ (AliveEnv(env0, reports[j].launch) => env0.eng[reports[j].launch].gst = "prepared"))
          BY ONLY <1>2, <2>d0, <2>t0, <4>1, <4>2 DEF GenPlanInv, Alive, AliveEnv, env0
        <4>5. d.u.phase \in {"switching", "trial"} =>
                (reports[j].launch \in {p.nodes[k].launch : k \in DOMAIN p.nodes} /\ reports[j].r.k = "rolled_back" =>
                   GenDoneEnv(env0, reports[j].launch))
          <5>1. d.u.phase \in {"switching", "trial"} =>
                  \A m \in 1..Len(reports) :
                    reports[m].k = "report" /\ reports[m].launch \in {p.nodes[k].launch : k \in DOMAIN p.nodes}
                    /\ reports[m].r.k = "rolled_back" => GenDone(reports[m].launch)
            BY ONLY <1>2, <2>d0, <2>t0, Zenon DEF GenPlanInv
          <5> QED
            BY ONLY <4>1, <4>2, <5>1 DEF GenDone, GenDoneEnv, Alive, AliveEnv, env0
        <4> QED
          BY ONLY <4>1, <4>2, <4>3, <4>4, <4>5 DEF GenEventOk
      <3>3. CASE \E j \in 1..Len(exits) : es[i] = exits[j]
        BY ONLY <2>d0, <3>3 DEF ExitInv, ExitedLife, GenEventOk, AliveEnv, env0
      <3> QED
        BY ONLY <2>2, <3>0, <3>1, <3>2, <3>3
    <2>6. /\ GenActiveInv(p, we, Deliver(env0, we.out))
          /\ Deliver(env0, we.out).eng = env0.eng
          /\ (d.u.phase = "preparing" => we.d.u.phase \in {"preparing", "abandoned"})
          /\ (d.u.phase \in {"switching", "trial"} =>
                we.d.u.phase \in {"switching", "trial", "rolled_back"}
                /\ OnlyRollbackAdded(env0, Deliver(env0, we.out)))
      BY ONLY <2>0, <2>2, <2>4, <2>5, <2>eqw0, <2>eqwe, GenEventsProp
    <2>7. /\ act = Settle(wa)
          /\ GenActiveInv(p, wa, Deliver(env0, wa.out))
          /\ Deliver(env0, wa.out).eng = eng
          /\ (wa.d.u.phase = "preparing" => d.u.phase = "preparing")
          /\ (wa.d.u.phase = "rolled_back" => d.u.phase \in {"switching", "trial"})
          /\ (d.u.phase \in {"switching", "trial"} /\ wa.d.u.phase \in {"switching", "trial"}
              => OnlyRollbackAdded(env0, Deliver(env0, wa.out)))
      <3>1. act = Settle(wa)
        BY ONLY <1>2, <2>eqa, <2>eqi, <2>eqw0, <2>eqwa DEF Act, AdvanceUpdater, RevisionInputs
      <3>2. CASE Ended(we.d.u.phase)
        <4>1. wa = we
          BY ONLY <2>eqwe, <2>eqwa, <3>2 DEF Advance, U
        <4> QED
          BY ONLY <2>4, <2>6, <3>1, <4>1 DEF Ended, env0
      <3>3. CASE ~Ended(we.d.u.phase)
        <4>1. wa = Progress(we)
          BY ONLY <2>eqwe, <2>eqwa, <3>3 DEF Advance, U
        <4>2. /\ GenActiveInv(p, wa, Deliver(env0, wa.out))
              /\ Deliver(env0, wa.out).eng = Deliver(env0, we.out).eng
              /\ (we.d.u.phase = "preparing" => wa.d.u.phase \in {"preparing", "switching"})
              /\ (we.d.u.phase \in {"switching", "trial"} => wa.d.u.phase # "preparing")
              /\ (we.d.u.phase \in {"switching", "trial"} /\ wa.d.u.phase \in {"switching", "trial"}
                  => OnlyRollbackAdded(Deliver(env0, we.out), Deliver(env0, wa.out)))
          BY ONLY <2>0, <2>6, <3>3, <4>1, GenProgressProp
        <4>3. (wa.d.u.phase = "preparing" => d.u.phase = "preparing")
              /\ (wa.d.u.phase = "rolled_back" => d.u.phase \in {"switching", "trial"})
          BY ONLY <2>4, <2>6, <3>3, <4>2 DEF Ended
        <4>4. d.u.phase \in {"switching", "trial"} /\ wa.d.u.phase \in {"switching", "trial"}
              => OnlyRollbackAdded(env0, Deliver(env0, wa.out))
          <5>1. EnvInv(Deliver(env0, we.out)) /\ EnvInv(Deliver(env0, wa.out))
            BY ONLY <2>6, <4>2 DEF GenActiveInv
          <5> QED
            BY ONLY <2>4, <2>6, <3>3, <4>2, <5>1, OnlyRollbackTrans DEF Ended
        <4> QED
          BY ONLY <2>6, <3>1, <4>2, <4>3, <4>4 DEF env0
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY ONLY <1>2, <2>1, <2>2, <2>3a, <2>4, <2>7, <2>t0, GenSettleToIndInv DEF env0
  <1> QED
    BY <1>1, <1>2

THEOREM StepRelaunchGen ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "generation", RelaunchPrevious
  PROVE  IndInv' /\ KeptEpochAct
  BY DEF RelaunchPrevious, IndInv, DaemonInv, GenPlanInv
=============================================================================
