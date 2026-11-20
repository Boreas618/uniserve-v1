---------------------- MODULE ConvergenceDaemonEpoch3 -----------------------
(***************************************************************************)
(* Part 3 of epoch-mode daemon proofs: event handling in `Wake`            *)
(* (`EpochEventOk`, `EpochOneEventProp`, `EpochEventsProp`).               *)
(***************************************************************************)
EXTENDS ConvergenceDaemonEpoch2

USE Assumptions DEF Design

EpochEventOk(ev) ==
    /\ ev.k \in {"hello", "report", "exit"}
    /\ ev.launch \in Launches
    /\ (ev.k = "report" => ev.r.k # "room_wanted")

LEMMA EpochOneEventProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w, EpochActiveInv(p, w, Deliver(env0, w.out)),
         NEW ev, EpochEventOk(ev)
  PROVE  LET step ==
               IF Ended(U(w).phase) THEN w
               ELSE CASE ev.k = "hello" -> Hello(w, ev.host, ev.launch, ev.build)
                      [] ev.k = "report" -> ReportArrived(w, ev.host, ev.launch, ev.r)
                      [] ev.k = "exit" -> Exit(w, ev.host, ev.launch)
         IN EpochActiveInv(p, step, Deliver(env0, step.out))
  <1> DEFINE e0 == Deliver(env0, w.out)
             u == w.d.u
             step ==
               IF Ended(U(w).phase) THEN w
               ELSE CASE ev.k = "hello" -> Hello(w, ev.host, ev.launch, ev.build)
                      [] ev.k = "report" -> ReportArrived(w, ev.host, ev.launch, ev.r)
                      [] ev.k = "exit" -> Exit(w, ev.host, ev.launch)
  <1> HIDE DEF step
  <1> SUFFICES EpochActiveInv(p, step, Deliver(env0, step.out))
    BY Zenon DEF step
  <1>0. WorldShape(w) /\ IsSeq(u.nodes) /\ IsSeq(u.targets)
        /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ DOMAIN p.launches = 1..Len(p.launches)
    <2>1. WorldShape(w) /\ IsSeq(u.nodes) /\ IsSeq(u.targets)
      BY DEF EpochActiveInv
    <2>2. IsSeq(p.nodes) /\ IsSeq(p.launches)
      BY DEF PlanOk
    <2>3. DOMAIN p.nodes = 1..Len(p.nodes) /\ DOMAIN p.launches = 1..Len(p.launches)
      BY ONLY <2>2, IsSeqLen
    <2> QED
      BY ONLY <2>1, <2>3
  <1>1. CASE Ended(u.phase)
    <2>1. step = w
      BY ONLY <1>1 DEF step, U, u
    <2> QED
      BY <2>1
  <1>2. CASE ~Ended(u.phase) /\ ev.k = "hello"
    <2>0. step = Hello(w, ev.host, ev.launch, ev.build)
      BY ONLY <1>2, Zenon DEF step, U, u
    <2> DEFINE at == NodeOf(u, ev.host, ev.launch)
    <2>1. CASE u.phase # "preparing" \/ at.i = 0 \/ ~at.target
      <3>1. step = w
        BY ONLY <2>0, <2>1 DEF Hello, U, u, at
      <3> QED
        BY <3>1
    <2>2. CASE u.phase = "preparing" /\ at.i # 0 /\ at.target
      <3>1. CASE u.build = ""
        <4>1. step = SetU(w, "build", ev.build)
          BY <2>0, <2>2, <3>1 DEF Hello, U, EpochActiveInv
        <4> QED
          BY <4>1, UpdateFieldsMem, EpochActiveSetU
      <3>2. CASE u.build # "" /\ u.build = ev.build
        <4>1. step = w
          BY <2>0, <2>2, <3>2 DEF Hello, U, EpochActiveInv
        <4> QED
          BY <4>1
      <3>3. CASE u.build # "" /\ u.build # ev.build
        <4>1. step = Abandon(w)
          BY <2>0, <2>2, <3>3 DEF Hello, U, EpochActiveInv
        <4> QED
          BY <2>2, <4>1, EpochAbandonProp
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>1, <2>2
  <1>3. CASE ~Ended(u.phase) /\ ev.k = "report"
    <2>0a. step = ReportArrived(w, ev.host, ev.launch, ev.r)
      BY ONLY <1>3, Zenon DEF step, U, u
    <2> DEFINE at == NodeOf(u, ev.host, ev.launch)
    <2>0. /\ at.target \in BOOLEAN
          /\ (at.target => at.i \in 1..Len(p.launches) /\ u.targets[at.i].launch = ev.launch)
          /\ (~at.target => at.i \in 0..Len(p.nodes) /\ (at.i # 0 => u.nodes[at.i].launch = ev.launch))
      <3>1. Len(u.nodes) = Len(p.nodes) /\ Len(u.targets) = Len(p.launches) /\ u.form = "epoch"
        BY DEF EpochActiveInv
      <3> QED
        BY <1>0, <3>1, NodeOfProp
    <2>0b. ev.r.k # "room_wanted" /\ u.form = "epoch" /\ at = NodeOf(w.d.u, ev.host, ev.launch)
      BY <1>3 DEF EpochEventOk, EpochActiveInv, at, u
    <2> HIDE DEF at
    <2>1. CASE at.i = 0
      <3>1. step = w
        BY ONLY <2>0a, <2>0b, <2>1 DEF ReportArrived, RefuseRoom, U
      <3> QED
        BY <3>1
    <2>2. CASE at.i # 0 /\ at.target
      <3> DEFINE j == at.i
      <3>0. step = TargetReport(w, j, ev.r) /\ j \in 1..Len(p.launches)
        BY ONLY <2>0a, <2>0b, <2>0, <2>2 DEF ReportArrived, AsksRoom, U, j
      <3>1. CASE u.phase = "preparing" /\ ev.r.k = "parked"
        <4> DEFINE ts1 == [u.targets EXCEPT ![j].gen = ev.r.g, ![j].shares = ev.r.shares]
                   w1 == SetU(w, "targets", ts1)
                   w2 == SetRec(w1, u.te, "gen", ev.r.g)
                   w3 == SetU(w2, "parked", u.parked \cup {j})
        <4> HIDE DEF ts1, w1, w2, w3
        <4>eq1. w1 = SetU(w, "targets", ts1) BY ONLY DEF w1
        <4>eq2. w2 = SetRec(w1, u.te, "gen", ev.r.g) BY ONLY DEF w2
        <4>eq3. w3 = SetU(w2, "parked", u.parked \cup {j}) BY ONLY DEF w3
        <4>1af. /\ "targets" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
                /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "retire" \in UpdateFields
                /\ "nodes" \in UpdateFields /\ "bystanders" \in UpdateFields
                /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1a. WorldShape(w1) /\ w1.out = w.out /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
               /\ w1.d.trial = w.d.trial /\ w1.d.u.targets = ts1
               /\ w1.d.u.form = u.form /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
               /\ w1.d.u.te = u.te /\ w1.d.u.retire = u.retire /\ w1.d.u.nodes = u.nodes
               /\ w1.d.u.bystanders = u.bystanders /\ w1.d.u.launches = u.launches
               /\ w1.d.u.relaunchDue = u.relaunchDue
          BY ONLY <1>0, <4>eq1, <4>1af, SetUProp DEF u
        <4>1b. WorldShape(w2) /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
               /\ w2.d.trial = w.d.trial /\ w2.d.u = w1.d.u
          BY ONLY <4>1a, <4>eq2, SetRecProp
        <4>1cf. /\ "parked" \in UpdateFields /\ "targets" \in UpdateFields /\ "form" \in UpdateFields
                /\ "phase" \in UpdateFields /\ "back" \in UpdateFields /\ "te" \in UpdateFields
                /\ "retire" \in UpdateFields /\ "nodes" \in UpdateFields /\ "bystanders" \in UpdateFields
                /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1c. WorldShape(w3) /\ w3.out = w.out /\ w3.d.active = w.d.active /\ w3.d.ended = w.d.ended
               /\ w3.d.trial = w.d.trial /\ w3.d.u.targets = ts1
               /\ w3.d.u.form = u.form /\ w3.d.u.phase = u.phase /\ w3.d.u.back = u.back
               /\ w3.d.u.te = u.te /\ w3.d.u.retire = u.retire /\ w3.d.u.nodes = u.nodes
               /\ w3.d.u.bystanders = u.bystanders /\ w3.d.u.launches = u.launches
               /\ w3.d.u.relaunchDue = u.relaunchDue
          BY ONLY <4>1a, <4>1b, <4>eq3, <4>1cf, SetUProp
        <4>1. step = w3 /\ w3.out = w.out
          BY ONLY <3>0, <3>1, <4>1c, <4>eq1, <4>eq2, <4>eq3 DEF TargetReport, U, u, ts1
        <4>2. IsSeq(ts1) /\ Len(ts1) = Len(p.launches)
              /\ \A k \in 1..Len(p.launches) :
                    ts1[k] = IF k = j THEN [u.targets[j] EXCEPT !.gen = ev.r.g, !.shares = ev.r.shares] ELSE u.targets[k]
          <5>1. IsSeq(u.targets) /\ Len(u.targets) = Len(p.launches) /\ j \in 1..Len(u.targets)
            BY <3>0 DEF EpochActiveInv
          <5> QED
            BY ONLY <5>1, IsSeqExcept DEF ts1
        <4>3. \A k \in DOMAIN p.launches :
                /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN ts1[k]
                /\ ts1[k].launch = p.launches[k].launch
                /\ ts1[k].host = p.launches[k].host
                /\ ts1[k].epoch = p.te
                /\ ts1[k].scopes = p.launches[k].scopes
          <5>1. \A k \in DOMAIN p.launches :
                  /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN u.targets[k]
                  /\ u.targets[k].launch = p.launches[k].launch
                  /\ u.targets[k].host = p.launches[k].host
                  /\ u.targets[k].epoch = p.te
                  /\ u.targets[k].scopes = p.launches[k].scopes
            BY DEF EpochActiveInv
          <5> QED
            BY ONLY <1>0, <3>0, <4>2, <5>1
        <4> QED
          <5>1. EpochActiveInv(p, w, e0)
            OBVIOUS
          <5> QED
            BY ONLY <4>1c, <4>1, <4>2, <4>3, <5>1, IsaM("auto") DEF EpochActiveInv
      <3>2. CASE u.phase = "preparing" /\ ev.r.k # "parked"
        <4>1. CASE IsFailure(ev.r)
          <5>1. step = Abandon(w)
            BY ONLY <2>0b, <3>0, <3>2, <4>1 DEF TargetReport, U, u
          <5> QED
            BY <3>2, <5>1, EpochAbandonProp
        <4>2. CASE ~IsFailure(ev.r)
          <5>1. step = w
            BY ONLY <2>0b, <3>0, <3>2, <4>2 DEF TargetReport, U, u
          <5> QED
            BY <5>1
        <4> QED
          BY <4>1, <4>2
      <3>3. CASE u.phase = "switching" /\ ~u.back /\ ev.r.k = "serving"
        <4>1. CASE w.d.recs[u.te].gen # 0 /\ w.d.recs[u.te].gen # ev.r.g
          <5>1. step = RollBack(w, j)
            BY ONLY <2>0b, <3>0, <3>3, <4>1 DEF TargetReport, U, u
          <5> QED
            BY <3>0, <3>3, <5>1, EpochRollBackProp
        <4>2. CASE ~(w.d.recs[u.te].gen # 0 /\ w.d.recs[u.te].gen # ev.r.g)
          <5> DEFINE ws == IF u.tserving = {} THEN Serve(w, u.te) ELSE w
                     es == Deliver(env0, ws.out)
          <5> HIDE DEF ws, es
          <5>eqws. ws = (IF u.tserving = {} THEN Serve(w, u.te) ELSE w) BY ONLY DEF ws
          <5>eqes. es = Deliver(env0, ws.out) BY ONLY DEF es
          <5>1. step = SetU(ws, "tserving", u.tserving \cup {j})
            BY ONLY <2>0b, <3>0, <3>3, <4>2, <5>eqws DEF TargetReport, U, u
          <5>2. WorldShape(ws) /\ ws.d = w.d /\ EpochEnv(p, es) /\ es.eng = e0.eng /\ es.cmds = e0.cmds
            <6>1. CASE u.tserving = {}
              <7> DEFINE m == [k |-> "serve", epoch |-> u.te]
              <7> HIDE DEF m
              <7>eqm. m = [k |-> "serve", epoch |-> u.te] BY ONLY DEF m
              <7>0. EpochEnv(p, e0) /\ EnvInv(e0) /\ u.te \in DOMAIN Seed /\ IsSeq(w.out)
                BY DEF EpochActiveInv, EpochEnv, PlanOk, WorldShape
              <7>1a. ws = Send(w, m) /\ m.epoch \in DOMAIN Seed
                BY ONLY <5>eqws, <6>1, <7>0, <7>eqm DEF Serve
              <7>1. ws = Send(w, m) /\ IsSeq(w.out) /\ es = DeliverOne(e0, m) /\ m.epoch \in DOMAIN Seed
                BY ONLY <1>0, <5>eqes, <7>0, <7>1a, SendEnv DEF WorldShape, e0
              <7>2. EnvInv(es) /\ EnvGstEq(e0, es) /\ es.cmds = e0.cmds /\ es.eng = e0.eng
                BY ONLY <7>0, <7>1, <7>eqm, DeliverOneServe
              <7>3. WorldShape(ws) /\ ws.d = w.d
                BY ONLY <1>0, <7>1, IsSeqAppend DEF Send, WorldShape
              <7> QED
                BY ONLY <7>0, <7>2, <7>3 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
            <6>2. CASE u.tserving # {}
              <7>1. ws = w /\ es = e0
                BY ONLY <5>eqws, <5>eqes, <6>2 DEF e0
              <7> QED
                BY <1>0, <7>1 DEF EpochActiveInv, e0
            <6> QED
              BY ONLY <6>1, <6>2
          <5>3. EpochActiveInv(p, ws, es)
            <6>1. EpochActiveInv(p, w, e0)
              OBVIOUS
            <6> QED
              BY ONLY <3>3, <5>2, <6>1, EpochActiveSameDEng DEF u
          <5> QED
            BY ONLY <5>1, <5>3, <5>eqes, UpdateFieldsMem, EpochActiveSetU
        <4> QED
          BY <4>1, <4>2
      <3>4. CASE u.phase = "switching" /\ u.back /\ ev.r.k = "drained"
        <4>1. step = SetU(w, "tleft", u.tleft \cup {j})
          BY ONLY <2>0b, <3>0, <3>4 DEF TargetReport, U, u
        <4> QED
          BY <4>1, UpdateFieldsMem, EpochActiveSetU
      <3>5. CASE u.phase = "switching" /\ u.back /\ ev.r.k = "shrunk"
        <4> DEFINE PDr(n) == DrainsAcross(u, n)
                   ns == Filter(u.nodes, PDr)
                   eg == Deliver(env0, step.out)
        <4> HIDE DEF PDr, ns, eg
        <4>1. step = GrowOn(w, {ev.r.host}, ns)
          BY ONLY <2>0b, <3>0, <3>5 DEF TargetReport, U, u, PDr, ns
        <4>2. IsSeq(ns) /\ \A k \in 1..Len(ns) : ns[k].launch \in Launches
          <5>1. /\ IsSeq(Filter(u.nodes, PDr))
                /\ (\A k \in 1..Len(Filter(u.nodes, PDr)) : \E i \in 1..Len(u.nodes) : Filter(u.nodes, PDr)[k] = u.nodes[i] /\ PDr(u.nodes[i]))
            BY ONLY <1>0, FilterProp, IsaM("blast")
          <5>2. \A i \in 1..Len(u.nodes) : u.nodes[i].launch \in Launches
            BY EpochNodeLaunchProps
          <5> QED
            BY ONLY <5>1, <5>2 DEF ns
        <4>3. /\ WorldShape(step) /\ step.d = w.d /\ EnvInv(eg) /\ EnvGstEq(e0, eg) /\ eg.eng = e0.eng
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(eg.cmds[l])
                    /\ (\A idx \in 1..Len(e0.cmds[l]) : eg.cmds[l][idx] = e0.cmds[l][idx])
                    /\ (\A idx \in (Len(e0.cmds[l]) + 1)..Len(eg.cmds[l]) : eg.cmds[l][idx].k = "grow")
          <5>1. EnvInv(e0)
            BY DEF EpochActiveInv, EpochEnv
          <5> QED
            BY ONLY <1>0, <4>1, <4>2, <5>1, GrowOnProp DEF eg, e0
        <4>4. EpochNoGenCmds(eg)
          <5>0. EnvInv(e0) /\ EpochNoGenCmds(e0)
            BY DEF EpochActiveInv, EpochEnv
          <5>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
            <6> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
              OBVIOUS
            <6> QED
              BY ONLY <4>3, <5>0, IsSeqLen DEF EnvInv, EnvType
          <5> QED
            BY ONLY <4>3, <5>0, <5>1 DEF EpochNoGenCmds
        <4> QED
          <5>eqeg. eg = Deliver(env0, step.out) BY ONLY DEF eg
          <5>1. EpochActiveInv(p, w, e0)
            OBVIOUS
          <5>1b. EpochEnv(p, e0)
            BY DEF EpochActiveInv
          <5>2. EpochEnv(p, eg)
            BY ONLY <4>3, <4>4, <5>1b DEF EpochEnv, EnvGstEq
          <5>3. EpochActiveInv(p, step, eg)
            BY ONLY <3>5, <4>3, <5>1, <5>2, EpochActiveSameDEng DEF u
          <5> QED
            BY ONLY <5>eqeg, <5>3
      <3>6. CASE u.phase = "switching" /\ u.back /\ ev.r.k \notin {"drained", "shrunk"}
        <4>1. CASE IsFailure(ev.r) /\ j \notin u.tleft
          <5> DEFINE ws == SetU(w, "tleft", u.tleft \cup {j})
                     m == [k |-> "stop", launch |-> u.targets[j].launch]
                     es == Deliver(env0, step.out)
          <5> HIDE DEF ws, m, es
          <5>eqws. ws = SetU(w, "tleft", u.tleft \cup {j}) BY ONLY DEF ws
          <5>eqm. m = [k |-> "stop", launch |-> u.targets[j].launch] BY ONLY DEF m
          <5>eqes. es = Deliver(env0, step.out) BY ONLY DEF es
          <5>1a. EpochActiveInv(p, ws, e0) /\ WorldShape(ws) /\ ws.out = w.out /\ ws.d.u.phase = u.phase
            <6>0. "tleft" \in UpdateFields /\ "phase" \in UpdateFields BY ONLY UpdateFieldsMem, Zenon
            <6>1. EpochActiveInv(p, w, Deliver(env0, w.out))
              OBVIOUS
            <6>2. EpochActiveInv(p, ws, Deliver(env0, ws.out))
              BY ONLY <5>eqws, <6>0, <6>1, EpochActiveSetU
            <6>3. WorldShape(ws) /\ ws.out = w.out /\ ws.d.u.phase = u.phase
              BY ONLY <1>0, <5>eqws, <6>0, SetUProp DEF u
            <6> QED
              BY ONLY <6>2, <6>3 DEF e0
          <5>1. step = Send(ws, m) /\ ws.out = w.out /\ IsSeq(ws.out)
                /\ es = DeliverOne(e0, m) /\ m.launch \in Launches
            <6>1. u.targets[j].launch \in Launches
              BY <3>0, EpochNodeLaunchProps DEF EpochActiveInv
            <6>2. step = Send(ws, m)
              BY ONLY <2>0b, <3>0, <3>6, <4>1, <5>eqws, <5>eqm DEF TargetReport, Stop, U, u
            <6> QED
              BY ONLY <5>1a, <5>eqes, <5>eqm, <6>1, <6>2, SendEnv DEF WorldShape, e0
          <5>2. EnvInv(es) /\ EnvGstEq(e0, es) /\ es.cmds = e0.cmds
                /\ \A l \in Launches : e0.eng[l].life = "absent" => es.eng[l].life = "absent"
            <6>1. EnvInv(e0)
              BY DEF EpochActiveInv, EpochEnv
            <6> QED
              BY ONLY <5>1, <5>eqm, <6>1, DeliverOneStop
          <5>3. WorldShape(step) /\ step.d = ws.d
            BY ONLY <5>1a, <5>1, IsSeqAppend DEF Send, WorldShape
          <5> QED
            <6>0. EpochEnv(p, e0)
              BY DEF EpochActiveInv
            <6>1. EpochEnv(p, es)
              BY ONLY <5>2, <6>0 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
            <6>2. EpochActiveInv(p, step, es)
              BY ONLY <3>6, <5>1a, <5>2, <5>3, <6>1, EpochActiveSameDStop DEF u
            <6> QED
              BY ONLY <5>eqes, <6>2
        <4>2. CASE ~(IsFailure(ev.r) /\ j \notin u.tleft)
          <5>1. step = w
            BY ONLY <2>0b, <3>0, <3>6, <4>2 DEF TargetReport, U, u
          <5> QED
            BY <5>1
        <4> QED
          BY <4>1, <4>2
      <3>7. CASE ((u.phase = "switching" /\ ~u.back /\ ev.r.k # "serving") \/ u.phase = "trial") /\ IsFailure(ev.r)
        <4>1. step = RollBack(w, j)
          BY ONLY <2>0b, <3>0, <3>7 DEF TargetReport, U, u, IsFailure
        <4> QED
          BY <3>0, <3>7, <4>1, EpochRollBackProp
      <3>8. CASE ((u.phase = "switching" /\ ~u.back /\ ev.r.k # "serving") \/ u.phase = "trial") /\ ~IsFailure(ev.r)
        <4>1. step = w
          BY ONLY <2>0b, <3>0, <3>8 DEF TargetReport, U, u
        <4> QED
          BY <4>1
      <3> QED
        BY <1>3, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <3>7, <3>8 DEF EpochActiveInv, Phases, Ended
    <2>3. CASE at.i # 0 /\ ~at.target
      <3> DEFINE i == at.i
      <3>0. step = PreviousReport(w, i, ev.r) /\ i \in 1..Len(p.nodes)
        BY ONLY <2>0a, <2>0b, <2>0, <2>3 DEF ReportArrived, AsksRoom, U, i
      <3>1. CASE u.phase = "switching" /\ ev.r.k = "drained" /\ ev.r.epoch = u.nodes[i].epoch
        <4> DEFINE w1 == SetU(w, "drained", u.drained \cup {i})
        <4> HIDE DEF w1
        <4>eqw1. w1 = SetU(w, "drained", u.drained \cup {i}) BY ONLY DEF w1
        <4>0. EpochActiveInv(p, w1, e0) /\ WorldShape(w1) /\ w1.out = w.out
              /\ w1.d.u.nodes = u.nodes /\ w1.d.u.recompute = u.recompute
              /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
              /\ w1.d.u.relaunchDue = u.relaunchDue
          <5>0. /\ "drained" \in UpdateFields /\ "nodes" \in UpdateFields /\ "recompute" \in UpdateFields
                /\ "phase" \in UpdateFields /\ "back" \in UpdateFields /\ "relaunchDue" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>1. EpochActiveInv(p, w, Deliver(env0, w.out))
            OBVIOUS
          <5>2. EpochActiveInv(p, w1, Deliver(env0, w1.out))
            BY ONLY <4>eqw1, <5>0, <5>1, EpochActiveSetU
          <5>3. WorldShape(w1) /\ w1.out = w.out
                /\ w1.d.u.nodes = u.nodes /\ w1.d.u.recompute = u.recompute
                /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
                /\ w1.d.u.relaunchDue = u.relaunchDue
            BY ONLY <1>0, <4>eqw1, <5>0, SetUProp DEF u
          <5> QED
            BY ONLY <5>2, <5>3 DEF e0
        <4>1. CASE u.back /\ i \notin u.relaunchDue
          <5> DEFINE m == [k |-> "promote", to |-> u.nodes[i].launch,
                           recompute |-> u.recompute, grow |-> DrainsAcross(w1.d.u, u.nodes[i])]
                     es == Deliver(env0, step.out)
          <5> HIDE DEF m, es
          <5>eqm. m = [k |-> "promote", to |-> u.nodes[i].launch,
                       recompute |-> u.recompute, grow |-> DrainsAcross(w1.d.u, u.nodes[i])] BY ONLY DEF m
          <5>eqes. es = Deliver(env0, step.out) BY ONLY DEF es
          <5>1. step = Send(w1, m) /\ w1.out = w.out /\ IsSeq(w1.out)
                /\ es = DeliverOne(e0, m) /\ m.to \in Launches
            <6>1. u.nodes[i].launch \in Launches
              BY <3>0, EpochNodeLaunchProps DEF EpochActiveInv
            <6>2. step = Send(w1, m)
              BY ONLY <3>0, <3>1, <4>0, <4>1, <4>eqw1, <5>eqm DEF PreviousReport, PromotePrevious, PromoteCmd, U, u
            <6> QED
              BY ONLY <4>0, <5>eqes, <5>eqm, <6>1, <6>2, SendEnv DEF WorldShape, e0
          <5>2. /\ EnvInv(es) /\ EnvGstEq(e0, es) /\ es.eng = e0.eng
                /\ Len(es.cmds[m.to]) = Len(e0.cmds[m.to]) + 1
                /\ (\A idx \in 1..Len(e0.cmds[m.to]) : es.cmds[m.to][idx] = e0.cmds[m.to][idx])
                /\ es.cmds[m.to][Len(e0.cmds[m.to]) + 1] = m
                /\ \A l \in Launches : l # m.to => es.cmds[l] = e0.cmds[l]
            <6>1. EnvInv(e0)
              BY DEF EpochActiveInv, EpochEnv
            <6> QED
              BY ONLY <5>1, <5>eqm, <6>1, DeliverOneCmd
          <5>3. EpochNoGenCmds(es)
            <6>0. EnvInv(e0) /\ EpochNoGenCmds(e0)
              BY DEF EpochActiveInv, EpochEnv
            <6>1. Len(e0.cmds[m.to]) \in Nat
              BY ONLY <5>1, <6>0, IsSeqLen DEF EnvInv, EnvType
            <6> QED
              BY ONLY <5>2, <5>eqm, <6>0, <6>1 DEF EpochNoGenCmds
          <5>4. WorldShape(step) /\ step.d = w1.d
            BY ONLY <4>0, <5>1, IsSeqAppend DEF Send, WorldShape
          <5> QED
            <6>0. EpochEnv(p, e0)
              BY DEF EpochActiveInv
            <6>1. EpochEnv(p, es)
              BY ONLY <5>2, <5>3, <6>0 DEF EpochEnv, EnvGstEq
            <6>2. EpochActiveInv(p, step, es)
              BY ONLY <3>1, <4>0, <5>2, <5>4, <6>1, EpochActiveSameDEng DEF u
            <6> QED
              BY ONLY <5>eqes, <6>2
        <4>2. CASE ~(u.back /\ i \notin u.relaunchDue)
          <5>1. step = w1 /\ w1.out = w.out
            BY ONLY <3>0, <3>1, <4>0, <4>2, <4>eqw1 DEF PreviousReport, U, u
          <5> QED
            BY ONLY <4>0, <5>1 DEF e0
        <4> QED
          BY <4>1, <4>2
      <3>2. CASE u.phase = "switching" /\ u.back /\ ev.r.k = "serving"
        <4> DEFINE ep == u.nodes[i].epoch
                   first == ~\E k \in u.acked : u.nodes[k].epoch = ep
                   ws == IF first THEN Serve(w, ep) ELSE w
                   es == Deliver(env0, ws.out)
        <4> HIDE DEF ep, first, ws, es
        <4>eqws. ws = (IF first THEN Serve(w, ep) ELSE w) BY ONLY DEF ws
        <4>eqes. es = Deliver(env0, ws.out) BY ONLY DEF es
        <4>1. step = SetU(ws, "acked", u.acked \cup {i})
          BY ONLY <2>0b, <3>0, <3>2, <4>eqws DEF PreviousReport, PreviousServes, U, u, ep, first
        <4>2. WorldShape(ws) /\ ws.d = w.d /\ EpochEnv(p, es) /\ es.eng = e0.eng /\ es.cmds = e0.cmds
          <5>1. CASE first
            <6> DEFINE m == [k |-> "serve", epoch |-> ep]
            <6> HIDE DEF m
            <6>eqm. m = [k |-> "serve", epoch |-> ep] BY ONLY DEF m
            <6>0. EpochEnv(p, e0) /\ EnvInv(e0) /\ ep \in DOMAIN Seed /\ IsSeq(w.out)
              BY <3>0, EpochNodeLaunchProps DEF EpochActiveInv, EpochEnv, WorldShape, ep
            <6>1a. ws = Send(w, m) /\ m.epoch \in DOMAIN Seed
              BY ONLY <4>eqws, <5>1, <6>0, <6>eqm DEF Serve
            <6>1. ws = Send(w, m) /\ IsSeq(w.out) /\ es = DeliverOne(e0, m) /\ m.epoch \in DOMAIN Seed
              BY ONLY <1>0, <4>eqes, <6>0, <6>1a, SendEnv DEF WorldShape, e0
            <6>2. EnvInv(es) /\ EnvGstEq(e0, es) /\ es.cmds = e0.cmds /\ es.eng = e0.eng
              BY ONLY <6>0, <6>1, <6>eqm, DeliverOneServe
            <6>3. WorldShape(ws) /\ ws.d = w.d
              BY ONLY <1>0, <6>1, IsSeqAppend DEF Send, WorldShape
            <6> QED
              BY ONLY <6>0, <6>2, <6>3 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
          <5>2. CASE ~first
            <6>1. ws = w /\ es = e0
              BY ONLY <4>eqws, <4>eqes, <5>2 DEF e0
            <6> QED
              BY <1>0, <6>1 DEF EpochActiveInv, e0
          <5> QED
            BY ONLY <5>1, <5>2
        <4>3. EpochActiveInv(p, ws, es)
          <5>1. EpochActiveInv(p, w, e0)
            OBVIOUS
          <5> QED
            BY ONLY <3>2, <4>2, <5>1, EpochActiveSameDEng DEF u
        <4> QED
          BY ONLY <4>1, <4>3, <4>eqes, UpdateFieldsMem, EpochActiveSetU
      <3>3. CASE u.phase \in {"switching", "trial"} /\ ~u.back /\ ev.r.k = "shrunk"
        <4> DEFINE PGr(t) == GrowsAcross(u, t)
                   ts == Filter(u.targets, PGr)
                   eg == Deliver(env0, step.out)
        <4> HIDE DEF PGr, ts, eg
        <4>1. step = GrowOn(w, {ev.r.host}, ts)
          BY ONLY <3>0, <3>3 DEF PreviousReport, U, u, PGr, ts
        <4>2. IsSeq(ts) /\ \A k \in 1..Len(ts) : ts[k].launch \in Launches
          <5>1. /\ IsSeq(Filter(u.targets, PGr))
                /\ (\A k \in 1..Len(Filter(u.targets, PGr)) : \E j \in 1..Len(u.targets) : Filter(u.targets, PGr)[k] = u.targets[j] /\ PGr(u.targets[j]))
            BY ONLY <1>0, FilterProp, IsaM("blast")
          <5>2. \A j \in 1..Len(u.targets) : u.targets[j].launch \in Launches
            BY EpochNodeLaunchProps
          <5> QED
            BY ONLY <5>1, <5>2 DEF ts
        <4>3. /\ WorldShape(step) /\ step.d = w.d /\ EnvInv(eg) /\ EnvGstEq(e0, eg) /\ eg.eng = e0.eng
              /\ \A l \in Launches :
                    /\ Len(e0.cmds[l]) <= Len(eg.cmds[l])
                    /\ (\A idx \in 1..Len(e0.cmds[l]) : eg.cmds[l][idx] = e0.cmds[l][idx])
                    /\ (\A idx \in (Len(e0.cmds[l]) + 1)..Len(eg.cmds[l]) : eg.cmds[l][idx].k = "grow")
          <5>1. EnvInv(e0)
            BY DEF EpochActiveInv, EpochEnv
          <5> QED
            BY ONLY <1>0, <4>1, <4>2, <5>1, GrowOnProp DEF eg, e0
        <4>4. EpochNoGenCmds(eg)
          <5>0. EnvInv(e0) /\ EpochNoGenCmds(e0)
            BY DEF EpochActiveInv, EpochEnv
          <5>1. \A l \in Launches : Len(e0.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
            <6> SUFFICES ASSUME NEW l \in Launches PROVE Len(e0.cmds[l]) \in Nat /\ Len(eg.cmds[l]) \in Nat
              OBVIOUS
            <6> QED
              BY ONLY <4>3, <5>0, IsSeqLen DEF EnvInv, EnvType
          <5> QED
            BY ONLY <4>3, <5>0, <5>1 DEF EpochNoGenCmds
        <4> QED
          <5>eqeg. eg = Deliver(env0, step.out) BY ONLY DEF eg
          <5>1. EpochActiveInv(p, w, e0)
            OBVIOUS
          <5>1b. EpochEnv(p, e0)
            BY DEF EpochActiveInv
          <5>2. EpochEnv(p, eg)
            BY ONLY <4>3, <4>4, <5>1b DEF EpochEnv, EnvGstEq
          <5>3. EpochActiveInv(p, step, eg)
            BY ONLY <3>3, <4>3, <5>1, <5>2, EpochActiveSameDEng DEF u
          <5> QED
            BY ONLY <5>eqeg, <5>3
      <3>4. CASE ~(u.phase = "switching" /\ ev.r.k = "drained" /\ ev.r.epoch = u.nodes[i].epoch)
                 /\ ~(u.phase = "switching" /\ u.back /\ ev.r.k = "serving")
                 /\ ~(u.phase \in {"switching", "trial"} /\ ~u.back /\ ev.r.k = "shrunk")
        <4>1. step = w
          BY ONLY <3>0, <3>4 DEF PreviousReport, U, u
        <4> QED
          BY <4>1
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>4. CASE ~Ended(u.phase) /\ ev.k = "exit"
    <2>0a. step = Exit(w, ev.host, ev.launch)
      BY ONLY <1>4, Zenon DEF step, U, u
    <2> DEFINE at == NodeOf(u, ev.host, ev.launch)
    <2>0. /\ at.target \in BOOLEAN
          /\ (at.target => at.i \in 1..Len(p.launches) /\ u.targets[at.i].launch = ev.launch)
          /\ (~at.target => at.i \in 0..Len(p.nodes) /\ (at.i # 0 => u.nodes[at.i].launch = ev.launch))
      <3>1. Len(u.nodes) = Len(p.nodes) /\ Len(u.targets) = Len(p.launches) /\ u.form = "epoch"
        BY DEF EpochActiveInv
      <3> QED
        BY <1>0, <3>1, NodeOfProp
    <2>0b. u.form = "epoch" /\ at = NodeOf(w.d.u, ev.host, ev.launch)
      BY DEF EpochActiveInv, at, u
    <2> HIDE DEF at
    <2>1. CASE at.i = 0
      <3>1. step = w
        BY ONLY <2>0a, <2>0b, <2>1 DEF Exit, U
      <3> QED
        BY <3>1
    <2>2. CASE at.i # 0 /\ at.target
      <3> DEFINE w1 == SetU(w, "tleft", u.tleft \cup {at.i})
      <3> HIDE DEF w1
      <3>eqw1. w1 = SetU(w, "tleft", u.tleft \cup {at.i}) BY ONLY DEF w1
      <3>1. EpochActiveInv(p, w1, e0) /\ w1.out = w.out /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
        <4>0. "tleft" \in UpdateFields /\ "phase" \in UpdateFields /\ "back" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1. EpochActiveInv(p, w, Deliver(env0, w.out))
          OBVIOUS
        <4>2. EpochActiveInv(p, w1, Deliver(env0, w1.out))
          BY ONLY <3>eqw1, <4>0, <4>1, EpochActiveSetU
        <4>3. w1.out = w.out /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
          BY ONLY <1>0, <3>eqw1, <4>0, SetUProp DEF u
        <4> QED
          BY ONLY <4>2, <4>3 DEF e0
      <3>2. CASE u.phase = "preparing"
        <4>1. step = Abandon(w1)
          BY ONLY <2>0a, <2>0b, <2>2, <3>2, <3>eqw1 DEF Exit, U, u
        <4> QED
          BY <3>1, <3>2, <4>1, EpochAbandonProp
      <3>3. CASE (u.phase = "switching" /\ ~u.back) \/ u.phase = "trial"
        <4>1. step = RollBack(w1, at.i) /\ at.i \in 0..Len(p.launches)
          BY ONLY <2>0a, <2>0b, <2>0, <2>2, <3>3, <3>eqw1 DEF Exit, U, u
        <4> QED
          BY <3>1, <3>3, <4>1, EpochRollBackProp
      <3>4. CASE u.phase = "switching" /\ u.back
        <4>1. step = w1
          BY ONLY <2>0a, <2>0b, <2>2, <3>4, <3>eqw1 DEF Exit, U, u
        <4> QED
          BY ONLY <3>1, <4>1 DEF e0
      <3> QED
        BY <1>4, <3>2, <3>3, <3>4 DEF EpochActiveInv, Phases, Ended
    <2>3. CASE at.i # 0 /\ ~at.target
      <3> DEFINE i == at.i
                 w1 == SetU(w, "prevExited", u.prevExited \cup {i})
      <3> HIDE DEF w1
      <3>eqw1. w1 = SetU(w, "prevExited", u.prevExited \cup {i}) BY ONLY DEF w1
      <3>1a. EpochActiveInv(p, w1, e0) /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
             /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended /\ w1.d.trial = w.d.trial
             /\ w1.d.u.prevExited = u.prevExited \cup {i}
             /\ w1.d.u.form = u.form /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
             /\ w1.d.u.te = u.te /\ w1.d.u.retire = u.retire /\ w1.d.u.nodes = u.nodes
             /\ w1.d.u.targets = u.targets /\ w1.d.u.bystanders = u.bystanders
             /\ w1.d.u.launches = u.launches /\ w1.d.u.relaunchDue = u.relaunchDue
             /\ w1.d.u.drained = u.drained /\ w1.d.u.acked = u.acked
             /\ w1.d.u.prevStopped = u.prevStopped /\ w1.d.u.weightsKept = u.weightsKept
             /\ w1.d.u.keeps = u.keeps
        <4>0a. /\ "prevExited" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
               /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "retire" \in UpdateFields
               /\ "nodes" \in UpdateFields /\ "targets" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>0b. /\ "bystanders" \in UpdateFields /\ "launches" \in UpdateFields
               /\ "relaunchDue" \in UpdateFields /\ "drained" \in UpdateFields
               /\ "acked" \in UpdateFields /\ "prevStopped" \in UpdateFields
               /\ "weightsKept" \in UpdateFields /\ "keeps" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1. EpochActiveInv(p, w, Deliver(env0, w.out))
          OBVIOUS
        <4>2. EpochActiveInv(p, w1, Deliver(env0, w1.out))
          BY ONLY <3>eqw1, <4>0a, <4>1, EpochActiveSetU
        <4>3a. WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
               /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended /\ w1.d.trial = w.d.trial
               /\ w1.d.u.prevExited = u.prevExited \cup {i}
               /\ w1.d.u.form = u.form /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
               /\ w1.d.u.te = u.te /\ w1.d.u.retire = u.retire /\ w1.d.u.nodes = u.nodes
               /\ w1.d.u.targets = u.targets
          BY ONLY <1>0, <3>eqw1, <4>0a, SetUProp DEF u
        <4>3b. w1.d.u.bystanders = u.bystanders /\ w1.d.u.launches = u.launches
               /\ w1.d.u.relaunchDue = u.relaunchDue /\ w1.d.u.drained = u.drained
               /\ w1.d.u.acked = u.acked /\ w1.d.u.prevStopped = u.prevStopped
               /\ w1.d.u.weightsKept = u.weightsKept /\ w1.d.u.keeps = u.keeps
          BY ONLY <1>0, <3>eqw1, <4>0a, <4>0b, SetUProp DEF u
        <4> QED
          BY ONLY <4>2, <4>3a, <4>3b DEF e0
      <3>1. EpochActiveInv(p, w1, e0) /\ w1.out = w.out /\ w1.d.u.phase = u.phase /\ w1.d.u.back = u.back
        BY ONLY <3>1a
      <3>2. CASE u.phase = "preparing"
        <4>1. step = Abandon(w1)
          BY ONLY <2>0a, <2>0b, <2>3, <3>2, <3>eqw1 DEF Exit, U, u, i
        <4> QED
          BY <3>1, <3>2, <4>1, EpochAbandonProp
      <3>3. CASE u.phase = "switching" /\ ~u.back
        <4>1. step = SetU(w1, "drained", u.drained \cup {i})
          BY ONLY <2>0a, <2>0b, <2>3, <3>1a, <3>3, <3>eqw1 DEF Exit, U, u, i
        <4> QED
          BY <3>1, <4>1, UpdateFieldsMem, EpochActiveSetU
      <3>4. CASE u.phase = "switching" /\ u.back
        <4> DEFINE w2 == SetU(w1, "drained", u.drained \ {i})
        <4> HIDE DEF w2
        <4>eqw2. w2 = SetU(w1, "drained", u.drained \ {i}) BY ONLY DEF w2
        <4>0. EpochActiveInv(p, w2, e0) /\ WorldShape(w2) /\ w2.out = w.out /\ w2.d.active = w1.d.active
              /\ w2.d.ended = w1.d.ended /\ w2.d.trial = w1.d.trial
              /\ w2.d.u.form = u.form /\ w2.d.u.phase = u.phase /\ w2.d.u.back = u.back
              /\ w2.d.u.te = u.te /\ w2.d.u.retire = u.retire /\ w2.d.u.nodes = u.nodes
              /\ w2.d.u.targets = u.targets /\ w2.d.u.bystanders = u.bystanders
              /\ w2.d.u.launches = u.launches /\ w2.d.u.relaunchDue = u.relaunchDue
              /\ w2.d.u.acked = u.acked
          <5>0a. /\ "drained" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
                 /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "retire" \in UpdateFields
                 /\ "nodes" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
                 /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
                 /\ "acked" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>1. EpochActiveInv(p, w2, Deliver(env0, w2.out))
            BY ONLY <3>1a, <4>eqw2, <5>0a, EpochActiveSetU DEF e0
          <5>2a. WorldShape(w2) /\ w2.out = w.out /\ w2.d.active = w1.d.active
                 /\ w2.d.ended = w1.d.ended /\ w2.d.trial = w1.d.trial
                 /\ w2.d.u.form = u.form /\ w2.d.u.phase = u.phase /\ w2.d.u.back = u.back
                 /\ w2.d.u.te = u.te /\ w2.d.u.retire = u.retire /\ w2.d.u.nodes = u.nodes
            BY ONLY <3>1a, <4>eqw2, <5>0a, SetUProp
          <5>2b. w2.d.u.targets = u.targets /\ w2.d.u.bystanders = u.bystanders
                 /\ w2.d.u.launches = u.launches /\ w2.d.u.relaunchDue = u.relaunchDue
                 /\ w2.d.u.acked = u.acked
            BY ONLY <3>1a, <4>eqw2, <5>0a, <5>0b, SetUProp
          <5> QED
            BY ONLY <5>1, <5>2a, <5>2b DEF e0
        <4>1. step = (IF i \notin u.acked THEN SetU(w2, "relaunchDue", u.relaunchDue \cup {i}) ELSE w2)
              /\ i \in DOMAIN p.nodes
          BY ONLY <1>0, <2>0a, <2>0b, <2>0, <2>3, <3>4, <3>eqw1, <4>eqw2 DEF Exit, U, u, i
        <4>2. CASE i \notin u.acked
          <5>0. step = SetU(w2, "relaunchDue", u.relaunchDue \cup {i})
            BY ONLY <4>1, <4>2
          <5>1. WorldShape(step) /\ step.out = w.out /\ step.d.active = w2.d.active
                /\ step.d.ended = w2.d.ended /\ step.d.trial = w2.d.trial
                /\ step.d.u.relaunchDue = u.relaunchDue \cup {i}
                /\ step.d.u.form = u.form /\ step.d.u.phase = u.phase /\ step.d.u.back = u.back
                /\ step.d.u.te = u.te /\ step.d.u.retire = u.retire /\ step.d.u.nodes = u.nodes
                /\ step.d.u.targets = u.targets /\ step.d.u.bystanders = u.bystanders
                /\ step.d.u.launches = u.launches
            <6>0a. /\ "relaunchDue" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
                   /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "retire" \in UpdateFields
                   /\ "nodes" \in UpdateFields
              BY ONLY UpdateFieldsMem, Zenon
            <6>0b. "targets" \in UpdateFields /\ "bystanders" \in UpdateFields /\ "launches" \in UpdateFields
              BY ONLY UpdateFieldsMem, Zenon
            <6>1. WorldShape(step) /\ step.out = w.out /\ step.d.active = w2.d.active
                  /\ step.d.ended = w2.d.ended /\ step.d.trial = w2.d.trial
                  /\ step.d.u.relaunchDue = u.relaunchDue \cup {i}
                  /\ step.d.u.form = u.form /\ step.d.u.phase = u.phase /\ step.d.u.back = u.back
                  /\ step.d.u.te = u.te /\ step.d.u.retire = u.retire /\ step.d.u.nodes = u.nodes
              BY ONLY <4>0, <5>0, <6>0a, SetUProp
            <6>2. step.d.u.targets = u.targets /\ step.d.u.bystanders = u.bystanders
                  /\ step.d.u.launches = u.launches
              BY ONLY <4>0, <5>0, <6>0a, <6>0b, SetUProp
            <6> QED
              BY ONLY <6>1, <6>2
          <5>2. step.d.u.relaunchDue \subseteq DOMAIN p.nodes
            BY ONLY <4>0, <4>1, <5>1 DEF EpochActiveInv
          <5> QED
            BY ONLY <4>0, <5>1, <5>2, IsaM("auto") DEF EpochActiveInv, e0
        <4>3. CASE i \in u.acked
          BY ONLY <4>0, <4>1, <4>3 DEF e0
        <4> QED
          BY <4>2, <4>3
      <3>5. CASE u.phase = "trial" /\ u.prevStopped
        <4> DEFINE n == u.nodes[i]
                   shared == \E b \in Range(BystandersOf(w1.d.u, n.epoch)) : b.host = n.host
                   asked == \E k \in u.weightsKept : u.nodes[k].host = n.host
                   w1b == SetU(w1, "prevExited", w1.d.u.prevExited \cup {i})
                   wk == SetU(w1b, "weightsKept", u.weightsKept \cup {i})
                   m == [k |-> "keep", host |-> n.host, epoch |-> n.epoch, toHost |-> u.keeps = "host",
                         refused |-> [k |-> "keep", host |-> n.host, epoch |-> n.epoch] \in w1.refuse]
        <4> HIDE DEF n, shared, asked, w1b, wk, m
        <4>eq1b. w1b = SetU(w1, "prevExited", w1.d.u.prevExited \cup {i}) BY ONLY DEF w1b
        <4>eqwk. wk = SetU(w1b, "weightsKept", u.weightsKept \cup {i}) BY ONLY DEF wk
        <4>eqm. m = [k |-> "keep", host |-> n.host, epoch |-> n.epoch, toHost |-> u.keeps = "host",
                     refused |-> [k |-> "keep", host |-> n.host, epoch |-> n.epoch] \in w1.refuse] BY ONLY DEF m
        <4>0a. EpochActiveInv(p, w1b, e0) /\ WorldShape(w1b) /\ w1b.out = w.out
               /\ w1b.d.u.phase = u.phase /\ w1b.d.u.weightsKept = u.weightsKept /\ w1b.d.u.keeps = u.keeps
               /\ w1b.d.u.nodes = u.nodes /\ w1b.d.u.bystanders = u.bystanders
          <5>0. /\ "prevExited" \in UpdateFields /\ "phase" \in UpdateFields
                /\ "weightsKept" \in UpdateFields /\ "keeps" \in UpdateFields
                /\ "nodes" \in UpdateFields /\ "bystanders" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>1. EpochActiveInv(p, w1b, Deliver(env0, w1b.out))
            BY ONLY <3>1a, <4>eq1b, <5>0, EpochActiveSetU DEF e0
          <5>2. WorldShape(w1b) /\ w1b.out = w.out
                /\ w1b.d.u.phase = u.phase /\ w1b.d.u.weightsKept = u.weightsKept /\ w1b.d.u.keeps = u.keeps
                /\ w1b.d.u.nodes = u.nodes /\ w1b.d.u.bystanders = u.bystanders
            BY ONLY <3>1a, <4>eq1b, <5>0, SetUProp
          <5> QED
            BY ONLY <5>1, <5>2 DEF e0
        <4>0b. EpochActiveInv(p, wk, e0) /\ WorldShape(wk) /\ wk.out = w.out /\ wk.d.u.phase = u.phase
          <5>0. "weightsKept" \in UpdateFields /\ "phase" \in UpdateFields
            BY ONLY UpdateFieldsMem, Zenon
          <5>1. EpochActiveInv(p, wk, Deliver(env0, wk.out))
            BY ONLY <4>0a, <4>eqwk, <5>0, EpochActiveSetU DEF e0
          <5>2. WorldShape(wk) /\ wk.out = w.out /\ wk.d.u.phase = u.phase
            BY ONLY <4>0a, <4>eqwk, <5>0, SetUProp
          <5> QED
            BY ONLY <5>1, <5>2 DEF e0
        <4>1. step = (IF asked \/ shared THEN wk ELSE Send(wk, m))
          <5>1. step = KeepWeights(w1, i)
            BY ONLY <2>0a, <2>0b, <2>3, <3>5, <3>eqw1 DEF Exit, U, u, i
          <5> QED
            BY ONLY <3>1a, <3>5, <4>eq1b, <4>eqwk, <4>eqm, <5>1 DEF KeepWeights, U, u, n, shared, asked
        <4>2. WorldShape(wk) /\ wk.out = w.out /\ EpochActiveInv(p, wk, e0) /\ wk.d.u.phase = u.phase
          BY ONLY <4>0b
        <4>3. Deliver(env0, Send(wk, m).out) = e0 /\ WorldShape(Send(wk, m)) /\ Send(wk, m).d = wk.d
          <5>1. Deliver(env0, Send(wk, m).out) = DeliverOne(e0, m) /\ DeliverOne(e0, m) = e0
            BY ONLY <4>2, <4>eqm, SendEnv, DeliverOneOther DEF WorldShape, e0
          <5>2. WorldShape(Send(wk, m)) /\ Send(wk, m).d = wk.d
            BY ONLY <4>2, IsSeqAppend DEF Send, WorldShape
          <5> QED
            BY ONLY <5>1, <5>2
        <4>4. CASE asked \/ shared
          BY ONLY <4>1, <4>2, <4>4 DEF e0
        <4>5. CASE ~(asked \/ shared)
          <5>1. step = Send(wk, m)
            BY ONLY <4>1, <4>5
          <5>2. EpochEnv(p, e0)
            BY ONLY <4>2 DEF EpochActiveInv
          <5> QED
            BY ONLY <3>5, <4>2, <4>3, <5>1, <5>2, EpochActiveSameDEng DEF u
        <4> QED
          BY <4>4, <4>5
      <3>6. CASE u.phase = "trial" /\ ~u.prevStopped
        <4>1. step = w1
          BY ONLY <2>0a, <2>0b, <2>3, <3>6 DEF Exit, U, u, i, w1
        <4> QED
          BY ONLY <3>1, <4>1 DEF e0
      <3> QED
        BY <1>4, <3>2, <3>3, <3>4, <3>5, <3>6 DEF EpochActiveInv, Phases, Ended
    <2> QED
      BY <2>1, <2>2, <2>3
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF EpochEventOk

LEMMA EpochEventsProp ==
  ASSUME NEW env0, NEW p, PlanOk(p), p.form = "epoch",
         NEW w0, w0.out = << >>, EpochActiveInv(p, w0, env0),
         NEW es, IsSeq(es), \A i \in 1..Len(es) : EpochEventOk(es[i])
  PROVE  EpochActiveInv(p, Events(w0, es), Deliver(env0, Events(w0, es).out))
  <1> DEFINE StepOp(x, e) ==
               IF Ended(U(x).phase) THEN x
               ELSE CASE e.k = "hello" -> Hello(x, e.host, e.launch, e.build)
                      [] e.k = "report" -> ReportArrived(x, e.host, e.launch, e.r)
                      [] e.k = "exit" -> Exit(x, e.host, e.launch)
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
  <1> DEFINE Q(k) == k <= Len(es) => EpochActiveInv(p, f[k], Deliver(env0, f[k].out))
  <1>2. Q(0)
    <2>1. f[0] = w0
      <3> HIDE DEF StepOp
      <3> QED
        BY
      <1>0, <1>1b
    <2> QED
      BY
    <1>0, <2>1, DeliverEmpty DEF Q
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
    <2>2. EpochEventOk(es[k + 1]) /\ EpochActiveInv(p, f[k], Deliver(env0, f[k].out))
          /\ PlanOk(p) /\ p.form = "epoch"
      BY <1>0, <2>1 DEF Q
    <2>3. EpochActiveInv(p, StepOp(f[k], es[k + 1]), Deliver(env0, StepOp(f[k], es[k + 1]).out))
      BY ONLY <2>2, EpochOneEventProp, IsaM("auto") DEF StepOp
    <2> QED
      BY ONLY <2>1, <2>3 DEF Q
  <1>4. \A k \in Nat : Q(k)
    <2> HIDE DEF Q
    <2> QED
      BY ONLY
    <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. Events(w0, es) = f[Len(es)]
    BY ONLY
  <1>1, IsaM("auto") DEF Events, StepOp
  <1> QED
    BY ONLY
  <1>0, <1>4, <1>5 DEF Q
=============================================================================
