----------------------- MODULE ConvergenceDaemonEpoch ------------------------
(***************************************************************************)
(* Preservation of `IndInv` and `KeptEpochAct` by the daemon actions       *)
(* (`Apply`, `Decide`, `Wake`, `RelaunchPrevious`) when `Len(Plan) = 1 /\  *)
(* Plan[1].form = "epoch"`.                                                *)
(***************************************************************************)
EXTENDS ConvergenceDaemonEpoch3

USE Assumptions DEF Design

LEMMA NewUpdateFields ==
  ASSUME NEW inp, NEW dd
  PROVE  LET u == NewUpdate(inp, dd)
         IN /\ u.targets = << >> /\ u.te = inp.te /\ u.tmods = inp.tmods
            /\ u.launches = inp.launches /\ u.form = inp.form
            /\ u.phase = "preparing" /\ u.back = FALSE
            /\ u.retire = (IF inp.form = "epoch" THEN dd.retire ELSE {})
            /\ u.claimed = FALSE /\ u.relaunchDue = {}
            /\ u.nodes = inp.nodes /\ u.bystanders = inp.bystanders
  <1>1. /\ NewUpdate(inp, dd).targets = << >> /\ NewUpdate(inp, dd).te = inp.te
        /\ NewUpdate(inp, dd).tmods = inp.tmods /\ NewUpdate(inp, dd).launches = inp.launches
        /\ NewUpdate(inp, dd).form = inp.form /\ NewUpdate(inp, dd).phase = "preparing"
    BY ONLY DEF NewUpdate
  <1>2. /\ NewUpdate(inp, dd).back = FALSE
        /\ NewUpdate(inp, dd).retire = (IF inp.form = "epoch" THEN dd.retire ELSE {})
        /\ NewUpdate(inp, dd).claimed = FALSE /\ NewUpdate(inp, dd).relaunchDue = {}
        /\ NewUpdate(inp, dd).nodes = inp.nodes /\ NewUpdate(inp, dd).bystanders = inp.bystanders
    BY ONLY DEF NewUpdate
  <1> QED
    BY ONLY <1>1, <1>2

-----------------------------------------------------------------------------
(* Restoring IndInv' and KeptEpochAct after Settle for an epoch update.    *)

LEMMA EpochSettleToIndInv ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "epoch",
         ~d.active => next = 1,
         NEW env0, EnvInv(env0), env0.req = req, NEW w,
         EpochActiveInv(Plan[1], w, Deliver(env0, w.out)),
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
  <1>0. PlanOk(p) /\ p.form = "epoch"
    BY Assumptions DEF Sizes
  <1>i0. TypeInv /\ StreamInv /\ PageInv /\ ReqInv /\ CommitInv /\ DaemonInv
    BY Zenon DEF IndInv
  <1>d0. PreApplyInv /\ NoGenInv /\ EpochPlanInv /\ ExitInv
    BY ONLY <1>i0, Zenon DEF DaemonInv
  <1>e0. /\ d' = a.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
         /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
         /\ next' = 2 /\ OutsideDaemon /\ env0.req = req /\ EnvInv(env0)
         /\ a = Settle(w) /\ env = Deliver(env0, a.out)
         /\ ended = (d.active /\ ~a.d.active /\ a.d.ended # << >>
                     /\ a.d.ended[Len(a.d.ended)] = <<d.u.n, "rolled_back">>)
         /\ (~d.active => next = 1) /\ Len(Plan) = 1 /\ Plan[1].form = "epoch"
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
  <1>w0. EpochActiveInv(p, w, Deliver(env0, w.out))
    OBVIOUS
  <1>1. /\ WorldShape(a) /\ a.out = w.out /\ env = Deliver(env0, w.out)
        /\ IsSeq(a.d.ended) /\ EpochEnv(p, env)
        /\ (~Ended(w.d.u.phase) => a = w)
        /\ (Ended(w.d.u.phase) =>
              /\ ~a.d.active /\ ~a.d.trial /\ a.d.u = NoUpdate
              /\ Len(a.d.ended) = 1 /\ a.d.ended[1] = <<w.d.u.n, w.d.u.phase>>
              /\ a.d.ended # << >> /\ a.d.retire = w.d.retire \cup w.d.u.retire)
    <2>1. WorldShape(w) /\ IsSeq(w.d.ended) /\ (w.d.active => Len(w.d.ended) = 0)
      BY ONLY <1>w0, IsSeqEmpty DEF EpochActiveInv
    <2> QED
      BY ONLY <1>e0, <1>w0, <2>1, SettleProp DEF EpochActiveInv
  <1>2. /\ a.d.active \in BOOLEAN /\ a.d.trial \in BOOLEAN
        /\ a.d.u.phase \in Phases /\ a.d.u.back \in BOOLEAN /\ a.d.u.form \in {"generation", "epoch"}
    <2>1. WorldShape(w) /\ w.d.active = TRUE /\ w.d.trial \in BOOLEAN
          /\ w.d.u.phase \in Phases /\ w.d.u.back \in BOOLEAN /\ w.d.u.form \in {"generation", "epoch"}
      BY ONLY <1>w0 DEF EpochActiveInv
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
  <1>4. rolledGens' = {} /\ rolled' \subseteq Launches
        /\ \A l \in rolled' : Info[l].kind = "target" /\ Dead(l)'
    <2>0. rolledGens = {}
      BY ONLY <1>d0, <1>e0 DEF NoGenInv
    <2>1. CASE ended
      <3>1. d.active /\ d.u.form = "epoch" /\ w.d.u.phase = "rolled_back" /\ rolled = {}
        <4>1. d.active /\ ~a.d.active /\ a.d.ended # << >> /\ a.d.ended[Len(a.d.ended)] = <<d.u.n, "rolled_back">>
          BY ONLY <1>e0, <2>1
        <4>2a. w.d.active = TRUE
          BY ONLY <1>w0 DEF EpochActiveInv
        <4>2. w.d.active = TRUE /\ w.d.u.phase = "rolled_back"
          BY ONLY <1>1, <4>1, <4>2a DEF Ended
        <4> QED
          BY ONLY <1>d0, <1>e0, <4>1, <4>2 DEF EpochPlanInv
      <3>2. \A l \in {d.u.targets[j].launch : j \in DOMAIN d.u.targets} :
              l \in Launches /\ Info[l].kind = "target" /\ Dead(l)'
        <4>1a. IsSeq(d.u.targets) /\ Len(d.u.targets) = Len(p.launches)
               /\ \A j \in DOMAIN p.launches : d.u.targets[j].launch = p.launches[j].launch
          BY ONLY <1>d0, <1>e0, <3>1 DEF EpochPlanInv
        <4>1b. IsSeq(p.launches)
               /\ \A j \in DOMAIN p.launches : p.launches[j].launch \in Launches /\ Info[p.launches[j].launch].kind = "target"
          BY ONLY <1>0 DEF PlanOk
        <4>1. DOMAIN d.u.targets = DOMAIN p.launches /\ DOMAIN p.launches = 1..Len(p.launches)
              /\ \A j \in DOMAIN p.launches : d.u.targets[j].launch = p.launches[j].launch
          BY ONLY <4>1a, <4>1b, IsSeqLen
        <4>2. \A l \in Launches : Info[l].kind = "target" => env.eng[l].life \in {"absent", "stopped", "exited"}
          BY ONLY <1>1, <1>w0, <3>1 DEF EpochActiveInv
        <4> QED
          BY ONLY <1>e0, <4>1, <4>1b, <4>2 DEF Dead
      <3>3. rolledGens' = rolledGens /\ rolled' = rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
        BY ONLY <1>r0, <2>1, <3>1
      <3> QED
        BY ONLY <2>0, <3>1, <3>2, <3>3
    <2>2. CASE ~ended
      <3>1. rolled' = rolled /\ rolledGens' = rolledGens
        BY ONLY <1>r0, <2>2
      <3>2. rolled = {}
        <4>1. CASE d.active
          BY ONLY <1>d0, <1>e0, <4>1 DEF EpochPlanInv
        <4>2. CASE ~d.active
          <5>1. next = 1
            BY ONLY <1>e0, <4>2
          <5> QED
            BY ONLY <1>d0, <5>1 DEF PreApplyInv
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY ONLY <2>0, <3>1, <3>2
    <2> QED
      BY <2>1, <2>2
  <1>5. TypeInv'
    <2>1. EnvInv(env) /\ WorldShape(a) /\ IsSeq(a.d.ended)
      BY ONLY <1>1 DEF EpochEnv
    <2> QED
      BY ONLY <1>i0, <1>e0, <1>h0, <1>2, <1>3, <1>4, <2>1, DaemonTypeInv DEF EnvInv, WorldShape
  <1>6. StreamInv'
    <2>1. \A l \in Launches :
            /\ eng[l].gen = 1 /\ eng[l].numbered = 1
            /\ eng'[l].gst = "steady" /\ eng'[l].gen = 1 /\ eng'[l].next = 0 /\ eng'[l].numbered = 1
      BY ONLY <1>d0, <1>e0, <1>1 DEF NoGenInv, EpochEnv
    <2>2. \A wd \in Worlds :
            /\ IsSeq(stream[wd]) /\ Len(stream[wd]) \in 0..Len(stream[wd])
            /\ \A b \in Buckets : GraphAt(stream[wd], Len(stream[wd]))[b] = 1
      <3>1. DOMAIN stream = Worlds /\ \A wd \in Worlds : IsSeq(stream[wd])
        BY ONLY <1>i0, Zenon DEF TypeInv
      <3>2. \A wd \in Worlds : \A k \in 0..Len(stream[wd]) : \A b \in Buckets : GraphAt(stream[wd], k)[b] = 1
        BY ONLY <1>d0, <1>e0 DEF NoGenInv
      <3> QED
        BY ONLY <3>1, <3>2, IsSeqLen
    <2> QED
      BY ONLY <1>i0, <1>e0, <2>1, <2>2 DEF StreamInv, WorldStreamInv, Worlds, OutsideDaemon
  <1>7. PageInv' /\ ReqInv'
    <2>1. EnvInv(env)
      BY ONLY <1>1 DEF EpochEnv
    <2> QED
      BY ONLY <1>i0, <1>e0, <2>1 DEF PageInv, ReqInv, EnvInv, EnvPage, EnvReq, Expected, OutsideDaemon
  <1>8. CommitInv'
    <2>1. \A l \in Launches : \A i \in 1..Len(cmds'[l]) : cmds'[l][i].k # "commit"
      BY ONLY <1>e0, <1>1 DEF EpochEnv, EpochNoGenCmds
    <2>2. ~CommitDecided
      <3>1. CASE d.active
        <4>1. Len(d.ended) = 0 /\ ~Ended(d.u.phase)
          BY ONLY <1>d0, <3>1 DEF ExitInv
        <4>2. IsSeq(d.ended)
          BY ONLY <1>i0, Zenon DEF TypeInv
        <4>3. DOMAIN d.ended = 1..0
          BY ONLY <4>1, <4>2, IsSeqLen
        <4> QED
          BY ONLY <4>1, <4>3 DEF CommitDecided, Ended
      <3>2. CASE ~d.active
        <4>1. next = 1
          BY ONLY <1>e0, <3>2
        <4>2. d.ended = << >>
          BY ONLY <1>d0, <4>1 DEF PreApplyInv
        <4>3. DOMAIN d.ended = 1..0
          BY ONLY <4>2, IsSeqEmpty, IsSeqLen
        <4> QED
          BY ONLY <3>2, <4>3 DEF CommitDecided
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY ONLY <1>i0, <1>e0, <2>1, <2>2 DEF CommitInv, OutsideDaemon
  <1>9. DaemonInv'
    <2>0. next' # 1 /\ Plan[1].form # "generation"
      BY ONLY <1>e0
    <2>1. PreApplyInv' /\ GenPlanInv'
      BY ONLY <2>0, Zenon DEF PreApplyInv, GenPlanInv
    <2>2. NoGenInv'
      BY ONLY <1>d0, <1>e0, <1>1, <1>4 DEF NoGenInv, EpochEnv, EpochNoGenCmds, OutsideDaemon
    <2>3. EpochPlanInv'
      <3>1. \A l \in rolled' : Info[l].kind = "target" /\ Dead(l)'
        BY ONLY <1>4
      <3>2. \A l \in Launches : Info[l].kind = "relaunch" /\ eng'[l].life # "absent" =>
              \E i \in DOMAIN p.nodes : p.nodes[i].launch \in DOMAIN Relaunch /\ Relaunch[p.nodes[i].launch] = l
        BY ONLY <1>e0, <1>1 DEF EpochEnv
      <3>3. d'.active => ~Ended(w.d.u.phase) /\ d' = w.d /\ rolled' = {}
        <4>1. CASE d.active
          BY ONLY <1>1, <1>d0, <1>e0, <1>r0, <4>1 DEF EpochPlanInv
        <4>2. CASE ~d.active
          BY ONLY <1>1, <1>d0, <1>e0, <1>r0, <4>2 DEF PreApplyInv
        <4> QED
          BY <4>1, <4>2
      <3>4. d'.active =>
              /\ next' = 2 /\ d'.ended = << >> /\ ~Ended(d'.u.phase) /\ rolled' = {}
              /\ (d'.u.back => d'.u.phase = "switching")
              /\ d'.u.form = "epoch" /\ d'.u.te = p.te /\ d'.u.retire = {}
              /\ d'.u.bystanders = p.bystanders /\ d'.u.launches = p.launches
              /\ d'.u.relaunchDue \subseteq DOMAIN p.nodes
              /\ IsSeq(d'.u.nodes) /\ Len(d'.u.nodes) = Len(p.nodes)
              /\ (\A i \in DOMAIN p.nodes :
                    /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d'.u.nodes[i]
                    /\ d'.u.nodes[i].host = p.nodes[i].host
                    /\ d'.u.nodes[i].epoch = p.nodes[i].epoch
                    /\ d'.u.nodes[i].scopes = p.nodes[i].scopes
                    /\ (d'.u.nodes[i].launch = p.nodes[i].launch
                        \/ (p.nodes[i].launch \in DOMAIN Relaunch /\ d'.u.nodes[i].launch = Relaunch[p.nodes[i].launch])))
              /\ (~d'.u.back =>
                    /\ (\A i \in DOMAIN p.nodes : d'.u.nodes[i].launch = p.nodes[i].launch)
                    /\ (\A l \in Launches : Info[l].kind = "relaunch" => eng'[l].life = "absent"))
              /\ IsSeq(d'.u.targets) /\ Len(d'.u.targets) = Len(p.launches)
              /\ (\A j \in DOMAIN p.launches :
                    /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN d'.u.targets[j]
                    /\ d'.u.targets[j].launch = p.launches[j].launch
                    /\ d'.u.targets[j].host = p.launches[j].host
                    /\ d'.u.targets[j].epoch = p.te
                    /\ d'.u.targets[j].scopes = p.launches[j].scopes)
              /\ (d'.u.phase = "preparing" =>
                    \A l \in Launches : Info[l].kind = "target" =>
                       IdleLife(l)' /\ \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k # "promote")
        <4> SUFFICES ASSUME d'.active
                     PROVE  /\ next' = 2 /\ d'.ended = << >> /\ ~Ended(d'.u.phase) /\ rolled' = {}
                            /\ (d'.u.back => d'.u.phase = "switching")
                            /\ d'.u.form = "epoch" /\ d'.u.te = p.te /\ d'.u.retire = {}
                            /\ d'.u.bystanders = p.bystanders /\ d'.u.launches = p.launches
                            /\ d'.u.relaunchDue \subseteq DOMAIN p.nodes
                            /\ IsSeq(d'.u.nodes) /\ Len(d'.u.nodes) = Len(p.nodes)
                            /\ (\A i \in DOMAIN p.nodes :
                                  /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d'.u.nodes[i]
                                  /\ d'.u.nodes[i].host = p.nodes[i].host
                                  /\ d'.u.nodes[i].epoch = p.nodes[i].epoch
                                  /\ d'.u.nodes[i].scopes = p.nodes[i].scopes
                                  /\ (d'.u.nodes[i].launch = p.nodes[i].launch
                                      \/ (p.nodes[i].launch \in DOMAIN Relaunch /\ d'.u.nodes[i].launch = Relaunch[p.nodes[i].launch])))
                            /\ (~d'.u.back =>
                                  /\ (\A i \in DOMAIN p.nodes : d'.u.nodes[i].launch = p.nodes[i].launch)
                                  /\ (\A l \in Launches : Info[l].kind = "relaunch" => eng'[l].life = "absent"))
                            /\ IsSeq(d'.u.targets) /\ Len(d'.u.targets) = Len(p.launches)
                            /\ (\A j \in DOMAIN p.launches :
                                  /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN d'.u.targets[j]
                                  /\ d'.u.targets[j].launch = p.launches[j].launch
                                  /\ d'.u.targets[j].host = p.launches[j].host
                                  /\ d'.u.targets[j].epoch = p.te
                                  /\ d'.u.targets[j].scopes = p.launches[j].scopes)
                            /\ (d'.u.phase = "preparing" =>
                                  \A l \in Launches : Info[l].kind = "target" =>
                                     IdleLife(l)' /\ \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k # "promote")
          OBVIOUS
        <4>0. d'.active
          OBVIOUS
        <4>1. EpochActiveInv(p, w, env) /\ ~Ended(w.d.u.phase) /\ d' = w.d /\ rolled' = {}
              /\ next' = 2 /\ eng' = env.eng /\ cmds' = env.cmds
          BY ONLY <1>1, <1>e0, <1>w0, <3>3, <4>0
        <4>2. /\ next' = 2 /\ d'.ended = << >> /\ ~Ended(d'.u.phase) /\ rolled' = {}
              /\ (d'.u.back => d'.u.phase = "switching")
              /\ d'.u.form = "epoch" /\ d'.u.te = p.te /\ d'.u.retire = {}
              /\ d'.u.bystanders = p.bystanders /\ d'.u.launches = p.launches
              /\ d'.u.relaunchDue \subseteq DOMAIN p.nodes
          BY ONLY <4>1 DEF EpochActiveInv
        <4>3. /\ IsSeq(d'.u.nodes) /\ Len(d'.u.nodes) = Len(p.nodes)
              /\ (\A i \in DOMAIN p.nodes :
                    /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d'.u.nodes[i]
                    /\ d'.u.nodes[i].host = p.nodes[i].host
                    /\ d'.u.nodes[i].epoch = p.nodes[i].epoch
                    /\ d'.u.nodes[i].scopes = p.nodes[i].scopes
                    /\ (d'.u.nodes[i].launch = p.nodes[i].launch
                        \/ (p.nodes[i].launch \in DOMAIN Relaunch /\ d'.u.nodes[i].launch = Relaunch[p.nodes[i].launch])))
              /\ (~d'.u.back =>
                    /\ (\A i \in DOMAIN p.nodes : d'.u.nodes[i].launch = p.nodes[i].launch)
                    /\ (\A l \in Launches : Info[l].kind = "relaunch" => eng'[l].life = "absent"))
          BY ONLY <4>1 DEF EpochActiveInv
        <4>4. /\ IsSeq(d'.u.targets) /\ Len(d'.u.targets) = Len(p.launches)
              /\ (\A j \in DOMAIN p.launches :
                    /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN d'.u.targets[j]
                    /\ d'.u.targets[j].launch = p.launches[j].launch
                    /\ d'.u.targets[j].host = p.launches[j].host
                    /\ d'.u.targets[j].epoch = p.te
                    /\ d'.u.targets[j].scopes = p.launches[j].scopes)
              /\ (d'.u.phase = "preparing" =>
                    \A l \in Launches : Info[l].kind = "target" =>
                       IdleLife(l)' /\ \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k # "promote")
          BY ONLY <4>1 DEF EpochActiveInv, IdleLife
        <4> QED
          BY ONLY <4>2, <4>3, <4>4, Zenon
      <3> QED
        BY ONLY <1>e0, <3>1, <3>2, <3>4 DEF EpochPlanInv
    <2>4. ExitInv'
      <3>1. ~late' /\ \A l \in rolled' : Dead(l)'
        BY ONLY <1>d0, <1>e0, <1>4 DEF ExitInv, OutsideDaemon
      <3>2. \A i \in 1..Len(hellos') : hellos'[i].k = "hello" /\ hellos'[i].launch \in Launches
        BY ONLY <1>d0, <1>h0 DEF ExitInv
      <3>3. \A i \in 1..Len(reports') : reports'[i].k = "report" /\ reports'[i].launch \in Launches /\ reports'[i].r.k # "room_wanted"
        BY ONLY <1>d0, <1>h0 DEF ExitInv
      <3>4. \A i \in 1..Len(exits') : exits'[i].k = "exit" /\ exits'[i].launch \in Launches
                                       /\ eng'[exits'[i].launch].life \in {"stopped", "exited"}
        BY ONLY <1>e0, <1>1 DEF EpochEnv, EnvInv, EnvType
      <3>5. d'.active => Len(d'.ended) = 0 /\ ~Ended(d'.u.phase)
        BY ONLY <1>e0, <1>w0, <1>1, IsSeqEmpty DEF EpochActiveInv
      <3> QED
        BY ONLY <1>e0, <3>1, <3>2, <3>3, <3>4, <3>5 DEF ExitInv, ExitedLife
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, <2>4, Zenon DEF DaemonInv
  <1>10. KeptEpochAct
    <2>1. WorldShape(w) /\ EnvInv(env0) /\ env = Deliver(env0, w.out) /\ env0.req = req /\ req' = env.req
      BY ONLY <1>e0, <1>w0, <1>1 DEF EpochActiveInv
    <2>2. IsSeq(w.out)
      BY ONLY <2>1 DEF WorldShape
    <2>3. DOMAIN env0.req = Requests /\ (\A q \in Requests : ReqShape(env0.req[q])) /\ EnvShape(env0)
      BY ONLY <2>1 DEF EnvInv, EnvType
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, DeliverKeptEpoch DEF EnvShape, KeptEpochAct
  <1> QED
    BY ONLY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, Zenon DEF IndInv

-----------------------------------------------------------------------------
(* Epoch daemon action step theorems.                                      *)

THEOREM StepApplyEpoch ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "epoch", Apply
  PROVE  IndInv' /\ KeptEpochAct
  <1> DEFINE p == Plan[1]
  <1>0. PlanOk(p) /\ p.form = "epoch"
    BY Assumptions DEF Sizes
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
    BY
  <1>1 DEF DaemonActs, DaemonActsOn
  <1> DEFINE env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
             act == Act(d, p, refuse)
             env == Deliver(env0, act.out)
             ended == d.active /\ ~act.d.active /\ act.d.ended # << >>
                      /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>
             d1 == [d EXCEPT !.active = TRUE, !.u = NewUpdate(p, d), !.trial = FALSE, !.retire = {}]
             w1 == [d |-> d1, out |-> << >>, refuse |-> refuse]
             w0 == Record(w1, p.te, [status |-> "preparing", mods |-> p.tmods, prev |-> "none", gen |-> 0])
             sp == SpawnTargets(w0, p.launches)
             esp == Deliver(env0, sp.w.out)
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
  <1> HIDE DEF act, env, ended, d1, w1, w0, sp, esp
  <1>eqd1. d1 = [d EXCEPT !.active = TRUE, !.u = NewUpdate(p, d), !.trial = FALSE, !.retire = {}] BY ONLY DEF d1
  <1>eqw1. w1 = [d |-> d1, out |-> << >>, refuse |-> refuse] BY ONLY DEF w1
  <1>eqw0. w0 = Record(w1, p.te, [status |-> "preparing", mods |-> p.tmods, prev |-> "none", gen |-> 0]) BY ONLY DEF w0
  <1>eqsp. sp = SpawnTargets(w0, p.launches) BY ONLY DEF sp
  <1>eqesp. esp = Deliver(env0, sp.w.out) BY ONLY DEF esp
  <1>i0. TypeInv /\ StreamInv /\ PageInv /\ ReqInv /\ CommitInv /\ DaemonInv
    BY Zenon DEF IndInv
  <1>d0. PreApplyInv /\ NoGenInv /\ EpochPlanInv /\ ExitInv
    BY ONLY <1>i0, Zenon DEF DaemonInv
  <1>3. EnvInv(env0) /\ EpochEnv(p, env0) /\ d.retire = {} /\ rolled = {} /\ rolledGens = {}
    <2>1. EnvInv(env0)
      BY Env0FromIndInv DEF IndInv, TypeInv, DaemonInv, ExitInv
    <2>2. EpochNoGenCmds(env0)
      BY ONLY <1>1, <1>d0, IsSeqEmpty DEF PreApplyInv, EpochNoGenCmds, env0
    <2> QED
      BY ONLY <1>0, <1>1, <1>d0, <2>1, <2>2 DEF PreApplyInv, NoGenInv, EpochEnv, env0
  <1>p0. Len(Plan) = 1 /\ Plan[1].form = "epoch"
    OBVIOUS
  <1>4. act = Settle(PrepareEpoch(w1))
    <2>1. ~d.active /\ d.retire = {} /\ p.form = "epoch" /\ NewUpdate(p, d).form = "epoch" /\ p.k = "apply" /\ DaemonShape(d)
      BY ONLY <1>0, <1>1, <1>3, <1>i0 DEF PlanOk, NewUpdate, TypeInv
    <2> QED
      BY ONLY <1>2a, <1>eqd1, <1>eqw1, <2>1 DEF Act, ApplyUpdate, Start, U, RevisionInputs, DaemonShape
  <1>5. WorldShape(w0) /\ w0.out = << >> /\ Deliver(env0, w0.out) = env0
        /\ w0.d.active = TRUE /\ w0.d.ended = << >> /\ w0.d.trial = FALSE /\ w0.d.retire = {}
        /\ w0.d.u = NewUpdate(p, d) /\ w1.d = d1 /\ d1.u = NewUpdate(p, d)
    <2>0. UpdateShape(NewUpdate(p, d))
      BY ONLY DEF UpdateShape, NewUpdate
    <2>1. WorldShape(w1) /\ w1.out = << >> /\ w1.d = d1 /\ d1.active = TRUE
          /\ d1.ended = << >> /\ d1.trial = FALSE /\ d1.retire = {} /\ d1.u = NewUpdate(p, d)
      <3>1. DaemonShape(d) /\ d.ended = << >>
        BY ONLY <1>1, <1>i0, <1>d0 DEF TypeInv, PreApplyInv
      <3> QED
        BY ONLY <1>eqd1, <1>eqw1, <2>0, <3>1, IsSeqEmpty DEF WorldShape, DaemonShape
    <2> QED
      BY ONLY <1>eqw0, <2>1, RecordProp, DeliverEmpty
  <1>6. /\ WorldShape(sp.w) /\ sp.err \in BOOLEAN /\ sp.w.d = [w0.d EXCEPT !.u.targets = sp.w.d.u.targets]
        /\ IsSeq(sp.w.d.u.targets) /\ Len(sp.w.d.u.targets) <= Len(p.launches)
        /\ (~sp.err => Len(sp.w.d.u.targets) = Len(p.launches))
        /\ (\A j \in 1..Len(sp.w.d.u.targets) :
              /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN sp.w.d.u.targets[j]
              /\ sp.w.d.u.targets[j].launch = p.launches[j].launch
              /\ sp.w.d.u.targets[j].host = p.launches[j].host
              /\ sp.w.d.u.targets[j].epoch = p.te
              /\ sp.w.d.u.targets[j].scopes = p.launches[j].scopes)
        /\ EnvInv(esp) /\ EnvGstEq(env0, esp) /\ esp.cmds = env0.cmds
        /\ \A l \in Launches :
              /\ ((\A j \in 1..Len(p.launches) : p.launches[j].launch # l) => esp.eng[l] = env0.eng[l])
              /\ ((\E j \in 1..Len(p.launches) : p.launches[j].launch = l) => esp.eng[l].life \in {"absent", "starting"})
    <2>1a. IsSeq(p.launches) /\ DOMAIN p.launches = 1..Len(p.launches)
           /\ (\A j \in 1..Len(p.launches) : p.launches[j].launch \in Launches /\ p.launches[j].epoch = p.te /\ Info[p.launches[j].launch].kind = "target")
           /\ (\A i, j \in 1..Len(p.launches) : i # j => p.launches[i].launch # p.launches[j].launch)
      BY ONLY <1>0, IsSeqLen DEF PlanOk
    <2>1b. \A l \in Launches : Info[l].kind = "target" => env0.eng[l].life = "absent"
      BY ONLY <1>1, <1>d0 DEF PreApplyInv, env0
    <2>1c. w0.d.u.targets = << >>
      BY ONLY <1>5, NewUpdateFields
    <2>1. IsSeq(p.launches) /\ DOMAIN p.launches = 1..Len(p.launches)
          /\ (\A j \in 1..Len(p.launches) : p.launches[j].launch \in Launches /\ p.launches[j].epoch = p.te /\ env0.eng[p.launches[j].launch].life = "absent")
          /\ (\A i, j \in 1..Len(p.launches) : i # j => p.launches[i].launch # p.launches[j].launch)
          /\ w0.d.u.targets = << >>
      BY ONLY <2>1a, <2>1b, <2>1c
    <2>2. /\ WorldShape(sp.w) /\ sp.err \in BOOLEAN /\ sp.w.d = [w0.d EXCEPT !.u.targets = sp.w.d.u.targets]
          /\ IsSeq(sp.w.d.u.targets) /\ Len(sp.w.d.u.targets) <= Len(p.launches)
          /\ (~sp.err => Len(sp.w.d.u.targets) = Len(p.launches))
          /\ (\A j \in 1..Len(sp.w.d.u.targets) :
                /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN sp.w.d.u.targets[j]
                /\ sp.w.d.u.targets[j].launch = p.launches[j].launch
                /\ sp.w.d.u.targets[j].host = p.launches[j].host
                /\ sp.w.d.u.targets[j].epoch = p.launches[j].epoch
                /\ sp.w.d.u.targets[j].scopes = p.launches[j].scopes)
          /\ EnvInv(esp) /\ EnvGstEq(env0, esp) /\ esp.cmds = env0.cmds
          /\ \A l \in Launches :
                /\ ((\A j \in 1..Len(p.launches) : p.launches[j].launch # l) => esp.eng[l] = env0.eng[l])
                /\ ((\E j \in 1..Len(p.launches) : p.launches[j].launch = l) => esp.eng[l].life \in {"absent", "starting"})
      BY ONLY <1>3, <1>5, <1>eqsp, <1>eqesp, <2>1, SpawnTargetsProp
    <2> QED
      BY ONLY <2>1, <2>2, IsSeqLen
  <1>7. EpochEnv(p, esp) /\ (\A l \in Launches : Info[l].kind = "relaunch" => esp.eng[l].life = "absent")
        /\ (\A l \in Launches : Info[l].kind = "target" => esp.eng[l].life \in {"absent", "starting"})
    <2>1. \A l \in Launches : Info[l].kind = "relaunch" => esp.eng[l].life = "absent"
      <3> SUFFICES ASSUME NEW l \in Launches, Info[l].kind = "relaunch" PROVE esp.eng[l].life = "absent"
        OBVIOUS
      <3>1. \A j \in 1..Len(p.launches) : p.launches[j].launch # l
        BY <1>0, IsSeqLen DEF PlanOk
      <3>2. env0.eng[l].life = "absent"
        BY <1>1, <1>d0 DEF PreApplyInv, env0
      <3> QED
        BY ONLY <1>6, <3>1, <3>2
    <2>2. \A l \in Launches : Info[l].kind = "target" => esp.eng[l].life \in {"absent", "starting"}
      <3> SUFFICES ASSUME NEW l \in Launches, Info[l].kind = "target" PROVE esp.eng[l].life \in {"absent", "starting"}
        OBVIOUS
      <3>1. \E j \in 1..Len(p.launches) : p.launches[j].launch = l
        BY <1>0, IsSeqLen DEF PlanOk
      <3> QED
        BY ONLY <1>6, <3>1
    <2>3. EpochEnv(p, env0)
      BY ONLY <1>3
    <2>4. EnvInv(esp) /\ EnvGstEq(env0, esp) /\ esp.cmds = env0.cmds
      BY ONLY <1>6, Zenon
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, <2>4 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
  <1>8. CASE sp.err
    <2> DEFINE ab == Abandon(sp.w)
               w0a == SetU(sp.w, "failed", TRUE)
               wra == SetRec(w0a, p.te, "status", "released")
               wsa == StopAll(wra, sp.w.d.u.targets)
               wea == Enter(wsa, "abandoned")
               wfa == SetU(wea, "retire", wea.d.u.retire \cup {p.te})
               efa == Deliver(env0, wfa.out)
    <2> HIDE DEF ab, w0a, wra, wsa, wea, wfa, efa
    <2>eqab. ab = Abandon(sp.w) BY ONLY DEF ab
    <2>eq0a. w0a = SetU(sp.w, "failed", TRUE) BY ONLY DEF w0a
    <2>eqra. wra = SetRec(w0a, p.te, "status", "released") BY ONLY DEF wra
    <2>eqsa. wsa = StopAll(wra, sp.w.d.u.targets) BY ONLY DEF wsa
    <2>eqea. wea = Enter(wsa, "abandoned") BY ONLY DEF wea
    <2>eqfa. wfa = SetU(wea, "retire", wea.d.u.retire \cup {p.te}) BY ONLY DEF wfa
    <2>eqefa. efa = Deliver(env0, wfa.out) BY ONLY DEF efa
    <2>1a. WorldShape(w0a) /\ w0a.out = sp.w.out /\ w0a.d.active = TRUE /\ w0a.d.ended = << >>
           /\ w0a.d.trial = FALSE
           /\ w0a.d.u.form = sp.w.d.u.form /\ w0a.d.u.te = sp.w.d.u.te /\ w0a.d.u.targets = sp.w.d.u.targets
           /\ w0a.d.u.claimed = sp.w.d.u.claimed /\ w0a.d.u.retire = sp.w.d.u.retire
      <3>0. /\ "failed" \in UpdateFields /\ "form" \in UpdateFields /\ "te" \in UpdateFields
            /\ "targets" \in UpdateFields /\ "claimed" \in UpdateFields /\ "retire" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1. WorldShape(sp.w) /\ sp.w.d.active = TRUE /\ sp.w.d.ended = << >> /\ sp.w.d.trial = FALSE
        BY ONLY <1>5, <1>6 DEF WorldShape, DaemonShape
      <3> QED
        BY ONLY <3>0, <3>1, <2>eq0a, SetUProp
    <2>1b. WorldShape(wra) /\ wra.out = sp.w.out /\ wra.d.active = TRUE /\ wra.d.ended = << >>
           /\ wra.d.trial = FALSE /\ wra.d.u = w0a.d.u
      BY ONLY <2>1a, <2>eqra, SetRecProp
    <2>2. /\ WorldShape(wsa) /\ wsa.d = wra.d /\ EnvInv(Deliver(env0, wsa.out))
          /\ EnvGstEq(esp, Deliver(env0, wsa.out)) /\ Deliver(env0, wsa.out).cmds = esp.cmds
          /\ \A l \in Launches : esp.eng[l].life = "absent" => Deliver(env0, wsa.out).eng[l].life = "absent"
      <3>1a. IsSeq(p.launches) /\ DOMAIN p.launches = 1..Len(p.launches) /\ Len(p.launches) \in Nat
             /\ \A j \in DOMAIN p.launches : p.launches[j].launch \in Launches
        BY ONLY <1>0, IsSeqLen DEF PlanOk
      <3>1b. Len(sp.w.d.u.targets) \in Nat
        BY ONLY <1>6, IsSeqLen
      <3>1. \A j \in 1..Len(sp.w.d.u.targets) : sp.w.d.u.targets[j].launch \in Launches
        BY ONLY <1>6, <3>1a, <3>1b
      <3> QED
        BY ONLY <1>6, <1>eqesp, <2>1b, <2>eqsa, <3>1, StopAllProp
    <2>1c. WorldShape(wea) /\ wea.out = wsa.out /\ wea.d.active = TRUE /\ wea.d.ended = << >>
           /\ wea.d.trial = FALSE /\ wea.d.u.phase = "abandoned"
           /\ wea.d.u.claimed = sp.w.d.u.claimed /\ wea.d.u.retire = sp.w.d.u.retire
           /\ wea.d.u.te = sp.w.d.u.te /\ wea.d.u.form = sp.w.d.u.form
      <3>0. /\ "claimed" \in UpdateFields /\ "retire" \in UpdateFields
            /\ "te" \in UpdateFields /\ "form" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3> QED
        BY ONLY <2>1a, <2>1b, <2>2, <2>eqea, <3>0, EnterProp
    <2>1d. WorldShape(wfa) /\ wfa.out = wsa.out /\ wfa.d.active = TRUE /\ wfa.d.ended = << >>
           /\ wfa.d.trial = FALSE /\ wfa.d.u.phase = "abandoned"
      <3>0. "retire" \in UpdateFields /\ "phase" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3> QED
        BY ONLY <2>1c, <2>eqfa, <3>0, SetUProp
    <2>1. PrepareEpoch(w1) = ab /\ ab = wfa /\ wfa.out = wsa.out
      <3>1. PrepareEpoch(w1) = ab
        <4>1. w1.d.u.te = p.te /\ w1.d.u.tmods = p.tmods /\ w1.d.u.launches = p.launches
          BY ONLY <1>5, NewUpdateFields
        <4> QED
          BY ONLY <1>eqw0, <1>eqsp, <1>8, <2>eqab, <4>1 DEF PrepareEpoch, U
      <3>2. sp.w.d.u.form = "epoch" /\ sp.w.d.u.te = p.te /\ ~sp.w.d.u.claimed
        <4>0. /\ "targets" \in UpdateFields /\ "form" \in UpdateFields
              /\ "te" \in UpdateFields /\ "claimed" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>1. UpdateShape(w0.d.u) /\ DaemonShape(w0.d)
          BY ONLY <1>5 DEF WorldShape
        <4>2. w0.d.u.form = p.form /\ w0.d.u.te = p.te /\ w0.d.u.claimed = FALSE
          BY ONLY <1>5, NewUpdateFields
        <4>3. sp.w.d.u = [w0.d.u EXCEPT !.targets = sp.w.d.u.targets]
          BY ONLY <1>6, <4>1 DEF DaemonShape
        <4> QED
          BY ONLY <1>0, <4>0, <4>1, <4>2, <4>3 DEF UpdateShape
      <3> QED
        BY ONLY <2>1a, <2>1b, <2>1c, <2>1d, <2>2, <2>eqab, <2>eq0a, <2>eqra, <2>eqsa, <2>eqea, <2>eqfa, <3>1, <3>2 DEF Abandon, U
    <2>3. /\ WorldShape(wfa) /\ wfa.d.active = TRUE /\ wfa.d.ended = << >> /\ wfa.d.u.phase = "abandoned"
          /\ EpochEnv(p, efa)
      BY ONLY <1>7, <2>1d, <2>2, <2>eqefa DEF EpochEnv, EpochNoGenCmds, EnvGstEq
    <2>4. /\ ~d'.active /\ d'.active = FALSE /\ d'.u = NoUpdate /\ IsSeq(d'.ended) /\ Len(d'.ended) = 1
          /\ d'.trial = FALSE /\ WorldShape(act) /\ act.out = wfa.out /\ env = efa
          /\ rolled' = {} /\ rolledGens' = {} /\ rolledAt' = rolledAt
      <3>1. act = Settle(wfa)
        BY ONLY <1>4, <2>1
      <3>2a. act.d.active = FALSE /\ act.d.trial = FALSE
        BY ONLY <2>3, <3>1 DEF Settle, U, Ended, WorldShape, DaemonShape
      <3>2. /\ WorldShape(act) /\ act.out = wfa.out /\ ~act.d.active /\ act.d.active = FALSE
            /\ act.d.u = NoUpdate /\ IsSeq(act.d.ended) /\ Len(act.d.ended) = 1 /\ act.d.trial = FALSE
        BY ONLY <2>3, <3>1, <3>2a, IsSeqEmpty, SettleProp DEF Ended
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <2>eqefa, <3>2
    <2>4b. eng' = efa.eng /\ cmds' = efa.cmds
      BY ONLY <1>2a, <2>4
    <2>5. TypeInv'
      <3>1. EnvInv(efa) /\ IsSeq(hellos') /\ IsSeq(reports')
        BY ONLY <1>1, <1>i0, <2>3 DEF TypeInv, EpochEnv
      <3>2. DOMAIN rolledAt' = Worlds /\ \A wd \in Worlds : rolledAt'[wd] \in 0..Len(stream[wd])
        BY ONLY <1>i0, <2>4 DEF TypeInv
      <3> QED
        BY ONLY <1>1, <1>2a, <1>i0, <1>p0, <2>3, <2>4, <3>1, <3>2, NoUpdateProps, DaemonTypeInv DEF EnvInv, WorldShape
    <2>6. StreamInv' /\ PageInv' /\ ReqInv' /\ CommitInv'
      <3>1. StreamInv'
        <4>1. \A l \in Launches :
                /\ eng[l].gen = 1 /\ eng[l].numbered = 1
                /\ eng'[l].gst = "steady" /\ eng'[l].gen = 1 /\ eng'[l].next = 0 /\ eng'[l].numbered = 1
          <5>1. \A l \in Launches :
                  eng'[l].gst = "steady" /\ eng'[l].gen = 1 /\ eng'[l].next = 0 /\ eng'[l].numbered = 1
            BY ONLY <2>3, <2>4b DEF EpochEnv
          <5>2. \A l \in Launches : eng[l].gen = 1 /\ eng[l].numbered = 1
            BY ONLY <1>d0, <1>p0 DEF NoGenInv
          <5> QED
            BY ONLY <5>1, <5>2
        <4>2. \A wd \in Worlds :
                /\ IsSeq(stream[wd]) /\ Len(stream[wd]) \in 0..Len(stream[wd])
                /\ \A b \in Buckets : GraphAt(stream[wd], Len(stream[wd]))[b] = 1
          <5>1. DOMAIN stream = Worlds /\ \A wd \in Worlds : IsSeq(stream[wd])
            BY ONLY <1>i0, Zenon DEF TypeInv
          <5>2. \A wd \in Worlds : \A k \in 0..Len(stream[wd]) : \A b \in Buckets : GraphAt(stream[wd], k)[b] = 1
            BY ONLY <1>d0, <1>p0 DEF NoGenInv
          <5> QED
            BY ONLY <5>1, <5>2, IsSeqLen
        <4> QED
          BY ONLY <1>1, <1>i0, <4>1, <4>2 DEF StreamInv, WorldStreamInv, Worlds, OutsideDaemon
      <3>2. PageInv' /\ ReqInv'
        <4>1. EnvInv(efa) /\ env0.req = req
          BY ONLY <2>3 DEF EpochEnv, env0
        <4> QED
          BY ONLY <1>1, <1>2a, <1>i0, <2>4, <4>1 DEF PageInv, ReqInv, EnvInv, EnvPage, EnvReq, Expected, OutsideDaemon
      <3>3. CommitInv'
        <4>1. ~CommitDecided
          BY ONLY <1>1, <1>d0, IsSeqEmpty, IsSeqLen DEF PreApplyInv, CommitDecided
        <4>2. \A l \in Launches : \A i \in 1..Len(cmds'[l]) : cmds'[l][i].k # "commit"
          BY ONLY <2>3, <2>4b DEF EpochEnv, EpochNoGenCmds
        <4> QED
          BY ONLY <1>1, <1>i0, <4>1, <4>2 DEF CommitInv, OutsideDaemon
      <3> QED
        BY ONLY <3>1, <3>2, <3>3
    <2>7. DaemonInv'
      <3>0. next' # 1 /\ Plan[1].form # "generation"
        BY ONLY <1>0, <1>1
      <3>1. PreApplyInv' /\ GenPlanInv'
        BY ONLY <3>0, Zenon DEF PreApplyInv, GenPlanInv
      <3>2. NoGenInv'
        <4>1. \A l \in Launches :
                /\ eng'[l].gst = "steady" /\ eng'[l].gen = 1 /\ eng'[l].next = 0 /\ eng'[l].numbered = 1
                /\ \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k \notin {"prepare", "switch", "commit", "rollback"}
          BY ONLY <2>3, <2>4b DEF EpochEnv, EpochNoGenCmds
        <4>2. \A w \in Worlds : \A k \in 0..Len(stream[w]) : \A b \in Buckets : GraphAt(stream[w], k)[b] = 1
          BY ONLY <1>d0, <1>p0 DEF NoGenInv
        <4> QED
          BY ONLY <1>1, <1>p0, <2>4, <4>1, <4>2 DEF NoGenInv, OutsideDaemon
      <3>3. EpochPlanInv'
        BY ONLY <1>1, <1>2a, <1>p0, <2>3, <2>4 DEF EpochPlanInv, EpochEnv, Dead
      <3>4. ExitInv'
        BY ONLY <1>1, <1>2a, <1>d0, <1>p0, <2>3, <2>4 DEF ExitInv, EpochEnv, EnvInv, EnvType, ExitedLife, OutsideDaemon
      <3> QED
        BY ONLY <3>1, <3>2, <3>3, <3>4, Zenon DEF DaemonInv
    <2>8. KeptEpochAct
      <3>1. EnvInv(env0) /\ WorldShape(wfa) /\ Deliver(env0, wfa.out) = env /\ env0.req = req /\ req' = env.req
        BY ONLY <1>2a, <1>3, <2>3, <2>4, <2>eqefa DEF env0
      <3>2. IsSeq(wfa.out)
        BY ONLY <3>1 DEF WorldShape
      <3>3. DOMAIN env0.req = Requests /\ (\A q \in Requests : ReqShape(env0.req[q])) /\ EnvShape(env0)
        BY ONLY <3>1 DEF EnvInv, EnvType
      <3> QED
        BY ONLY <3>1, <3>2, <3>3, DeliverKeptEpoch DEF EnvShape, KeptEpochAct
    <2> QED
      BY ONLY <2>5, <2>6, <2>7, <2>8, Zenon DEF IndInv
  <1>9. CASE ~sp.err
    <2> DEFINE u_sp == sp.w.d.u
               c == ClaimEverywhere(sp.w, p.te, u_sp.targets, {})
               ec == Deliver(env0, c.w.out)
    <2> HIDE DEF u_sp, c, ec
    <2>equ. u_sp = sp.w.d.u BY ONLY DEF u_sp
    <2>eqc. c = ClaimEverywhere(sp.w, p.te, u_sp.targets, {}) BY ONLY DEF c
    <2>eqec. ec = Deliver(env0, c.w.out) BY ONLY DEF ec
    <2>1. EpochActiveInv(p, sp.w, esp) /\ u_sp.phase = "preparing" /\ u_sp.retire = {} /\ ~u_sp.claimed
      <3>1. "preparing" \in Phases /\ ~Ended("preparing") /\ FALSE \in BOOLEAN /\ DOMAIN p.launches = 1..Len(p.launches)
            /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ IsSeq(p.nodes) /\ IsSeq(p.bystanders) /\ IsSeq(p.launches)
        BY ONLY <1>0, IsSeqLen DEF PlanOk, Phases, Ended
      <3>2a. DaemonShape(w0.d) /\ UpdateShape(w0.d.u)
        BY ONLY <1>5 DEF WorldShape
      <3>2b. /\ "targets" \in UpdateFields /\ "form" \in UpdateFields /\ "phase" \in UpdateFields
             /\ "back" \in UpdateFields /\ "te" \in UpdateFields /\ "retire" \in UpdateFields
             /\ "claimed" \in UpdateFields /\ "relaunchDue" \in UpdateFields
             /\ "nodes" \in UpdateFields /\ "bystanders" \in UpdateFields /\ "launches" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>2c. /\ w0.d.u.form = p.form /\ w0.d.u.phase = "preparing" /\ w0.d.u.back = FALSE
             /\ w0.d.u.te = p.te /\ w0.d.u.retire = (IF p.form = "epoch" THEN d.retire ELSE {})
             /\ w0.d.u.claimed = FALSE /\ w0.d.u.relaunchDue = {}
             /\ w0.d.u.nodes = p.nodes /\ w0.d.u.bystanders = p.bystanders /\ w0.d.u.launches = p.launches
        BY ONLY <1>5, NewUpdateFields
      <3>2d. sp.w.d.active = w0.d.active /\ sp.w.d.ended = w0.d.ended /\ sp.w.d.trial = w0.d.trial
             /\ u_sp = [w0.d.u EXCEPT !.targets = u_sp.targets]
        BY ONLY <1>6, <2>equ, <3>2a DEF DaemonShape
      <3>2. sp.w.d.active = TRUE /\ sp.w.d.ended = << >> /\ sp.w.d.trial = FALSE
            /\ u_sp.form = "epoch" /\ u_sp.phase = "preparing" /\ u_sp.back = FALSE /\ ~u_sp.back
            /\ u_sp.te = p.te /\ u_sp.retire = {} /\ ~u_sp.claimed /\ u_sp.relaunchDue = {}
            /\ u_sp.nodes = p.nodes /\ u_sp.bystanders = p.bystanders /\ u_sp.launches = p.launches
        BY ONLY <1>0, <1>3, <1>5, <3>2a, <3>2b, <3>2c, <3>2d DEF UpdateShape
      <3>3. \A l \in Launches : Info[l].kind = "target" =>
              esp.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"}
              /\ \A j \in 1..Len(esp.cmds[l]) : esp.cmds[l][j].k # "promote"
        BY ONLY <1>1, <1>6, <1>7, <1>d0, IsSeqEmpty DEF PreApplyInv, env0
      <3>4. \A i \in DOMAIN p.nodes :
              {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN p.nodes[i]
        BY ONLY <1>0 DEF PlanOk
      <3> QED
        BY ONLY <1>6, <1>7, <1>9, <2>equ, <3>1, <3>2, <3>3, <3>4 DEF EpochActiveInv
    <2>2. /\ WorldShape(c.w) /\ c.w.d = sp.w.d /\ c.err \in BOOLEAN
          /\ EnvInv(ec) /\ EnvGstEq(esp, ec) /\ ec.cmds = esp.cmds /\ ec.eng = esp.eng
      <3>1. IsSeq(Sorted(Hosts(u_sp))) /\ \A i \in 1..Len(Sorted(Hosts(u_sp))) : Sorted(Hosts(u_sp))[i] \in Hosts(u_sp)
        <4>1. EpochActiveInv(p, sp.w, Deliver(env0, sp.w.out))
          BY ONLY <1>eqesp, <2>1
        <4> QED
          BY <1>0, <2>equ, <4>1, EpochNodeLaunchProps, EpochHostsFinite, SortedProp DEF EpochActiveInv
      <3>2. \A i \in 1..Len(Sorted(Hosts(u_sp))) : \A l \in Launches :
              Info[l].host = Sorted(Hosts(u_sp))[i]
              /\ Info[l].epoch \in ({} \cup (IF ScopesOn(u_sp.targets, Sorted(Hosts(u_sp))[i]) = {} THEN {p.te} ELSE {}))
              => esp.eng[l].life \notin {"serving", "draining"}
        <4> SUFFICES ASSUME NEW i \in 1..Len(Sorted(Hosts(u_sp))), NEW l \in Launches,
                            Info[l].epoch = p.te
                     PROVE  esp.eng[l].life \notin {"serving", "draining"}
          OBVIOUS
        <4>1. Info[l].kind = "target"
          BY <1>0, Assumptions DEF PlanOk, Sizes
        <4> QED
          BY ONLY <1>7, <4>1
      <3>3. c = ClaimHosts(sp.w, Sorted(Hosts(u_sp)), p.te, u_sp.targets, {}, << >>)
        BY ONLY <2>equ, <2>eqc DEF ClaimEverywhere, U
      <3> QED
        BY ONLY <1>6, <1>eqesp, <2>eqec, <3>1, <3>2, <3>3, ClaimHostsProp
    <2>3. EpochActiveInv(p, c.w, ec) /\ c.w.d.u.phase = "preparing"
      <3>1. EpochEnv(p, ec)
        BY ONLY <1>7, <2>2 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
      <3>2. c.w.d.active = sp.w.d.active /\ c.w.d.ended = sp.w.d.ended /\ c.w.d.trial = sp.w.d.trial
            /\ c.w.d.u = sp.w.d.u /\ ec.eng = esp.eng /\ ec.cmds = esp.cmds
        BY ONLY <2>2
      <3> QED
        BY ONLY <2>1, <2>2, <2>equ, <3>1, <3>2 DEF EpochActiveInv
    <2>t0a. IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "epoch"
      OBVIOUS
    <2>t0b. IsSeq(hellos) /\ IsSeq(reports)
      BY ONLY <1>i0, Zenon DEF TypeInv
    <2>t0. IsSeq(hellos) /\ IsSeq(reports) /\ IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "epoch"
      BY ONLY <2>t0a, <2>t0b
    <2>4. CASE c.err
      <3>1. act = Settle(Abandon(c.w))
        <4>1a. w1.d.u.te = p.te /\ w1.d.u.tmods = p.tmods /\ w1.d.u.launches = p.launches
               /\ w1.d.u.retire = (IF p.form = "epoch" THEN d.retire ELSE {})
          BY ONLY <1>5, NewUpdateFields
        <4>1. w1.d.u.te = p.te /\ w1.d.u.tmods = p.tmods /\ w1.d.u.launches = p.launches
              /\ w1.d.u.retire = {}
          BY ONLY <1>0, <1>3, <4>1a
        <4>2. PrepareEpoch(w1) = Abandon(c.w)
          BY ONLY <1>eqw0, <1>eqsp, <1>9, <2>equ, <2>eqc, <2>4, <4>1 DEF PrepareEpoch, U
        <4> QED
          BY ONLY <1>4, <4>2
      <3>2. EpochActiveInv(p, Abandon(c.w), Deliver(env0, Abandon(c.w).out))
        <4>1. EpochActiveInv(p, c.w, Deliver(env0, c.w.out))
          BY ONLY <2>3, <2>eqec
        <4> QED
          BY ONLY <1>0, <2>3, <4>1, EpochAbandonProp
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <2>t0, <3>1, <3>2, EpochSettleToIndInv
    <2>5. CASE ~c.err
      <3> DEFINE wfc == SetU(c.w, "claimed", TRUE)
                 wf == SetU(wfc, "retire", {})
      <3> HIDE DEF wfc, wf
      <3>eqwfc. wfc = SetU(c.w, "claimed", TRUE) BY ONLY DEF wfc
      <3>eqwf. wf = SetU(wfc, "retire", {}) BY ONLY DEF wf
      <3>0a. /\ "claimed" \in UpdateFields /\ "retire" \in UpdateFields /\ "form" \in UpdateFields
             /\ "phase" \in UpdateFields /\ "back" \in UpdateFields /\ "te" \in UpdateFields
             /\ "nodes" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
             /\ "launches" \in UpdateFields /\ "relaunchDue" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1a. EpochActiveInv(p, wfc, ec) /\ WorldShape(wfc) /\ wfc.out = c.w.out /\ wfc.d.active = c.w.d.active
             /\ wfc.d.ended = c.w.d.ended /\ wfc.d.trial = c.w.d.trial
             /\ wfc.d.u.form = c.w.d.u.form /\ wfc.d.u.phase = c.w.d.u.phase /\ wfc.d.u.back = c.w.d.u.back
             /\ wfc.d.u.te = c.w.d.u.te /\ wfc.d.u.nodes = c.w.d.u.nodes /\ wfc.d.u.targets = c.w.d.u.targets
             /\ wfc.d.u.bystanders = c.w.d.u.bystanders /\ wfc.d.u.launches = c.w.d.u.launches
             /\ wfc.d.u.relaunchDue = c.w.d.u.relaunchDue
        <4>1. EpochActiveInv(p, wfc, Deliver(env0, wfc.out))
          BY ONLY <2>3, <2>eqec, <3>eqwfc, <3>0a, EpochActiveSetU
        <4>2. WorldShape(wfc) /\ wfc.out = c.w.out /\ wfc.d.active = c.w.d.active
              /\ wfc.d.ended = c.w.d.ended /\ wfc.d.trial = c.w.d.trial
              /\ wfc.d.u.form = c.w.d.u.form /\ wfc.d.u.phase = c.w.d.u.phase /\ wfc.d.u.back = c.w.d.u.back
              /\ wfc.d.u.te = c.w.d.u.te /\ wfc.d.u.nodes = c.w.d.u.nodes
          BY ONLY <2>2, <3>eqwfc, <3>0a, SetUProp
        <4>3. wfc.d.u.targets = c.w.d.u.targets /\ wfc.d.u.bystanders = c.w.d.u.bystanders
              /\ wfc.d.u.launches = c.w.d.u.launches /\ wfc.d.u.relaunchDue = c.w.d.u.relaunchDue
          BY ONLY <2>2, <3>eqwfc, <3>0a, <3>0b, SetUProp
        <4> QED
          BY ONLY <2>eqec, <4>1, <4>2, <4>3
      <3>1b. WorldShape(wf) /\ wf.out = c.w.out /\ wf.d.active = c.w.d.active
             /\ wf.d.ended = c.w.d.ended /\ wf.d.trial = c.w.d.trial /\ wf.d.u.retire = {}
             /\ wf.d.u.form = c.w.d.u.form /\ wf.d.u.phase = c.w.d.u.phase /\ wf.d.u.back = c.w.d.u.back
             /\ wf.d.u.te = c.w.d.u.te /\ wf.d.u.nodes = c.w.d.u.nodes /\ wf.d.u.targets = c.w.d.u.targets
             /\ wf.d.u.bystanders = c.w.d.u.bystanders /\ wf.d.u.launches = c.w.d.u.launches
             /\ wf.d.u.relaunchDue = c.w.d.u.relaunchDue
        <4>1. WorldShape(wf) /\ wf.out = c.w.out /\ wf.d.active = c.w.d.active
              /\ wf.d.ended = c.w.d.ended /\ wf.d.trial = c.w.d.trial /\ wf.d.u.retire = {}
              /\ wf.d.u.form = c.w.d.u.form /\ wf.d.u.phase = c.w.d.u.phase /\ wf.d.u.back = c.w.d.u.back
              /\ wf.d.u.te = c.w.d.u.te /\ wf.d.u.nodes = c.w.d.u.nodes
          BY ONLY <3>1a, <3>eqwf, <3>0a, SetUProp
        <4>2. wf.d.u.targets = c.w.d.u.targets /\ wf.d.u.bystanders = c.w.d.u.bystanders
              /\ wf.d.u.launches = c.w.d.u.launches /\ wf.d.u.relaunchDue = c.w.d.u.relaunchDue
          BY ONLY <3>1a, <3>eqwf, <3>0a, <3>0b, SetUProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3>1. act = Settle(wf) /\ wf.out = c.w.out
        <4>1a. w1.d.u.te = p.te /\ w1.d.u.tmods = p.tmods /\ w1.d.u.launches = p.launches
               /\ w1.d.u.retire = (IF p.form = "epoch" THEN d.retire ELSE {})
          BY ONLY <1>5, NewUpdateFields
        <4>1. w1.d.u.te = p.te /\ w1.d.u.tmods = p.tmods /\ w1.d.u.launches = p.launches
              /\ w1.d.u.retire = {}
          BY ONLY <1>0, <1>3, <4>1a
        <4>2. PrepareEpoch(w1) = wf
          BY ONLY <1>eqw0, <1>eqsp, <1>9, <2>equ, <2>eqc, <2>5, <3>eqwfc, <3>eqwf, <4>1 DEF PrepareEpoch, U
        <4> QED
          BY ONLY <1>4, <3>1b, <4>2
      <3>2. EpochActiveInv(p, wf, Deliver(env0, wf.out))
        <4>1. EpochActiveInv(p, wf, ec)
          BY ONLY <2>3, <3>1b DEF EpochActiveInv
        <4> QED
          BY ONLY <2>eqec, <3>1b, <4>1
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <2>t0, <3>1, <3>2, EpochSettleToIndInv
    <2> QED
      BY <2>4, <2>5
  <1> QED
    BY <1>8, <1>9

THEOREM StepDecideEpoch ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "epoch",
         NEW kind \in {"commit", "rollback", "threshold", "begin_trial"}, Decide(kind)
  PROVE  IndInv' /\ KeptEpochAct
  <1> DEFINE p == Plan[1]
             inp == [k |-> kind]
  <1>0. PlanOk(p) /\ p.form = "epoch"
    BY Assumptions DEF Sizes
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
    BY <1>1 DEF DaemonActs, DaemonActsOn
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
  <1>eqw0. w0 = [d |-> d, out |-> << >>, refuse |-> refuse] BY ONLY DEF w0
  <1>i0. TypeInv /\ DaemonInv BY Zenon DEF IndInv
  <1>d0. NoGenInv /\ EpochPlanInv /\ ExitInv BY ONLY <1>i0, Zenon DEF DaemonInv
  <1>t0a. IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "epoch"
    OBVIOUS
  <1>t0b. IsSeq(hellos) /\ IsSeq(reports)
    BY ONLY <1>i0, Zenon DEF TypeInv
  <1>t0. IsSeq(hellos) /\ IsSeq(reports) /\ IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "epoch"
    BY ONLY <1>t0a, <1>t0b
  <1>3. EnvInv(env0) /\ EpochActiveInv(p, w0, env0) /\ next = 2 /\ d.u.phase \in {"preparing", "switching", "trial"}
        /\ w0.d = d /\ w0.out = << >> /\ Deliver(env0, w0.out) = env0
    <2>1. EnvInv(env0)
      BY Env0FromIndInv DEF IndInv, TypeInv, DaemonInv, ExitInv
    <2>2. WorldShape(w0) /\ w0.d = d /\ w0.out = << >> /\ Deliver(env0, w0.out) = env0
      BY ONLY <1>eqw0, <1>i0, IsSeqEmpty, DeliverEmpty DEF TypeInv, WorldShape
    <2>3. EpochEnv(p, env0)
      BY ONLY <1>0, <1>d0, <1>t0, <2>1 DEF NoGenInv, EpochPlanInv, EpochEnv, EpochNoGenCmds, env0
    <2> QED
      BY ONLY <1>0, <1>1, <1>i0, <1>d0, <1>t0, <2>1, <2>2, <2>3
         DEF TypeInv, EpochPlanInv, ExitInv, EpochActiveInv, IdleLife, Phases, Ended, env0
  <1>4. CASE kind = "commit"
    <2> DEFINE w1 == CommitUpdate(w0)
    <2> HIDE DEF w1
    <2>eqw1. w1 = CommitUpdate(w0) BY ONLY DEF w1
    <2>1. act = Settle(w1)
      <3>1. d.active /\ w0 = [d |-> d, out |-> << >>, refuse |-> refuse]
        BY ONLY <1>1, <1>eqw0
      <3> QED
        BY ONLY <1>2a, <1>4, <2>eqw1, <3>1 DEF Act, OnUpdate, inp, RevisionInputs
    <2>2. CASE d.u.phase = "preparing" \/ (d.u.phase = "switching" /\ ~d.u.back)
      <3>1. w1 = SetU(w0, "commitAsked", TRUE)
        BY ONLY <1>3, <2>eqw1, <2>2 DEF CommitUpdate, U
      <3>2. EpochActiveInv(p, w1, Deliver(env0, w1.out)) /\ w1.out = << >>
        <4>0. "commitAsked" \in UpdateFields BY ONLY UpdateFieldsMem, Zenon
        <4>1. EpochActiveInv(p, w1, Deliver(env0, w1.out))
          BY ONLY <1>3, <3>1, <4>0, EpochActiveSetU
        <4>2. WorldShape(w0)
          BY ONLY <1>3 DEF EpochActiveInv
        <4>3. w1.out = << >>
          BY ONLY <1>3, <3>1, <4>0, <4>2, SetUProp
        <4> QED
          BY ONLY <4>1, <4>3
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <3>2, EpochSettleToIndInv
    <2>3. CASE d.u.phase = "trial"
      <3>1. w1 = Committed(w0)
        BY ONLY <1>3, <2>eqw1, <2>3 DEF CommitUpdate, U
      <3>2. EpochActiveInv(p, w1, Deliver(env0, w1.out))
        BY ONLY <1>0, <1>3, <2>3, <3>1, EpochCommittedProp
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <3>2, EpochSettleToIndInv
    <2>4. CASE d.u.phase = "switching" /\ d.u.back
      <3>1. w1 = w0
        BY ONLY <1>3, <2>eqw1, <2>4 DEF CommitUpdate, U
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <3>1, EpochSettleToIndInv
    <2> QED
      BY <1>3, <2>2, <2>3, <2>4
  <1>5. CASE kind = "rollback"
    <2> DEFINE w1 == RollbackUpdate(w0)
    <2> HIDE DEF w1
    <2>eqw1. w1 = RollbackUpdate(w0) BY ONLY DEF w1
    <2>1. act = Settle(w1)
      <3>1. d.active /\ w0 = [d |-> d, out |-> << >>, refuse |-> refuse]
        BY ONLY <1>1, <1>eqw0
      <3> QED
        BY ONLY <1>2a, <1>5, <2>eqw1, <3>1 DEF Act, OnUpdate, inp, RevisionInputs
    <2>2. CASE d.u.phase = "preparing"
      <3>1. w1 = Abandon(w0)
        BY ONLY <1>3, <2>eqw1, <2>2 DEF RollbackUpdate, U
      <3>2. EpochActiveInv(p, w1, Deliver(env0, w1.out))
        BY ONLY <1>0, <1>3, <2>2, <3>1, EpochAbandonProp
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <3>2, EpochSettleToIndInv
    <2>3. CASE d.u.phase = "switching" /\ ~d.u.back
      <3>1. w1 = SetU(w0, "rollbackAsked", TRUE)
        BY ONLY <1>3, <2>eqw1, <2>3 DEF RollbackUpdate, U
      <3>2. EpochActiveInv(p, w1, Deliver(env0, w1.out)) /\ w1.out = << >>
        <4>0. "rollbackAsked" \in UpdateFields BY ONLY UpdateFieldsMem, Zenon
        <4>1. EpochActiveInv(p, w1, Deliver(env0, w1.out))
          BY ONLY <1>3, <3>1, <4>0, EpochActiveSetU
        <4>2. WorldShape(w0)
          BY ONLY <1>3 DEF EpochActiveInv
        <4>3. w1.out = << >>
          BY ONLY <1>3, <3>1, <4>0, <4>2, SetUProp
        <4> QED
          BY ONLY <4>1, <4>3
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <3>2, EpochSettleToIndInv
    <2>4. CASE d.u.phase = "trial"
      <3>1. w1 = RollBack(w0, 0) /\ 0 \in 0..Len(p.launches)
        <4>1. 0 \in 0..Len(p.launches)
          BY ONLY <1>0, IsSeqLen DEF PlanOk
        <4> QED
          BY ONLY <1>3, <2>eqw1, <2>4, <4>1 DEF RollbackUpdate, U
      <3>2. EpochActiveInv(p, w1, Deliver(env0, w1.out))
        BY ONLY <1>0, <1>3, <2>4, <3>1, EpochRollBackProp
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <3>2, EpochSettleToIndInv
    <2>5. CASE d.u.phase = "switching" /\ d.u.back
      <3>1. w1 = w0
        BY ONLY <1>3, <2>eqw1, <2>5 DEF RollbackUpdate, U
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <3>1, EpochSettleToIndInv
    <2> QED
      BY <1>3, <2>2, <2>3, <2>4, <2>5
  <1>6. CASE kind = "threshold"
    <2>1. CASE d.u.phase = "trial" /\ d.trial
      <3> DEFINE w1 == RollBack(w0, 0)
      <3> HIDE DEF w1
      <3>eqw1. w1 = RollBack(w0, 0) BY ONLY DEF w1
      <3>1. act = Settle(w1) /\ 0 \in 0..Len(p.launches)
        <4>1. 0 \in 0..Len(p.launches)
          BY ONLY <1>0, IsSeqLen DEF PlanOk
        <4>2. d.active /\ w0 = [d |-> d, out |-> << >>, refuse |-> refuse]
          BY ONLY <1>1, <1>eqw0
        <4> QED
          BY ONLY <1>2a, <1>6, <2>1, <3>eqw1, <4>1, <4>2 DEF Act, U, inp, RevisionInputs
      <3>2. EpochActiveInv(p, w1, Deliver(env0, w1.out))
        BY ONLY <1>0, <1>3, <2>1, <3>eqw1, <3>1, EpochRollBackProp
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <3>1, <3>2, EpochSettleToIndInv
    <2>2. CASE ~(d.u.phase = "trial" /\ d.trial)
      <3>1. act = Settle(w0)
        <4>1. d.active /\ w0 = [d |-> d, out |-> << >>, refuse |-> refuse] /\ ~Ended(d.u.phase)
          BY ONLY <1>1, <1>eqw0, <1>3 DEF Ended
        <4> QED
          BY ONLY <1>2a, <1>6, <2>2, <4>1 DEF Act, U, Settle, inp, RevisionInputs
      <3> QED
        BY ONLY <1>1, <1>2a, <1>3, <1>t0, <3>1, EpochSettleToIndInv
    <2> QED
      BY <2>1, <2>2
  <1>7. CASE kind = "begin_trial"
    <2> DEFINE w1 == IF d.u.phase = "trial" /\ d.u.switchBegan THEN [w0 EXCEPT !.d.trial = TRUE] ELSE w0
    <2> HIDE DEF w1
    <2>eqw1. w1 = (IF d.u.phase = "trial" /\ d.u.switchBegan THEN [w0 EXCEPT !.d.trial = TRUE] ELSE w0) BY ONLY DEF w1
    <2>1. act = Settle(w1) /\ w1.out = << >>
      <3>1. d.active /\ w0 = [d |-> d, out |-> << >>, refuse |-> refuse] /\ ~Ended(d.u.phase) /\ DaemonShape(d)
        BY ONLY <1>1, <1>eqw0, <1>3, <1>i0 DEF Ended, TypeInv
      <3> QED
        BY ONLY <1>2a, <1>7, <2>eqw1, <3>1 DEF Act, U, Settle, inp, RevisionInputs, DaemonShape
    <2>2. EpochActiveInv(p, w1, Deliver(env0, w1.out))
      <3>1. CASE d.u.phase = "trial" /\ d.u.switchBegan
        <4>1. w1 = [w0 EXCEPT !.d.trial = TRUE] /\ WorldShape(w0)
          BY ONLY <1>3, <2>eqw1, <3>1 DEF EpochActiveInv
        <4>2. WorldShape(w1) /\ w1.out = w0.out /\ w1.d.active = w0.d.active /\ w1.d.ended = w0.d.ended
              /\ w1.d.trial = TRUE /\ w1.d.u = w0.d.u
          BY ONLY <4>1 DEF WorldShape, DaemonShape
        <4>3. TRUE \in BOOLEAN /\ Deliver(env0, w1.out) = env0
          BY ONLY <1>3, <4>2
        <4> QED
          BY ONLY <1>3, <4>2, <4>3 DEF EpochActiveInv
      <3>2. CASE ~(d.u.phase = "trial" /\ d.u.switchBegan)
        BY ONLY <1>3, <2>eqw1, <3>2
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY ONLY <1>1, <1>2a, <1>3, <1>t0, <2>1, <2>2, EpochSettleToIndInv
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7

THEOREM StepWakeEpoch ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "epoch", Wake
  PROVE  IndInv' /\ KeptEpochAct
  <1>1. CASE ~d.active
    BY <1>1, StepWakeInactive
  <1>2. CASE d.active
    <2> DEFINE p == Plan[1]
    <2>0. PlanOk(p) /\ p.form = "epoch"
      BY Assumptions DEF Sizes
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
      BY <2>1 DEF DaemonActs, DaemonActsOn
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
    <2>eqinp. inp = [k |-> "advance", events |-> es] BY ONLY DEF inp
    <2>eqw0. w0 = [d |-> d, out |-> << >>, refuse |-> refuse] BY ONLY DEF w0
    <2>eqwe. we = Events(w0, es) BY ONLY DEF we
    <2>eqwa. wa = Advance(w0, es) BY ONLY DEF wa
    <2>i0. TypeInv /\ DaemonInv BY Zenon DEF IndInv
    <2>d0. NoGenInv /\ EpochPlanInv /\ ExitInv BY ONLY <2>i0, Zenon DEF DaemonInv
    <2>t0. IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "epoch"
      OBVIOUS
    <2>4. EnvInv(env0) /\ EpochActiveInv(p, w0, env0) /\ next = 2 /\ w0.out = << >>
      <3>1. \A i \in 1..Len(xs) : xs[i].k = "exit" /\ xs[i].launch \in Launches /\ ExitedLife(xs[i].launch)
        BY ONLY <2>2, <2>d0 DEF ExitInv
      <3>2. EnvInv(env0)
        BY <2>2, <3>1, Env0FromIndInv
      <3>3. WorldShape(w0) /\ w0.d = d /\ w0.out = << >>
        BY ONLY <2>eqw0, <2>i0, IsSeqEmpty DEF TypeInv, WorldShape
      <3>4. EpochEnv(p, env0)
        BY ONLY <2>0, <2>d0, <2>t0, <3>2 DEF NoGenInv, EpochPlanInv, EpochEnv, EpochNoGenCmds, env0
      <3> QED
        BY ONLY <1>2, <2>0, <2>i0, <2>d0, <2>t0, <3>2, <3>3, <3>4
           DEF TypeInv, EpochPlanInv, ExitInv, EpochActiveInv, IdleLife, Phases, Ended, env0
    <2>5. \A i \in 1..Len(es) : EpochEventOk(es[i])
      BY ONLY <2>2, <2>d0 DEF ExitInv, EpochEventOk
    <2>6. EpochActiveInv(p, we, Deliver(env0, we.out))
      BY ONLY <2>0, <2>2, <2>4, <2>5, <2>eqwe, EpochEventsProp
    <2>7. act = Settle(wa) /\ EpochActiveInv(p, wa, Deliver(env0, wa.out))
      <3>1. act = Settle(wa)
        BY ONLY <1>2, <2>3a, <2>eqinp, <2>eqw0, <2>eqwa DEF Act, AdvanceUpdater, RevisionInputs
      <3>2. CASE Ended(we.d.u.phase)
        <4>1. wa = we
          BY ONLY <2>eqwe, <2>eqwa, <3>2 DEF Advance, U
        <4> QED
          BY ONLY <2>6, <3>1, <4>1
      <3>3. CASE ~Ended(we.d.u.phase)
        <4>1. wa = Progress(we)
          BY ONLY <2>eqwe, <2>eqwa, <3>3 DEF Advance, U
        <4> QED
          BY ONLY <2>0, <2>6, <3>1, <3>3, <4>1, EpochProgressProp
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY ONLY <1>2, <2>1, <2>2, <2>3a, <2>4, <2>7, <2>t0, EpochSettleToIndInv
  <1> QED
    BY <1>1, <1>2

THEOREM StepRelaunchEpoch ==
  ASSUME IndInv, Len(Plan) = 1, Plan[1].form = "epoch", RelaunchPrevious
  PROVE  IndInv' /\ KeptEpochAct
  <1> DEFINE p == Plan[1]
  <1>0. PlanOk(p) /\ p.form = "epoch"
    BY Assumptions DEF Sizes
  <1>1. PICK l \in DOMAIN Relaunch :
          /\ d.active /\ d.u.phase = "switching" /\ d.u.back
          /\ (\E i \in d.u.relaunchDue : d.u.nodes[i].launch = l)
          /\ eng[Relaunch[l]].life = "absent"
          /\ DaemonActsOn([k |-> "relaunched", previous |-> l, launch |-> Relaunch[l]], exits,
                          [eng EXCEPT ![Relaunch[l]].life = "serving"])
          /\ UNCHANGED <<next, hellos, reports>> /\ OutsideDaemon
    BY DEF RelaunchPrevious
  <1> DEFINE rl == Relaunch[l]
             engines == [eng EXCEPT ![rl].life = "serving"]
             inp == [k |-> "relaunched", previous |-> l, launch |-> rl]
  <1>2. /\ l \in Launches /\ Info[l].kind = "node" /\ rl \in Launches /\ Info[rl].kind = "relaunch"
        /\ \E i \in DOMAIN p.nodes : p.nodes[i].launch = l /\ p.nodes[i].launch \in DOMAIN Relaunch /\ Relaunch[p.nodes[i].launch] = rl
    <2>1. PICK i \in d.u.relaunchDue : d.u.nodes[i].launch = l
      BY <1>1
    <2>2. i \in DOMAIN p.nodes
      BY <1>1, <2>1 DEF IndInv, DaemonInv, EpochPlanInv
    <2>3. l \in Launches /\ Info[l].kind = "node" /\ rl \in Launches /\ Info[rl].kind = "relaunch"
      BY <1>1, Assumptions DEF Sizes
    <2>4. d.u.nodes[i].launch = p.nodes[i].launch
      <3>1. d.u.nodes[i].launch = p.nodes[i].launch
            \/ (p.nodes[i].launch \in DOMAIN Relaunch /\ d.u.nodes[i].launch = Relaunch[p.nodes[i].launch])
        BY <1>1, <2>2 DEF IndInv, DaemonInv, EpochPlanInv
      <3>2. p.nodes[i].launch \in DOMAIN Relaunch => Info[Relaunch[p.nodes[i].launch]].kind = "relaunch"
        BY Assumptions DEF Sizes
      <3> QED
        BY <2>1, <2>3, <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>3. PICK refuse \in SUBSET Refusals :
          LET act == Act(d, inp, refuse)
              env0 == [cmds |-> cmds, eng |-> engines, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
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
    BY <1>1 DEF DaemonActsOn
  <1> DEFINE env0 == [cmds |-> cmds, eng |-> engines, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
             act == Act(d, inp, refuse)
             env == Deliver(env0, act.out)
             ended == d.active /\ ~act.d.active /\ act.d.ended # << >>
                      /\ act.d.ended[Len(act.d.ended)] = <<d.u.n, "rolled_back">>
             w0 == [d |-> d, out |-> << >>, refuse |-> refuse]
  <1>3a. /\ act = Act(d, inp, refuse) /\ env = Deliver(env0, act.out)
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
    BY ONLY <1>3, Zenon DEF act, env0, env, ended
  <1> HIDE DEF act, env, ended, w0
  <1>eqw0. w0 = [d |-> d, out |-> << >>, refuse |-> refuse] BY ONLY DEF w0
  <1>i0. TypeInv /\ DaemonInv BY Zenon DEF IndInv
  <1>d0. NoGenInv /\ EpochPlanInv /\ ExitInv BY ONLY <1>i0, Zenon DEF DaemonInv
  <1>t0a. IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "epoch"
    OBVIOUS
  <1>t0b. IsSeq(hellos) /\ IsSeq(reports)
    BY ONLY <1>i0, Zenon DEF TypeInv
  <1>t0. IsSeq(hellos) /\ IsSeq(reports) /\ IndInv /\ Len(Plan) = 1 /\ Plan[1].form = "epoch"
    BY ONLY <1>t0a, <1>t0b
  <1>4. EnvInv(env0) /\ EpochActiveInv(p, w0, env0) /\ next = 2 /\ w0.d = d /\ w0.out = << >>
    <2>1. EnvInv(env0)
          /\ \A x \in Launches :
                engines[x].gst = eng[x].gst /\ engines[x].gen = eng[x].gen
                /\ engines[x].next = eng[x].next /\ engines[x].numbered = eng[x].numbered
      BY <1>1, <1>2, Env0RelaunchFromIndInv
    <2>2. WorldShape(w0) /\ w0.d = d /\ w0.out = << >>
      BY ONLY <1>eqw0, <1>i0, IsSeqEmpty DEF TypeInv, WorldShape
    <2>3. \A x \in Launches : Info[x].kind = "relaunch" /\ engines[x].life # "absent" =>
            \E i \in DOMAIN p.nodes : p.nodes[i].launch \in DOMAIN Relaunch /\ Relaunch[p.nodes[i].launch] = x
      <3> SUFFICES ASSUME NEW x \in Launches, Info[x].kind = "relaunch", engines[x].life # "absent"
                   PROVE  \E i \in DOMAIN p.nodes : p.nodes[i].launch \in DOMAIN Relaunch /\ Relaunch[p.nodes[i].launch] = x
        OBVIOUS
      <3>0. x \in Launches /\ Info[x].kind = "relaunch" /\ engines[x].life # "absent"
        OBVIOUS
      <3>1. CASE x = rl
        BY ONLY <1>2, <3>1
      <3>2. CASE x # rl
        BY ONLY <1>0, <1>i0, <1>d0, <1>t0, <3>0, <3>2 DEF TypeInv, EpochPlanInv, engines
      <3> QED
        BY <3>1, <3>2
    <2>4. EpochEnv(p, env0)
      BY ONLY <1>0, <1>d0, <1>t0, <2>1, <2>3 DEF NoGenInv, EpochPlanInv, EpochEnv, EpochNoGenCmds, env0
    <2> QED
      BY ONLY <1>0, <1>1, <1>i0, <1>d0, <1>t0, <2>1, <2>2, <2>4
         DEF TypeInv, EpochPlanInv, ExitInv, EpochActiveInv, env0
  <1> DEFINE MatchL(n) == n.launch = l
             idx == FirstIndex(d.u.nodes, MatchL)
             w1 == Relaunched(w0, l, rl)
  <1> HIDE DEF idx, w1
  <1>eqidx. idx = FirstIndex(d.u.nodes, MatchL) BY ONLY DEF idx
  <1>eqw1. w1 = Relaunched(w0, l, rl) BY ONLY DEF w1
  <1>5. act = Settle(w1)
    <2>1. d.active /\ w0 = [d |-> d, out |-> << >>, refuse |-> refuse]
      BY ONLY <1>1, <1>eqw0
    <2> QED
      BY ONLY <1>3a, <1>eqw1, <2>1 DEF Act, inp, RevisionInputs
  <1>6. idx \in 0..Len(d.u.nodes) /\ (idx # 0 => idx \in 1..Len(d.u.nodes) /\ d.u.nodes[idx].launch = l)
    <2>0. IsSeq(d.u.nodes)
      BY ONLY <1>4 DEF EpochActiveInv
    <2> HIDE DEF MatchL
    <2>1. /\ FirstIndex(d.u.nodes, MatchL) \in 0..Len(d.u.nodes)
          /\ (FirstIndex(d.u.nodes, MatchL) = 0 => \A i \in 1..Len(d.u.nodes) : ~MatchL(d.u.nodes[i]))
          /\ (FirstIndex(d.u.nodes, MatchL) # 0 => FirstIndex(d.u.nodes, MatchL) \in 1..Len(d.u.nodes) /\ MatchL(d.u.nodes[FirstIndex(d.u.nodes, MatchL)]))
      BY ONLY <2>0, FirstIndexProp, IsaM("blast")
    <2> QED
      BY ONLY <1>eqidx, <2>1 DEF MatchL
  <1>7. EpochActiveInv(p, w1, Deliver(env0, w1.out))
    <2>1. CASE idx = 0
      <3>1. w1 = w0
        BY ONLY <1>4, <1>eqidx, <1>eqw1, <2>1 DEF Relaunched, U, MatchL
      <3> QED
        BY ONLY <1>4, <3>1, DeliverEmpty
    <2>2. CASE idx # 0
      <3> DEFINE ns == [k \in DOMAIN d.u.nodes |->
                          [d.u.nodes[k] EXCEPT !.launch = IF k = idx THEN rl ELSE @,
                                               !.head = IF @ = l THEN rl ELSE @]]
                 wa1 == SetU(w0, "nodes", ns)
                 wa == SetU(wa1, "relaunchDue", d.u.relaunchDue \ {idx})
                 wb == PreviousServes(wa, idx)
                 eb == Deliver(env0, wb.out)
      <3> HIDE DEF ns, wa1, wa, wb, eb
      <3>eqwa1. wa1 = SetU(w0, "nodes", ns) BY ONLY DEF wa1
      <3>eqwa. wa = SetU(wa1, "relaunchDue", d.u.relaunchDue \ {idx}) BY ONLY DEF wa
      <3>eqwb. wb = PreviousServes(wa, idx) BY ONLY DEF wb
      <3>eqeb. eb = Deliver(env0, wb.out) BY ONLY DEF eb
      <3>0. WorldShape(w0)
        BY ONLY <1>4 DEF EpochActiveInv
      <3>0a. /\ "nodes" \in UpdateFields /\ "relaunchDue" \in UpdateFields /\ "form" \in UpdateFields
             /\ "phase" \in UpdateFields /\ "back" \in UpdateFields /\ "te" \in UpdateFields
             /\ "retire" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>0b. /\ "targets" \in UpdateFields /\ "bystanders" \in UpdateFields
             /\ "launches" \in UpdateFields /\ "acked" \in UpdateFields
        BY ONLY UpdateFieldsMem, Zenon
      <3>1a. WorldShape(wa1) /\ wa1.out = << >> /\ wa1.d.active = w0.d.active
             /\ wa1.d.ended = w0.d.ended /\ wa1.d.trial = w0.d.trial /\ wa1.d.u.nodes = ns
             /\ wa1.d.u.form = d.u.form /\ wa1.d.u.phase = d.u.phase /\ wa1.d.u.back = d.u.back
             /\ wa1.d.u.te = d.u.te /\ wa1.d.u.retire = d.u.retire /\ wa1.d.u.targets = d.u.targets
             /\ wa1.d.u.bystanders = d.u.bystanders /\ wa1.d.u.launches = d.u.launches
             /\ wa1.d.u.relaunchDue = d.u.relaunchDue /\ wa1.d.u.acked = d.u.acked
        <4>1. WorldShape(wa1) /\ wa1.out = << >> /\ wa1.d.active = w0.d.active
              /\ wa1.d.ended = w0.d.ended /\ wa1.d.trial = w0.d.trial /\ wa1.d.u.nodes = ns
              /\ wa1.d.u.form = d.u.form /\ wa1.d.u.phase = d.u.phase /\ wa1.d.u.back = d.u.back
              /\ wa1.d.u.te = d.u.te /\ wa1.d.u.retire = d.u.retire /\ wa1.d.u.relaunchDue = d.u.relaunchDue
          BY ONLY <1>4, <3>0, <3>eqwa1, <3>0a, SetUProp
        <4>2. wa1.d.u.targets = d.u.targets /\ wa1.d.u.bystanders = d.u.bystanders
              /\ wa1.d.u.launches = d.u.launches /\ wa1.d.u.acked = d.u.acked
          BY ONLY <1>4, <3>0, <3>eqwa1, <3>0a, <3>0b, SetUProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3>1b. WorldShape(wa) /\ wa.out = << >> /\ wa.d.active = w0.d.active
             /\ wa.d.ended = w0.d.ended /\ wa.d.trial = w0.d.trial
             /\ wa.d.u.relaunchDue = d.u.relaunchDue \ {idx} /\ wa.d.u.nodes = ns
             /\ wa.d.u.form = d.u.form /\ wa.d.u.phase = d.u.phase /\ wa.d.u.back = d.u.back
             /\ wa.d.u.te = d.u.te /\ wa.d.u.retire = d.u.retire /\ wa.d.u.targets = d.u.targets
             /\ wa.d.u.bystanders = d.u.bystanders /\ wa.d.u.launches = d.u.launches
             /\ wa.d.u.acked = d.u.acked
        <4>1. WorldShape(wa) /\ wa.out = << >> /\ wa.d.active = w0.d.active
              /\ wa.d.ended = w0.d.ended /\ wa.d.trial = w0.d.trial
              /\ wa.d.u.relaunchDue = d.u.relaunchDue \ {idx} /\ wa.d.u.nodes = ns
              /\ wa.d.u.form = d.u.form /\ wa.d.u.phase = d.u.phase /\ wa.d.u.back = d.u.back
              /\ wa.d.u.te = d.u.te /\ wa.d.u.retire = d.u.retire
          BY ONLY <3>1a, <3>eqwa, <3>0a, SetUProp
        <4>2. wa.d.u.targets = d.u.targets /\ wa.d.u.bystanders = d.u.bystanders
              /\ wa.d.u.launches = d.u.launches /\ wa.d.u.acked = d.u.acked
          BY ONLY <3>1a, <3>eqwa, <3>0a, <3>0b, SetUProp
        <4> QED
          BY ONLY <4>1, <4>2
      <3>1. w1 = Progress(wb)
        <4>1. idx = FirstIndex(w0.d.u.nodes, LAMBDA n : n.launch = l)
          BY ONLY <1>4, <1>eqidx DEF MatchL
        <4>2. w0.d.u.form = "epoch" /\ w0.d.u.phase = "switching" /\ w0.d.u.back = TRUE
          BY ONLY <1>1, <1>4 DEF EpochActiveInv
        <4> QED
          BY ONLY <1>4, <1>eqw1, <2>2, <3>1a, <3>eqwa1, <3>eqwa, <3>eqwb, <4>1, <4>2 DEF Relaunched, U, ns
      <3>2. idx \in DOMAIN p.nodes /\ p.nodes[idx].launch = l
        <4>1. DOMAIN d.u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ idx \in DOMAIN p.nodes
          <5>1. IsSeq(d.u.nodes) /\ Len(d.u.nodes) = Len(p.nodes) /\ IsSeq(p.nodes)
            BY ONLY <1>0, <1>4 DEF EpochActiveInv, PlanOk
          <5> QED
            BY ONLY <1>6, <2>2, <5>1, IsSeqLen
        <4>2. d.u.nodes[idx].launch = p.nodes[idx].launch
              \/ (p.nodes[idx].launch \in DOMAIN Relaunch /\ d.u.nodes[idx].launch = Relaunch[p.nodes[idx].launch])
          BY ONLY <1>4, <4>1 DEF EpochActiveInv
        <4>3. p.nodes[idx].launch \in DOMAIN Relaunch => Info[Relaunch[p.nodes[idx].launch]].kind = "relaunch"
          BY Assumptions DEF Sizes
        <4> QED
          BY ONLY <1>2, <1>6, <2>2, <4>1, <4>2, <4>3
      <3>3. IsSeq(ns) /\ Len(ns) = Len(p.nodes)
            /\ \A k \in DOMAIN p.nodes :
                  /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN ns[k]
                  /\ ns[k].host = p.nodes[k].host
                  /\ ns[k].epoch = p.nodes[k].epoch
                  /\ ns[k].scopes = p.nodes[k].scopes
                  /\ (ns[k].launch = p.nodes[k].launch
                      \/ (p.nodes[k].launch \in DOMAIN Relaunch /\ ns[k].launch = Relaunch[p.nodes[k].launch]))
        <4>1. DOMAIN d.u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ Len(p.nodes) \in Nat
          <5>1. IsSeq(d.u.nodes) /\ Len(d.u.nodes) = Len(p.nodes) /\ IsSeq(p.nodes)
            BY ONLY <1>0, <1>4 DEF EpochActiveInv, PlanOk
          <5> QED
            BY ONLY <5>1, IsSeqLen
        <4>2. ns \in Seq({ns[k] : k \in 1..Len(p.nodes)}) /\ IsSeq(ns) /\ Len(ns) = Len(p.nodes)
          <5> DEFINE T == {ns[k] : k \in 1..Len(p.nodes)}
          <5>1. ns \in [1..Len(p.nodes) -> T]
            BY ONLY <4>1 DEF T, ns
          <5>2. ns \in Seq(T) /\ Len(ns) = Len(p.nodes)
            BY ONLY <4>1, <5>1, SeqDef, LenProperties
          <5> QED
            BY ONLY <5>2 DEF IsSeq
        <4>3. \A k \in DOMAIN p.nodes :
                /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d.u.nodes[k]
                /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN ns[k]
                /\ ns[k].host = d.u.nodes[k].host
                /\ ns[k].epoch = d.u.nodes[k].epoch
                /\ ns[k].scopes = d.u.nodes[k].scopes
                /\ ns[k].launch = IF k = idx THEN rl ELSE d.u.nodes[k].launch
          BY ONLY <1>4, <4>1 DEF EpochActiveInv, ns
        <4>4. \A k \in DOMAIN p.nodes :
                /\ d.u.nodes[k].host = p.nodes[k].host
                /\ d.u.nodes[k].epoch = p.nodes[k].epoch
                /\ d.u.nodes[k].scopes = p.nodes[k].scopes
                /\ (d.u.nodes[k].launch = p.nodes[k].launch
                    \/ (p.nodes[k].launch \in DOMAIN Relaunch /\ d.u.nodes[k].launch = Relaunch[p.nodes[k].launch]))
          BY ONLY <1>4 DEF EpochActiveInv
        <4> QED
          BY ONLY <1>1, <3>2, <4>2, <4>3, <4>4
      <3>4. EpochActiveInv(p, wa, env0) /\ wa.out = << >> /\ wa.d.u.phase = "switching" /\ wa.d.u.back = TRUE
        <4>1. wa.d.u.relaunchDue \subseteq DOMAIN p.nodes
          BY ONLY <1>4, <3>1b DEF EpochActiveInv
        <4>2. /\ w0.d.active = TRUE /\ w0.d.ended = << >> /\ w0.d.trial \in BOOLEAN
              /\ d.u.form = "epoch" /\ d.u.te = p.te /\ d.u.retire = {}
              /\ d.u.bystanders = p.bystanders /\ d.u.launches = p.launches
              /\ EpochEnv(p, env0) /\ "switching" \in Phases /\ ~Ended("switching")
          BY ONLY <1>1, <1>4 DEF EpochActiveInv, Phases, Ended
        <4> QED
          BY ONLY <1>1, <1>4, <3>1b, <3>3, <4>1, <4>2 DEF EpochActiveInv
      <3>5. EpochActiveInv(p, wb, eb) /\ ~Ended(wb.d.u.phase)
        <4> DEFINE ep == wa.d.u.nodes[idx].epoch
                   first == ~\E k \in wa.d.u.acked : wa.d.u.nodes[k].epoch = ep
                   ws == IF first THEN Serve(wa, ep) ELSE wa
                   es == Deliver(env0, ws.out)
        <4> HIDE DEF ep, first, ws, es
        <4>eqws. ws = (IF first THEN Serve(wa, ep) ELSE wa) BY ONLY DEF ws
        <4>eqes. es = Deliver(env0, ws.out) BY ONLY DEF es
        <4>1. wb = SetU(ws, "acked", wa.d.u.acked \cup {idx})
          BY ONLY <3>4, <3>eqwb, <4>eqws DEF PreviousServes, U, EpochActiveInv, ep, first
        <4>2. WorldShape(ws) /\ ws.d = wa.d /\ EpochEnv(p, es) /\ es.eng = env0.eng /\ es.cmds = env0.cmds
          <5>1. CASE first
            <6> DEFINE m == [k |-> "serve", epoch |-> ep]
            <6> HIDE DEF m
            <6>eqm. m = [k |-> "serve", epoch |-> ep] BY ONLY DEF m
            <6>0. EpochEnv(p, env0) /\ EnvInv(env0) /\ ep \in DOMAIN Seed /\ IsSeq(wa.out) /\ WorldShape(wa)
              <7>1. EpochActiveInv(p, wa, Deliver(env0, wa.out))
                BY ONLY <3>4, DeliverEmpty
              <7>2. ep = p.nodes[idx].epoch /\ p.nodes[idx].launch \in Launches /\ p.nodes[idx].epoch = Info[p.nodes[idx].launch].epoch
                BY ONLY <1>0, <3>2, <3>4 DEF EpochActiveInv, PlanOk, ep
              <7>3. \A l0 \in Launches : Info[l0].epoch \in DOMAIN Seed
                BY Assumptions DEF Sizes
              <7> QED
                BY ONLY <1>4, <3>4, <7>1, <7>2, <7>3, IsSeqEmpty DEF EpochActiveInv, EpochEnv
            <6>1a. ws = Send(wa, m) /\ m.epoch \in DOMAIN Seed
              BY ONLY <4>eqws, <5>1, <6>0, <6>eqm DEF Serve
            <6>1. ws = Send(wa, m) /\ IsSeq(wa.out) /\ es = DeliverOne(env0, m) /\ m.epoch \in DOMAIN Seed
              BY ONLY <3>4, <4>eqes, <6>0, <6>1a, DeliverEmpty, SendEnv DEF WorldShape
            <6>2. EnvInv(es) /\ EnvGstEq(env0, es) /\ es.cmds = env0.cmds /\ es.eng = env0.eng
              BY ONLY <6>0, <6>1, <6>eqm, DeliverOneServe
            <6>3. WorldShape(ws) /\ ws.d = wa.d
              BY ONLY <3>4, <6>1, IsSeqAppend DEF Send, WorldShape, EpochActiveInv
            <6> QED
              BY ONLY <6>0, <6>2, <6>3 DEF EpochEnv, EpochNoGenCmds, EnvGstEq
          <5>2. CASE ~first
            <6>1. ws = wa /\ es = env0
              BY ONLY <3>4, <4>eqws, <4>eqes, <5>2, DeliverEmpty
            <6> QED
              BY ONLY <3>4, <6>1 DEF EpochActiveInv
          <5> QED
            BY ONLY <5>1, <5>2
        <4>3. EpochActiveInv(p, ws, es)
          BY ONLY <3>4, <4>2, EpochActiveSameDEng
        <4>4. "acked" \in UpdateFields /\ "phase" \in UpdateFields
          BY ONLY UpdateFieldsMem, Zenon
        <4>5. EpochActiveInv(p, wb, Deliver(env0, wb.out))
          BY ONLY <4>1, <4>3, <4>eqes, <4>4, EpochActiveSetU
        <4>6. wb.d.u.phase = "switching"
          BY ONLY <3>4, <4>1, <4>2, <4>4, SetUProp
        <4> QED
          BY ONLY <3>eqeb, <4>5, <4>6 DEF Ended
      <3> QED
        BY ONLY <1>0, <3>1, <3>5, <3>eqeb, EpochProgressProp
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY ONLY <1>1, <1>3a, <1>4, <1>5, <1>7, <1>t0, EpochSettleToIndInv
=============================================================================
