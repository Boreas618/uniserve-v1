------------------------- MODULE RoutedStartedProof -------------------------
(***************************************************************************)
(* C4 (`RoutedStarted`): requests are routed only to an epoch an engine of *)
(* which started, proved of `Convergence` under no hazard and the          *)
(* constants' assumptions below.                                           *)
(*                                                                         *)
(* An engine that left "absent" never returns to it (`LifeKept`). The      *)
(* daemon routes to an epoch only by a "route" output, and every one names *)
(* an epoch with such an engine (`RouteInvariant.tla`) given what its      *)
(* inputs state; the invariant `RouteEnvInv` keeps those statements true   *)
(* of what is queued to the daemon: a report of serving comes from an      *)
(* engine that left "absent" (a promotion), the end of a relaunch or a     *)
(* restart that started an engine names it, the restarts asked name        *)
(* replicas a recovery can start, and the plan's serving engines are       *)
(* nodes and bystanders, which serve from the start.                       *)
(***************************************************************************)
EXTENDS RouteInvariant, StreamInvariant

(* A recovery starts each replica at a launch of the model.                 *)
ASSUME RestartAssumption == \A r \in DOMAIN Restarts : Restarts[r] \in Launches

(* The plan's updates: their serving engines are nodes or bystanders that   *)
(* execute the epoch they name, their targets' launches and a recovery's    *)
(* restarts execute the target epoch, and a recovery's replicas can start   *)
(* again.                                                                   *)
PlanRouted(p) ==
    /\ \A j \in DOMAIN p.nodes :
          /\ {"launch", "epoch"} \subseteq DOMAIN p.nodes[j]
          /\ p.nodes[j].launch \in Launches /\ Info[p.nodes[j].launch].kind \in {"node", "bystander"}
          /\ Info[p.nodes[j].launch].epoch = p.nodes[j].epoch
    /\ IsSeq(p.launches)
    /\ \A j \in DOMAIN p.launches : p.launches[j].launch \in Launches /\ Info[p.launches[j].launch].epoch = p.te
    /\ p.form = "recovery" =>
          /\ \A r \in DOMAIN Restarts : Info[Restarts[r]].epoch = p.te
          /\ \A j \in DOMAIN p.replicas : p.replicas[j].replica \in DOMAIN Restarts

ASSUME PlanAssumption == \A i \in 1..Len(Plan) : PlanRouted(Plan[i])

AsksRestart(a) ==
    \A x \in Executors : \A i \in 1..Len(a[x]) : a[x][i].k = "restart" => a[x][i].replica \in DOMAIN Restarts

RouteEnvInv ==
    /\ DaemonRouted(d)
    /\ \A l \in Launches : Info[l].kind \in {"node", "bystander"} => eng[l].life # "absent"
    /\ \A i \in 1..Len(reports) : reports[i].r.k = "serving" => Launched(reports[i].launch)
    /\ \A i \in 1..Len(replies) : DoneFact(replies[i])
    /\ AsksRestart(asks)

Inv == TypeInv /\ StreamInv /\ RouteEnvInv

(* What `Launched` and `DoneFact` state of the engines after a step.        *)
LaunchedNext(l) == l \in Launches /\ eng'[l].life # "absent"
DoneFactNext(i) ==
    i.outcome.k = "started" =>
        /\ LaunchedNext(i.outcome.launch)
        /\ i.effect.k = "relaunch" => i.effect.launch \in DOMAIN Relaunch /\ i.outcome.launch = Relaunch[i.effect.launch]
        /\ i.effect.k = "restart" => i.effect.replica \in DOMAIN Restarts /\ i.outcome.launch = Restarts[i.effect.replica]

-----------------------------------------------------------------------------
(* An engine's life leaves "absent" for good.                               *)

LiveKept == \A l \in Launches : eng[l].life # "absent" => eng'[l].life # "absent"

LEMMA ExceptLife ==
  ASSUME StreamInv, NEW x, NEW v, v # "absent", eng' = [eng EXCEPT ![x].life = v]
  PROVE  LiveKept
  BY DEF LiveKept, StreamInv, StreamTypeOK, EFields

LEMMA ExceptRevoke ==
  ASSUME StreamInv, NEW x, eng' = [eng EXCEPT ![x].life = IF eng[x].life \in Living THEN "revoked" ELSE eng[x].life]
  PROVE  LiveKept
  BY DEF LiveKept, StreamInv, StreamTypeOK, EFields

LEMMA ExceptOther ==
  ASSUME StreamInv, NEW x \in Launches, NEW e2, e2.life = eng[x].life, eng' = [eng EXCEPT ![x] = e2]
  PROVE  LiveKept
  BY DEF LiveKept, StreamInv, StreamTypeOK

LEMMA LifeKept ==
  ASSUME TypeInv, StreamInv, [Next]_vars
  PROVE  LiveKept
  <1>0. UNCHANGED eng => LiveKept
    BY DEF LiveKept
  <1>1. CASE UNCHANGED vars
    BY <1>1, <1>0 DEF vars, engineVars
  <1>2. CASE Apply \/ (\E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind))
             \/ (\E s \in Steers : Steer(s))
             \/ Wake \/ TakeEnd \/ RetainWeights \/ RetireKept
    BY <1>2, <1>0 DEF Apply, Decide, Steer, Wake, TakeEnd, RetainWeights, RetireKept, OutsideDaemon
  <1>3. CASE \E x \in Executors : Perform(x)
    <2> SUFFICES ASSUME NEW x \in Executors, Perform(x) PROVE LiveKept
      BY <1>3
    <2> DEFINE m == Head(asks[x])
               env == [eng |-> eng, pages |-> pages, req |-> req, exits |-> exits, route |-> route]
    <2>1. asks[x] # << >> /\ KindsIn(asks[x], EffectKinds)
      BY DEF Perform, TypeInv, AsksOK
    <2>2. m.k \in EffectKinds
      BY <2>1, KindsInTail
    <2>3. PICK e \in EndsOf(m, env) : eng' = e.env.eng
      BY DEF Perform
    <2>4. eng' \in {eng, [eng EXCEPT ![m.launch].life = "starting"], [eng EXCEPT ![m.launch].life = "stopped"],
                     [eng EXCEPT ![m.launch].life = "fenced"],
                     [eng EXCEPT ![Relaunch[m.launch]].life = "serving"],
                     [eng EXCEPT ![Restarts[m.replica]].life = "serving"],
                     [eng EXCEPT ![m.launch].life = IF eng[m.launch].life \in Living THEN "revoked"
                                                    ELSE eng[m.launch].life]}
      BY <2>2, <2>3, EndsOfEng
    <2> QED
      BY <2>4, <1>0, ExceptLife, ExceptRevoke
  <1>4. CASE \E l \in Launches :
               \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
               \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2> SUFFICES ASSUME NEW l \in Launches,
                        \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
                        \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
                 PROVE  LiveKept
      BY <1>4
    <2>0. DOMAIN eng[l] = EFields /\ DOMAIN eng = Launches
      BY DEF StreamInv, StreamTypeOK
    <2>1. CASE Receive(l)
      <3> DEFINE e == eng[l]
                 mm == Head(cmds[l])
      <3>1. \/ UNCHANGED eng
            \/ eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "preparing", !.next = mm.g,
                                                    !.numbered = mm.g, !.update = mm.n]]
            \/ eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "preparing", !.gen = e.next, !.next = mm.g,
                                                    !.numbered = mm.g, !.update = mm.n]]
            \/ eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "switching", !.whole = FALSE]]
            \/ eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "trial"]]
            \/ eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "steady", !.gen = e.next, !.next = 0]]
            \/ eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "steady", !.next = 0]]
            \/ eng' = [eng EXCEPT ![l].life = "serving"]
            \/ eng' = [eng EXCEPT ![l] = [e EXCEPT !.life = "draining", !.shrink = mm.shrink, !.lend = mm.lend]]
        BY <2>1 DEF Receive
      <3>2. CASE eng' = [eng EXCEPT ![l] = [e EXCEPT !.life = "draining", !.shrink = mm.shrink, !.lend = mm.lend]]
        BY <3>2, <2>0 DEF LiveKept, StreamInv, StreamTypeOK, EFields
      <3>3. CASE eng' = [eng EXCEPT ![l].life = "serving"]
        BY <3>3, ExceptLife
      <3>4. CASE UNCHANGED eng
        BY <3>4, <1>0
      <3>5. CASE eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "preparing", !.next = mm.g,
                                                       !.numbered = mm.g, !.update = mm.n]]
        BY <3>5, <2>0, ExceptOther DEF EFields
      <3>5a. CASE eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "preparing", !.gen = e.next, !.next = mm.g,
                                                        !.numbered = mm.g, !.update = mm.n]]
        BY <3>5a, <2>0, ExceptOther DEF EFields
      <3>6. CASE eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "switching", !.whole = FALSE]]
        BY <3>6, <2>0, ExceptOther DEF EFields
      <3>7. CASE eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "trial"]]
        BY <3>7, <2>0, ExceptOther DEF EFields
      <3>8. CASE eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "steady", !.gen = e.next, !.next = 0]]
        BY <3>8, <2>0, ExceptOther DEF EFields
      <3>9. CASE eng' = [eng EXCEPT ![l] = [e EXCEPT !.gst = "steady", !.next = 0]]
        BY <3>9, <2>0, ExceptOther DEF EFields
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5, <3>5a, <3>6, <3>7, <3>8, <3>9
    <2>2. CASE PrepareEnds(l)
      <3>1. \/ eng' = [eng EXCEPT ![l] = [eng[l] EXCEPT !.gst = "prepared"]]
            \/ eng' = [eng EXCEPT ![l] = [eng[l] EXCEPT !.gst = "steady", !.next = 0]]
        BY <2>2 DEF PrepareEnds
      <3> QED
        BY <3>1, <2>0, ExceptOther DEF EFields
    <2>3. CASE Lose(l)
      <3>1. eng' = [eng EXCEPT ![l].life = "exited"]
        BY <2>3 DEF Lose, EndRequests
      <3> QED
        BY <3>1, ExceptLife
    <2>4. CASE Greet(l)
      <3>1. eng' = [eng EXCEPT ![l] = [eng[l] EXCEPT !.helloed = TRUE]]
        BY <2>4 DEF Greet
      <3> QED
        BY <3>1, <2>0, ExceptOther DEF EFields
    <2>5. CASE Park(l) \/ Drained(l)
      <3>1. eng' = [eng EXCEPT ![l].life = "parked"]
        BY <2>5 DEF Park, Drained
      <3> QED
        BY <3>1, ExceptLife
    <2>6. CASE Fault(l) \/ Undeliver(l) \/ GiveBack(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
      BY <2>6, <1>0 DEF Fault, Undeliver, GiveBack, HandBack, Run, Install, engineVars
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6
  <1>5. CASE \E w \in Worlds : \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                               \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    <2> SUFFICES ASSUME NEW w \in Worlds,
                        \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                        \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
                 PROVE  LiveKept
      BY <1>5
    <2>0. w \in Launches /\ DOMAIN eng[w] = EFields
      BY DEF StreamInv, StreamTypeOK, Worlds
    <2>1. \/ UNCHANGED eng
          \/ eng' = [eng EXCEPT ![w] = [eng[w] EXCEPT !.whole = TRUE]]
          \/ eng' = [eng EXCEPT ![w] = [eng[w] EXCEPT !.gst = "trial"]]
          \/ eng' = [eng EXCEPT ![w] = [eng[w] EXCEPT !.gst = "steady", !.next = 0]]
      BY DEF SwitchWhole, SwitchEnds, GoesBack, SwitchBucket, Batch, engineVars
    <2> QED
      BY <2>0, <2>1, <1>0, ExceptOther DEF EFields
  <1>6. CASE \E q \in Requests : \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q) \/ \E r \in Replicas : Arrive(q, r)
    BY <1>6, <1>0 DEF Decode, Finish, Migrate, LendEnds, Arrive, ArriveAt, engineVars
  <1>7. CASE \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    BY <1>7, <1>0 DEF Follow, RoleSwitch, engineVars
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Next

(* What is stated of launched engines stays true.                           *)
LEMMA LaunchedKept ==
  ASSUME LiveKept
  PROVE  /\ \A l : Launched(l) => Launched(l)'
         /\ \A e : LaunchedEpoch(e) => LaunchedEpoch(e)'
         /\ \A x : DaemonRouted(x) => DaemonRouted(x)'
         /\ \A i : DoneFact(i) => DoneFact(i)'
         /\ \A l : Launched(l) => LaunchedNext(l)
         /\ \A i : DoneFact(i) => DoneFactNext(i)
  <1>1. \A l : Launched(l) => Launched(l)'
    BY DEF LiveKept, Launched
  <1>2. \A e : LaunchedEpoch(e) => LaunchedEpoch(e)'
    BY DEF LiveKept, LaunchedEpoch
  <1>3. \A x : DaemonRouted(x) => DaemonRouted(x)'
    BY <1>1 DEF DaemonRouted, UpdateRouted
  <1>4. \A i : DoneFact(i) => DoneFact(i)'
    BY <1>1 DEF DoneFact
  <1>5. \A l : Launched(l) => LaunchedNext(l)
    BY DEF LiveKept, Launched, LaunchedNext
  <1>6. \A i : DoneFact(i) => DoneFactNext(i)
    BY <1>5 DEF DoneFact, DoneFactNext
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6

-----------------------------------------------------------------------------
(* The ends of effects that started an engine.                              *)

LEMMA EndsOfStarted ==
  ASSUME NEW m, m.k \in EffectKinds, NEW env, "eng" \in DOMAIN env, NEW e \in EndsOf(m, env), e.o.k = "started"
  PROVE  \/ /\ m.k = "relaunch" /\ m.launch \in DOMAIN Relaunch /\ e.o.launch = Relaunch[m.launch]
             /\ e.env.eng = [env.eng EXCEPT ![Relaunch[m.launch]].life = "serving"]
         \/ /\ m.k = "restart" /\ e.o.launch = Restarts[m.replica]
             /\ e.env.eng = [env.eng EXCEPT ![Restarts[m.replica]].life = "serving"]
  <1>0. \A ok, o : \A v \in IfEnd(ok, o, env) : v.o.k = o
    BY DEF IfEnd, End, Outcome
  <1>1. CASE m.k = "relaunch"
    <2>0. Unstarted(m.launch).k = "failed"
      BY DEF Unstarted
    <2>1. CASE m.launch \in DOMAIN Relaunch /\ env.eng[Relaunch[m.launch]].life = "absent"
      <3>1. e \in {End(Started(Relaunch[m.launch]), [env EXCEPT !.eng[Relaunch[m.launch]].life = "serving"])}
                  \cup {End(Unstarted(m.launch), env)}
        BY <1>1, <2>1 DEF EndsOf
      <3> QED
        BY <1>1, <2>0, <2>1, <3>1 DEF End, Started
    <2>2. CASE ~(m.launch \in DOMAIN Relaunch /\ env.eng[Relaunch[m.launch]].life = "absent")
      <3>1. e \in {End(Unstarted(m.launch), env)}
        BY <1>1, <2>2 DEF EndsOf
      <3> QED
        BY <2>0, <3>1 DEF End
    <2> QED
      BY <2>1, <2>2
  <1>2. CASE m.k = "restart"
    <2>1. e \in {End(Started(Restarts[m.replica]), Restarted(env, Restarts[m.replica]))}
                \cup IfEnd([k |-> "restart", replica |-> m.replica] \in Refusals, "failed", env)
      BY <1>2 DEF EndsOf
    <2>2. Restarted(env, Restarts[m.replica]).eng = [env.eng EXCEPT ![Restarts[m.replica]].life = "serving"]
      BY DEF Restarted
    <2> QED
      BY <1>0, <1>2, <2>1, <2>2 DEF End, Started
  <1>2a. CASE m.k = "revoke"
    <2>1. e \in {End(Outcome("done"), Revoke(env, m.launch))}
      BY <1>2a DEF EndsOf
    <2> QED
      BY <2>1 DEF End, Outcome
  <1>3. CASE m.k \notin {"relaunch", "restart", "revoke"}
    <2>1. e.env \in EndEnvs(m, env)
      BY EndsOfEnv
    <2>2. \A o \in {"done", "failed", "unknown", "kept", "declined"} : Outcome(o).k # "started"
      BY DEF Outcome
    <2>3. e.o.k \in {"done", "failed", "unknown", "kept", "declined"}
      <3>1. CASE m.k = "copy"
        <4>1. e \in IfEnd(TRUE, "done", env) \cup IfEnd([k |-> "copy", host |-> m.host] \in Refusals, "failed", env)
          BY <3>1 DEF EndsOf
        <4> QED
          BY <1>0, <4>1
      <3>2. CASE m.k = "publish"
        <4>1. e \in IfEnd(TRUE, "done", env) \cup IfEnd([k |-> "publish", host |-> m.host] \in Refusals, "failed", env)
          BY <3>2 DEF EndsOf
        <4> QED
          BY <1>0, <4>1
      <3>4. CASE m.k = "program"
        <4>1. e \in IfEnd(TRUE, "failed", env) \cup IfEnd(TRUE, "done", env)
                    \cup IfEnd([k |-> "program", launch |-> m.launch] \in Refusals, "failed", env)
                    \cup IfEnd([k |-> "decline", launch |-> m.launch] \in Refusals, "declined", env)
          BY <3>4 DEF EndsOf
        <4> QED
          BY <1>0, <4>1
      <3>5. CASE m.k = "spawn"
        <4>1. e \in {End(Outcome("done"), [env EXCEPT !.eng[m.launch].life = "starting"]),
                     End(Outcome("unknown"), [env EXCEPT !.eng[m.launch].life = "starting"])}
                    \cup IfEnd([k |-> "spawn", launch |-> m.launch] \in Refusals, "failed", env)
                    \cup IfEnd([k |-> "spawn", launch |-> m.launch] \in Losses, "unknown", env)
          BY <3>5 DEF EndsOf
        <4> QED
          BY <1>0, <4>1 DEF End, Outcome
      <3>6. CASE m.k = "stop"
        <4>1. e \in {End(Outcome("done"), Stopped(env, m.launch)), End(Outcome("done"), env)}
                    \cup IfEnd(TRUE, "unknown", env)
                    \cup IfEnd([k |-> "stop", launch |-> m.launch] \in Losses, "unknown", env)
                    \cup (IF [k |-> "stop", launch |-> m.launch] \in Leases
                          THEN {End(Outcome("done"), Fenced(env, m.launch))} ELSE {})
          BY <3>6 DEF EndsOf
        <4> QED
          BY <1>0, <4>1 DEF End, Outcome
      <3>7. CASE m.k = "claim"
        <4>1. e \in {End(Outcome("done"), ClaimEffect(env, m))}
                    \cup IfEnd([k |-> "claim", host |-> m.host, epoch |-> m.epoch] \in Refusals, "failed", env)
          BY <3>7 DEF EndsOf
        <4> QED
          BY <1>0, <4>1 DEF End, Outcome
      <3>8. CASE m.k = "keep"
        <4>1. e \in {End(Outcome("kept"), KeepEffect(env, m))}
                    \cup IfEnd([k |-> "keep", host |-> m.host] \in Refusals, "failed", env)
          BY <3>8 DEF EndsOf
        <4> QED
          BY <1>0, <4>1 DEF End, Outcome
      <3>9. CASE m.k = "hold_sanitizer"
        <4>1. e \in IfEnd(TRUE, "done", env)
                    \cup IfEnd(m.held /\ [k |-> "hold_sanitizer", launch |-> m.launch] \in Refusals, "failed", env)
          BY <3>9 DEF EndsOf
        <4> QED
          BY <1>0, <4>1
      <3> QED
        BY <1>3, <3>1, <3>2, <3>4, <3>5, <3>6, <3>7, <3>8, <3>9 DEF EffectKinds
    <2> QED
      BY <2>3
  <1> QED
    BY <1>1, <1>2, <1>2a, <1>3

-----------------------------------------------------------------------------
(* What the daemon delivers: restarts it asks name replicas a recovery can  *)
(* start, and the epoch it routes to stays or is one an engine of which     *)
(* left "absent".                                                           *)

RoutedEnv(env, s0) ==
    /\ EnvOK(env)
    /\ AsksRestart(env.asks)
    /\ env.served = s0 \/ LaunchedEpoch(env.served)

LEMMA DeliverOneRouted ==
  ASSUME NEW env, NEW s0, RoutedEnv(env, s0), NEW m, OutOK(m)
  PROVE  RoutedEnv(DeliverOne(env, m), s0)
  <1>1. EnvOK(DeliverOne(env, m))
    BY DeliverOneOK DEF RoutedEnv
  <1>2. CASE m.k \in CommandKinds
    <2>1. DeliverOne(env, m) = [env EXCEPT !.cmds[m.to] = Append(@, m)]
      BY <1>2 DEF DeliverOne, CommandKinds, EffectKinds
    <2> QED
      BY <1>1, <2>1 DEF RoutedEnv, EnvOK
  <1>3. CASE m.k \in EffectKinds
    <2>1. DeliverOne(env, m) = [env EXCEPT !.asks[Executor(m)] = Append(@, m)]
      BY <1>3 DEF DeliverOne, CommandKinds, EffectKinds
    <2>2. \A x \in Executors : IsSeq(env.asks[x]) /\ Len(env.asks[x]) \in Nat
      BY IsSeqLen DEF RoutedEnv, EnvOK, AsksOK, KindsIn
    <2>3. m.k = "restart" => m.replica \in DOMAIN Restarts
      BY DEF OutOK
    <2>4. AsksRestart([env.asks EXCEPT ![Executor(m)] = Append(@, m)])
      <3> SUFFICES ASSUME NEW x \in Executors, NEW i \in 1..Len([env.asks EXCEPT ![Executor(m)] = Append(@, m)][x]),
                          [env.asks EXCEPT ![Executor(m)] = Append(@, m)][x][i].k = "restart"
                   PROVE  [env.asks EXCEPT ![Executor(m)] = Append(@, m)][x][i].replica \in DOMAIN Restarts
        BY DEF AsksRestart
      <3>1. CASE x = Executor(m)
        <4>1. /\ Len(Append(env.asks[x], m)) = Len(env.asks[x]) + 1
              /\ \A j \in 1..Len(env.asks[x]) : Append(env.asks[x], m)[j] = env.asks[x][j]
              /\ Append(env.asks[x], m)[Len(env.asks[x]) + 1] = m
          BY <2>2, IsSeqAppend
        <4> QED
          BY <3>1, <4>1, <2>2, <2>3 DEF RoutedEnv, AsksRestart, EnvOK, AsksOK
      <3>2. CASE x # Executor(m)
        <4>1. DOMAIN env.asks = Executors
          BY DEF RoutedEnv, EnvOK, AsksOK
        <4> QED
          BY <3>2, <4>1 DEF RoutedEnv, AsksRestart
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>1, <2>1, <2>4 DEF RoutedEnv, EnvOK
  <1>4. CASE m.k = "route"
    <2>1. m.k \notin CommandKinds \cup EffectKinds
      BY <1>4 DEF CommandKinds, EffectKinds
    <2>2. DeliverOne(env, m) = [env EXCEPT !.served = m.epoch]
      BY <1>4, <2>1 DEF DeliverOne
    <2>3. LaunchedEpoch(m.epoch)
      BY <1>4 DEF OutOK
    <2> QED
      BY <1>1, <2>2, <2>3 DEF RoutedEnv, EnvOK
  <1>5. CASE m.k \notin CommandKinds \cup EffectKinds /\ m.k # "route"
    <2>1. DeliverOne(env, m) = IF m.k = "retained" THEN [env EXCEPT !.retained = @ \cup {m.kept}] ELSE env
      BY <1>5 DEF DeliverOne
    <2> QED
      BY <1>1, <2>1 DEF RoutedEnv, EnvOK
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5

LEMMA DeliverRouted ==
  ASSUME NEW env, NEW s0, RoutedEnv(env, s0), NEW out, IsSeq(out), \A i \in 1..Len(out) : OutOK(out[i])
  PROVE  RoutedEnv(Deliver(env, out), s0)
  <1> DEFINE EnvRouted(x) == RoutedEnv(x, s0)
  <1>1. \A acc : \A i \in 1..Len(out) : EnvRouted(acc) => EnvRouted(DeliverOne(acc, out[i]))
    BY DeliverOneRouted DEF EnvRouted
  <1>2. EnvRouted(Fold(out, env, DeliverOne))
    <2>1. EnvRouted(env)
      BY DEF EnvRouted
    <2> HIDE DEF EnvRouted
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(out), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF Deliver, EnvRouted

(* A step of the daemon on an input its state and queues make true.        *)
LEMMA DaemonStep ==
  ASSUME Inv, NEW input, InputS(input), NEW xs, DaemonActsOn(input, xs)
  PROVE  /\ DaemonRouted(d')
         /\ AsksRestart(asks')
         /\ served' = served \/ LaunchedEpoch(served')
  <1> DEFINE a == Act(d, input)
             env0 == [cmds |-> cmds, asks |-> asks, served |-> served, retained |-> retained]
  <1>1. DaemonS(d)
    BY DEF Inv, TypeInv, RouteEnvInv, DaemonS
  <1>2. DaemonS(a.d) /\ IsSeq(a.out) /\ \A i \in 1..Len(a.out) : OutOK(a.out[i])
    BY <1>1, StepS
  <1>3. RoutedEnv(env0, served)
    BY DEF Inv, TypeInv, RouteEnvInv, RoutedEnv, EnvOK
  <1>4. RoutedEnv(Deliver(env0, a.out), served)
    BY <1>2, <1>3, DeliverRouted
  <1> QED
    BY <1>2, <1>4 DEF DaemonActsOn, DaemonS, RoutedEnv

-----------------------------------------------------------------------------
(* The invariant holds initially and is kept by every step.                 *)

LEMMA RouteInit == Init => RouteEnvInv
  <1> SUFFICES ASSUME Init PROVE RouteEnvInv
    OBVIOUS
  <1>1. DaemonRouted(d)
    BY IsSeqEmpty DEF Init, InitDaemon, DaemonRouted, UpdateRouted, NoUpdate, NoProgram, NoCont
  <1>2. \A l \in Launches : Info[l].kind \in {"node", "bystander"} => eng[l].life # "absent"
    BY DEF Init
  <1> QED
    BY <1>1, <1>2, IsSeqEmpty DEF Init, RouteEnvInv, AsksRestart

LEMMA PlanApplyFact ==
  ASSUME RouteEnvInv, NEW i \in 1..Len(Plan)
  PROVE  ApplyFact(Plan[i])
  <1>1. PlanRouted(Plan[i])
    BY PlanAssumption
  <1> QED
    BY <1>1, RestartAssumption DEF PlanRouted, ApplyFact, Launched, RouteEnvInv

(* The first `a` items of a sequence of items of kinds `K`.                  *)
LEMMA PrefixKinds ==
  ASSUME NEW s, NEW K, KindsIn(s, K), NEW a \in 0..Len(s)
  PROVE  /\ KindsIn(SubSeq(s, 1, a), K) /\ IsSeq(SubSeq(s, 1, a)) /\ Len(SubSeq(s, 1, a)) = a
         /\ \A i \in 1..a : SubSeq(s, 1, a)[i] = s[i]
  <1>1. IsSeq(s) /\ Len(s) \in Nat
    BY IsSeqLen DEF KindsIn
  <1>2. 1 \in 1..(Len(s) + 1) /\ a \in 0..Len(s)
    BY <1>1
  <1>3. /\ IsSeq(SubSeq(s, 1, a))
        /\ Len(SubSeq(s, 1, a)) = IF 1 <= a THEN a - 1 + 1 ELSE 0
        /\ \A i \in 1..Len(SubSeq(s, 1, a)) : SubSeq(s, 1, a)[i] = s[1 + i - 1]
    BY <1>1, <1>2, IsSeqSubSeq
  <1>4. Len(SubSeq(s, 1, a)) = a
    BY <1>2, <1>3
  <1>5. KindsIn(SubSeq(s, 1, a), K)
    BY <1>2, KindsInSubSeq
  <1> QED
    BY <1>3, <1>4, <1>5

LEMMA WakeInput ==
  ASSUME RouteEnvInv, TypeInv, NEW a \in 0..Len(hellos), NEW b \in 0..Len(reports), NEW c \in 0..Len(exits)
  PROVE  InputS([k |-> "advance", events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)])
  <1> DEFINE hp == SubSeq(hellos, 1, a)
             rp == SubSeq(reports, 1, b)
             xp == SubSeq(exits, 1, c)
             es == hp \o rp \o xp
             input == [k |-> "advance", events |-> es]
  <1>1. /\ KindsIn(hellos, {"hello"}) /\ KindsIn(reports, {"report"}) /\ KindsIn(exits, {"exit"})
    BY DEF TypeInv
  <1>2. /\ KindsIn(hp, {"hello"}) /\ IsSeq(hp) /\ Len(hp) = a /\ \A i \in 1..a : hp[i] = hellos[i]
        /\ KindsIn(rp, {"report"}) /\ IsSeq(rp) /\ Len(rp) = b /\ \A i \in 1..b : rp[i] = reports[i]
        /\ KindsIn(xp, {"exit"}) /\ IsSeq(xp) /\ Len(xp) = c /\ \A i \in 1..c : xp[i] = exits[i]
    BY <1>1, PrefixKinds
  <1>3. InputOK(input)
    <2>1. /\ KindsIn(hp, EventKinds) /\ KindsIn(rp, EventKinds) /\ KindsIn(xp, EventKinds)
      BY <1>2, KindsInMono DEF EventKinds
    <2>2. KindsIn(es, EventKinds)
      BY <2>1, KindsInConcat
    <2> QED
      BY <2>2 DEF InputOK, InputKinds, EventsOK, KindsIn
  <1>4. \A j \in 1..Len(es) : EventFact(es[j])
    <2>1. /\ IsSeq(hp \o rp) /\ Len(hp \o rp) = a + b
          /\ \A i \in 1..(a + b) : (hp \o rp)[i] = IF i <= a THEN hp[i] ELSE rp[i - a]
      BY <1>2, IsSeqConcat
    <2>2. /\ Len(es) = a + b + c
          /\ \A i \in 1..(a + b + c) : es[i] = IF i <= a + b THEN (hp \o rp)[i] ELSE xp[i - (a + b)]
      BY <1>2, <2>1, IsSeqConcat
    \* The prefixes' bounds lie within the queues' lengths, which are natural numbers.
    <2>0. Len(hellos) \in Nat /\ Len(reports) \in Nat /\ Len(exits) \in Nat
      BY <1>1, IsSeqLen DEF KindsIn
    <2>3. \A i \in 1..a : hellos[i].k = "hello"
      BY <1>1, <2>0 DEF KindsIn
    <2>4. \A i \in 1..c : exits[i].k = "exit"
      BY <1>1, <2>0 DEF KindsIn
    <2>5. /\ \A i \in 1..b : reports[i].r.k = "serving" => Launched(reports[i].launch)
      BY <2>0 DEF RouteEnvInv
    <2> SUFFICES ASSUME NEW j \in 1..Len(es) PROVE EventFact(es[j])
      OBVIOUS
    <2>6. CASE j <= a
      BY <1>2, <2>1, <2>2, <2>3, <2>6 DEF EventFact
    <2>7. CASE a < j /\ j <= a + b
      BY <1>2, <2>1, <2>2, <2>5, <2>7 DEF EventFact
    <2>8. CASE a + b < j
      BY <1>2, <2>1, <2>2, <2>4, <2>8 DEF EventFact
    <2> QED
      BY <2>6, <2>7, <2>8
  <1> QED
    BY <1>3, <1>4 DEF InputS

LEMMA TakeEndInput ==
  ASSUME RouteEnvInv, TypeInv, replies # << >>
  PROVE  /\ InputS(Head(replies))
         /\ Len(replies) \in Nat \ {0} /\ Len(Tail(replies)) = Len(replies) - 1
         /\ \A i \in 1..(Len(replies) - 1) : Tail(replies)[i] = replies[i + 1]
  <1>2. KindsIn(replies, {"done"}) /\ RepliesOK(replies)
    BY DEF TypeInv, RepliesOK
  <1>3. /\ Len(replies) \in Nat \ {0} /\ Head(replies) = replies[1]
        /\ Len(Tail(replies)) = Len(replies) - 1
        /\ \A i \in 1..(Len(replies) - 1) : Tail(replies)[i] = replies[i + 1]
    BY <1>2, IsSeqTail DEF KindsIn
  <1>4. Head(replies).k = "done" /\ Head(replies).effect.k \in DoneKinds
    BY <1>2, <1>3 DEF RepliesOK, KindsIn
  <1>5. DoneFact(Head(replies))
    BY <1>3 DEF RouteEnvInv
  <1> QED
    BY <1>3, <1>4, <1>5 DEF InputS, InputOK, InputKinds

LEMMA RouteNext ==
  ASSUME Inv, [Next]_vars, LiveKept, TypeInv', StreamInv'
  PROVE  RouteEnvInv'
  <1>0. /\ DaemonRouted(d)
        /\ \A l \in Launches : Info[l].kind \in {"node", "bystander"} => eng[l].life # "absent"
        /\ \A i \in 1..Len(reports) : reports[i].r.k = "serving" => Launched(reports[i].launch)
        /\ \A i \in 1..Len(replies) : DoneFact(replies[i])
        /\ AsksRestart(asks)
        /\ TypeInv /\ StreamInv
    BY DEF Inv, RouteEnvInv
  <1>a. /\ \A l : Launched(l) => Launched(l)'
        /\ \A x : DaemonRouted(x) => DaemonRouted(x)'
        /\ \A i : DoneFact(i) => DoneFact(i)'
        /\ \A l : Launched(l) => LaunchedNext(l)
        /\ \A i : DoneFact(i) => DoneFactNext(i)
    BY LaunchedKept
  <1>b. \A l \in Launches : Info[l].kind \in {"node", "bystander"} => eng'[l].life # "absent"
    BY <1>0 DEF LiveKept
  (* Reports and replies queued so far stay true; new ones are shown below.  *)
  <1>c. reports' = reports /\ replies' = replies =>
          /\ \A i \in 1..Len(reports') : reports'[i].r.k = "serving" => LaunchedNext(reports'[i].launch)
          /\ \A i \in 1..Len(replies') : DoneFactNext(replies'[i])
    BY <1>0, <1>a
  <1>1. CASE UNCHANGED vars
    <2>1. reports' = reports /\ replies' = replies /\ d' = d /\ asks' = asks
      BY <1>1 DEF vars, daemonVars, engineVars, effectVars
    <2> QED
      BY <2>1, <1>0, <1>a, <1>b, <1>c DEF RouteEnvInv
  <1>2. CASE \E input, xs : InputS(input) /\ DaemonActsOn(input, xs) /\ UNCHANGED <<replies, reports>>
    <2>1. PICK input, xs : InputS(input) /\ DaemonActsOn(input, xs) /\ UNCHANGED <<replies, reports>>
      BY <1>2
    <2>2. DaemonRouted(d') /\ AsksRestart(asks')
      BY <2>1, DaemonStep
    <2>3. reports' = reports /\ replies' = replies
      BY <2>1
    \* What the queued reports and ends state, in the next state's engines: stated through
    \* `LaunchedNext` and `DoneFactNext`, since priming `Launched(reports'[i].launch)` whole would
    \* prime the already primed queue again, which tlapm's level check rejects.
    <2>4. \A i \in 1..Len(reports') : reports'[i].r.k = "serving" => LaunchedNext(reports'[i].launch)
      BY <2>3, <1>c
    <2>5. \A i \in 1..Len(replies') : DoneFactNext(replies'[i])
      BY <2>3, <1>c
    \* `DaemonStep` states `DaemonRouted` of the next daemon over this state's engines; `<1>a`
    \* carries it to the next state's engines, which `RouteEnvInv'` reads.
    <2>6. (\A i \in 1..Len(reports) : reports[i].r.k = "serving" => Launched(reports[i].launch))'
      BY <2>4 DEF Launched, LaunchedNext
    <2>7. (\A i \in 1..Len(replies) : DoneFact(replies[i]))'
      BY <2>5 DEF DoneFact, DoneFactNext, Launched, LaunchedNext
    <2>8. (\A l \in Launches : Info[l].kind \in {"node", "bystander"} => eng[l].life # "absent")'
      BY <1>b
    <2> HIDE DEF DaemonRouted, AsksRestart, Launched, DoneFact
    <2> QED
      BY <2>2, <2>6, <2>7, <2>8, <1>a DEF RouteEnvInv
  <1>3. CASE Apply
    <2>1. next \in 1..Len(Plan) /\ DaemonActs(Plan[next], exits) /\ UNCHANGED <<replies, reports>>
      BY <1>3, <1>0 DEF Apply, TypeInv
    <2>2. InputS(Plan[next])
      <3>1. Plan[next].k = "apply" /\ ApplyOK(Plan[next])
        BY <2>1, Assumptions DEF ConstantsOK
      <3>2. ApplyFact(Plan[next])
        BY <2>1, <1>0, PlanApplyFact DEF RouteEnvInv
      <3> QED
        BY <3>1, <3>2 DEF InputS, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>2 DEF DaemonActs
  <1>4. CASE \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    <2>1. PICK kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
      BY <1>4
    <2>2. InputS([k |-> kind])
      BY InputDecide DEF InputS
    <2> QED
      BY <2>1, <2>2, <1>2 DEF Decide, DaemonActs
  <1>4a. CASE \E s \in Steers : Steer(s)
    <2>1. PICK s \in Steers : Steer(s)
      BY <1>4a
    <2>2. InputS(s)
      BY Assumptions DEF ConstantsOK, InputS, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>2 DEF Steer, DaemonActs
  <1>5. CASE Wake
    <2>1. PICK a \in 0..Len(hellos), b \in 0..Len(reports), c \in 0..Len(exits) :
            /\ a + b + c \in 1..MaxEvents
            /\ DaemonActs([k |-> "advance",
                           events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)],
                          SubSeq(exits, c + 1, Len(exits)))
            /\ hellos' = SubSeq(hellos, a + 1, Len(hellos))
            /\ reports' = SubSeq(reports, b + 1, Len(reports))
            /\ UNCHANGED <<next, replies, issued>> /\ OutsideDaemon
      BY <1>5 DEF Wake
    <2>2. Len(reports) \in Nat /\ IsSeq(reports)
      BY <1>0, IsSeqLen DEF TypeInv, KindsIn
    <2>5. InputS([k |-> "advance", events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)])
      BY <2>1, <1>0, WakeInput DEF Inv
    <2>6. DaemonRouted(d') /\ AsksRestart(asks')
      BY <2>1, <2>5, DaemonStep DEF DaemonActs
    <2>7. \A i \in 1..Len(reports') : reports'[i].r.k = "serving" => LaunchedNext(reports'[i].launch)
      <3>1. /\ Len(SubSeq(reports, b + 1, Len(reports))) = Len(reports) - b
            /\ \A i \in 1..(Len(reports) - b) : SubSeq(reports, b + 1, Len(reports))[i] = reports[b + i]
        BY <2>2, IsSeqSubSeq
      <3>2. SUFFICES ASSUME NEW i \in 1..Len(reports'), reports'[i].r.k = "serving"
                     PROVE  LaunchedNext(reports'[i].launch)
        OBVIOUS
      <3>3. reports'[i] = reports[b + i] /\ b + i \in 1..Len(reports)
        BY <2>1, <2>2, <3>1
      <3>4. Launched(reports[b + i].launch)
        BY <3>2, <3>3, <1>0
      <3> QED
        BY <3>3, <3>4, <1>a
    <2> QED
      BY <2>1, <2>6, <2>7, <1>0, <1>a, <1>b DEF RouteEnvInv, Launched, LaunchedNext, DoneFact, DoneFactNext
  <1>6. CASE TakeEnd
    <2>1. replies # << >> /\ DaemonActs(Head(replies), exits) /\ replies' = Tail(replies)
          /\ UNCHANGED reports
      BY <1>6 DEF TakeEnd
    <2>4. /\ InputS(Head(replies))
          /\ Len(replies) \in Nat \ {0} /\ Len(Tail(replies)) = Len(replies) - 1
          /\ \A i \in 1..(Len(replies) - 1) : Tail(replies)[i] = replies[i + 1]
      BY <2>1, <1>0, TakeEndInput DEF Inv
    <2>5. DaemonRouted(d') /\ AsksRestart(asks')
      BY <2>1, <2>4, DaemonStep DEF DaemonActs
    <2>6. \A i \in 1..Len(replies') : DoneFactNext(replies'[i])
      BY <2>1, <2>4, <1>0, <1>a
    <2> QED
      BY <2>1, <2>5, <2>6, <1>0, <1>a, <1>b DEF RouteEnvInv, Launched, LaunchedNext, DoneFact, DoneFactNext
  <1>7. CASE RetainWeights
    <2>1. PICK reaped : DaemonActs([k |-> "retain", engines |-> Retention.engines, reaped |-> reaped,
                                    epochs |-> Retention.epochs, hosts |-> Retention.hosts], exits)
                        /\ UNCHANGED <<replies, reports>>
      BY <1>7 DEF RetainWeights
    <2>2. InputS([k |-> "retain", engines |-> Retention.engines, reaped |-> reaped,
                  epochs |-> Retention.epochs, hosts |-> Retention.hosts])
      BY Assumptions DEF ConstantsOK, InputS, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>2 DEF DaemonActs
  <1>8. CASE RetireKept
    <2> DEFINE hs == {ServingNodes[i].host : i \in DOMAIN ServingNodes}
                     \cup {Info[l].host : l \in {x \in Launches : Info[x].epoch \in d.retire}}
               input == [k |-> "retire", nodes |-> ServingNodes, hosts |-> Sorted(hs)]
    <2>1. DaemonActs(input, exits) /\ UNCHANGED <<replies, reports>>
      BY <1>8 DEF RetireKept
    <2>2. InputS(input)
      BY DEF InputS, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>2 DEF DaemonActs
  <1>9. CASE \E x \in Executors : Perform(x)
    <2> SUFFICES ASSUME NEW x \in Executors, Perform(x) PROVE RouteEnvInv'
      BY <1>9
    <2> DEFINE m == Head(asks[x])
               env == [eng |-> eng, pages |-> pages, req |-> req, exits |-> exits, route |-> route]
    <2>1. asks[x] # << >> /\ KindsIn(asks[x], EffectKinds) /\ IsSeq(asks[x])
      BY <1>0 DEF Perform, TypeInv, AsksOK, KindsIn
    <2>2. m.k \in EffectKinds /\ m = asks[x][1]
          /\ Len(asks[x]) \in Nat \ {0} /\ Len(Tail(asks[x])) = Len(asks[x]) - 1
          /\ \A i \in 1..(Len(asks[x]) - 1) : Tail(asks[x])[i] = asks[x][i + 1]
      BY <2>1, KindsInTail, IsSeqTail
    <2>3. PICK e \in EndsOf(m, env) :
            /\ asks' = [asks EXCEPT ![x] = Tail(@)]
            /\ replies' = Append(replies, [k |-> "done", ticket |-> m.ticket, effect |-> EffectOf(m), outcome |-> e.o])
            /\ eng' = e.env.eng
            /\ UNCHANGED <<d, reports>>
      BY DEF Perform, daemonVars
    \* The performed effect leaves its executor's queue; every other queue stays.
    <2>4. AsksRestart(asks')
      <3>1. DOMAIN asks = Executors
        BY <1>0 DEF TypeInv, AsksOK
      <3>2. AsksRestart(asks)
        BY <1>0
      <3> SUFFICES ASSUME NEW y \in Executors, NEW i \in 1..Len(asks'[y]), asks'[y][i].k = "restart"
                   PROVE  asks'[y][i].replica \in DOMAIN Restarts
        BY DEF AsksRestart
      <3>3. CASE y = x
        <4>1. asks'[y] = Tail(asks[x])
          BY <2>3, <3>1, <3>3
        <4>2. i + 1 \in 1..Len(asks[x]) /\ asks'[y][i] = asks[x][i + 1]
          BY <2>2, <4>1
        <4> QED
          BY <3>2, <4>2 DEF AsksRestart
      <3>4. CASE y # x
        <4>1. asks'[y] = asks[y]
          BY <2>3, <3>1, <3>4
        <4> QED
          BY <3>2, <4>1 DEF AsksRestart
      <3> QED
        BY <3>3, <3>4
    <2>5. DoneFactNext([k |-> "done", ticket |-> m.ticket, effect |-> EffectOf(m), outcome |-> e.o])
      <3> SUFFICES ASSUME e.o.k = "started"
                   PROVE  DoneFactNext([k |-> "done", ticket |-> m.ticket, effect |-> EffectOf(m), outcome |-> e.o])
        BY DEF DoneFactNext
      <3>0. DOMAIN eng = Launches /\ \A l \in Launches : DOMAIN eng[l] = EFields
        BY <1>0 DEF StreamInv, StreamTypeOK
      <3>1. CASE m.k = "relaunch" /\ m.launch \in DOMAIN Relaunch /\ e.o.launch = Relaunch[m.launch]
                 /\ e.env.eng = [env.eng EXCEPT ![Relaunch[m.launch]].life = "serving"]
        <4>1. Relaunch[m.launch] \in Launches
          BY <3>1, RelaunchAssumption
        <4>2. eng'[Relaunch[m.launch]].life = "serving"
          BY <2>3, <3>0, <3>1, <4>1 DEF EFields
        <4>3. EffectOf(m) = [k |-> "relaunch", launch |-> m.launch]
          BY <3>1 DEF EffectOf
        <4> QED
          BY <3>1, <4>1, <4>2, <4>3 DEF DoneFactNext, LaunchedNext
      <3>2. CASE m.k = "restart" /\ e.o.launch = Restarts[m.replica]
                 /\ e.env.eng = [env.eng EXCEPT ![Restarts[m.replica]].life = "serving"]
        <4>0. m.replica \in DOMAIN Restarts
          BY <3>2, <2>1, <2>2, <1>0 DEF AsksRestart
        <4>1. Restarts[m.replica] \in Launches
          BY <4>0, RestartAssumption
        <4>2. eng'[Restarts[m.replica]].life = "serving"
          BY <2>3, <3>0, <3>2, <4>1 DEF EFields
        <4>3. EffectOf(m) = [k |-> "restart", replica |-> m.replica]
          BY <3>2 DEF EffectOf
        <4> QED
          BY <3>2, <4>0, <4>1, <4>2, <4>3 DEF DoneFactNext, LaunchedNext
      <3> QED
        BY <2>2, EndsOfStarted, <3>1, <3>2
    <2>6. \A i \in 1..Len(replies') : DoneFactNext(replies'[i])
      <3>1. Len(replies) \in Nat /\ IsSeq(replies)
        BY <1>0, IsSeqLen DEF TypeInv, RepliesOK, KindsIn
      <3>2. /\ Len(replies') = Len(replies) + 1
            /\ \A i \in 1..Len(replies) : replies'[i] = replies[i]
            /\ replies'[Len(replies) + 1] = [k |-> "done", ticket |-> m.ticket, effect |-> EffectOf(m), outcome |-> e.o]
        BY <2>3, <3>1, IsSeqAppend
      <3> QED
        BY <3>1, <3>2, <2>5, <1>0, <1>a
    <2> QED
      BY <2>3, <2>4, <2>6, <1>0, <1>a, <1>b DEF RouteEnvInv, Launched, LaunchedNext, DoneFact, DoneFactNext
  <1>10. CASE \E l \in Launches :
               \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
               \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2> SUFFICES ASSUME NEW l \in Launches,
                        \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
                        \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
                 PROVE  RouteEnvInv'
      BY <1>10
    (* Each of these steps keeps the daemon and the asks, and appends at most *)
    (* one report of `l` and one end.                                         *)
    <2>0. /\ Len(reports) \in Nat /\ IsSeq(reports) /\ Len(replies) \in Nat /\ IsSeq(replies)
      BY <1>0, IsSeqLen DEF TypeInv, KindsIn, RepliesOK
    <2>1. UNCHANGED <<d, asks>>
      BY DEF Receive, PrepareEnds, Fault, Lose, Greet, Park, Undeliver, GiveBack, Drained, HandBack, Run,
             Install, daemonVars, effectVars
    <2>2. \/ UNCHANGED reports
          \/ \E r : /\ reports' = Append(reports, [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> r])
                    /\ r.k = "serving" => eng'[l].life = "serving"
      <3>1. CASE Receive(l)
        <4> DEFINE mm == Head(cmds[l])
                   e == eng[l]
                   rep(y) == [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> y]
        <4>1. DOMAIN eng = Launches /\ DOMAIN eng[l] = EFields
          BY <1>0 DEF StreamInv, StreamTypeOK
        <4>2. CASE Alive(l) /\ mm.k = "promote" /\ e.life \in {"parked", "draining", "serving"}
          <5>1. eng' = [eng EXCEPT ![l].life = "serving"]
                /\ reports' = Append(reports, rep([k |-> "serving", g |-> e.gen]))
            BY <3>1, <4>2 DEF Receive, Report
          <5>2. eng'[l].life = "serving"
            BY <4>1, <5>1 DEF EFields
          <5> QED
            BY <5>1, <5>2
        <4>3. CASE ~(Alive(l) /\ mm.k = "promote" /\ e.life \in {"parked", "draining", "serving"})
          \* Only a promotion of a parked engine reports serving; the switch and the rollbacks
          \* report otherwise, and every other command reports nothing.
          <5>1. \/ UNCHANGED reports
                \/ \E y : reports' = Append(reports, rep(y)) /\ y.k # "serving"
            <6>1. CASE ~Alive(l)
              BY <3>1, <6>1 DEF Receive
            <6>2. CASE Alive(l) /\ mm.k = "switch" /\ e.gst = "prepared" /\ e.next = mm.g
              <7>1. \/ reports' = reports
                    \/ reports' = Append(reports, rep([k |-> "switched", g |-> mm.g, n |-> mm.n]))
                BY <3>1, <6>2 DEF Receive, Report
              <7> QED
                BY <7>1
            <6>3. CASE Alive(l) /\ mm.k = "rollback" /\ e.gst \in {"preparing", "prepared", "switching", "trial"}
              <7>1. reports' = Append(reports, rep([k |-> "rolled_back", n |-> mm.n]))
                BY <3>1, <6>3 DEF Receive, Report
              <7> QED
                BY <7>1
            \* A prepare reports only its refusal.
            <6>2a. CASE Alive(l) /\ mm.k = "prepare"
              <7>1. \/ reports' = reports
                    \/ reports' = Append(reports, rep([k |-> "prepare_failed", n |-> mm.n]))
                BY <3>1, <6>2a DEF Receive, Report
              <7> QED
                BY <7>1
            <6>4. CASE Alive(l) /\ ~(mm.k = "switch" /\ e.gst = "prepared" /\ e.next = mm.g)
                       /\ ~(mm.k = "rollback" /\ e.gst \in {"preparing", "prepared", "switching", "trial"})
                       /\ mm.k # "prepare"
              <7>1. ~(mm.k = "promote" /\ e.life \in {"parked", "draining", "serving"})
                BY <4>3, <6>4
              <7>2. UNCHANGED reports
                BY <3>1, <6>4, <7>1 DEF Receive
              <7> QED
                BY <7>2
            <6> QED
              BY <6>1, <6>2, <6>2a, <6>3, <6>4
          <5> QED
            BY <5>1
        <4> QED
          BY <4>2, <4>3
      <3>2. CASE ~Receive(l)
        BY <3>2 DEF PrepareEnds, Fault, Lose, Greet, Park, Undeliver, GiveBack, Drained, HandBack, Run, Install,
                    Report, engineVars
      <3> QED
        BY <3>1, <3>2
    <2>3. \/ UNCHANGED replies
          \/ replies' = Append(replies, [k |-> "done", ticket |-> 0,
                                         effect |-> [k |-> "command", host |-> Info[l].host, launch |-> l,
                                                     n |-> CmdUpdate(Head(cmds[l]))],
                                         outcome |-> Outcome("failed")])
      BY DEF Receive, PrepareEnds, Fault, Lose, Greet, Park, Undeliver, GiveBack, Drained, HandBack, Run,
             Install, effectVars
    <2>4. \A i \in 1..Len(reports') : reports'[i].r.k = "serving" => LaunchedNext(reports'[i].launch)
      <3>1. CASE UNCHANGED reports
        BY <3>1, <1>0, <1>a
      <3>2. CASE ~UNCHANGED reports
        <4>1. PICK r : /\ reports' = Append(reports, [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> r])
                       /\ r.k = "serving" => eng'[l].life = "serving"
          BY <3>2, <2>2
        <4>2. /\ Len(reports') = Len(reports) + 1
              /\ \A i \in 1..Len(reports) : reports'[i] = reports[i]
              /\ reports'[Len(reports) + 1] = [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> r]
          BY <2>0, <4>1, IsSeqAppend
        <4>3. SUFFICES ASSUME NEW i \in 1..Len(reports'), reports'[i].r.k = "serving"
                       PROVE  LaunchedNext(reports'[i].launch)
          OBVIOUS
        <4>4. CASE i \in 1..Len(reports)
          BY <4>2, <4>3, <4>4, <1>0, <1>a
        <4>5. CASE i = Len(reports) + 1
          BY <4>1, <4>2, <4>3, <4>5 DEF LaunchedNext
        <4> QED
          BY <2>0, <4>2, <4>4, <4>5
      <3> QED
        BY <3>1, <3>2
    <2>5. \A i \in 1..Len(replies') : DoneFactNext(replies'[i])
      <3>1. CASE UNCHANGED replies
        BY <3>1, <1>0, <1>a
      <3>2. CASE ~UNCHANGED replies
        <4> DEFINE rep == [k |-> "done", ticket |-> 0,
                           effect |-> [k |-> "command", host |-> Info[l].host, launch |-> l,
                                       n |-> CmdUpdate(Head(cmds[l]))],
                           outcome |-> Outcome("failed")]
        <4>1. replies' = Append(replies, rep)
          BY <3>2, <2>3
        <4>2. /\ Len(replies') = Len(replies) + 1
              /\ \A i \in 1..Len(replies) : replies'[i] = replies[i]
              /\ replies'[Len(replies) + 1] = rep
          BY <2>0, <4>1, IsSeqAppend
        <4>3. DoneFactNext(rep)
          BY DEF DoneFactNext, Outcome
        <4>4. SUFFICES ASSUME NEW i \in 1..Len(replies') PROVE DoneFactNext(replies'[i])
          OBVIOUS
        <4>5. CASE i \in 1..Len(replies)
          BY <4>2, <4>5, <1>0, <1>a
        <4>6. CASE i = Len(replies) + 1
          BY <4>2, <4>3, <4>6
        <4> QED
          BY <2>0, <4>2, <4>5, <4>6
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>4, <2>5, <1>0, <1>a, <1>b DEF RouteEnvInv, Launched, LaunchedNext, DoneFact, DoneFactNext
  <1>11. CASE \E w \in Worlds : \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                                \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    <2> SUFFICES ASSUME NEW w \in Worlds,
                        \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                        \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
                 PROVE  RouteEnvInv'
      BY <1>11
    <2>0. Len(reports) \in Nat /\ IsSeq(reports)
      BY <1>0, IsSeqLen DEF TypeInv, KindsIn
    <2>1. UNCHANGED <<d, asks, replies>>
      BY DEF SwitchWhole, SwitchEnds, GoesBack, SwitchBucket, Batch, daemonVars, effectVars
    <2>2. \/ UNCHANGED reports
          \/ \E r : r.k # "serving"
                    /\ reports' = Append(reports, [k |-> "report", host |-> Info[w].host, launch |-> w, r |-> r])
      BY DEF SwitchWhole, SwitchEnds, GoesBack, SwitchBucket, Batch, Report, engineVars
    <2>3. \A i \in 1..Len(reports') : reports'[i].r.k = "serving" => LaunchedNext(reports'[i].launch)
      <3>1. CASE UNCHANGED reports
        BY <3>1, <1>0, <1>a
      <3>2. CASE ~UNCHANGED reports
        <4>1. PICK r : r.k # "serving"
                       /\ reports' = Append(reports, [k |-> "report", host |-> Info[w].host, launch |-> w, r |-> r])
          BY <3>2, <2>2
        <4>2. /\ Len(reports') = Len(reports) + 1
              /\ \A i \in 1..Len(reports) : reports'[i] = reports[i]
              /\ reports'[Len(reports) + 1] = [k |-> "report", host |-> Info[w].host, launch |-> w, r |-> r]
          BY <2>0, <4>1, IsSeqAppend
        <4>3. SUFFICES ASSUME NEW i \in 1..Len(reports'), reports'[i].r.k = "serving"
                       PROVE  LaunchedNext(reports'[i].launch)
          OBVIOUS
        <4>4. CASE i \in 1..Len(reports)
          BY <4>2, <4>3, <4>4, <1>0, <1>a
        <4>5. CASE i = Len(reports) + 1
          BY <4>1, <4>2, <4>3, <4>5
        <4> QED
          BY <2>0, <4>2, <4>4, <4>5
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>3, <1>0, <1>a, <1>b DEF RouteEnvInv, Launched, LaunchedNext, DoneFact, DoneFactNext
  <1>12. CASE \/ \E q \in Requests : \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q) \/ \E r \in Replicas : Arrive(q, r)
              \/ \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    <2>1. d' = d /\ asks' = asks /\ replies' = replies /\ reports' = reports
      BY <1>12 DEF Decode, Finish, Migrate, LendEnds, Arrive, ArriveAt, Follow, RoleSwitch, daemonVars, effectVars, engineVars
    <2> QED
      BY <2>1, <1>0, <1>a, <1>b, <1>c DEF RouteEnvInv
  <1> QED
    BY <1>1, <1>3, <1>4, <1>4a, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF Next

-----------------------------------------------------------------------------
(* C4.                                                                      *)

THEOREM InvHolds == Spec => []Inv
  <1>1. Init => Inv
    BY TypeInvInit, StreamInit, RouteInit DEF Inv
  <1>2. Inv /\ [Next]_vars => Inv'
    <2> SUFFICES ASSUME Inv, [Next]_vars PROVE Inv'
      OBVIOUS
    <2>1. TypeInv' /\ StreamInv'
      BY TypeInvNext, StreamNext DEF Inv
    <2>2. LiveKept
      BY LifeKept DEF Inv
    <2> QED
      BY <2>1, <2>2, RouteNext DEF Inv
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

LEMMA RoutedStep ==
  ASSUME Inv, [Next]_vars
  PROVE  served' = served \/ LaunchedEpoch(served')
  <1>0. RouteEnvInv /\ TypeInv
    BY DEF Inv
  <1>a. \A input, xs : InputS(input) /\ DaemonActsOn(input, xs) => served' = served \/ LaunchedEpoch(served')
    BY DaemonStep
  <1>1. CASE UNCHANGED vars
    BY <1>1 DEF vars, blockVars
  <1>2. CASE Apply
    <2>1. next \in 1..Len(Plan) /\ DaemonActs(Plan[next], exits)
      BY <1>2, <1>0 DEF Apply, TypeInv
    <2>2. InputS(Plan[next])
      BY <2>1, <1>0, PlanApplyFact, Assumptions DEF ConstantsOK, InputS, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>a DEF DaemonActs
  <1>3. CASE \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    <2>1. PICK kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
      BY <1>3
    <2>2. InputS([k |-> kind])
      BY InputDecide DEF InputS
    <2> QED
      BY <2>1, <2>2, <1>a DEF Decide, DaemonActs
  <1>3a. CASE \E s \in Steers : Steer(s)
    <2>1. PICK s \in Steers : Steer(s)
      BY <1>3a
    <2>2. InputS(s)
      BY Assumptions DEF ConstantsOK, InputS, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>a DEF Steer, DaemonActs
  <1>4. CASE Wake
    <2>1. PICK a \in 0..Len(hellos), b \in 0..Len(reports), c \in 0..Len(exits) :
            DaemonActs([k |-> "advance",
                        events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)],
                       SubSeq(exits, c + 1, Len(exits)))
      BY <1>4 DEF Wake
    <2>2. InputS([k |-> "advance", events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)])
      BY <2>1, <1>0, WakeInput
    <2> QED
      BY <2>1, <2>2, <1>a DEF DaemonActs
  <1>5. CASE TakeEnd
    <2>1. replies # << >> /\ DaemonActs(Head(replies), exits)
      BY <1>5 DEF TakeEnd
    <2>2. InputS(Head(replies))
      BY <2>1, <1>0, TakeEndInput
    <2> QED
      BY <2>1, <2>2, <1>a DEF DaemonActs
  <1>6. CASE RetainWeights
    <2>1. PICK reaped : DaemonActs([k |-> "retain", engines |-> Retention.engines, reaped |-> reaped,
                                    epochs |-> Retention.epochs, hosts |-> Retention.hosts], exits)
      BY <1>6 DEF RetainWeights
    <2>2. InputS([k |-> "retain", engines |-> Retention.engines, reaped |-> reaped,
                  epochs |-> Retention.epochs, hosts |-> Retention.hosts])
      BY Assumptions DEF ConstantsOK, InputS, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>a DEF DaemonActs
  <1>7. CASE RetireKept
    <2> DEFINE hs == {ServingNodes[i].host : i \in DOMAIN ServingNodes}
                     \cup {Info[l].host : l \in {x \in Launches : Info[x].epoch \in d.retire}}
               input == [k |-> "retire", nodes |-> ServingNodes, hosts |-> Sorted(hs)]
    <2>1. DaemonActs(input, exits)
      BY <1>7 DEF RetireKept
    <2>2. InputS(input)
      BY DEF InputS, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>a DEF DaemonActs
  <1>8. CASE \E x \in Executors : Perform(x)
    BY <1>8 DEF Perform
  <1>9. CASE \E l \in Launches :
               \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
               \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2>1. PICK l \in Launches :
            \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
            \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
      BY ONLY <1>9
    <2>2. CASE Receive(l)
      <3>1. UNCHANGED <<daemonVars, hellos, exits, faults, effectVars, pos, installed, ran,
                        misrun, rolledAt, rolledGens, req, route, served, role, misread, late,
                        rolled>>
        BY ONLY <2>2, Zenon DEF Receive
      <3> QED
        BY ONLY <3>1
    <2>3. CASE PrepareEnds(l)
      BY ONLY <2>3 DEF PrepareEnds, blockVars
    <2>4. CASE Fault(l)
      BY ONLY <2>4 DEF Fault, blockVars
    <2>5. CASE Lose(l)
      BY ONLY <2>5 DEF Lose, blockVars
    <2>6. CASE Greet(l)
      BY ONLY <2>6 DEF Greet, blockVars
    <2>7. CASE Park(l)
      BY ONLY <2>7 DEF Park, blockVars
    <2>8. CASE Undeliver(l)
      BY ONLY <2>8 DEF Undeliver, blockVars
    <2>9. CASE GiveBack(l)
      BY ONLY <2>9 DEF GiveBack, blockVars
    <2>10. CASE Drained(l)
      BY ONLY <2>10 DEF Drained, blockVars
    <2>10a. CASE HandBack(l)
      BY ONLY <2>10a DEF HandBack, blockVars
    <2>11. CASE Run(l)
      BY ONLY <2>11 DEF Run, blockVars
    <2>12. CASE \E b \in Buckets : Install(l, b)
      BY ONLY <2>12 DEF Install, blockVars
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>10a, <2>11, <2>12
  <1>10. CASE \E w \in Worlds : \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                                \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    BY <1>10 DEF SwitchWhole, SwitchEnds, GoesBack, SwitchBucket, Batch, blockVars
  <1>11. CASE \/ \E q \in Requests : \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q) \/ \E r \in Replicas : Arrive(q, r)
              \/ \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    BY <1>11 DEF Decode, Finish, Migrate, LendEnds, Arrive, ArriveAt, Follow, RoleSwitch
  <1> QED
    BY <1>1, <1>2, <1>3, <1>3a, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF Next

THEOREM RoutedStartedHolds == Spec => RoutedStarted
  <1>1. Inv /\ [Next]_vars
        => [served' # served => \E l \in Launches : Info[l].epoch = served' /\ eng'[l].life # "absent"]_vars
    <2> SUFFICES ASSUME Inv, [Next]_vars, served' # served
                 PROVE  \E l \in Launches : Info[l].epoch = served' /\ eng'[l].life # "absent"
      OBVIOUS
    <2>1. LaunchedEpoch(served')
      BY RoutedStep
    <2>2. LiveKept
      BY LifeKept DEF Inv
    <2> QED
      BY <2>1, <2>2 DEF LaunchedEpoch, LiveKept
  <1> QED
    BY <1>1, InvHolds, PTL DEF Spec, RoutedStarted
=============================================================================
