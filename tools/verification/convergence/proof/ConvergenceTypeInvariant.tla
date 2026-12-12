----------------------- MODULE ConvergenceTypeInvariant -----------------------
(***************************************************************************)
(* The type invariant of `Convergence` under no hazard (`Design`) and      *)
(* typed constants (`ConstantsOK`): the daemon state is typed             *)
(* (`DaemonOK`, `UpdaterTypeInvariant.tla`); the events queued to it are  *)
(* hellos, reports and exits; every effect queued at an executor is of a  *)
(* kind a node or the leader carries out (`EffectKinds`), and every end    *)
(* queued to the daemon is a `done` of an effect the daemon handles        *)
(* (`DoneKinds`); each request is a record of its fields. So every input   *)
(* the daemon takes is typed (`InputOK`), what it sends is a sequence, and *)
(* the effect at the head of an executor's queue ends in a way `EndsOf`    *)
(* determines.                                                             *)
(*                                                                         *)
(* E3 (`KeptEpoch`) follows: a request under way keeps the epoch it was    *)
(* routed to, since only an arrival sets a request's epoch, and only a     *)
(* request that is not under way arrives.                                  *)
(***************************************************************************)
EXTENDS ConvergenceSafety, UpdaterTypeInvariant

Design == Hazards = {}

(* What the configurations' constants satisfy: the plan's updates are       *)
(* `apply` inputs whose engines, bystanders, standbys, replicas and hosts   *)
(* are sequences, as are those of the retention the leader may ask for.     *)
ConstantsOK ==
    /\ IsSeq(Plan)
    /\ \A i \in 1..Len(Plan) : Plan[i].k = "apply" /\ ApplyOK(Plan[i])
    /\ IsSeq(Retention.engines) /\ IsSeq(Retention.epochs) /\ IsSeq(Retention.hosts)
    /\ \A s \in Steers : s.k = "steer"

ASSUME Assumptions == Design /\ ConstantsOK

ReqFields == {"st", "replica", "epoch", "engine", "host", "page", "keep", "was"}

KindsIn(s, K) == IsSeq(s) /\ \A i \in 1..Len(s) : s[i].k \in K
AsksOK(a) ==
    /\ DOMAIN a = Executors
    /\ \A x \in Executors : KindsIn(a[x], EffectKinds)
RepliesOK(r) == KindsIn(r, {"done"}) /\ \A i \in 1..Len(r) : r[i].effect.k \in DoneKinds
ReqOK(r) == DOMAIN r = Requests /\ \A q \in Requests : DOMAIN r[q] = ReqFields

TypeInv ==
    /\ DaemonOK(d)
    /\ next \in Nat \ {0}
    /\ KindsIn(hellos, {"hello"}) /\ KindsIn(reports, {"report"}) /\ KindsIn(exits, {"exit"})
    /\ AsksOK(asks)
    /\ RepliesOK(replies)
    /\ ReqOK(req)

(* E3 of one step.                                                          *)
KeepsEpochs(r1, r2) ==
    \A q \in Requests : r1[q].st = "running" /\ r2[q].st = "running" => r2[q].epoch = r1[q].epoch

-----------------------------------------------------------------------------
(* Sequences of records of given kinds.                                     *)

LEMMA KindsInEmpty ==
  ASSUME NEW K
  PROVE  KindsIn(<< >>, K)
  BY IsSeqEmpty DEF KindsIn

LEMMA KindsInAppend ==
  ASSUME NEW s, NEW K, KindsIn(s, K), NEW m, m.k \in K
  PROVE  KindsIn(Append(s, m), K)
  <1>1. Len(s) \in Nat /\ IsSeq(s)
    BY IsSeqLen DEF KindsIn
  <1>2. IsSeq(Append(s, m)) /\ Len(Append(s, m)) = Len(s) + 1
        /\ \A i \in 1..Len(s) : Append(s, m)[i] = s[i]
        /\ Append(s, m)[Len(s) + 1] = m
    BY <1>1, IsSeqAppend
  <1> QED
    BY <1>1, <1>2 DEF KindsIn

LEMMA KindsInTail ==
  ASSUME NEW s, NEW K, KindsIn(s, K), s # << >>
  PROVE  KindsIn(Tail(s), K) /\ Head(s).k \in K /\ Head(s) = s[1]
  BY IsSeqTail DEF KindsIn

LEMMA KindsInSubSeq ==
  ASSUME NEW s, NEW K, KindsIn(s, K), NEW m \in 1..(Len(s) + 1), NEW n \in 0..Len(s)
  PROVE  KindsIn(SubSeq(s, m, n), K)
  <1>1. /\ IsSeq(SubSeq(s, m, n))
        /\ Len(SubSeq(s, m, n)) = IF m <= n THEN n - m + 1 ELSE 0
        /\ \A i \in 1..Len(SubSeq(s, m, n)) : SubSeq(s, m, n)[i] = s[m + i - 1]
    BY IsSeqSubSeq DEF KindsIn
  <1>2. Len(s) \in Nat
    BY IsSeqLen DEF KindsIn
  <1> QED
    BY <1>1, <1>2 DEF KindsIn

LEMMA KindsInConcat ==
  ASSUME NEW s1, NEW s2, NEW K, KindsIn(s1, K), KindsIn(s2, K)
  PROVE  KindsIn(s1 \o s2, K)
  <1>1. Len(s1) \in Nat /\ Len(s2) \in Nat
    BY IsSeqLen DEF KindsIn
  <1> QED
    BY <1>1, IsSeqConcat DEF KindsIn

LEMMA KindsInMono ==
  ASSUME NEW s, NEW K, NEW K2, KindsIn(s, K), K \subseteq K2
  PROVE  KindsIn(s, K2)
  BY DEF KindsIn

-----------------------------------------------------------------------------
(* What the daemon delivers.                                                *)

EnvOK(env) == DOMAIN env = {"cmds", "asks", "served", "retained"} /\ AsksOK(env.asks)

LEMMA DeliverOneOK ==
  ASSUME NEW env, EnvOK(env), NEW m
  PROVE  EnvOK(DeliverOne(env, m))
  <1>1. CommandKinds \cap EffectKinds = {}
    BY DEF CommandKinds, EffectKinds
  <1>2. CASE m.k \in CommandKinds
    <2>1. DeliverOne(env, m) = [env EXCEPT !.cmds[m.to] = Append(@, m)]
      BY <1>2 DEF DeliverOne, CommandKinds, EffectKinds
    <2> QED
      BY <2>1 DEF EnvOK
  <1>3. CASE m.k \in EffectKinds
    <2>1. m.k \notin CommandKinds
      BY <1>1, <1>3
    <2>2. DeliverOne(env, m) = [env EXCEPT !.asks[Executor(m)] = Append(@, m)]
      BY <1>3, <2>1 DEF DeliverOne, EffectKinds
    <2>3. \A x \in Executors : KindsIn(env.asks[x], EffectKinds)
      BY DEF EnvOK, AsksOK
    <2>4. Executor(m) \in Executors => KindsIn(Append(env.asks[Executor(m)], m), EffectKinds)
      BY <1>3, <2>3, KindsInAppend
    <2> QED
      BY <2>2, <2>3, <2>4 DEF EnvOK, AsksOK
  <1>4. CASE m.k \notin CommandKinds \cup EffectKinds
    BY <1>4 DEF DeliverOne, EnvOK, CommandKinds, EffectKinds
  <1> QED
    BY <1>2, <1>3, <1>4

LEMMA DeliverOK ==
  ASSUME NEW env, EnvOK(env), NEW out, IsSeq(out)
  PROVE  EnvOK(Deliver(env, out))
  <1>1. \A acc : \A i \in 1..Len(out) : EnvOK(acc) => EnvOK(DeliverOne(acc, out[i]))
    BY DeliverOneOK
  <1>2. EnvOK(Fold(out, env, DeliverOne))
    BY ONLY <1>1, EnvOK(env), IsSeq(out), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF Deliver

LEMMA DaemonActsOK ==
  ASSUME TypeInv, NEW input, InputOK(input), NEW xs, KindsIn(xs, {"exit"}), DaemonActsOn(input, xs)
  PROVE  DaemonOK(d') /\ AsksOK(asks') /\ KindsIn(exits', {"exit"})
  <1> DEFINE a == Act(d, input)
             env0 == [cmds |-> cmds, asks |-> asks, served |-> served, retained |-> retained]
  <1>1. IsSeq(a.out) /\ DaemonOK(a.d)
    BY StepOK DEF TypeInv
  <1>2. EnvOK(env0)
    BY DEF EnvOK, TypeInv
  <1>3. EnvOK(Deliver(env0, a.out))
    BY <1>1, <1>2, DeliverOK
  <1> QED
    BY <1>1, <1>3 DEF DaemonActsOn, EnvOK

-----------------------------------------------------------------------------
(* The ends of an effect.                                                   *)

LEMMA EndRequestsOK ==
  ASSUME NEW env, ReqOK(env.req), "req" \in DOMAIN env, NEW l
  PROVE  /\ ReqOK(EndRequests(env, l).req)
         /\ KeepsEpochs(env.req, EndRequests(env, l).req)
  <1> DEFINE qs == {q \in Requests : env.req[q].st \in {"running", "lent"} /\ env.req[q].engine = l}
             R2 == [q \in Requests |-> IF q \in qs THEN [env.req[q] EXCEPT !.st = "done"] ELSE env.req[q]]
  <1>1. EndRequests(env, l).req = R2
    BY DEF EndRequests
  <1>2. \A q \in Requests : DOMAIN R2[q] = ReqFields /\ (q \in qs => R2[q].st = "done")
                         /\ (q \notin qs => R2[q] = env.req[q])
    BY DEF ReqOK, ReqFields
  <1> QED
    BY <1>1, <1>2 DEF ReqOK, KeepsEpochs

(* What an effect's end leaves of the engines, pages, requests and exits:   *)
(* one of the changes `EndsOf` names for its kind.                          *)
EndEnvs(m, env) ==
    {env, [env EXCEPT !.eng[m.launch].life = "starting"], Stopped(env, m.launch),
     EndRequests([env EXCEPT !.eng[m.launch].life = "fenced"], m.launch),
     [env EXCEPT !.eng[Relaunch[m.launch]].life = "serving"], Restarted(env, Restarts[m.replica]),
     ClaimEffect(env, m), KeepEffect(env, m), Revoke(env, m.launch)}

LEMMA EndsOfEnv ==
  ASSUME NEW m, m.k \in EffectKinds, NEW env, NEW e \in EndsOf(m, env)
  PROVE  e.env \in EndEnvs(m, env)
  <1>0. \A ok, o : \A v \in IfEnd(ok, o, env) : v.env = env
    BY DEF IfEnd, End
  <1>1. CASE m.k = "copy"
    <2>1. e \in IfEnd(TRUE, "done", env) \cup IfEnd([k |-> "copy", host |-> m.host] \in Refusals, "failed", env)
      BY <1>1 DEF EndsOf
    <2> QED
      BY <1>0, <2>1 DEF EndEnvs
  <1>1a. CASE m.k = "publish"
    <2>1. e \in IfEnd(TRUE, "done", env) \cup IfEnd([k |-> "publish", host |-> m.host] \in Refusals, "failed", env)
      BY <1>1a DEF EndsOf
    <2> QED
      BY <1>0, <2>1 DEF EndEnvs
  <1>1c. CASE m.k = "program"
    <2>1. e \in IfEnd(TRUE, "failed", env) \cup IfEnd(TRUE, "done", env)
                \cup IfEnd([k |-> "program", launch |-> m.launch] \in Refusals, "failed", env)
                \cup IfEnd([k |-> "decline", launch |-> m.launch] \in Refusals, "declined", env)
      BY <1>1c DEF EndsOf
    <2> QED
      BY <1>0, <2>1 DEF EndEnvs
  <1>1d. CASE m.k = "hold_sanitizer"
    <2>1. e \in IfEnd(TRUE, "done", env)
                \cup IfEnd(m.held /\ [k |-> "hold_sanitizer", launch |-> m.launch] \in Refusals, "failed", env)
      BY <1>1d DEF EndsOf
    <2> QED
      BY <1>0, <2>1 DEF EndEnvs
  <1>2. CASE m.k = "spawn"
    <2> DEFINE st == [env EXCEPT !.eng[m.launch].life = "starting"]
    <2>1. e \in {End(Outcome("done"), st), End(Outcome("unknown"), st)}
                \cup IfEnd([k |-> "spawn", launch |-> m.launch] \in Refusals, "failed", env)
                \cup IfEnd([k |-> "spawn", launch |-> m.launch] \in Losses, "unknown", env)
      BY <1>2 DEF EndsOf
    <2> QED
      BY <1>0, <2>1 DEF End, EndEnvs
  <1>3. CASE m.k = "stop"
    <2>0. Fenced(env, m.launch) \in {env, EndRequests([env EXCEPT !.eng[m.launch].life = "fenced"], m.launch)}
      BY DEF Fenced
    <2>1. e \in {End(Outcome("done"), Stopped(env, m.launch)), End(Outcome("done"), env)}
                \cup IfEnd(TRUE, "unknown", env)
                \cup IfEnd([k |-> "stop", launch |-> m.launch] \in Losses, "unknown", env)
                \cup {End(Outcome("done"), Fenced(env, m.launch))}
      BY <1>3 DEF EndsOf
    <2> QED
      BY <1>0, <2>0, <2>1 DEF End, EndEnvs
  <1>4. CASE m.k = "claim"
    <2>1. e \in {End(Outcome("done"), ClaimEffect(env, m))}
                \cup IfEnd([k |-> "claim", host |-> m.host, epoch |-> m.epoch] \in Refusals, "failed", env)
      BY <1>4 DEF EndsOf
    <2> QED
      BY <1>0, <2>1 DEF End, EndEnvs
  <1>5. CASE m.k = "keep"
    <2>1. e \in {End(Outcome("kept"), KeepEffect(env, m))}
                \cup IfEnd([k |-> "keep", host |-> m.host] \in Refusals, "failed", env)
      BY <1>5 DEF EndsOf
    <2> QED
      BY <1>0, <2>1 DEF End, EndEnvs
  <1>6. CASE m.k = "relaunch"
    <2>1. e \in {End(Started(Relaunch[m.launch]), [env EXCEPT !.eng[Relaunch[m.launch]].life = "serving"])}
                \cup {End(Unstarted(m.launch), env)}
      BY <1>6 DEF EndsOf
    <2> QED
      BY <2>1 DEF End, EndEnvs
  <1>7. CASE m.k = "restart"
    <2>1. e \in {End(Started(Restarts[m.replica]), Restarted(env, Restarts[m.replica]))}
                \cup IfEnd([k |-> "restart", replica |-> m.replica] \in Refusals, "failed", env)
      BY <1>7 DEF EndsOf
    <2> QED
      BY <1>0, <2>1 DEF End, EndEnvs
  <1>8. CASE m.k = "revoke"
    <2>1. e \in {End(Outcome("done"), Revoke(env, m.launch))}
      BY <1>8 DEF EndsOf
    <2> QED
      BY <2>1 DEF End, EndEnvs
  <1> QED
    BY <1>1, <1>1a, <1>1c, <1>1d, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF EffectKinds

LEMMA EndsOfOK ==
  ASSUME NEW m, m.k \in EffectKinds, NEW E, NEW Pg, NEW R, NEW X, ReqOK(R), KindsIn(X, {"exit"}),
         NEW Rt, NEW e \in EndsOf(m, [eng |-> E, pages |-> Pg, req |-> R, exits |-> X, route |-> Rt])
  PROVE  /\ ReqOK(e.env.req)
         /\ KeepsEpochs(R, e.env.req)
         /\ KindsIn(e.env.exits, {"exit"})
  <1> DEFINE env == [eng |-> E, pages |-> Pg, req |-> R, exits |-> X, route |-> Rt]
             Same(v) == v.req = R /\ v.exits = X
             Good(v) == ReqOK(v.req) /\ KeepsEpochs(R, v.req) /\ KindsIn(v.exits, {"exit"})
  <1>1. KeepsEpochs(R, R)
    BY DEF KeepsEpochs
  <1>2. Good(Stopped(env, m.launch))
    <2> DEFINE l == m.launch
               env1 == [env EXCEPT !.eng[l].life = "stopped",
                                   !.exits = Append(@, [k |-> "exit", host |-> Info[l].host, launch |-> l])]
    <2>1. env1.req = R /\ KindsIn(env1.exits, {"exit"}) /\ "req" \in DOMAIN env1
      BY KindsInAppend
    <2>2. ReqOK(EndRequests(env1, l).req) /\ KeepsEpochs(R, EndRequests(env1, l).req)
      BY <2>1, EndRequestsOK
    <2>3. EndRequests(env1, l).exits = env1.exits
      BY DEF EndRequests
    <2> QED
      BY <2>1, <2>2, <2>3 DEF Stopped, Good
  <1>2b. Good(EndRequests([env EXCEPT !.eng[m.launch].life = "fenced"], m.launch))
    <2> DEFINE l == m.launch
               env1 == [env EXCEPT !.eng[l].life = "fenced"]
    <2>1. env1.req = R /\ env1.exits = X /\ "req" \in DOMAIN env1
      OBVIOUS
    <2>2. ReqOK(EndRequests(env1, l).req) /\ KeepsEpochs(R, EndRequests(env1, l).req)
      BY <2>1, EndRequestsOK
    <2>3. EndRequests(env1, l).exits = env1.exits
      BY DEF EndRequests
    <2> QED
      BY <2>1, <2>2, <2>3 DEF Good
  <1>2a. Good(Revoke(env, m.launch))
    <2> DEFINE l == m.launch
               env1 == [env EXCEPT !.eng[l].life = IF @ \in Living THEN "revoked" ELSE @]
    <2>1. env1.req = R /\ env1.exits = X /\ "req" \in DOMAIN env1
      OBVIOUS
    <2>2. ReqOK(EndRequests(env1, l).req) /\ KeepsEpochs(R, EndRequests(env1, l).req)
      BY <2>1, EndRequestsOK
    <2>3. EndRequests(env1, l).exits = env1.exits
      BY DEF EndRequests
    <2> QED
      BY <2>1, <2>2, <2>3 DEF Revoke, Good
  <1>3. \A v : Same(v) => Good(v)
    BY <1>1 DEF Same, Good
  <1>4. /\ Same(env)
        /\ Same([env EXCEPT !.eng[m.launch].life = "starting"])
        /\ Same([env EXCEPT !.eng[Relaunch[m.launch]].life = "serving"])
        /\ Same(Restarted(env, Restarts[m.replica]))
        /\ Same(ClaimEffect(env, m))
        /\ Same(KeepEffect(env, m))
    BY DEF Same, Restarted, ClaimEffect, KeepEffect, GiveUpOn
  <1>5. e.env \in EndEnvs(m, env)
    BY EndsOfEnv
  <1> QED
    BY <1>2, <1>2a, <1>2b, <1>3, <1>4, <1>5 DEF EndEnvs, Good

LEMMA EffectOfKind ==
  ASSUME NEW m, m.k \in EffectKinds
  PROVE  EffectOf(m).k \in DoneKinds
  BY DEF EffectOf, EffectKinds, DoneKinds

-----------------------------------------------------------------------------
(* The type invariant holds initially and is kept by every step.            *)

LEMMA TypeInvInit == Init => TypeInv
  <1> SUFFICES ASSUME Init PROVE TypeInv
    OBVIOUS
  <1>1. DaemonOK(d)
    BY InitDaemonOK DEF Init
  <1>2. AsksOK(asks)
    BY KindsInEmpty DEF Init, AsksOK
  <1> QED
    BY <1>1, <1>2, KindsInEmpty DEF Init, TypeInv, RepliesOK, KindsIn, ReqOK, ReqFields

(* An arrival makes a request that is not under way run.                   *)
LEMMA ArriveShape ==
  ASSUME NEW q, NEW r, Arrive(q, r)
  PROVE  /\ req[q].st \in {"idle", "migrating", "lent"}
         /\ \E e2, l2, h2, k2, b2, w2 :
              req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e2, engine |-> l2,
                                         host |-> h2, page |-> k2, keep |-> b2, was |-> w2]]
  \* The request arrives at the replica's routed epoch or, with a part share, the epoch beside it.
  <1>0. PICK e : ArriveAt(q, r, e)
    BY DEF Arrive
  <1> DEFINE x == req[q]
             lent == x.st = "lent"
             keep == x.st \in {"migrating", "lent"} /\ ~d.u.recompute /\ ~(d.u.back /\ d.u.untrusted)
             back == IF lent THEN [pages EXCEPT ![x.host][x.page].holder = 0] ELSE pages
             New(l, h, k, b, wa) == [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                        host |-> h, page |-> k, keep |-> b, was |-> wa]]
  <1>1. req[q].st \in {"idle", "migrating", "lent"}
    BY <1>0 DEF ArriveAt
  <1>2. PICK l \in EnginesOf(r, e) :
          LET h == Info[l].host
              was == x.epoch
          IN /\ eng[l].life = "serving" /\ h \in DOMAIN pages
             /\ late' = (late \/ l \in RolledTargets)
             /\ IF keep
                THEN \E k \in Free(h, e) :
                       /\ misread' = (misread \/ IF lent
                                                 THEN pages[x.host][x.page].holder # q
                                                      \/ pages[x.host][x.page].content # Written(x)
                                                 ELSE \E c \in Cached(h, Content(was)) :
                                                        pages[h][c].content # Content(was))
                       /\ pages' = [back EXCEPT ![h][k].holder = q, ![h][k].content = Mixed, ![h][k].key = None]
                       /\ req' = New(l, h, k, TRUE, was)
                ELSE \/ \E k \in Cached(h, Content(e)) :
                          /\ e \in pages[h][k].owners
                          /\ misread' = (misread \/ pages[h][k].content # Content(e))
                          /\ pages' = [back EXCEPT ![h][k].holder = q]
                          /\ req' = New(l, h, k, FALSE, was)
                     \/ \E k \in Free(h, e) :
                          /\ UNCHANGED misread
                          /\ pages' = [back EXCEPT ![h][k].holder = q, ![h][k].content = Content(e), ![h][k].key = None]
                          /\ req' = New(l, h, k, FALSE, was)
    BY <1>0 DEF ArriveAt
  <1>3. \E k, b : req' = New(l, Info[l].host, k, b, req[q].epoch)
    BY <1>2
  <1> QED
    BY <1>1, <1>3

LEMMA InputDecide ==
  ASSUME NEW kind \in {"commit", "rollback", "threshold", "begin_trial"}
  PROVE  InputOK([k |-> kind])
  BY DEF InputOK, InputKinds

LEMMA TypeInvNext == TypeInv /\ [Next]_vars => TypeInv'
  <1> SUFFICES ASSUME TypeInv, [Next]_vars PROVE TypeInv'
    OBVIOUS
  <1> USE DEF TypeInv, daemonVars, engineVars, effectVars, batchVars, blockVars
  <1>0. KindsIn(exits, {"exit"}) /\ KindsIn(hellos, {"hello"}) /\ KindsIn(reports, {"report"})
        /\ RepliesOK(replies) /\ AsksOK(asks) /\ ReqOK(req) /\ next \in Nat \ {0}
    OBVIOUS
  <1>1. CASE UNCHANGED vars
    BY <1>1 DEF vars, daemonVars, engineVars, effectVars, batchVars, blockVars
  <1>2. CASE Apply
    <2>1. next \in 1..Len(Plan)
      BY <1>2 DEF Apply
    <2>2. InputOK(Plan[next])
      BY <2>1, Assumptions DEF ConstantsOK, InputOK, InputKinds
    <2> QED
      BY <1>2, <2>2, <1>0, DaemonActsOK DEF Apply, DaemonActs, OutsideDaemon
  <1>3. CASE \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    BY <1>3, <1>0, InputDecide, DaemonActsOK DEF Decide, DaemonActs, OutsideDaemon
  <1>3a. CASE \E s \in Steers : Steer(s)
    <2>1. PICK s \in Steers : Steer(s)
      BY <1>3a
    <2>2. InputOK(s)
      BY Assumptions DEF ConstantsOK, InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>0, DaemonActsOK DEF Steer, DaemonActs, OutsideDaemon
  <1>4. CASE Wake
    <2> SUFFICES ASSUME NEW a \in 0..Len(hellos), NEW b \in 0..Len(reports), NEW c \in 0..Len(exits),
                        DaemonActs([k |-> "advance",
                                    events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)],
                                   SubSeq(exits, c + 1, Len(exits))),
                        hellos' = SubSeq(hellos, a + 1, Len(hellos)),
                        reports' = SubSeq(reports, b + 1, Len(reports)),
                        UNCHANGED <<next, replies, issued>>, OutsideDaemon
                 PROVE  TypeInv'
      BY <1>4 DEF Wake
    <2>1. Len(hellos) \in Nat /\ Len(reports) \in Nat /\ Len(exits) \in Nat
      BY <1>0, IsSeqLen DEF KindsIn
    <2>2a. KindsIn(SubSeq(hellos, 1, a), {"hello"})
      <3>1. 1 \in 1..(Len(hellos) + 1) /\ a \in 0..Len(hellos)
        BY <2>1
      <3> QED
        BY <1>0, <3>1, KindsInSubSeq
    <2>2b. KindsIn(SubSeq(reports, 1, b), {"report"})
      <3>1. 1 \in 1..(Len(reports) + 1) /\ b \in 0..Len(reports)
        BY <2>1
      <3> QED
        BY <1>0, <3>1, KindsInSubSeq
    <2>2c. KindsIn(SubSeq(exits, 1, c), {"exit"})
      <3>1. 1 \in 1..(Len(exits) + 1) /\ c \in 0..Len(exits)
        BY <2>1
      <3> QED
        BY <1>0, <3>1, KindsInSubSeq
    <2>2. /\ KindsIn(SubSeq(hellos, 1, a), EventKinds) /\ KindsIn(SubSeq(reports, 1, b), EventKinds)
          /\ KindsIn(SubSeq(exits, 1, c), EventKinds)
      BY <2>2a, <2>2b, <2>2c DEF EventKinds, KindsIn
    <2>3. EventsOK(SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c))
      BY <2>2, KindsInConcat DEF EventsOK, KindsIn
    <2>4. InputOK([k |-> "advance",
                   events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)])
      BY <2>3 DEF InputOK, InputKinds
    <2>5a. KindsIn(SubSeq(exits, c + 1, Len(exits)), {"exit"})
      <3>1. c + 1 \in 1..(Len(exits) + 1) /\ Len(exits) \in 0..Len(exits)
        BY <2>1
      <3> QED
        BY <1>0, <3>1, KindsInSubSeq
    <2>5b. KindsIn(SubSeq(hellos, a + 1, Len(hellos)), {"hello"})
      <3>1. a + 1 \in 1..(Len(hellos) + 1) /\ Len(hellos) \in 0..Len(hellos)
        BY <2>1
      <3> QED
        BY <1>0, <3>1, KindsInSubSeq
    <2>5c. KindsIn(SubSeq(reports, b + 1, Len(reports)), {"report"})
      <3>1. b + 1 \in 1..(Len(reports) + 1) /\ Len(reports) \in 0..Len(reports)
        BY <2>1
      <3> QED
        BY <1>0, <3>1, KindsInSubSeq
    <2>5. /\ KindsIn(SubSeq(exits, c + 1, Len(exits)), {"exit"})
          /\ KindsIn(SubSeq(hellos, a + 1, Len(hellos)), {"hello"})
          /\ KindsIn(SubSeq(reports, b + 1, Len(reports)), {"report"})
      BY <2>5a, <2>5b, <2>5c
    <2> QED
      BY <1>0, <2>4, <2>5, DaemonActsOK DEF DaemonActs, OutsideDaemon
  <1>5. CASE TakeEnd
    <2>1. replies # << >> /\ KindsIn(replies, {"done"})
      BY <1>5, <1>0 DEF TakeEnd, RepliesOK
    <2>2. Head(replies) = replies[1] /\ Head(replies).k = "done" /\ KindsIn(Tail(replies), {"done"})
      BY <2>1, KindsInTail
    <2>3. Len(replies) \in Nat \ {0} /\ \A i \in 1..(Len(replies) - 1) : Tail(replies)[i] = replies[i + 1]
          /\ Len(Tail(replies)) = Len(replies) - 1
      BY <2>1, IsSeqTail DEF KindsIn
    <2>4a. Head(replies).k = "done" /\ Head(replies).effect.k \in DoneKinds
      BY <1>0, <2>2, <2>3 DEF RepliesOK
    <2>4. InputOK(Head(replies))
      BY <2>4a DEF InputOK, InputKinds
    <2>5. RepliesOK(Tail(replies))
      <3>1. \A i \in 1..Len(Tail(replies)) : Tail(replies)[i].effect.k \in DoneKinds
        BY <1>0, <2>3 DEF RepliesOK
      <3> QED
        BY <2>2, <3>1 DEF RepliesOK
    <2> QED
      BY <1>5, <1>0, <2>4, <2>5, DaemonActsOK DEF TakeEnd, DaemonActs, OutsideDaemon
  <1>6. CASE RetainWeights
    <2>1. \A reaped : InputOK([k |-> "retain", engines |-> Retention.engines, reaped |-> reaped,
                               epochs |-> Retention.epochs, hosts |-> Retention.hosts])
      BY Assumptions DEF ConstantsOK, InputOK, InputKinds
    <2> QED
      BY <1>6, <1>0, <2>1, DaemonActsOK DEF RetainWeights, DaemonActs, OutsideDaemon
  <1>7. CASE RetireKept
    <2> DEFINE hs == {ServingNodes[i].host : i \in DOMAIN ServingNodes}
                     \cup {Info[l].host : l \in {x \in Launches : Info[x].epoch \in d.retire}}
               input == [k |-> "retire", nodes |-> ServingNodes, hosts |-> Sorted(hs)]
    <2>1. DaemonActs(input, exits) /\ UNCHANGED <<next, hellos, reports, replies>> /\ OutsideDaemon
      BY <1>7 DEF RetireKept
    <2>2. InputOK(input)
      BY DEF InputOK, InputKinds
    <2> QED
      BY <2>1, <2>2, <1>0, DaemonActsOK DEF DaemonActs, OutsideDaemon
  <1>8. CASE \E x \in Executors : Perform(x)
    <2> SUFFICES ASSUME NEW x \in Executors, Perform(x) PROVE TypeInv'
      BY <1>8
    <2> DEFINE m == Head(asks[x])
               env == [eng |-> eng, pages |-> pages, req |-> req, exits |-> exits, route |-> route]
    <2>1. asks[x] # << >> /\ KindsIn(asks[x], EffectKinds)
      BY <1>0 DEF Perform, AsksOK
    <2>2. m.k \in EffectKinds /\ KindsIn(Tail(asks[x]), EffectKinds)
      BY <2>1, KindsInTail
    <2>3. PICK e \in EndsOf(m, env) :
            /\ asks' = [asks EXCEPT ![x] = Tail(@)]
            /\ replies' = Append(replies, [k |-> "done", ticket |-> m.ticket, effect |-> EffectOf(m), outcome |-> e.o])
            /\ eng' = e.env.eng /\ pages' = e.env.pages /\ req' = e.env.req /\ exits' = e.env.exits
      BY DEF Perform
    <2>4. ReqOK(req') /\ KindsIn(exits', {"exit"})
      BY <1>0, <2>2, <2>3, EndsOfOK
    <2>5. AsksOK(asks')
      BY <1>0, <2>2, <2>3 DEF AsksOK
    <2>6. RepliesOK(replies')
      <3>1. EffectOf(m).k \in DoneKinds
        BY <2>2, EffectOfKind
      <3>2. Len(replies) \in Nat
        BY <1>0, IsSeqLen DEF RepliesOK, KindsIn
      <3> DEFINE rep == [k |-> "done", ticket |-> m.ticket, effect |-> EffectOf(m), outcome |-> e.o]
      <3>3. /\ IsSeq(Append(replies, rep)) /\ Len(Append(replies, rep)) = Len(replies) + 1
            /\ \A i \in 1..Len(replies) : Append(replies, rep)[i] = replies[i]
            /\ Append(replies, rep)[Len(replies) + 1] = rep
        BY <1>0, <3>2, IsSeqAppend DEF RepliesOK, KindsIn
      <3> QED
        BY <1>0, <2>3, <3>1, <3>2, <3>3 DEF RepliesOK, KindsIn
    <2> QED
      BY <2>4, <2>5, <2>6, <1>0 DEF Perform
  <1>9. CASE \E l \in Launches :
               \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
               \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2> SUFFICES ASSUME NEW l \in Launches,
                        \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
                        \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
                 PROVE  TypeInv'
      BY <1>9
    <2>0. \A r : KindsIn(Append(reports, [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> r]), {"report"})
      BY <1>0, KindsInAppend
    <2>1. CASE Receive(l)
      <3>1. KindsIn(reports', {"report"})
        BY <2>1, <2>0, <1>0 DEF Receive, Report
      <3> QED
        BY <2>1, <3>1, <1>0 DEF Receive
    <2>2. CASE PrepareEnds(l)
      BY <2>2, <2>0, <1>0 DEF PrepareEnds, Report, effectVars, blockVars
    <2>3. CASE Fault(l)
      BY <2>3, <2>0, <1>0 DEF Fault, Report, effectVars, blockVars
    <2>4. CASE Lose(l)
      <3> DEFINE env == EndRequests([eng |-> [eng EXCEPT ![l].life = "exited"], req |-> req, pages |-> pages], l)
      <3>1. ReqOK(env.req)
        BY <1>0, EndRequestsOK
      <3>2. KindsIn(Append(exits, [k |-> "exit", host |-> Info[l].host, launch |-> l]), {"exit"})
        BY <1>0, KindsInAppend
      <3> QED
        BY <2>4, <3>1, <3>2, <1>0 DEF Lose, effectVars
    <2>5. CASE Greet(l)
      <3>1. \A b : KindsIn(Append(hellos, [k |-> "hello", host |-> Info[l].host, launch |-> l, build |-> b]), {"hello"})
        BY <1>0, KindsInAppend
      <3> QED
        BY <2>5, <3>1, <1>0 DEF Greet, effectVars, blockVars
    <2>6. CASE Park(l)
      BY <2>6, <2>0, <1>0 DEF Park, Report, effectVars
    <2>7. CASE Undeliver(l)
      <3>1. Len(replies) \in Nat
        BY <1>0, IsSeqLen DEF RepliesOK, KindsIn
      <3> DEFINE rep == [k |-> "done", ticket |-> 0,
                         effect |-> [k |-> "command", host |-> Info[l].host, launch |-> l,
                                     n |-> CmdUpdate(Head(cmds[l]))],
                         outcome |-> Outcome("failed")]
      <3>2. replies' = Append(replies, rep)
        BY <2>7 DEF Undeliver
      <3>3. /\ IsSeq(Append(replies, rep)) /\ Len(Append(replies, rep)) = Len(replies) + 1
            /\ \A i \in 1..Len(replies) : Append(replies, rep)[i] = replies[i]
            /\ Append(replies, rep)[Len(replies) + 1] = rep
        BY <1>0, <3>1, IsSeqAppend DEF RepliesOK, KindsIn
      <3>4. RepliesOK(replies')
        BY <1>0, <3>1, <3>2, <3>3 DEF RepliesOK, KindsIn, DoneKinds
      <3> QED
        BY <2>7, <3>4, <1>0 DEF Undeliver, blockVars
    <2>8. CASE GiveBack(l)
      BY <2>8, <2>0, <1>0 DEF GiveBack, Report, effectVars
    <2>9. CASE Drained(l) \/ HandBack(l)
      BY <2>9, <2>0, <1>0 DEF Drained, HandBack, Report, effectVars, blockVars
    <2>10. CASE Run(l)
      BY <2>10, <1>0 DEF Run, engineVars, effectVars, blockVars
    <2>11. CASE \E b \in Buckets : Install(l, b)
      BY <2>11, <1>0 DEF Install, engineVars, effectVars, blockVars
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11
  <1>10. CASE \E w \in Worlds : \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                                \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    <2> SUFFICES ASSUME NEW w \in Worlds,
                        \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                        \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
                 PROVE  TypeInv'
      BY <1>10
    <2>0. \A r : KindsIn(Append(reports, [k |-> "report", host |-> Info[w].host, launch |-> w, r |-> r]), {"report"})
      BY <1>0, KindsInAppend
    <2>1. CASE SwitchWhole(w)
      BY <2>1, <1>0 DEF SwitchWhole, effectVars, blockVars
    <2>2. CASE SwitchEnds(w)
      BY <2>2, <2>0, <1>0 DEF SwitchEnds, Report, effectVars, blockVars
    <2>3. CASE GoesBack(w)
      BY <2>3, <2>0, <1>0 DEF GoesBack, Report, effectVars, blockVars
    <2>4. CASE \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
      BY <2>4, <1>0 DEF SwitchBucket, Batch, engineVars, effectVars, blockVars
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>11. CASE \E q \in Requests : \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q)
                                  \/ \E r \in Replicas : Arrive(q, r)
    <2> SUFFICES ASSUME NEW q \in Requests,
                        \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q) \/ \E r \in Replicas : Arrive(q, r)
                 PROVE  TypeInv'
      BY <1>11
    <2>1. CASE Decode(q)
      BY <2>1, <1>0 DEF Decode, engineVars, effectVars
    <2>2. CASE Finish(q)
      BY <2>2, <1>0 DEF Finish, engineVars, effectVars, ReqOK
    <2>3. CASE Migrate(q) \/ LendEnds(q)
      BY <2>3, <1>0 DEF Migrate, LendEnds, engineVars, effectVars, ReqOK
    <2>4. CASE \E r \in Replicas : Arrive(q, r)
      <3>0. PICK r \in Replicas : Arrive(q, r)
        BY <2>4
      <3>a. PICK e2, l2, h2, k2, b2, w2 :
              req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e2, engine |-> l2,
                                         host |-> h2, page |-> k2, keep |-> b2, was |-> w2]]
        BY <3>0, ArriveShape
      <3>1. ReqOK(req')
        BY <3>a, <1>0 DEF ReqOK, ReqFields
      <3> QED
        BY <3>0, <3>1, <1>0 DEF Arrive, ArriveAt
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>12. CASE \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    <2>1. Hazards = {}
      BY Assumptions DEF Design
    <2> QED
      BY <1>12, <1>0, <2>1 DEF Follow, RoleSwitch
  <1> QED
    BY <1>1, <1>2, <1>3, <1>3a, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF Next

THEOREM TypeInvHolds == Spec => []TypeInv
  BY TypeInvInit, TypeInvNext, PTL DEF Spec

-----------------------------------------------------------------------------
(* E3: a request under way keeps the epoch it was routed to.                *)

LEMMA StepKeptEpoch ==
  ASSUME TypeInv, [Next]_vars
  PROVE  KeepsEpochs(req, req')
  <1>0. ReqOK(req) /\ KindsIn(exits, {"exit"}) /\ AsksOK(asks)
    BY DEF TypeInv
  <1>a. UNCHANGED req => KeepsEpochs(req, req')
    BY DEF KeepsEpochs
  <1>1. CASE UNCHANGED vars
    BY <1>1, <1>a DEF vars, blockVars
  <1>2. CASE Apply \/ (\E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind))
             \/ (\E s \in Steers : Steer(s))
             \/ Wake \/ TakeEnd \/ RetainWeights \/ RetireKept
    BY <1>2, <1>a DEF Apply, Decide, Steer, Wake, TakeEnd, RetainWeights, RetireKept, OutsideDaemon
  <1>3. CASE \E x \in Executors : Perform(x)
    <2> SUFFICES ASSUME NEW x \in Executors, Perform(x) PROVE KeepsEpochs(req, req')
      BY <1>3
    <2> DEFINE m == Head(asks[x])
               env == [eng |-> eng, pages |-> pages, req |-> req, exits |-> exits, route |-> route]
    <2>1. asks[x] # << >> /\ KindsIn(asks[x], EffectKinds)
      BY <1>0 DEF Perform, AsksOK
    <2>2. m.k \in EffectKinds
      BY <2>1, KindsInTail
    <2>3. PICK e \in EndsOf(m, env) : req' = e.env.req
      BY DEF Perform
    <2> QED
      BY <1>0, <2>2, <2>3, EndsOfOK
  <1>4. CASE \E l \in Launches :
               \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
               \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2> SUFFICES ASSUME NEW l \in Launches,
                        \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
                        \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
                 PROVE  KeepsEpochs(req, req')
      BY <1>4
    <2>1. CASE Lose(l)
      <3> DEFINE env == [eng |-> [eng EXCEPT ![l].life = "exited"], req |-> req, pages |-> pages]
      <3>1. req' = EndRequests(env, l).req
        BY <2>1 DEF Lose
      <3> QED
        BY <1>0, <3>1, EndRequestsOK
    <2>2. CASE ~Lose(l)
      BY <2>2, <1>a DEF Receive, PrepareEnds, Fault, Greet, Park, Undeliver, GiveBack, Drained, HandBack, Run,
                        Install, blockVars
    <2> QED
      BY <2>1, <2>2
  <1>5. CASE \E w \in Worlds : \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                               \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    BY <1>5, <1>a DEF SwitchWhole, SwitchEnds, GoesBack, SwitchBucket, Batch, blockVars
  <1>6. CASE \E q \in Requests : \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q)
                                 \/ \E r \in Replicas : Arrive(q, r)
    <2> SUFFICES ASSUME NEW q \in Requests,
                        \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q) \/ \E r \in Replicas : Arrive(q, r)
                 PROVE  KeepsEpochs(req, req')
      BY <1>6
    <2>1. CASE Decode(q)
      BY <2>1, <1>a DEF Decode
    <2>2. CASE Finish(q) \/ Migrate(q) \/ LendEnds(q)
      <3>1. \/ req' = [req EXCEPT ![q].st = "done"]
            \/ req' = [req EXCEPT ![q].st = "migrating"]
            \/ req' = [req EXCEPT ![q].st = "lent"]
        BY <2>2 DEF Finish, Migrate, LendEnds
      <3> QED
        BY <3>1, <1>0 DEF KeepsEpochs, ReqOK, ReqFields
    <2>3. CASE \E r \in Replicas : Arrive(q, r)
      <3>0. PICK r \in Replicas : Arrive(q, r)
        BY <2>3
      <3>1. req[q].st \in {"idle", "migrating", "lent"}
        BY <3>0, ArriveShape
      <3>2. PICK e2, l2, h2, k2, b2, w2 :
              req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e2, engine |-> l2,
                                         host |-> h2, page |-> k2, keep |-> b2, was |-> w2]]
        BY <3>0, ArriveShape
      <3> QED
        BY <3>1, <3>2, <1>0 DEF KeepsEpochs, ReqOK
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>7. CASE \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    <2>1. Hazards = {}
      BY Assumptions DEF Design
    <2> QED
      BY <1>7, <1>a, <2>1 DEF Follow, RoleSwitch
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Next

THEOREM KeptEpochHolds == Spec => KeptEpoch
  <1>1. TypeInv /\ [Next]_vars
        => [\A q \in Requests : req[q].st = "running" /\ req'[q].st = "running" => req'[q].epoch = req[q].epoch]_vars
    BY StepKeptEpoch DEF KeepsEpochs
  <1> QED
    BY <1>1, TypeInvHolds, PTL DEF Spec, KeptEpoch
=============================================================================
