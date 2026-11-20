------------------------ MODULE ConvergenceDaemonBase ------------------------
(***************************************************************************)
(* Shared daemon-step helpers used by `ConvergenceDaemonGen`,              *)
(* `ConvergenceDaemonEpoch`, and `ConvergenceDaemon`: `Settle`, `Record`,  *)
(* `FirstIndex`, `NodeOf`, environment construction from `IndInv`, type    *)
(* and stream restoration from `EnvInv`, `Wake` event-sequence slicing,    *)
(* and the inactive-daemon `Wake` step.                                    *)
(***************************************************************************)
EXTENDS ConvergenceUpdater, ConvergenceActions

USE Assumptions DEF Design

-----------------------------------------------------------------------------
(* Basic record, settle, and sequence-lookup helpers.                      *)

LEMMA NoUpdateProps ==
  /\ UpdateShape(NoUpdate)
  /\ NoUpdate.phase \in Phases
  /\ NoUpdate.back \in BOOLEAN
  /\ NoUpdate.form \in {"generation", "epoch"}
  <1>1. UpdateShape(NoUpdate)
    BY DEF UpdateShape, NoUpdate
  <1>2. NoUpdate.phase \in Phases /\ NoUpdate.back \in BOOLEAN /\ NoUpdate.form \in {"generation", "epoch"}
    BY DEF NoUpdate, Phases
  <1> QED
    BY <1>1, <1>2

LEMMA RecordProp ==
  ASSUME NEW w, WorldShape(w), NEW e, NEW r
  PROVE  LET w1 == Record(w, e, r)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d.active = w.d.active /\ w1.d.u = w.d.u /\ w1.d.ended = w.d.ended
            /\ w1.d.unavailable = w.d.unavailable /\ w1.d.retire = w.d.retire
            /\ w1.d.trial = w.d.trial /\ w1.d.cur = w.d.cur /\ w1.d.revs = w.d.revs
  BY DEF Record, WorldShape, DaemonShape

LEMMA SetRecProp ==
  ASSUME NEW w, WorldShape(w), NEW e, NEW f, NEW v
  PROVE  LET w1 == SetRec(w, e, f, v)
         IN /\ WorldShape(w1) /\ w1.out = w.out /\ w1.refuse = w.refuse
            /\ w1.d.active = w.d.active /\ w1.d.u = w.d.u /\ w1.d.ended = w.d.ended
            /\ w1.d.unavailable = w.d.unavailable /\ w1.d.retire = w.d.retire
            /\ w1.d.trial = w.d.trial /\ w1.d.cur = w.d.cur /\ w1.d.revs = w.d.revs
  BY RecordProp DEF SetRec

LEMMA SettleProp ==
  ASSUME NEW w, WorldShape(w), IsSeq(w.d.ended),
         w.d.active => Len(w.d.ended) = 0
  PROVE  LET s == Settle(w)
         IN /\ WorldShape(s) /\ s.out = w.out /\ s.refuse = w.refuse
            /\ IsSeq(s.d.ended)
            /\ ((~w.d.active \/ ~Ended(w.d.u.phase)) => s = w)
            /\ ((w.d.active /\ Ended(w.d.u.phase)) =>
                  /\ ~s.d.active /\ ~s.d.trial /\ s.d.u = NoUpdate
                  /\ Len(s.d.ended) = 1 /\ s.d.ended[1] = <<w.d.u.n, w.d.u.phase>>
                  /\ s.d.ended # << >>
                  /\ s.d.retire = w.d.retire \cup w.d.u.retire)
  <1>1. CASE ~w.d.active \/ ~Ended(w.d.u.phase)
    BY <1>1 DEF Settle, U
  <1>2. CASE w.d.active /\ Ended(w.d.u.phase)
    <2>1. Len(w.d.ended) = 0 /\ Len(w.d.ended) # EndedKept
      BY <1>2 DEF EndedKept
    <2> DEFINE e1 == Append(w.d.ended, <<w.d.u.n, w.d.u.phase>>)
    <2>2. IsSeq(e1) /\ Len(e1) = 1 /\ e1[1] = <<w.d.u.n, w.d.u.phase>> /\ e1 # << >>
      BY <2>1, IsSeqAppend, IsSeqEmptyEquiv
    <2>3. Settle(w) = [w EXCEPT !.d.active = FALSE,
                                !.d.unavailable = IF w.d.u.phase = "rolled_back" /\ w.d.u.failed
                                                  THEN w.d.unavailable \cup {w.d.u.digest}
                                                  ELSE w.d.unavailable,
                                !.d.retire = w.d.retire \cup w.d.u.retire,
                                !.d.ended = e1, !.d.trial = FALSE, !.d.u = NoUpdate]
      BY <1>2, <2>1 DEF Settle, U
    <2> QED
      BY <1>2, <2>2, <2>3, NoUpdateProps DEF WorldShape, DaemonShape
  <1> QED
    BY <1>1, <1>2

LEMMA FirstIndexProp ==
  ASSUME NEW s, IsSeq(s), NEW P(_)
  PROVE  /\ FirstIndex(s, P) \in 0..Len(s)
         /\ (FirstIndex(s, P) = 0 => \A i \in 1..Len(s) : ~P(s[i]))
         /\ (FirstIndex(s, P) # 0 => FirstIndex(s, P) \in 1..Len(s) /\ P(s[FirstIndex(s, P)]))
  <1>0. Len(s) \in Nat /\ DOMAIN s = 1..Len(s)
    BY IsSeqLen
  <1>1. CASE ~\E i \in DOMAIN s : P(s[i])
    BY <1>0, <1>1 DEF FirstIndex
  <1>2. CASE \E i \in DOMAIN s : P(s[i])
    <2> DEFINE S == {i \in 1..Len(s) : P(s[i])}
    <2>1. S \subseteq Nat /\ S # {}
      BY <1>0, <1>2 DEF S
    <2>2. \E m \in S : \A y \in S : m <= y
      BY <2>1, NatSetHasMin
    <2>3. \E i \in DOMAIN s : P(s[i]) /\ \A j \in 1..(i - 1) : ~P(s[j])
      BY <1>0, <2>2 DEF S
    <2> QED
      BY <1>0, <1>2, <2>3 DEF FirstIndex
  <1> QED
    BY <1>1, <1>2

LEMMA NodeOfProp ==
  ASSUME NEW u, IsSeq(u.nodes), u.form = "epoch" => IsSeq(u.targets),
         NEW host, NEW launch
  PROVE  LET at == NodeOf(u, host, launch)
         IN /\ at.target \in BOOLEAN
            /\ (at.target => u.form = "epoch" /\ at.i \in 1..Len(u.targets)
                             /\ u.targets[at.i].host = host /\ u.targets[at.i].launch = launch)
            /\ (~at.target =>
                  /\ at.i \in 0..Len(u.nodes)
                  /\ (at.i # 0 => u.nodes[at.i].host = host /\ u.nodes[at.i].launch = launch))
  <1> DEFINE Match(x) == x.host = host /\ x.launch = launch
             t == IF u.form = "epoch" THEN FirstIndex(u.targets, Match) ELSE 0
             n == FirstIndex(u.nodes, Match)
  <1>0. IsSeq(u.nodes)
    OBVIOUS
  <1>1. n \in 0..Len(u.nodes) /\ (n # 0 => n \in 1..Len(u.nodes) /\ Match(u.nodes[n]))
    <2> HIDE DEF Match
    <2>1. /\ FirstIndex(u.nodes, Match) \in 0..Len(u.nodes)
          /\ (FirstIndex(u.nodes, Match) = 0 => \A i \in 1..Len(u.nodes) : ~Match(u.nodes[i]))
          /\ (FirstIndex(u.nodes, Match) # 0 => FirstIndex(u.nodes, Match) \in 1..Len(u.nodes) /\ Match(u.nodes[FirstIndex(u.nodes, Match)]))
      BY ONLY <1>0, FirstIndexProp, IsaM("blast")
    <2> QED
      BY ONLY <2>1
  <1>2. CASE u.form = "epoch"
    <2>1. IsSeq(u.targets)
      BY <1>2
    <2>2. t \in 0..Len(u.targets) /\ (t # 0 => t \in 1..Len(u.targets) /\ Match(u.targets[t]))
      <3> HIDE DEF Match
      <3>1. /\ FirstIndex(u.targets, Match) \in 0..Len(u.targets)
            /\ (FirstIndex(u.targets, Match) = 0 => \A i \in 1..Len(u.targets) : ~Match(u.targets[i]))
            /\ (FirstIndex(u.targets, Match) # 0 => FirstIndex(u.targets, Match) \in 1..Len(u.targets) /\ Match(u.targets[FirstIndex(u.targets, Match)]))
        BY ONLY FirstIndexProp, <2>1, IsaM("blast")
      <3> QED
        BY <1>2, <3>1
    <2> QED
      BY <1>1, <1>2, <2>2 DEF NodeOf, Match
  <1>3. CASE u.form # "epoch"
    <2>1. t = 0
      BY <1>3
    <2> QED
      BY <1>1, <1>3, <2>1 DEF NodeOf, Match
  <1> QED
    BY <1>2, <1>3

-----------------------------------------------------------------------------
(* Connecting IndInv and EnvInv across DaemonActsOn.                       *)

LEMMA StreamFromEnvGstEq ==
  ASSUME StreamInv,
         UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun>>,
         \A l \in Launches :
            /\ eng'[l].gst = eng[l].gst /\ eng'[l].gen = eng[l].gen
            /\ eng'[l].next = eng[l].next /\ eng'[l].numbered = eng[l].numbered
            /\ eng'[l].whole = eng[l].whole
  PROVE  StreamInv'
  BY DEF StreamInv, WorldStreamInv, Worlds

LEMMA Env0FromIndInv ==
  ASSUME IndInv, NEW xs, IsSeq(xs),
         \A i \in 1..Len(xs) : xs[i].k = "exit" /\ xs[i].launch \in Launches /\ ExitedLife(xs[i].launch)
  PROVE  EnvInv([cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> xs])
  <1> DEFINE env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> xs]
  <1>1. EnvType(env0)
    BY DEF IndInv, TypeInv, EnvType, EnvShape, ExitedLife
  <1>2. EnvPage(env0)
    BY DEF IndInv, PageInv, EnvPage
  <1>3. EnvReq(env0)
    BY DEF IndInv, ReqInv, EnvReq, Expected
  <1> QED
    BY <1>1, <1>2, <1>3 DEF EnvInv

LEMMA Env0RelaunchFromIndInv ==
  ASSUME IndInv, NEW rl \in Launches, eng[rl].life = "absent"
  PROVE  LET engines == [eng EXCEPT ![rl].life = "serving"]
             env0 == [cmds |-> cmds, eng |-> engines, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
         IN /\ EnvInv(env0)
            /\ \A l \in Launches :
                  /\ engines[l].gst = eng[l].gst /\ engines[l].gen = eng[l].gen
                  /\ engines[l].next = eng[l].next /\ engines[l].numbered = eng[l].numbered
                  /\ engines[l].whole = eng[l].whole
  <1> DEFINE engines == [eng EXCEPT ![rl].life = "serving"]
             env0 == [cmds |-> cmds, eng |-> engines, pages |-> pages, req |-> req, served |-> served, exits |-> exits]
  <1>1. DOMAIN engines = Launches /\ \A l \in Launches :
          /\ EngShape(engines[l]) /\ engines[l].life \in Lives /\ engines[l].gst \in GStates
          /\ engines[l].gen \in Nat \ {0} /\ engines[l].next \in Nat /\ engines[l].numbered \in Nat \ {0}
          /\ engines[l].whole \in BOOLEAN /\ engines[l].helloed \in BOOLEAN
          /\ engines[l].gst = eng[l].gst /\ engines[l].gen = eng[l].gen
          /\ engines[l].next = eng[l].next /\ engines[l].numbered = eng[l].numbered
          /\ engines[l].whole = eng[l].whole
          /\ (l # rl => engines[l] = eng[l])
          /\ engines[rl].life = "serving"
    <2>1. DOMAIN eng = Launches /\ DOMAIN engines = Launches
      BY DEF IndInv, TypeInv
    <2>2. engines[rl] = [eng[rl] EXCEPT !.life = "serving"]
          /\ \A l \in Launches : l # rl => engines[l] = eng[l]
      BY <2>1
    <2>2b. EngShape(eng[rl])
      BY DEF IndInv, TypeInv
    <2>3. EngShape(eng[rl]) /\ EngShape(engines[rl])
          /\ engines[rl].life = "serving" /\ "serving" \in Lives
          /\ engines[rl].gst = eng[rl].gst /\ engines[rl].gen = eng[rl].gen
          /\ engines[rl].next = eng[rl].next /\ engines[rl].numbered = eng[rl].numbered
          /\ engines[rl].whole = eng[rl].whole /\ engines[rl].helloed = eng[rl].helloed
      BY ONLY <2>2, <2>2b DEF EngShape, Lives
    <2> QED
      BY <2>1, <2>2, <2>3 DEF IndInv, TypeInv
  <1>2. \A i \in 1..Len(exits) :
          exits[i].k = "exit" /\ exits[i].launch \in Launches
          /\ engines[exits[i].launch].life \in {"stopped", "exited"}
    BY <1>1 DEF IndInv, DaemonInv, ExitInv, ExitedLife
  <1>3. EnvType(env0)
    <2>1. EnvShape(env0)
      BY DEF EnvShape
    <2>2. DOMAIN env0.cmds = Launches /\ (\A l \in Launches : IsSeq(env0.cmds[l]))
      BY DEF IndInv, TypeInv
    <2>3. DOMAIN env0.eng = Launches /\ \A l \in Launches :
            /\ EngShape(env0.eng[l]) /\ env0.eng[l].life \in Lives /\ env0.eng[l].gst \in GStates
            /\ env0.eng[l].gen \in Nat \ {0} /\ env0.eng[l].next \in Nat /\ env0.eng[l].numbered \in Nat \ {0}
            /\ env0.eng[l].whole \in BOOLEAN /\ env0.eng[l].helloed \in BOOLEAN
      BY <1>1
    <2>4. DOMAIN env0.pages = DOMAIN Pages0 /\ \A h \in DOMAIN Pages0 :
            DOMAIN env0.pages[h] = DOMAIN Pages0[h]
            /\ \A k \in DOMAIN Pages0[h] : PageShape(env0.pages[h][k]) /\ env0.pages[h][k].holder \in Requests \cup {0}
      BY DEF IndInv, TypeInv
    <2>5. DOMAIN env0.req = Requests /\ \A q \in Requests :
            ReqShape(env0.req[q]) /\ env0.req[q].st \in {"idle", "running", "migrating", "done"} /\ env0.req[q].keep \in BOOLEAN
      BY DEF IndInv, TypeInv
    <2>6. env0.served \in DOMAIN Seed \cup {0} /\ IsSeq(env0.exits)
          /\ \A i \in 1..Len(env0.exits) :
               env0.exits[i].k = "exit" /\ env0.exits[i].launch \in Launches
               /\ env0.eng[env0.exits[i].launch].life \in {"stopped", "exited"}
      BY <1>2 DEF IndInv, TypeInv
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF EnvType
  <1>4. EnvPage(env0)
    BY DEF IndInv, PageInv, EnvPage
  <1>5. EnvReq(env0)
    <2> SUFFICES ASSUME NEW q \in Requests, req[q].st = "running"
                 PROVE  /\ req[q].engine \in Launches
                        /\ req[q].host = Info[req[q].engine].host
                        /\ req[q].epoch = Info[req[q].engine].epoch
                        /\ req[q].host \in DOMAIN Pages0
                        /\ req[q].page \in DOMAIN Pages0[req[q].host]
                        /\ engines[req[q].engine].life \in {"serving", "draining"}
                        /\ req[q].epoch \in pages[req[q].host][req[q].page].owners
                        /\ pages[req[q].host][req[q].page].holder = q
                        /\ pages[req[q].host][req[q].page].content =
                              IF req[q].keep THEN Mixed ELSE Content(req[q].epoch)
      BY DEF EnvReq
    <2>1. req[q].engine # rl
      BY DEF IndInv, ReqInv
    <2> QED
      BY <1>1, <2>1 DEF IndInv, ReqInv, Expected
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5 DEF EnvInv

LEMMA DaemonTypeInv ==
  ASSUME TypeInv, NEW env, EnvType(env),
         DaemonShape(d'), d'.active \in BOOLEAN, d'.trial \in BOOLEAN,
         UpdateShape(d'.u), IsSeq(d'.ended),
         d'.u.phase \in Phases, d'.u.back \in BOOLEAN, d'.u.form \in {"generation", "epoch"},
         next' \in 1..(Len(Plan) + 1),
         IsSeq(hellos'), IsSeq(reports'),
         DOMAIN rolledAt' = Worlds, \A w \in Worlds : rolledAt'[w] \in 0..Len(stream[w]),
         rolled' \subseteq Launches,
         cmds' = env.cmds, eng' = env.eng, pages' = env.pages, req' = env.req,
         served' = env.served, exits' = env.exits,
         OutsideDaemon
  PROVE  TypeInv'
  <1>1. TypeOK'
    BY DEF TypeInv, TypeOK, OutsideDaemon
  <1>2. /\ DaemonShape(d') /\ d'.active \in BOOLEAN /\ d'.trial \in BOOLEAN
        /\ UpdateShape(d'.u) /\ IsSeq(d'.ended)
        /\ d'.u.phase \in Phases /\ d'.u.back \in BOOLEAN /\ d'.u.form \in {"generation", "epoch"}
        /\ DOMAIN cmds' = Launches /\ (\A l \in Launches : IsSeq(cmds'[l]))
        /\ IsSeq(hellos') /\ IsSeq(reports') /\ IsSeq(exits')
    BY DEF EnvType
  <1>3. DOMAIN eng' = Launches /\ \A l \in Launches :
          /\ EngShape(eng'[l]) /\ eng'[l].life \in Lives /\ eng'[l].gst \in GStates
          /\ eng'[l].gen \in Nat \ {0} /\ eng'[l].next \in Nat /\ eng'[l].numbered \in Nat \ {0}
          /\ eng'[l].whole \in BOOLEAN /\ eng'[l].helloed \in BOOLEAN
    BY DEF EnvType
  <1>4. /\ DOMAIN stream' = Worlds /\ (\A w \in Worlds : IsSeq(stream'[w]))
        /\ DOMAIN pos' = Launches /\ (\A l \in Launches : pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1))
        /\ DOMAIN graph' = Launches /\ (\A l \in Launches : DOMAIN graph'[l] = Buckets)
        /\ DOMAIN installed' = Launches /\ DOMAIN released' = Launches
        /\ DOMAIN switching' = Worlds /\ (\A w \in Worlds : switching'[w] \subseteq Buckets)
        /\ DOMAIN rolledAt' = Worlds /\ (\A w \in Worlds : rolledAt'[w] \in 0..Len(stream'[w]))
    BY DEF TypeInv, OutsideDaemon
  <1>5. /\ DOMAIN pages' = DOMAIN Pages0
        /\ \A h \in DOMAIN Pages0 :
              DOMAIN pages'[h] = DOMAIN Pages0[h]
              /\ \A k \in DOMAIN Pages0[h] : PageShape(pages'[h][k]) /\ pages'[h][k].holder \in Requests \cup {0}
        /\ DOMAIN req' = Requests
        /\ \A q \in Requests :
              ReqShape(req'[q]) /\ req'[q].st \in {"idle", "running", "migrating", "done"} /\ req'[q].keep \in BOOLEAN
        /\ DOMAIN route' = Replicas /\ (\A r \in Replicas : route'[r] \in DOMAIN Seed)
        /\ served' \in DOMAIN Seed \cup {0}
        /\ DOMAIN role' = Replicas /\ (\A r \in Replicas : role'[r] \in Roles)
        /\ rolled' \subseteq Launches
    BY DEF TypeInv, EnvType, OutsideDaemon
  <1> QED
    BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5 DEF TypeInv

-----------------------------------------------------------------------------
(* Wake event slicing and the inactive-daemon Wake step.                   *)

LEMMA WakeSliceProp ==
  ASSUME IndInv,
         NEW a \in 0..Len(hellos), NEW b \in 0..Len(reports), NEW c \in 0..Len(exits)
  PROVE  LET h1 == SubSeq(hellos, 1, a)
             r1 == SubSeq(reports, 1, b)
             x1 == SubSeq(exits, 1, c)
             es == h1 \o r1 \o x1
             h2 == SubSeq(hellos, a + 1, Len(hellos))
             r2 == SubSeq(reports, b + 1, Len(reports))
             x2 == SubSeq(exits, c + 1, Len(exits))
         IN /\ IsSeq(es) /\ IsSeq(h2) /\ IsSeq(r2) /\ IsSeq(x2)
            /\ \A i \in 1..Len(h2) : \E j \in 1..Len(hellos) : h2[i] = hellos[j]
            /\ \A i \in 1..Len(r2) : \E j \in 1..Len(reports) : r2[i] = reports[j]
            /\ \A i \in 1..Len(x2) : \E j \in 1..Len(exits) : x2[i] = exits[j]
            /\ \A i \in 1..Len(es) :
                  \/ (\E j \in 1..Len(hellos) : es[i] = hellos[j])
                  \/ (\E j \in 1..Len(reports) : es[i] = reports[j])
                  \/ (\E j \in 1..Len(exits) : es[i] = exits[j])
  <1> DEFINE h1 == SubSeq(hellos, 1, a)
             r1 == SubSeq(reports, 1, b)
             x1 == SubSeq(exits, 1, c)
             h2 == SubSeq(hellos, a + 1, Len(hellos))
             r2 == SubSeq(reports, b + 1, Len(reports))
             x2 == SubSeq(exits, c + 1, Len(exits))
  <1>0. IsSeq(hellos) /\ IsSeq(reports) /\ IsSeq(exits)
        /\ Len(hellos) \in Nat /\ Len(reports) \in Nat /\ Len(exits) \in Nat
    BY IsSeqLen DEF IndInv, TypeInv
  <1>1. IsSeq(h1) /\ (\A i \in 1..Len(h1) : h1[i] = hellos[i]) /\ Len(h1) = a
        /\ IsSeq(h2) /\ (\A i \in 1..Len(h2) : \E j \in 1..Len(hellos) : h2[i] = hellos[j])
    <2>1. 1 \in 1..(Len(hellos) + 1) /\ a \in 0..Len(hellos) /\ (a + 1) \in 1..(Len(hellos) + 1)
      BY <1>0
    <2>2. IsSeq(h1) /\ Len(h1) = (IF 1 <= a THEN a - 1 + 1 ELSE 0)
          /\ (\A i \in 1..Len(h1) : h1[i] = hellos[1 + i - 1])
      BY <1>0, <2>1, IsSeqSubSeq
    <2>3. IsSeq(h2) /\ Len(h2) = (IF a + 1 <= Len(hellos) THEN Len(hellos) - (a + 1) + 1 ELSE 0)
          /\ (\A i \in 1..Len(h2) : h2[i] = hellos[(a + 1) + i - 1])
      BY <1>0, <2>1, IsSeqSubSeq
    <2> QED
      BY <1>0, <2>2, <2>3
  <1>2. IsSeq(r1) /\ (\A i \in 1..Len(r1) : r1[i] = reports[i]) /\ Len(r1) = b
        /\ IsSeq(r2) /\ (\A i \in 1..Len(r2) : \E j \in 1..Len(reports) : r2[i] = reports[j])
    <2>1. 1 \in 1..(Len(reports) + 1) /\ b \in 0..Len(reports) /\ (b + 1) \in 1..(Len(reports) + 1)
      BY <1>0
    <2>2. IsSeq(r1) /\ Len(r1) = (IF 1 <= b THEN b - 1 + 1 ELSE 0)
          /\ (\A i \in 1..Len(r1) : r1[i] = reports[1 + i - 1])
      BY <1>0, <2>1, IsSeqSubSeq
    <2>3. IsSeq(r2) /\ Len(r2) = (IF b + 1 <= Len(reports) THEN Len(reports) - (b + 1) + 1 ELSE 0)
          /\ (\A i \in 1..Len(r2) : r2[i] = reports[(b + 1) + i - 1])
      BY <1>0, <2>1, IsSeqSubSeq
    <2> QED
      BY <1>0, <2>2, <2>3
  <1>3. IsSeq(x1) /\ (\A i \in 1..Len(x1) : x1[i] = exits[i]) /\ Len(x1) = c
        /\ IsSeq(x2) /\ (\A i \in 1..Len(x2) : \E j \in 1..Len(exits) : x2[i] = exits[j])
    <2>1. 1 \in 1..(Len(exits) + 1) /\ c \in 0..Len(exits) /\ (c + 1) \in 1..(Len(exits) + 1)
      BY <1>0
    <2>2. IsSeq(x1) /\ Len(x1) = (IF 1 <= c THEN c - 1 + 1 ELSE 0)
          /\ (\A i \in 1..Len(x1) : x1[i] = exits[1 + i - 1])
      BY <1>0, <2>1, IsSeqSubSeq
    <2>3. IsSeq(x2) /\ Len(x2) = (IF c + 1 <= Len(exits) THEN Len(exits) - (c + 1) + 1 ELSE 0)
          /\ (\A i \in 1..Len(x2) : x2[i] = exits[(c + 1) + i - 1])
      BY <1>0, <2>1, IsSeqSubSeq
    <2> QED
      BY <1>0, <2>2, <2>3
  <1>4. IsSeq(h1 \o r1) /\ Len(h1 \o r1) = a + b
        /\ \A i \in 1..(a + b) :
              (h1 \o r1)[i] = IF i <= a THEN h1[i] ELSE r1[i - a]
    BY <1>1, <1>2, IsSeqConcat
  <1>5. IsSeq((h1 \o r1) \o x1) /\ Len((h1 \o r1) \o x1) = a + b + c
        /\ \A i \in 1..(a + b + c) :
              ((h1 \o r1) \o x1)[i] = IF i <= a + b THEN (h1 \o r1)[i] ELSE x1[i - (a + b)]
    BY <1>3, <1>4, IsSeqConcat
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA InactiveWakeFoldProp ==
  ASSUME NEW w, NEW es, IsSeq(es),
         \A i \in 1..Len(es) : es[i].k = "report" => es[i].r.k # "room_wanted"
  PROVE  Fold(es, w, LAMBDA x, e : IF e.k = "report" THEN RefuseRoom(x, e.launch, e.r) ELSE x) = w
  <1> DEFINE Op(x, e) == IF e.k = "report" THEN RefuseRoom(x, e.launch, e.r) ELSE x
  <1>0a. IsSeq(es)
    OBVIOUS
  <1>0. Len(es) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(es) |-> IF i = 0 THEN w ELSE Op(f[i - 1], es[i])]
                 /\ Fold(es, w, Op) = f[Len(es)]
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>0a, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(es) |-> IF i = 0 THEN w ELSE Op(f[i - 1], es[i])]
                 /\ Fold(es, w, Op) = f[Len(es)]
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1a, IsaM("blast")
  <1> DEFINE Q(k) == k <= Len(es) => f[k] = w
  <1>2. Q(0)
    BY <1>0, <1>1 DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(es) PROVE f[k + 1] = w
      BY DEF Q
    <2>1. k <= Len(es) /\ f[k] = w /\ f[k + 1] = Op(f[k], es[k + 1])
      BY <1>0, <1>1 DEF Q
    <2>2. es[k + 1].k = "report" => es[k + 1].r.k # "room_wanted"
      BY <1>0
    <2> QED
      BY <2>1, <2>2 DEF Op, RefuseRoom
  <1>4. \A k \in Nat : Q(k)
    <2> HIDE DEF Q
    <2> QED
      BY ONLY <1>2, <1>3, NatInduction, IsaM("blast")
  <1>5. f[Len(es)] = w
    BY <1>0, <1>4 DEF Q
  <1>6. Fold(es, w, Op) = w
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>5, IsaM("blast")
  <1> QED
    BY ONLY <1>6, IsaM("blast") DEF Op

THEOREM StepWakeInactive ==
  ASSUME IndInv, ~d.active, Wake
  PROVE  IndInv' /\ KeptEpochAct
  <1>1. PICK a \in 0..Len(hellos), b \in 0..Len(reports), c \in 0..Len(exits) :
          /\ a + b + c \in 1..MaxEvents
          /\ DaemonActs([k |-> "advance",
                         events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)],
                        SubSeq(exits, c + 1, Len(exits)))
          /\ hellos' = SubSeq(hellos, a + 1, Len(hellos))
          /\ reports' = SubSeq(reports, b + 1, Len(reports))
          /\ UNCHANGED next /\ OutsideDaemon
    BY DEF Wake
  <1> DEFINE es == SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)
             xs == SubSeq(exits, c + 1, Len(exits))
             inp == [k |-> "advance", events |-> es]
  <1>2. /\ IsSeq(es) /\ IsSeq(hellos') /\ IsSeq(reports') /\ IsSeq(xs)
        /\ (\A i \in 1..Len(hellos') : \E j \in 1..Len(hellos) : hellos'[i] = hellos[j])
        /\ (\A i \in 1..Len(reports') : \E j \in 1..Len(reports) : reports'[i] = reports[j])
        /\ (\A i \in 1..Len(xs) : \E j \in 1..Len(exits) : xs[i] = exits[j])
        /\ (\A i \in 1..Len(es) :
              \/ (\E j \in 1..Len(hellos) : es[i] = hellos[j])
              \/ (\E j \in 1..Len(reports) : es[i] = reports[j])
              \/ (\E j \in 1..Len(exits) : es[i] = exits[j]))
    BY <1>1, WakeSliceProp
  <1>3. \A i \in 1..Len(es) : es[i].k = "report" => es[i].r.k # "room_wanted"
    BY <1>2 DEF IndInv, DaemonInv, ExitInv
  <1>4. PICK refuse \in SUBSET Refusals :
          LET act == Act(d, inp, refuse)
              env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> xs]
              env == Deliver(env0, act.out)
          IN /\ d' = act.d /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages
             /\ req' = env.req /\ served' = env.served /\ exits' = env.exits
             /\ rolledAt' = rolledAt /\ rolledGens' = rolledGens /\ rolled' = rolled
    BY <1>1 DEF DaemonActs, DaemonActsOn
  <1> DEFINE w0 == [d |-> d, out |-> << >>, refuse |-> refuse]
  <1>5. Act(d, inp, refuse) = w0
    <2>1. inp.k = "advance" /\ inp.events = es /\ inp.k \notin RevisionInputs
      BY DEF RevisionInputs
    <2>2. Act(d, inp, refuse) = AdvanceUpdater(w0, es)
      BY <2>1 DEF Act
    <2>2b. ~w0.d.active
      OBVIOUS
    <2>3. AdvanceUpdater(w0, es) =
            Fold(es, w0, LAMBDA x, e : IF e.k = "report" THEN RefuseRoom(x, e.launch, e.r) ELSE x)
      BY ONLY <2>2b, IsaM("auto") DEF AdvanceUpdater
    <2>3a. IsSeq(es)
      BY <1>2
    <2> QED
      BY ONLY <2>3a, <1>3, <2>2, <2>3, InactiveWakeFoldProp, IsaM("auto")
  <1>6. /\ d' = d /\ cmds' = cmds /\ eng' = eng /\ pages' = pages
        /\ req' = req /\ served' = served /\ exits' = xs
        /\ rolledAt' = rolledAt /\ rolledGens' = rolledGens /\ rolled' = rolled
    BY <1>4, <1>5, DeliverEmpty
  <1>7. TypeInv'
    <2> DEFINE env0 == [cmds |-> cmds, eng |-> eng, pages |-> pages, req |-> req, served |-> served, exits |-> xs]
    <2>1. EnvInv(env0)
      <3>1. \A i \in 1..Len(xs) : xs[i].k = "exit" /\ xs[i].launch \in Launches /\ ExitedLife(xs[i].launch)
        BY <1>2 DEF IndInv, DaemonInv, ExitInv
      <3> QED
        BY <1>2, <3>1, Env0FromIndInv
    <2>2. EnvType(env0) /\ cmds' = env0.cmds /\ eng' = env0.eng /\ pages' = env0.pages
          /\ req' = env0.req /\ served' = env0.served /\ exits' = env0.exits
      BY <1>6, <2>1 DEF EnvInv
    <2>3. DaemonShape(d') /\ d'.active \in BOOLEAN /\ d'.trial \in BOOLEAN
          /\ UpdateShape(d'.u) /\ IsSeq(d'.ended)
          /\ d'.u.phase \in Phases /\ d'.u.back \in BOOLEAN /\ d'.u.form \in {"generation", "epoch"}
          /\ next' \in 1..(Len(Plan) + 1)
          /\ DOMAIN rolledAt' = Worlds /\ (\A wd \in Worlds : rolledAt'[wd] \in 0..Len(stream[wd]))
          /\ rolled' \subseteq Launches
      BY <1>1, <1>6 DEF IndInv, TypeInv, TypeOK
    <2> QED
      BY <1>1, <1>2, <2>2, <2>3, DaemonTypeInv DEF IndInv
  <1>8. StreamInv' /\ CommitInv' /\ PageInv' /\ ReqInv'
    BY <1>1, <1>6, StreamKept, CommitKept, PageKept, ReqKept DEF IndInv, OutsideDaemon
  <1>9. DaemonInv'
    <2>1. PreApplyInv'
      BY <1>1, <1>2, <1>6 DEF IndInv, DaemonInv, PreApplyInv
    <2>2. NoGenInv'
      BY <1>1, <1>6 DEF IndInv, DaemonInv, NoGenInv, OutsideDaemon
    <2>3. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]
                 GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>0. GenPlanInv
        BY DEF IndInv, DaemonInv
      <3>1. ~d.active /\ ~d'.active /\ d' = d /\ next' = next /\ cmds' = cmds /\ eng' = eng
            /\ stream' = stream /\ ran' = ran /\ rolledAt' = rolledAt
            /\ rolledGens' = rolledGens /\ rolled' = rolled
        BY <1>1, <1>6 DEF OutsideDaemon
      <3>2a. \A j \in 1..Len(reports) :
               reports[j].k = "report" /\ reports[j].r.k = "prepared" => reports[j].r.g = 2
        BY <3>0 DEF GenPlanInv
      <3>2. \A i \in 1..Len(reports') :
              reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2
        BY ONLY <1>2, <3>2a
      <3>3. /\ rolled = {} /\ 1 \notin rolledGens
            /\ (\A l \in Launches \ GN :
                  /\ cmds[l] = << >>
                  /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
                  /\ (l \in Worlds => \A k \in 0..Len(stream[l]) : \A b \in Buckets : GraphAt(stream[l], k)[b] = 1))
            /\ (\A l \in GN :
                  /\ eng[l].numbered \in {1, 2}
                  /\ (eng[l].numbered = 1 => eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0)
                  /\ (eng[l].numbered = 2 => \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "prepare")
                  /\ (\A j1, j2 \in 1..Len(cmds[l]) : j1 # j2 /\ cmds[l][j1].k = "prepare" => cmds[l][j2].k # "prepare")
                  /\ (eng[l].gst \in {"preparing", "prepared", "switching", "trial"} =>
                        eng[l].next = 2 /\ eng[l].numbered = 2))
            /\ ((next = 2 /\ ~d.active /\ rolledGens # {}) =>
                  /\ (\A l \in GN : eng[l].numbered = 2 /\ (Alive(l) => \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"))
                  /\ (\A wd \in Worlds :
                        /\ (\A k \in rolledAt[wd]..(Len(stream[wd]) - 1) : \A b \in Buckets : GraphAt(stream[wd], k)[b] = 1)
                        /\ (Alive(wd) =>
                              /\ eng[wd].gst = "steady" /\ eng[wd].gen = 1 /\ eng[wd].next = 0
                              /\ (\A j \in 1..Len(cmds[wd]) : cmds[wd][j].k = "rollback")
                              /\ \A b \in Buckets : GraphAt(stream[wd], Len(stream[wd]))[b] = 1)))
            /\ (\A x \in ran : rolledAt[x[1]] # 0 /\ x[2] > rolledAt[x[1]] => x[4] \notin rolledGens)
        BY <3>0 DEF GenPlanInv
      <3>4. \A l : Alive(l)' <=> Alive(l)
        BY <3>1 DEF Alive
      <3> QED
        BY ONLY <3>1, <3>2, <3>3, <3>4 DEF GenPlanInv
    <2>4. EpochPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "epoch" PROVE EpochPlanInv'
        BY DEF EpochPlanInv
      <3>0. EpochPlanInv
        BY DEF IndInv, DaemonInv
      <3>1. ~d.active /\ ~d'.active /\ rolled' = rolled /\ eng' = eng
        BY <1>1, <1>6
      <3>2. \A l : Dead(l)' <=> Dead(l)
        BY <3>1 DEF Dead
      <3>3. /\ (\A l \in rolled : Info[l].kind = "target" /\ Dead(l))
            /\ (\A l \in Launches : Info[l].kind = "relaunch" /\ eng[l].life # "absent" =>
                  \E i \in DOMAIN Plan[1].nodes :
                    Plan[1].nodes[i].launch \in DOMAIN Relaunch /\ Relaunch[Plan[1].nodes[i].launch] = l)
        BY <3>0 DEF EpochPlanInv
      <3> QED
        BY ONLY <3>1, <3>2, <3>3 DEF EpochPlanInv
    <2>5. ExitInv'
      BY <1>1, <1>2, <1>6 DEF IndInv, DaemonInv, ExitInv, OutsideDaemon, Dead, ExitedLife
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5 DEF DaemonInv
  <1>10. KeptEpochAct
    BY <1>6 DEF KeptEpochAct
  <1> QED
    BY ONLY <1>7, <1>8, <1>9, <1>10 DEF IndInv

LEMMA UpdateFieldsMem ==
  /\ "n" \in UpdateFields /\ "form" \in UpdateFields /\ "digest" \in UpdateFields
  /\ "se" \in UpdateFields /\ "phase" \in UpdateFields /\ "back" \in UpdateFields
  /\ "failed" \in UpdateFields /\ "commitAsked" \in UpdateFields
  /\ "rollbackAsked" \in UpdateFields /\ "trialBegan" \in UpdateFields
  /\ "switchBegan" \in UpdateFields /\ "nodes" \in UpdateFields /\ "acked" \in UpdateFields
  /\ "tmods" \in UpdateFields /\ "te" \in UpdateFields /\ "launches" \in UpdateFields
  /\ "targets" \in UpdateFields /\ "build" \in UpdateFields /\ "parked" \in UpdateFields
  /\ "tserving" \in UpdateFields /\ "draining" \in UpdateFields /\ "drained" \in UpdateFields
  /\ "tdraining" \in UpdateFields /\ "tleft" \in UpdateFields /\ "prevStopped" \in UpdateFields
  /\ "prevExited" \in UpdateFields /\ "weightsKept" \in UpdateFields
  /\ "relaunchDue" \in UpdateFields /\ "claimed" \in UpdateFields /\ "keeps" \in UpdateFields
  /\ "recompute" \in UpdateFields /\ "complete" \in UpdateFields /\ "tlayouts" \in UpdateFields
  /\ "retire" \in UpdateFields /\ "bystanders" \in UpdateFields
  BY DEF UpdateFields
=============================================================================
