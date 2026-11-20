------------------------ MODULE ConvergenceReceive1 -------------------------
(***************************************************************************)
(* Part 1 of `StepReceive`: shared command-pop helpers and Cases 1-4       *)
(* (noop/ignored, `prepare`, `switch`, `commit`).                          *)
(***************************************************************************)
EXTENDS ConvergenceBase

USE Assumptions DEF Design

ReceiveCommon(l) ==
    /\ cmds[l] # << >>
    /\ cmds' = [cmds EXCEPT ![l] = Tail(@)]
    /\ UNCHANGED <<daemonVars, hellos, exits, faults, pos, installed, ran, misrun,
                   rolledAt, rolledGens, req, route, served, role, misread, late, rolled>>

LEMMA ReceiveCommonProps ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l)
  PROVE  /\ IsSeq(cmds[l]) /\ Len(cmds[l]) \in Nat \ {0}
         /\ Head(cmds[l]) = cmds[l][1]
         /\ DOMAIN cmds' = Launches
         /\ (\A l2 \in Launches : l2 # l => cmds'[l2] = cmds[l2])
         /\ IsSeq(cmds'[l]) /\ Len(cmds'[l]) = Len(cmds[l]) - 1
         /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j] = cmds[l][j + 1])
         /\ next # 1
  <1>1. IsSeq(cmds[l]) /\ cmds[l] # << >>
    BY DEF IndInv, TypeInv, ReceiveCommon
  <1>2. /\ Len(cmds[l]) \in Nat \ {0}
        /\ Head(cmds[l]) = cmds[l][1]
        /\ IsSeq(Tail(cmds[l]))
        /\ Len(Tail(cmds[l])) = Len(cmds[l]) - 1
        /\ \A j \in 1..(Len(cmds[l]) - 1) : Tail(cmds[l])[j] = cmds[l][j + 1]
    BY <1>1, IsSeqTail
  <1>3. next # 1
    BY <1>1 DEF IndInv, DaemonInv, PreApplyInv
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv, TypeInv, ReceiveCommon

-----------------------------------------------------------------------------
(* Case 1: only cmds[l] pops, nothing else changes.                        *)

THEOREM StepReceiveNoop ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         UNCHANGED <<eng, reports, stream, graph, released, switching, pages>>,
         LET m == Head(cmds[l])  e == eng[l]
         IN ~(Alive(l) /\ m.k = "switch" /\ e.gst = "prepared" /\ e.next = m.g)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1>2. /\ IsSeq(cmds[l]) /\ Len(cmds[l]) \in Nat \ {0}
        /\ Head(cmds[l]) = cmds[l][1]
        /\ DOMAIN cmds' = Launches
        /\ (\A l2 \in Launches : l2 # l => cmds'[l2] = cmds[l2])
        /\ IsSeq(cmds'[l]) /\ Len(cmds'[l]) = Len(cmds[l]) - 1
        /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j] = cmds[l][j + 1])
        /\ next # 1
    BY ReceiveCommonProps
  <1>3. TypeInv'
    BY <1>0, <1>2 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
  <1>4. StreamInv' /\ PageInv' /\ ReqInv'
    <2>1. UNCHANGED <<stream, eng, installed, switching, pos, graph, released, misrun, ran,
                      misread, pages, req>>
      BY DEF ReceiveCommon
    <2> QED
      BY <2>1, StreamKept, PageKept, ReqKept DEF IndInv
  <1>5. CommitInv'
    BY <1>0, <1>2 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
  <1>6. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv
      BY <1>0 DEF DaemonInv
    <2>0. UNCHANGED <<d, next, hellos, reports, exits, eng, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY DEF ReceiveCommon, daemonVars
    <2>1. PreApplyInv'
      BY <2>0a, <1>2, <2>0 DEF PreApplyInv
    <2>2. NoGenInv'
      BY <2>0a, <1>2, <2>0 DEF NoGenInv
    <2>3. ExitInv'
      BY <2>0a, <2>0 DEF ExitInv, Dead, ExitedLife
    <2>4. EpochPlanInv'
      BY <2>0a, <1>2, <2>0 DEF EpochPlanInv, Dead, IdleLife
    <2>5. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>0. (\A l2 \in GN : l2 \in Launches) /\ (\A w \in Worlds : w \in Launches)
        BY Assumptions DEF Sizes, PlanOk, Worlds
      <3>1. l \in GN
        <4>1. \A l2 \in Launches \ GN : cmds[l2] = << >>
          BY <2>0a DEF GenPlanInv
        <4>2. cmds[l] # << >>
          BY DEF ReceiveCommon
        <4> QED
          BY <4>1, <4>2
      <3>2. ~(d.active /\ d.u.phase \in {"switching", "trial"} /\ Alive(l) /\ eng[l].gst = "prepared")
        <4> SUFFICES ASSUME d.active, d.u.phase \in {"switching", "trial"}, Alive(l), eng[l].gst = "prepared"
                     PROVE  FALSE
          OBVIOUS
        <4>1. eng[l].next = 2
          BY <2>0a, <3>1 DEF GenPlanInv
        <4>2. cmds[l] # << >> /\ cmds[l][1].k = "switch" /\ cmds[l][1].g = 2
          BY <2>0a, <3>1 DEF GenPlanInv
        <4> QED
          BY <4>1, <4>2, <1>2
      <3>3. \A l2 \in Launches : GenDone(l2) => GenDone(l2)'
        BY <1>2, <2>0 DEF GenDone, Alive
      <3>4. \A l2 \in GN :
              /\ eng'[l2].numbered \in {1, 2}
              /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
              /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
              /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
              /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                    eng'[l2].next = 2 /\ eng'[l2].numbered = 2
        BY <2>0a, <3>0, <1>2, <2>0 DEF GenPlanInv
      <3>5. d'.active /\ d'.u.phase = "preparing" =>
              \A l2 \in GN :
                /\ Len(cmds'[l2]) <= 1
                /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "prepare"
                /\ eng'[l2].numbered = 2 => cmds'[l2] = << >>
                /\ eng'[l2].gst \in {"steady", "preparing", "prepared"}
        <4> SUFFICES ASSUME d.active, d.u.phase = "preparing", NEW l2 \in GN
                     PROVE  /\ Len(cmds'[l2]) <= 1
                            /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "prepare"
                            /\ eng'[l2].numbered = 2 => cmds'[l2] = << >>
                            /\ eng'[l2].gst \in {"steady", "preparing", "prepared"}
          BY <2>0
        <4>1. l2 \in Launches
          BY <3>0
        <4> QED
          BY <2>0a, <1>2, <2>0, <4>1 DEF GenPlanInv, ReceiveCommon
      <3>6. d'.active /\ d'.u.phase \in {"switching", "trial"} =>
              \A l2 \in GN :
                /\ eng'[l2].numbered = 2
                /\ (Alive(l2)' /\ eng'[l2].gst = "prepared") =>
                      /\ cmds'[l2] # << >> /\ cmds'[l2][1].k = "switch" /\ cmds'[l2][1].g = 2
                      /\ \A j \in 2..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                /\ (Alive(l2)' /\ eng'[l2].gst # "prepared") =>
                      /\ eng'[l2].gst \in {"switching", "trial", "steady"}
                      /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                /\ ~Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k \in {"switch", "rollback"}
        <4> SUFFICES ASSUME d.active, d.u.phase \in {"switching", "trial"}, NEW l2 \in GN
                     PROVE  /\ eng'[l2].numbered = 2
                            /\ (Alive(l2)' /\ eng'[l2].gst = "prepared") =>
                                  /\ cmds'[l2] # << >> /\ cmds'[l2][1].k = "switch" /\ cmds'[l2][1].g = 2
                                  /\ \A j \in 2..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                            /\ (Alive(l2)' /\ eng'[l2].gst # "prepared") =>
                                  /\ eng'[l2].gst \in {"switching", "trial", "steady"}
                                  /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                            /\ ~Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k \in {"switch", "rollback"}
          BY <2>0
        <4>1. l2 \in Launches
          BY <3>0
        <4> QED
          BY <2>0a, <3>2, <1>2, <2>0, <4>1 DEF GenPlanInv, Alive
      <3>7. (next' = 2 /\ ~d'.active /\ rolledGens' # {}) =>
              /\ \A l2 \in GN : eng'[l2].numbered = 2 /\ (Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback")
              /\ \A w \in Worlds :
                    /\ \A k \in rolledAt'[w]..(Len(stream'[w]) - 1) : \A b \in Buckets : GraphAt(stream'[w], k)[b] = 1
                    /\ Alive(w)' =>
                          /\ eng'[w].gst = "steady" /\ eng'[w].gen = 1 /\ eng'[w].next = 0
                          /\ \A j \in 1..Len(cmds'[w]) : cmds'[w][j].k = "rollback"
                          /\ \A b \in Buckets : GraphAt(stream'[w], Len(stream'[w]))[b] = 1
        BY <2>0a, <3>0, <1>2, <2>0 DEF GenPlanInv, Alive
      <3> QED
        BY <2>0a, <3>0, <3>1, <3>3, <3>4, <3>5, <3>6, <3>7, <1>2, <2>0 DEF GenPlanInv, Alive
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF DaemonInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

-----------------------------------------------------------------------------
(* Case 2: prepare.                                                        *)

THEOREM StepReceivePrepare ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         Alive(l), Head(cmds[l]).k = "prepare", eng[l].life = "serving", eng[l].gst = "steady",
         eng' = [eng EXCEPT ![l].gst = "preparing", ![l].next = eng[l].numbered + 1,
                            ![l].numbered = eng[l].numbered + 1],
         UNCHANGED <<reports, stream, graph, released, switching, pages>>
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE e == eng[l]
  <1>2. /\ IsSeq(cmds[l]) /\ Len(cmds[l]) \in Nat \ {0}
        /\ Head(cmds[l]) = cmds[l][1]
        /\ DOMAIN cmds' = Launches
        /\ (\A l2 \in Launches : l2 # l => cmds'[l2] = cmds[l2])
        /\ IsSeq(cmds'[l]) /\ Len(cmds'[l]) = Len(cmds[l]) - 1
        /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j] = cmds[l][j + 1])
        /\ next # 1
    BY ReceiveCommonProps
  <1>3. ~(Len(Plan) = 0 \/ Plan[1].form = "epoch") /\ Len(Plan) = 1 /\ Plan[1].form = "generation"
    <2>1. ~(Len(Plan) = 0 \/ Plan[1].form = "epoch")
      BY <1>0, <1>2 DEF DaemonInv, NoGenInv
    <2> QED
      BY <2>1, Assumptions DEF Sizes, PlanOk
  <1> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>4. /\ l \in GN /\ e.numbered = 1 /\ e.gen = 1
        /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j].k # "prepare")
        /\ (d.active => d.u.phase = "preparing" /\ cmds'[l] = << >>)
        /\ ~(next = 2 /\ ~d.active /\ rolledGens # {})
    <2>0. GenPlanInv
      BY <1>0 DEF DaemonInv
    <2>1. l \in GN
      <3>1. \A l2 \in Launches \ GN : cmds[l2] = << >>
        BY <2>0, <1>3 DEF GenPlanInv
      <3>2. cmds[l] # << >>
        BY DEF ReceiveCommon
      <3> QED
        BY <3>1, <3>2
    <2>2. e.numbered = 1 /\ e.gen = 1
      <3>1. e.numbered \in {1, 2}
            /\ (e.numbered = 1 => e.gen = 1)
            /\ (e.numbered = 2 => \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "prepare")
        BY <2>0, <1>3, <2>1 DEF GenPlanInv
      <3>2. 1 \in 1..Len(cmds[l]) /\ cmds[l][1].k = "prepare"
        BY <1>2
      <3> QED
        BY <3>1, <3>2
    <2>3. \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k # "prepare"
      <3> SUFFICES ASSUME NEW j \in 1..Len(cmds'[l]) PROVE cmds'[l][j].k # "prepare"
        OBVIOUS
      <3>1. 1 \in 1..Len(cmds[l]) /\ j + 1 \in 1..Len(cmds[l]) /\ 1 # j + 1
            /\ cmds[l][1].k = "prepare" /\ cmds'[l][j] = cmds[l][j + 1]
        BY <1>2
      <3> QED
        BY <2>0, <1>3, <2>1, <3>1 DEF GenPlanInv
    <2>4. d.active => d.u.phase = "preparing" /\ cmds'[l] = << >>
      <3> SUFFICES ASSUME d.active PROVE d.u.phase = "preparing" /\ cmds'[l] = << >>
        OBVIOUS
      <3>1. d.u.phase = "preparing"
        <4> SUFFICES ASSUME d.u.phase \in {"switching", "trial"} PROVE FALSE
          BY <1>0 DEF TypeInv, DaemonInv, ExitInv, Phases, Ended
        <4>1. e.numbered = 2
          BY <2>0, <1>3, <2>1 DEF GenPlanInv
        <4> QED
          BY <2>2, <4>1
      <3>2. Len(cmds[l]) <= 1
        BY <2>0, <1>3, <2>1, <3>1 DEF GenPlanInv
      <3>3. Len(cmds'[l]) = 0
        BY <1>2, <3>2
      <3> QED
        BY <3>1, <3>3, <1>2, IsSeqEmptyEquiv
    <2>5. ~(next = 2 /\ ~d.active /\ rolledGens # {})
      <3> SUFFICES ASSUME next = 2, ~d.active, rolledGens # {} PROVE FALSE
        OBVIOUS
      <3>1. e.numbered = 2
        BY <2>0, <1>3, <2>1 DEF GenPlanInv
      <3> QED
        BY <2>2, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>5. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = e.life /\ eng'[l].gst = "preparing" /\ eng'[l].gen = 1
        /\ eng'[l].next = 2 /\ eng'[l].numbered = 2
        /\ eng'[l].whole = e.whole /\ eng'[l].shrink = e.shrink /\ eng'[l].helloed = e.helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1, <1>4 DEF EngShape
  <1>6. TypeInv'
    <2>1. \A l2 \in Launches :
            /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
            /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
            /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
      <3> SUFFICES ASSUME NEW l2 \in Launches
                   PROVE  /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
                          /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
                          /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
        OBVIOUS
      <3> QED
        BY <1>0, <1>5 DEF TypeInv, GStates
    <2> QED
      BY <1>0, <1>2, <1>5, <2>1 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
  <1>7. StreamInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3>0. WorldStreamInv(w) /\ w \in Launches
        BY <1>0 DEF StreamInv, Worlds
      <3>1. CASE w = l
        <4>1. (\A b \in Buckets : GraphAt(stream[w], Len(stream[w]))[b] = 1)
              /\ (\A x \in ReleasedAt(stream[w], Len(stream[w])) : x \in Nat /\ x <= 1)
              /\ 1 \notin ReleasedAt(stream[w], Len(stream[w]))
          BY <3>0, <3>1, <1>4 DEF WorldStreamInv
        <4>2. \A x \in ReleasedAt(stream[w], Len(stream[w])) : x < 2 /\ x \in Nat /\ x <= 2
          BY <4>1
        <4> QED
          BY <3>0, <4>1, <4>2, <3>1, <1>4, <1>5 DEF WorldStreamInv, ReceiveCommon
      <3>2. CASE w # l
        BY <3>0, <3>2, <1>5 DEF WorldStreamInv, ReceiveCommon
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>0, <2>1 DEF StreamInv, ReceiveCommon
  <1>8. CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. CommitInv'
      BY <1>0, <1>2 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
    <2>2. PageInv'
      BY PageKept DEF IndInv, ReceiveCommon
    <2>3. ReqInv'
      BY <1>0, <1>5 DEF ReqInv, Expected, ReceiveCommon
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>9. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, hellos, reports, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY DEF ReceiveCommon, daemonVars
    <2>1. PreApplyInv'
      BY <2>0a, <1>2, <2>0 DEF PreApplyInv
    <2>2. NoGenInv'
      BY <2>0a, <1>3, <2>0 DEF NoGenInv
    <2>3. EpochPlanInv'
      BY <2>0a, <1>3, <2>0 DEF EpochPlanInv
    <2>4. ExitInv'
      BY <2>0a, <1>5, <2>0 DEF ExitInv, Dead, ExitedLife
    <2>5. GenPlanInv'
      <3>0. (\A l2 \in GN : l2 \in Launches) /\ (\A w \in Worlds : w \in Launches)
        BY <1>3, Assumptions DEF Sizes, PlanOk, Worlds
      <3>1. \A l2 \in Launches : Alive(l2)' <=> Alive(l2)
        BY <1>5 DEF Alive
      <3>2. d.active =>
              /\ (\A i \in 1..Len(reports) :
                    reports[i].k = "report" /\ reports[i].launch = l => reports[i].r.k # "prepared")
              /\ (\A i \in d.u.acked : i \in DOMAIN p.nodes => p.nodes[i].launch # l)
        <4> SUFFICES ASSUME d.active
                     PROVE  /\ (\A i \in 1..Len(reports) :
                                  reports[i].k = "report" /\ reports[i].launch = l => reports[i].r.k # "prepared")
                            /\ (\A i \in d.u.acked : i \in DOMAIN p.nodes => p.nodes[i].launch # l)
          OBVIOUS
        <4>1. d.u.phase = "preparing"
          BY <1>4
        <4>2. \A i \in 1..Len(reports) :
                reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "prepared" =>
                   eng[reports[i].launch].numbered = 2
          BY <2>0a, <1>3, <4>1 DEF GenPlanInv
        <4>3. \A i \in d.u.acked : i \in DOMAIN p.nodes => eng[p.nodes[i].launch].numbered = 2
          BY <2>0a, <1>3, <4>1 DEF GenPlanInv
        <4> QED
          BY <1>4, <4>2, <4>3
      <3>3. \A l2 \in GN :
              /\ eng'[l2].numbered \in {1, 2}
              /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
              /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
              /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
              /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                    eng'[l2].next = 2 /\ eng'[l2].numbered = 2
        BY <2>0a, <3>0, <1>2, <1>3, <1>4, <1>5 DEF GenPlanInv
      <3>4. d'.active =>
              /\ \A l2 \in GN : eng'[l2].gen = 1
              /\ d'.u.phase = "preparing"
              /\ \A l2 \in GN :
                    /\ Len(cmds'[l2]) <= 1
                    /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "prepare"
                    /\ eng'[l2].numbered = 2 => cmds'[l2] = << >>
                    /\ eng'[l2].gst \in {"steady", "preparing", "prepared"}
              /\ \A i \in 1..Len(reports') :
                    reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared" =>
                       \A rl \in Launches : rl = reports'[i].launch =>
                         eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared")
              /\ \A i \in d'.u.acked : i \in DOMAIN p.nodes =>
                    eng'[p.nodes[i].launch].numbered = 2
                    /\ (Alive(p.nodes[i].launch)' => eng'[p.nodes[i].launch].gst = "prepared")
        <4> SUFFICES ASSUME d.active
                     PROVE  /\ \A l2 \in GN : eng'[l2].gen = 1
                            /\ d.u.phase = "preparing"
                            /\ \A l2 \in GN :
                                  /\ Len(cmds'[l2]) <= 1
                                  /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "prepare"
                                  /\ eng'[l2].numbered = 2 => cmds'[l2] = << >>
                                  /\ eng'[l2].gst \in {"steady", "preparing", "prepared"}
                            /\ \A i \in 1..Len(reports) :
                                  reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "prepared" =>
                                     \A rl \in Launches : rl = reports[i].launch =>
                                       eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared")
                            /\ \A i \in d.u.acked : i \in DOMAIN p.nodes =>
                                  eng'[p.nodes[i].launch].numbered = 2
                                  /\ (Alive(p.nodes[i].launch)' => eng'[p.nodes[i].launch].gst = "prepared")
          BY <2>0
        <4> QED
          BY <2>0a, <3>0, <3>1, <3>2, <1>2, <1>3, <1>4, <1>5 DEF GenPlanInv
      <3> QED
        BY <2>0a, <3>0, <3>3, <3>4, <1>2, <1>3, <1>4, <1>5, <2>0 DEF GenPlanInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF DaemonInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9 DEF IndInv

-----------------------------------------------------------------------------
(* Case 3: switch.                                                         *)

THEOREM StepReceiveSwitch ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         Alive(l), Head(cmds[l]).k = "switch", eng[l].gst = "prepared", eng[l].next = Head(cmds[l]).g,
         IF IsHead(l)
         THEN /\ eng' = [eng EXCEPT ![l].gst = "switching", ![l].whole = FALSE]
              /\ Job(l, [k |-> "policy", g |-> Head(cmds[l]).g])
              /\ switching' = [switching EXCEPT ![l] = {}]
              /\ UNCHANGED <<reports, graph, released, pages>>
         ELSE /\ eng' = [eng EXCEPT ![l].gst = "trial"]
              /\ Report(l, [k |-> "switched", g |-> Head(cmds[l]).g])
              /\ UNCHANGED <<stream, graph, released, switching, pages>>
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE m == Head(cmds[l])
             e == eng[l]
  <1>2. /\ IsSeq(cmds[l]) /\ Len(cmds[l]) \in Nat \ {0}
        /\ m = cmds[l][1]
        /\ DOMAIN cmds' = Launches
        /\ (\A l2 \in Launches : l2 # l => cmds'[l2] = cmds[l2])
        /\ IsSeq(cmds'[l]) /\ Len(cmds'[l]) = Len(cmds[l]) - 1
        /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j] = cmds[l][j + 1])
        /\ next # 1
    BY ReceiveCommonProps
  <1>3. ~(Len(Plan) = 0 \/ Plan[1].form = "epoch") /\ Len(Plan) = 1 /\ Plan[1].form = "generation"
    <2>1. ~(Len(Plan) = 0 \/ Plan[1].form = "epoch")
      BY <1>0, <1>2 DEF DaemonInv, NoGenInv
    <2> QED
      BY <2>1, Assumptions DEF Sizes, PlanOk
  <1> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>4. /\ l \in GN /\ (d.active => d.u.phase \in {"switching", "trial"})
        /\ ~(next = 2 /\ ~d.active /\ rolledGens # {})
        /\ (d.active => \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "rollback")
    <2>0. GenPlanInv
      BY <1>0 DEF DaemonInv
    <2>1. l \in GN
      <3>1. \A l2 \in Launches \ GN : cmds[l2] = << >>
        BY <2>0, <1>3 DEF GenPlanInv
      <3>2. cmds[l] # << >>
        BY DEF ReceiveCommon
      <3> QED
        BY <3>1, <3>2
    <2>2. d.active => d.u.phase \in {"switching", "trial"}
      <3> SUFFICES ASSUME d.active, d.u.phase = "preparing" PROVE FALSE
        BY <1>0 DEF TypeInv, DaemonInv, ExitInv, Phases, Ended
      <3>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "prepare"
        BY <2>0, <1>3, <2>1 DEF GenPlanInv
      <3> QED
        BY <3>1, <1>2
    <2>3. ~(next = 2 /\ ~d.active /\ rolledGens # {})
      <3> SUFFICES ASSUME next = 2, ~d.active, rolledGens # {} PROVE FALSE
        OBVIOUS
      <3>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
        BY <2>0, <1>3, <2>1 DEF GenPlanInv
      <3> QED
        BY <3>1, <1>2
    <2>4. d.active => \A j \in 1..Len(cmds'[l]) : cmds'[l][j].k = "rollback"
      <3> SUFFICES ASSUME d.active, NEW j \in 1..Len(cmds'[l]) PROVE cmds'[l][j].k = "rollback"
        OBVIOUS
      <3>1. j + 1 \in 2..Len(cmds[l]) /\ cmds'[l][j] = cmds[l][j + 1]
        BY <1>2
      <3>2. \A j2 \in 2..Len(cmds[l]) : cmds[l][j2].k = "rollback"
        BY <2>0, <1>3, <2>1, <2>2 DEF GenPlanInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>5. CASE IsHead(l)
    <2> DEFINE job == [k |-> "policy", g |-> m.g]
               s == stream[l]
               L == Len(s)
    <2>1. /\ eng' = [eng EXCEPT ![l].gst = "switching", ![l].whole = FALSE]
          /\ stream' = [stream EXCEPT ![l] = Append(@, job)]
          /\ switching' = [switching EXCEPT ![l] = {}]
          /\ UNCHANGED <<reports, graph, released, pages>>
      BY <1>5 DEF Job
    <2>2. l \in Worlds /\ IsSeq(s) /\ L \in Nat
      BY <1>0, <1>5, IsSeqLen DEF TypeInv, IsHead
    <2>3. /\ DOMAIN stream' = Worlds
          /\ IsSeq(stream'[l]) /\ Len(stream'[l]) = L + 1
          /\ (\A i \in 1..L : stream'[l][i] = s[i])
          /\ stream'[l][L + 1] = job
          /\ \A w2 \in Worlds : w2 # l => stream'[w2] = stream[w2]
      <3>1. DOMAIN stream = Worlds
        BY <1>0 DEF TypeInv
      <3>2. DOMAIN stream' = Worlds /\ stream'[l] = Append(s, job)
            /\ \A w2 \in Worlds : w2 # l => stream'[w2] = stream[w2]
        BY <2>1, <2>2, <3>1
      <3> QED
        BY <2>2, <3>2, IsSeqAppend
    <2>4. /\ (\A k \in 0..L : GraphAt(stream'[l], k) = GraphAt(s, k))
          /\ (\A k \in 0..L : ReleasedAt(stream'[l], k) = ReleasedAt(s, k))
          /\ GraphAt(stream'[l], L + 1) = GraphAt(s, L)
          /\ ReleasedAt(stream'[l], L + 1) = ReleasedAt(s, L)
      <3>1. (\A k \in 0..L : GraphAt(stream'[l], k) = GraphAt(s, k))
            /\ (\A k \in 0..L : ReleasedAt(stream'[l], k) = ReleasedAt(s, k))
        BY <1>0, <2>1, <2>2, GraphAtAppend, ReleasedAtAppend DEF TypeInv
      <3>2. GraphAt(stream'[l], L + 1) = GraphStep(GraphAt(stream'[l], L), job)
        BY <2>2, <2>3, GraphAtSucc
      <3>3. ReleasedAt(stream'[l], L + 1) = ReleasedAt(stream'[l], L)
        BY <2>2, <2>3, ReleasedAtSucc
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3 DEF GraphStep
    <2>5. /\ DOMAIN eng' = Launches
          /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
          /\ EngShape(eng'[l])
          /\ eng'[l].life = e.life /\ eng'[l].gst = "switching" /\ eng'[l].gen = e.gen
          /\ eng'[l].next = e.next /\ eng'[l].numbered = e.numbered
          /\ eng'[l].whole = FALSE /\ eng'[l].shrink = e.shrink /\ eng'[l].helloed = e.helloed
      <3>1. DOMAIN eng = Launches /\ EngShape(eng[l])
        BY <1>0 DEF TypeInv
      <3> QED
        BY <2>1, <3>1 DEF EngShape
    <2>6. TypeInv'
      <3>0. \A l2 \in Launches :
              /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
              /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
              /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
        <4> SUFFICES ASSUME NEW l2 \in Launches
                     PROVE  /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
                            /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
                            /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
          OBVIOUS
        <4> QED
          BY <1>0, <2>5 DEF TypeInv, GStates
      <3>1. \A l2 \in Launches : pos'[l2] \in 1..(Len(stream'[Info[l2].head]) + 1)
        <4> SUFFICES ASSUME NEW l2 \in Launches PROVE pos'[l2] \in 1..(Len(stream'[Info[l2].head]) + 1)
          OBVIOUS
        <4>1a. Info[l2].head \in Worlds
          BY Assumptions DEF Sizes
        <4>1b. pos[l2] \in 1..(Len(stream[Info[l2].head]) + 1) /\ Len(stream[Info[l2].head]) \in Nat
          BY <1>0, <4>1a, IsSeqLen DEF TypeInv
        <4> QED
          BY <4>1a, <4>1b, <2>2, <2>3 DEF ReceiveCommon
      <3>2. \A w2 \in Worlds : rolledAt'[w2] \in 0..Len(stream'[w2])
        <4> SUFFICES ASSUME NEW w2 \in Worlds PROVE rolledAt'[w2] \in 0..Len(stream'[w2])
          OBVIOUS
        <4>1. rolledAt[w2] \in 0..Len(stream[w2]) /\ Len(stream[w2]) \in Nat
          BY <1>0, IsSeqLen DEF TypeInv
        <4> QED
          BY <4>1, <2>2, <2>3 DEF ReceiveCommon
      <3> QED
        BY <1>0, <1>2, <2>1, <2>2, <2>3, <2>5, <3>0, <3>1, <3>2 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
    <2>7. StreamInv'
      <3>1. WorldStreamInv(l)'
        <4>0. WorldStreamInv(l)
          BY <1>0, <2>2 DEF StreamInv
        <4>1. \A k \in 0..(L + 1), b \in Buckets : GraphAt(stream'[l], k)[b] \notin ReleasedAt(stream'[l], k)
          <5> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b \in Buckets
                       PROVE  GraphAt(stream'[l], k)[b] \notin ReleasedAt(stream'[l], k)
            OBVIOUS
          <5>1. CASE k \in 0..L
            BY <5>1, <2>4, <4>0 DEF WorldStreamInv
          <5>2. CASE k = L + 1
            BY <5>2, <2>2, <2>4, <4>0 DEF WorldStreamInv
          <5> QED
            BY <2>2, <5>1, <5>2
        <4>2. switching'[l] = {}
          BY <1>0, <2>1, <2>2 DEF TypeInv
        <4>3. \A i \in 1..(L + 1) :
                /\ stream'[l][i].k = "bucket" =>
                      stream'[l][i].b \in Buckets /\ \A r \in RanksOf(l) : <<stream'[l][i].b, stream'[l][i].g>> \in installed'[r]
                /\ stream'[l][i].k = "rollback" =>
                      \A r \in RanksOf(l), b \in Buckets : <<b, stream'[l][i].kept>> \in installed'[r]
                /\ stream'[l][i].k = "batch" => stream'[l][i].b \in Buckets
          <5> SUFFICES ASSUME NEW i \in 1..(L + 1)
                       PROVE  /\ stream'[l][i].k = "bucket" =>
                                    stream'[l][i].b \in Buckets /\ \A r \in RanksOf(l) : <<stream'[l][i].b, stream'[l][i].g>> \in installed'[r]
                              /\ stream'[l][i].k = "rollback" =>
                                    \A r \in RanksOf(l), b \in Buckets : <<b, stream'[l][i].kept>> \in installed'[r]
                              /\ stream'[l][i].k = "batch" => stream'[l][i].b \in Buckets
            OBVIOUS
          <5>1. CASE i \in 1..L
            BY <5>1, <2>3, <4>0 DEF WorldStreamInv, ReceiveCommon
          <5>2. CASE i = L + 1
            BY <5>2, <2>3
          <5> QED
            BY <2>2, <5>1, <5>2
        <4> QED
          BY <4>0, <4>1, <4>2, <4>3, <2>2, <2>3, <2>4, <2>5 DEF WorldStreamInv, ReceiveCommon
      <3>2. \A w2 \in Worlds : w2 # l => WorldStreamInv(w2)'
        <4> SUFFICES ASSUME NEW w2 \in Worlds, w2 # l PROVE WorldStreamInv(w2)'
          OBVIOUS
        <4>0. WorldStreamInv(w2) /\ w2 \in Launches /\ switching'[w2] = switching[w2]
          BY <1>0, <2>1 DEF StreamInv, Worlds, TypeInv
        <4> QED
          BY <4>0, <2>3, <2>5 DEF WorldStreamInv, ReceiveCommon
      <3>3. \A r \in Launches :
              /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
              /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
              /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
        <4> SUFFICES ASSUME NEW r \in Launches
                     PROVE  /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
                            /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
                            /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
          OBVIOUS
        <4>1a. Info[r].head \in Worlds
          BY Assumptions DEF Sizes
        <4>1b. pos[r] - 1 \in 0..Len(stream[Info[r].head])
          BY <1>0, <4>1a, IsSeqLen DEF TypeInv
        <4> QED
          BY <4>1a, <4>1b, <1>0, <2>1, <2>3, <2>4 DEF StreamInv, ReceiveCommon
      <3>4. \A x \in ran' :
              /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
              /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
        <4> SUFFICES ASSUME NEW x \in ran
                     PROVE  /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
                            /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
          BY DEF ReceiveCommon
        <4>1. x[1] \in Worlds /\ x[2] \in 1..Len(stream[x[1]]) /\ stream[x[1]][x[2]].k = "batch"
              /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]
          BY <1>0 DEF StreamInv
        <4>2. x[1] = l => x[2] \in 1..L /\ x[2] - 1 \in 0..L
          BY <4>1, <2>2
        <4> QED
          BY <4>1, <4>2, <2>2, <2>3, <2>4
      <3> QED
        BY <1>0, <3>1, <3>2, <3>3, <3>4 DEF StreamInv, ReceiveCommon
    <2>8. CommitInv' /\ PageInv' /\ ReqInv'
      <3>1. CommitInv'
        BY <1>0, <1>2, <2>2, <2>3 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
      <3>2. PageInv'
        BY <2>1, PageKept DEF IndInv, ReceiveCommon
      <3>3. ReqInv'
        BY <1>0, <2>1, <2>5 DEF ReqInv, Expected, ReceiveCommon
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>9. DaemonInv'
      <3>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
        BY <1>0 DEF DaemonInv, TypeInv
      <3>0. UNCHANGED <<d, next, hellos, reports, exits, ran, rolledAt, rolledGens, late, rolled>>
        BY <2>1 DEF ReceiveCommon, daemonVars
      <3>1. PreApplyInv'
        BY <3>0a, <1>2, <3>0 DEF PreApplyInv
      <3>2. NoGenInv'
        BY <3>0a, <1>3, <3>0 DEF NoGenInv
      <3>3. EpochPlanInv'
        BY <3>0a, <1>3, <3>0 DEF EpochPlanInv
      <3>4. ExitInv'
        BY <3>0a, <2>5, <3>0 DEF ExitInv, Dead, ExitedLife
      <3>5. GenPlanInv'
        <4>0. \A l2 \in GN : l2 \in Launches
          BY <1>3, Assumptions DEF Sizes, PlanOk
        <4>1. \A l2 \in Launches : (Alive(l2)' <=> Alive(l2)) /\ (GenDone(l2) => GenDone(l2)')
          <5> SUFFICES ASSUME NEW l2 \in Launches
                       PROVE  (Alive(l2)' <=> Alive(l2)) /\ (GenDone(l2) => GenDone(l2)')
            OBVIOUS
          <5> QED
            BY <1>2, <2>5 DEF Alive, GenDone
        <4>2. \A l2 \in GN :
                /\ eng'[l2].numbered \in {1, 2}
                /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                      eng'[l2].next = 2 /\ eng'[l2].numbered = 2
          BY <3>0a, <4>0, <1>2, <1>3, <2>5 DEF GenPlanInv
        <4>3. d'.active =>
                /\ \A l2 \in GN : eng'[l2].gen = 1
                /\ d'.u.phase \in {"switching", "trial"}
                /\ \A l2 \in GN :
                      /\ eng'[l2].numbered = 2
                      /\ (Alive(l2)' /\ eng'[l2].gst = "prepared") =>
                            /\ cmds'[l2] # << >> /\ cmds'[l2][1].k = "switch" /\ cmds'[l2][1].g = 2
                            /\ \A j \in 2..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                      /\ (Alive(l2)' /\ eng'[l2].gst # "prepared") =>
                            /\ eng'[l2].gst \in {"switching", "trial", "steady"}
                            /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                      /\ ~Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k \in {"switch", "rollback"}
                /\ \A i \in 1..Len(reports') :
                      reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back" =>
                         \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)'
                /\ d'.u.back =>
                      \A i \in d'.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'
          <5> SUFFICES ASSUME d.active
                       PROVE  /\ \A l2 \in GN : eng'[l2].gen = 1
                              /\ d.u.phase \in {"switching", "trial"}
                              /\ \A l2 \in GN :
                                    /\ eng'[l2].numbered = 2
                                    /\ (Alive(l2)' /\ eng'[l2].gst = "prepared") =>
                                          /\ cmds'[l2] # << >> /\ cmds'[l2][1].k = "switch" /\ cmds'[l2][1].g = 2
                                          /\ \A j \in 2..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                                    /\ (Alive(l2)' /\ eng'[l2].gst # "prepared") =>
                                          /\ eng'[l2].gst \in {"switching", "trial", "steady"}
                                          /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                                    /\ ~Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k \in {"switch", "rollback"}
                              /\ \A i \in 1..Len(reports) :
                                    reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "rolled_back" =>
                                       \A rl \in Launches : rl = reports[i].launch => GenDone(rl)'
                              /\ d.u.back =>
                                    \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'
            BY <3>0
          <5>1. \A l2 \in GN :
                  /\ eng'[l2].gen = 1
                  /\ eng'[l2].numbered = 2
                  /\ (Alive(l2)' /\ eng'[l2].gst = "prepared") =>
                        /\ cmds'[l2] # << >> /\ cmds'[l2][1].k = "switch" /\ cmds'[l2][1].g = 2
                        /\ \A j \in 2..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                  /\ (Alive(l2)' /\ eng'[l2].gst # "prepared") =>
                        /\ eng'[l2].gst \in {"switching", "trial", "steady"}
                        /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                  /\ ~Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k \in {"switch", "rollback"}
            <6> SUFFICES ASSUME NEW l2 \in GN
                         PROVE  /\ eng'[l2].gen = 1
                                /\ eng'[l2].numbered = 2
                                /\ (Alive(l2)' /\ eng'[l2].gst = "prepared") =>
                                      /\ cmds'[l2] # << >> /\ cmds'[l2][1].k = "switch" /\ cmds'[l2][1].g = 2
                                      /\ \A j \in 2..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                                /\ (Alive(l2)' /\ eng'[l2].gst # "prepared") =>
                                      /\ eng'[l2].gst \in {"switching", "trial", "steady"}
                                      /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                                /\ ~Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k \in {"switch", "rollback"}
              OBVIOUS
            <6>1. CASE l2 = l
              BY <6>1, <3>0a, <4>0, <4>1, <1>2, <1>3, <1>4, <2>5 DEF GenPlanInv
            <6>2. CASE l2 # l
              BY <6>2, <3>0a, <4>0, <4>1, <1>2, <1>3, <1>4, <2>5 DEF GenPlanInv
            <6> QED
              BY <6>1, <6>2
          <5>2. /\ (\A i \in 1..Len(reports) :
                      reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "rolled_back" =>
                         \A rl \in Launches : rl = reports[i].launch => GenDone(rl)')
                /\ (d.u.back =>
                      \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)')
            BY <3>0a, <4>0, <4>1, <1>3, <1>4 DEF GenPlanInv
          <5> QED
            BY <1>4, <5>1, <5>2
        <4>4. \A l2 \in Launches \ GN :
                /\ cmds'[l2] = << >>
                /\ eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0 /\ eng'[l2].numbered = 1
                /\ (l2 \in Worlds => \A k \in 0..Len(stream'[l2]) : \A b \in Buckets : GraphAt(stream'[l2], k)[b] = 1)
          BY <3>0a, <1>2, <1>3, <1>4, <2>3, <2>5 DEF GenPlanInv
        <4> QED
          BY <3>0a, <4>0, <4>2, <4>3, <4>4, <1>3, <1>4, <3>0 DEF GenPlanInv
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5 DEF DaemonInv
    <2> QED
      BY <2>6, <2>7, <2>8, <2>9 DEF IndInv
  <1>6. CASE ~IsHead(l)
    <2> DEFINE rep == [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> [k |-> "switched", g |-> m.g]]
    <2>1. /\ eng' = [eng EXCEPT ![l].gst = "trial"]
          /\ reports' = Append(reports, rep)
          /\ UNCHANGED <<stream, graph, released, switching, pages>>
          /\ l \notin Worlds
      BY <1>6 DEF Report, IsHead, Worlds
    <2>2. IsSeq(reports) /\ Len(reports) \in Nat
      BY <1>0, IsSeqLen DEF TypeInv
    <2>3. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
          /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
          /\ reports'[Len(reports) + 1] = rep
          /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "switched"
      BY <2>1, <2>2, IsSeqAppend
    <2>4. /\ DOMAIN eng' = Launches
          /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
          /\ EngShape(eng'[l])
          /\ eng'[l].life = e.life /\ eng'[l].gst = "trial" /\ eng'[l].gen = e.gen
          /\ eng'[l].next = e.next /\ eng'[l].numbered = e.numbered
          /\ eng'[l].whole = e.whole /\ eng'[l].shrink = e.shrink /\ eng'[l].helloed = e.helloed
      <3>1. DOMAIN eng = Launches /\ EngShape(eng[l])
        BY <1>0 DEF TypeInv
      <3> QED
        BY <2>1, <3>1 DEF EngShape
    <2>5. TypeInv'
      <3>0. \A l2 \in Launches :
              /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
              /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
              /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
        <4> SUFFICES ASSUME NEW l2 \in Launches
                     PROVE  /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
                            /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
                            /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
          OBVIOUS
        <4> QED
          BY <1>0, <2>4 DEF TypeInv, GStates
      <3> QED
        BY <1>0, <1>2, <2>1, <2>3, <2>4, <3>0 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
    <2>6. StreamInv'
      <3>1. \A w \in Worlds : WorldStreamInv(w)'
        <4> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
          OBVIOUS
        <4>0. WorldStreamInv(w) /\ w \in Launches /\ w # l
          BY <1>0, <2>1 DEF StreamInv, Worlds
        <4> QED
          BY <4>0, <2>1, <2>4 DEF WorldStreamInv, ReceiveCommon
      <3> QED
        BY <1>0, <2>1, <3>1 DEF StreamInv, ReceiveCommon
    <2>7. CommitInv' /\ PageInv' /\ ReqInv'
      <3>1. CommitInv'
        BY <1>0, <1>2, <2>1 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
      <3>2. PageInv'
        BY <2>1, PageKept DEF IndInv, ReceiveCommon
      <3>3. ReqInv'
        BY <1>0, <2>1, <2>4 DEF ReqInv, Expected, ReceiveCommon
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>8. DaemonInv'
      <3>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
        BY <1>0 DEF DaemonInv, TypeInv
      <3>0. UNCHANGED <<d, next, hellos, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
        BY <2>1 DEF ReceiveCommon, daemonVars
      <3>1. PreApplyInv'
        BY <3>0a, <1>2, <3>0 DEF PreApplyInv
      <3>2. NoGenInv'
        BY <3>0a, <1>3, <3>0 DEF NoGenInv
      <3>3. EpochPlanInv'
        BY <3>0a, <1>3, <3>0 DEF EpochPlanInv
      <3>4. ExitInv'
        BY <3>0a, <2>2, <2>3, <2>4, <3>0 DEF ExitInv, Dead, ExitedLife
      <3>5. GenPlanInv'
        <4>0. \A l2 \in GN : l2 \in Launches
          BY <1>3, Assumptions DEF Sizes, PlanOk
        <4>1. \A l2 \in Launches : (Alive(l2)' <=> Alive(l2)) /\ (GenDone(l2) => GenDone(l2)')
          <5> SUFFICES ASSUME NEW l2 \in Launches
                       PROVE  (Alive(l2)' <=> Alive(l2)) /\ (GenDone(l2) => GenDone(l2)')
            OBVIOUS
          <5> QED
            BY <1>2, <2>4 DEF Alive, GenDone
        <4>2. \A l2 \in GN :
                /\ eng'[l2].numbered \in {1, 2}
                /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                      eng'[l2].next = 2 /\ eng'[l2].numbered = 2
          BY <3>0a, <4>0, <1>2, <1>3, <2>4 DEF GenPlanInv
        <4>3. \A i \in 1..Len(reports') :
                /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                    /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back" =>
                      \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
          BY <3>0a, <4>0, <4>1, <1>3, <2>2, <2>3 DEF GenPlanInv
        <4>4. d'.active =>
                /\ \A l2 \in GN : eng'[l2].gen = 1
                /\ d'.u.phase \in {"switching", "trial"}
                /\ \A l2 \in GN :
                      /\ eng'[l2].numbered = 2
                      /\ (Alive(l2)' /\ eng'[l2].gst = "prepared") =>
                            /\ cmds'[l2] # << >> /\ cmds'[l2][1].k = "switch" /\ cmds'[l2][1].g = 2
                            /\ \A j \in 2..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                      /\ (Alive(l2)' /\ eng'[l2].gst # "prepared") =>
                            /\ eng'[l2].gst \in {"switching", "trial", "steady"}
                            /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                      /\ ~Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k \in {"switch", "rollback"}
                /\ d'.u.back =>
                      \A i \in d'.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'
          <5> SUFFICES ASSUME d.active
                       PROVE  /\ \A l2 \in GN : eng'[l2].gen = 1
                              /\ d.u.phase \in {"switching", "trial"}
                              /\ \A l2 \in GN :
                                    /\ eng'[l2].numbered = 2
                                    /\ (Alive(l2)' /\ eng'[l2].gst = "prepared") =>
                                          /\ cmds'[l2] # << >> /\ cmds'[l2][1].k = "switch" /\ cmds'[l2][1].g = 2
                                          /\ \A j \in 2..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                                    /\ (Alive(l2)' /\ eng'[l2].gst # "prepared") =>
                                          /\ eng'[l2].gst \in {"switching", "trial", "steady"}
                                          /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback"
                                    /\ ~Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k \in {"switch", "rollback"}
                              /\ d.u.back =>
                                    \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'
            BY <3>0
          <5> QED
            BY <3>0a, <4>0, <4>1, <1>2, <1>3, <1>4, <2>4 DEF GenPlanInv
        <4> QED
          BY <3>0a, <4>0, <4>2, <4>3, <4>4, <1>2, <1>3, <1>4, <2>4, <3>0 DEF GenPlanInv
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5 DEF DaemonInv
    <2> QED
      BY <2>5, <2>6, <2>7, <2>8 DEF IndInv
  <1> QED
    BY <1>5, <1>6

-----------------------------------------------------------------------------
(* Case 4: commit.                                                         *)

THEOREM StepReceiveCommit ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         Alive(l), Head(cmds[l]).k = "commit", eng[l].gst = "trial",
         eng' = [eng EXCEPT ![l].gst = "steady", ![l].gen = eng[l].next, ![l].next = 0],
         IF IsHead(l)
         THEN Job(l, [k |-> "release", g |-> eng[l].gen])
         ELSE UNCHANGED stream,
         UNCHANGED <<reports, graph, released, switching, pages>>
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE e == eng[l]
  <1>2. /\ IsSeq(cmds[l]) /\ Len(cmds[l]) \in Nat \ {0}
        /\ Head(cmds[l]) = cmds[l][1]
        /\ DOMAIN cmds' = Launches
        /\ (\A l2 \in Launches : l2 # l => cmds'[l2] = cmds[l2])
        /\ IsSeq(cmds'[l]) /\ Len(cmds'[l]) = Len(cmds[l]) - 1
        /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j] = cmds[l][j + 1])
        /\ next # 1
    BY ReceiveCommonProps
  <1>3. ~(Len(Plan) = 0 \/ Plan[1].form = "epoch") /\ Len(Plan) = 1 /\ Plan[1].form = "generation"
    <2>1. ~(Len(Plan) = 0 \/ Plan[1].form = "epoch")
      BY <1>0, <1>2 DEF DaemonInv, NoGenInv
    <2> QED
      BY <2>1, Assumptions DEF Sizes, PlanOk
  <1>3b. CommitDecided
    BY <1>0, <1>2 DEF CommitInv
  <1> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>4. l \in GN /\ ~d.active /\ ~(next = 2 /\ ~d.active /\ rolledGens # {})
    <2>0. GenPlanInv
      BY <1>0 DEF DaemonInv
    <2>1. l \in GN
      <3>1. \A l2 \in Launches \ GN : cmds[l2] = << >>
        BY <2>0, <1>3 DEF GenPlanInv
      <3>2. cmds[l] # << >>
        BY DEF ReceiveCommon
      <3> QED
        BY <3>1, <3>2
    <2>2. ~d.active
      <3> SUFFICES ASSUME d.active PROVE FALSE
        OBVIOUS
      <3>1. d.u.phase \in {"preparing", "switching", "trial"}
        BY <1>0 DEF TypeInv, DaemonInv, ExitInv, Phases, Ended
      <3>2. CASE d.u.phase = "preparing"
        <4>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "prepare"
          BY <2>0, <1>3, <2>1, <3>2 DEF GenPlanInv
        <4> QED
          BY <4>1, <1>2
      <3>3. CASE d.u.phase \in {"switching", "trial"}
        <4>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
          BY <2>0, <1>3, <2>1, <3>3 DEF GenPlanInv
        <4> QED
          BY <4>1, <1>2
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>3. ~(next = 2 /\ ~d.active /\ rolledGens # {})
      <3> SUFFICES ASSUME next = 2, ~d.active, rolledGens # {} PROVE FALSE
        OBVIOUS
      <3>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
        BY <2>0, <1>3, <2>1 DEF GenPlanInv
      <3> QED
        BY <3>1, <1>2
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>5. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = e.life /\ eng'[l].gst = "steady" /\ eng'[l].gen = 2
        /\ eng'[l].next = 0 /\ eng'[l].numbered = 2
        /\ eng'[l].whole = e.whole /\ eng'[l].shrink = e.shrink /\ eng'[l].helloed = e.helloed
        /\ e.next = 2 /\ e.numbered = 2
    <2>1. e.next = 2 /\ e.numbered = 2
      BY <1>0, <1>3, <1>4 DEF DaemonInv, GenPlanInv
    <2>2. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1, <2>2 DEF EngShape
  <1>5b. \A l2 \in Launches :
           /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
           /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
           /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
    <2> SUFFICES ASSUME NEW l2 \in Launches
                 PROVE  /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
                        /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
                        /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
      OBVIOUS
    <2> QED
      BY <1>0, <1>5 DEF TypeInv, GStates
  <1>6. CASE IsHead(l)
    <2> DEFINE job == [k |-> "release", g |-> e.gen]
               s == stream[l]
               L == Len(s)
    <2>1. stream' = [stream EXCEPT ![l] = Append(@, job)]
      BY <1>6 DEF Job
    <2>2. l \in Worlds /\ IsSeq(s) /\ L \in Nat
      BY <1>0, <1>6, IsSeqLen DEF TypeInv, IsHead
    <2>3. /\ DOMAIN stream' = Worlds
          /\ IsSeq(stream'[l]) /\ Len(stream'[l]) = L + 1
          /\ (\A i \in 1..L : stream'[l][i] = s[i])
          /\ stream'[l][L + 1] = job
          /\ \A w2 \in Worlds : w2 # l => stream'[w2] = stream[w2]
      <3>1. DOMAIN stream = Worlds
        BY <1>0 DEF TypeInv
      <3>2. DOMAIN stream' = Worlds /\ stream'[l] = Append(s, job)
            /\ \A w2 \in Worlds : w2 # l => stream'[w2] = stream[w2]
        BY <2>1, <2>2, <3>1
      <3> QED
        BY <2>2, <3>2, IsSeqAppend
    <2>4. /\ (\A k \in 0..L : GraphAt(stream'[l], k) = GraphAt(s, k))
          /\ (\A k \in 0..L : ReleasedAt(stream'[l], k) = ReleasedAt(s, k))
          /\ GraphAt(stream'[l], L + 1) = GraphAt(s, L)
          /\ ReleasedAt(stream'[l], L + 1) = ReleasedAt(s, L) \cup {e.gen}
      <3>1. (\A k \in 0..L : GraphAt(stream'[l], k) = GraphAt(s, k))
            /\ (\A k \in 0..L : ReleasedAt(stream'[l], k) = ReleasedAt(s, k))
        BY <1>0, <2>1, <2>2, GraphAtAppend, ReleasedAtAppend DEF TypeInv
      <3>2. GraphAt(stream'[l], L + 1) = GraphStep(GraphAt(stream'[l], L), job)
        BY <2>2, <2>3, GraphAtSucc
      <3>3. ReleasedAt(stream'[l], L + 1) = ReleasedAt(stream'[l], L) \cup {e.gen}
        BY <2>2, <2>3, ReleasedAtSucc
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3 DEF GraphStep
    <2>5. TypeInv'
      <3>1. \A l2 \in Launches : pos'[l2] \in 1..(Len(stream'[Info[l2].head]) + 1)
        <4> SUFFICES ASSUME NEW l2 \in Launches PROVE pos'[l2] \in 1..(Len(stream'[Info[l2].head]) + 1)
          OBVIOUS
        <4>1a. Info[l2].head \in Worlds
          BY Assumptions DEF Sizes
        <4>1b. pos[l2] \in 1..(Len(stream[Info[l2].head]) + 1) /\ Len(stream[Info[l2].head]) \in Nat
          BY <1>0, <4>1a, IsSeqLen DEF TypeInv
        <4> QED
          BY <4>1a, <4>1b, <2>2, <2>3 DEF ReceiveCommon
      <3>2. \A w2 \in Worlds : rolledAt'[w2] \in 0..Len(stream'[w2])
        <4> SUFFICES ASSUME NEW w2 \in Worlds PROVE rolledAt'[w2] \in 0..Len(stream'[w2])
          OBVIOUS
        <4>1. rolledAt[w2] \in 0..Len(stream[w2]) /\ Len(stream[w2]) \in Nat
          BY <1>0, IsSeqLen DEF TypeInv
        <4> QED
          BY <4>1, <2>2, <2>3 DEF ReceiveCommon
      <3> QED
        BY <1>0, <1>2, <1>5, <1>5b, <2>2, <2>3, <3>1, <3>2 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
    <2>6. StreamInv'
      <3>1. WorldStreamInv(l)'
        <4>0. WorldStreamInv(l)
          BY <1>0, <2>2 DEF StreamInv
        <4>1. e.gen < e.next /\ (\A b \in Buckets : GraphAt(s, L)[b] = e.next)
              /\ (\A b \in Buckets, r \in RanksOf(l) : <<b, e.next>> \in installed[r])
              /\ (\A x \in ReleasedAt(s, L) : x < e.next)
              /\ (\A x \in ReleasedAt(s, L) : x \in Nat /\ x <= e.numbered)
          BY <4>0 DEF WorldStreamInv
        <4>1b. e.gen \in Nat /\ e.next = 2 /\ e.numbered = 2
          BY <1>0, <1>5 DEF TypeInv
        <4>2. e.next \notin ReleasedAt(stream'[l], L + 1)
              /\ \A x \in ReleasedAt(stream'[l], L + 1) : x \in Nat /\ x <= e.numbered
          BY <4>1, <4>1b, <2>4
        <4>3. \A k \in 0..(L + 1), b \in Buckets : GraphAt(stream'[l], k)[b] \notin ReleasedAt(stream'[l], k)
          <5> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b \in Buckets
                       PROVE  GraphAt(stream'[l], k)[b] \notin ReleasedAt(stream'[l], k)
            OBVIOUS
          <5>1. CASE k \in 0..L
            BY <5>1, <2>4, <4>0 DEF WorldStreamInv
          <5>2. CASE k = L + 1
            BY <5>2, <2>4, <4>1, <4>2
          <5> QED
            BY <2>2, <5>1, <5>2
        <4> QED
          BY <4>0, <4>1, <4>2, <4>3, <1>5, <2>2, <2>3, <2>4 DEF WorldStreamInv, ReceiveCommon
      <3>2. \A w2 \in Worlds : w2 # l => WorldStreamInv(w2)'
        <4> SUFFICES ASSUME NEW w2 \in Worlds, w2 # l PROVE WorldStreamInv(w2)'
          OBVIOUS
        <4>0. WorldStreamInv(w2) /\ w2 \in Launches
          BY <1>0 DEF StreamInv, Worlds
        <4> QED
          BY <4>0, <1>5, <2>3 DEF WorldStreamInv, ReceiveCommon
      <3>3. \A r \in Launches :
              /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
              /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
              /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
        <4> SUFFICES ASSUME NEW r \in Launches
                     PROVE  /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
                            /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
                            /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
          OBVIOUS
        <4>1a. Info[r].head \in Worlds
          BY Assumptions DEF Sizes
        <4>1b. pos[r] - 1 \in 0..Len(stream[Info[r].head])
          BY <1>0, <4>1a, IsSeqLen DEF TypeInv
        <4> QED
          BY <4>1a, <4>1b, <1>0, <2>3, <2>4 DEF StreamInv, ReceiveCommon
      <3>4. \A x \in ran' :
              /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
              /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
        <4> SUFFICES ASSUME NEW x \in ran
                     PROVE  /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
                            /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
          BY DEF ReceiveCommon
        <4>1. x[1] \in Worlds /\ x[2] \in 1..Len(stream[x[1]]) /\ stream[x[1]][x[2]].k = "batch"
              /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]
          BY <1>0 DEF StreamInv
        <4>2. x[1] = l => x[2] \in 1..L /\ x[2] - 1 \in 0..L
          BY <4>1, <2>2
        <4> QED
          BY <4>1, <4>2, <2>2, <2>3, <2>4
      <3> QED
        BY <1>0, <3>1, <3>2, <3>3, <3>4 DEF StreamInv, ReceiveCommon
    <2>7. CommitInv' /\ PageInv' /\ ReqInv'
      <3>1. CommitInv'
        BY <1>0, <1>2, <1>3b, <2>2, <2>3 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
      <3>2. PageInv'
        BY PageKept DEF IndInv, ReceiveCommon
      <3>3. ReqInv'
        BY <1>0, <1>5 DEF ReqInv, Expected, ReceiveCommon
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>8. DaemonInv'
      <3>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
        BY <1>0 DEF DaemonInv, TypeInv
      <3>0. UNCHANGED <<d, next, hellos, reports, exits, ran, rolledAt, rolledGens, late, rolled>>
        BY DEF ReceiveCommon, daemonVars
      <3>1. PreApplyInv'
        BY <3>0a, <1>2, <3>0 DEF PreApplyInv
      <3>2. NoGenInv'
        BY <3>0a, <1>3, <3>0 DEF NoGenInv
      <3>3. EpochPlanInv'
        BY <3>0a, <1>3, <3>0 DEF EpochPlanInv
      <3>4. ExitInv'
        BY <3>0a, <1>5, <3>0 DEF ExitInv, Dead, ExitedLife
      <3>5. GenPlanInv'
        <4>0. \A l2 \in GN : l2 \in Launches
          BY <1>3, Assumptions DEF Sizes, PlanOk
        <4>1. \A l2 \in GN :
                /\ eng'[l2].numbered \in {1, 2}
                /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                      eng'[l2].next = 2 /\ eng'[l2].numbered = 2
          BY <3>0a, <4>0, <1>2, <1>3, <1>5 DEF GenPlanInv
        <4> QED
          BY <3>0a, <4>0, <4>1, <1>2, <1>3, <1>4, <1>5, <2>3, <3>0 DEF GenPlanInv
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5 DEF DaemonInv
    <2> QED
      BY <2>5, <2>6, <2>7, <2>8 DEF IndInv
  <1>7. CASE ~IsHead(l)
    <2>1. stream' = stream /\ l \notin Worlds
      BY <1>7 DEF IsHead, Worlds
    <2>2. TypeInv'
      BY <1>0, <1>2, <1>5, <1>5b, <2>1 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
    <2>3. StreamInv'
      <3>1. \A w \in Worlds : WorldStreamInv(w)'
        <4> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
          OBVIOUS
        <4>0. WorldStreamInv(w) /\ w \in Launches /\ w # l
          BY <1>0, <2>1 DEF StreamInv, Worlds
        <4> QED
          BY <4>0, <1>5, <2>1 DEF WorldStreamInv, ReceiveCommon
      <3> QED
        BY <1>0, <2>1, <3>1 DEF StreamInv, ReceiveCommon
    <2>4. CommitInv' /\ PageInv' /\ ReqInv'
      <3>1. CommitInv'
        BY <1>0, <1>2, <2>1 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
      <3>2. PageInv'
        BY PageKept DEF IndInv, ReceiveCommon
      <3>3. ReqInv'
        BY <1>0, <1>5 DEF ReqInv, Expected, ReceiveCommon
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>5. DaemonInv'
      <3>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
        BY <1>0 DEF DaemonInv, TypeInv
      <3>0. UNCHANGED <<d, next, hellos, reports, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
        BY <2>1 DEF ReceiveCommon, daemonVars
      <3>1. PreApplyInv'
        BY <3>0a, <1>2, <3>0 DEF PreApplyInv
      <3>2. NoGenInv'
        BY <3>0a, <1>3, <3>0 DEF NoGenInv
      <3>3. EpochPlanInv'
        BY <3>0a, <1>3, <3>0 DEF EpochPlanInv
      <3>4. ExitInv'
        BY <3>0a, <1>5, <3>0 DEF ExitInv, Dead, ExitedLife
      <3>5. GenPlanInv'
        <4>0. \A l2 \in GN : l2 \in Launches
          BY <1>3, Assumptions DEF Sizes, PlanOk
        <4>1. \A l2 \in GN :
                /\ eng'[l2].numbered \in {1, 2}
                /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                      eng'[l2].next = 2 /\ eng'[l2].numbered = 2
          BY <3>0a, <4>0, <1>2, <1>3, <1>5 DEF GenPlanInv
        <4> QED
          BY <3>0a, <4>0, <4>1, <1>2, <1>3, <1>4, <1>5, <3>0 DEF GenPlanInv
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5 DEF DaemonInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5 DEF IndInv
  <1> QED
    BY <1>6, <1>7
=============================================================================
