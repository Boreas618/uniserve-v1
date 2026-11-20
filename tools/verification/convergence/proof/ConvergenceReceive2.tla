------------------------ MODULE ConvergenceReceive2 -------------------------
(***************************************************************************)
(* Part 2 of `StepReceive`: Cases 5-9 (`rollback` early, `rollback` late,  *)
(* `promote`, `drain`, `grow`) and top-level `StepReceive`.                *)
(***************************************************************************)
EXTENDS ConvergenceReceive1

USE Assumptions DEF Design

-----------------------------------------------------------------------------
(* Case 5: rollback in preparing/prepared.                                 *)

THEOREM StepReceiveRollbackEarly ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         Alive(l), Head(cmds[l]).k = "rollback", eng[l].gst \in {"preparing", "prepared"},
         eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0],
         Report(l, [k |-> "rolled_back"]),
         UNCHANGED <<stream, graph, released, switching, pages>>
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE e == eng[l]
             rep == [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> [k |-> "rolled_back"]]
  <1>1. reports' = Append(reports, rep)
    BY DEF Report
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
  <1>4. l \in GN /\ ~d.active /\ ((next = 2 /\ ~d.active /\ rolledGens # {}) => l \notin Worlds)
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
        <4>1. CASE e.gst = "prepared"
          <5>1. cmds[l] # << >> /\ cmds[l][1].k = "switch"
            BY <2>0, <1>3, <2>1, <3>3, <4>1 DEF GenPlanInv
          <5> QED
            BY <5>1, <1>2
        <4>2. CASE e.gst = "preparing"
          <5>1. e.gst \in {"switching", "trial", "steady"}
            BY <2>0, <1>3, <2>1, <3>3, <4>2 DEF GenPlanInv
          <5> QED
            BY <5>1, <4>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>3. (next = 2 /\ ~d.active /\ rolledGens # {}) => l \notin Worlds
      <3> SUFFICES ASSUME next = 2, ~d.active, rolledGens # {}, l \in Worlds PROVE FALSE
        OBVIOUS
      <3>1. eng[l].gst = "steady"
        BY <2>0, <1>3 DEF GenPlanInv
      <3> QED
        BY <3>1
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>5. IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>6. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
        /\ reports'[Len(reports) + 1] = rep
        /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "rolled_back"
    BY <1>1, <1>5, IsSeqAppend
  <1>7. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = e.life /\ eng'[l].gst = "steady" /\ eng'[l].gen = e.gen
        /\ eng'[l].next = 0 /\ eng'[l].numbered = e.numbered
        /\ eng'[l].whole = e.whole /\ eng'[l].shrink = e.shrink /\ eng'[l].helloed = e.helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1 DEF EngShape
  <1>8. TypeInv'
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
        BY <1>0, <1>7 DEF TypeInv, GStates
    <2> QED
      BY <1>0, <1>2, <1>6, <1>7, <2>1 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
  <1>9. StreamInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3>0. WorldStreamInv(w)
        BY <1>0 DEF StreamInv
      <3>1. w \in Launches
        BY DEF Worlds
      <3> QED
        BY <3>0, <3>1, <1>7 DEF WorldStreamInv, ReceiveCommon
    <2> QED
      BY <1>0, <2>1 DEF StreamInv, ReceiveCommon
  <1>10. CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. CommitInv'
      BY <1>0, <1>2 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
    <2>2. PageInv'
      BY PageKept DEF IndInv, ReceiveCommon
    <2>3. ReqInv'
      BY <1>0, <1>7 DEF ReqInv, Expected, ReceiveCommon
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>11. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, hellos, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY DEF ReceiveCommon, daemonVars
    <2>1. PreApplyInv'
      BY <2>0a, <1>2, <2>0 DEF PreApplyInv
    <2>2. NoGenInv'
      BY <2>0a, <1>3, <2>0 DEF NoGenInv
    <2>3. EpochPlanInv'
      BY <2>0a, <1>3, <2>0 DEF EpochPlanInv
    <2>4. ExitInv'
      BY <2>0a, <1>5, <1>6, <1>7, <2>0 DEF ExitInv, Dead, ExitedLife
    <2>5. GenPlanInv'
      <3>1. \A l2 \in Launches \ GN : cmds'[l2] = << >> /\ eng'[l2].gst = "steady" /\ eng'[l2].gen = 1
                                      /\ eng'[l2].next = 0 /\ eng'[l2].numbered = 1
        BY <2>0a, <1>2, <1>3, <1>4, <1>7 DEF GenPlanInv
      <3>2. \A i \in 1..Len(reports') :
              reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2
        BY <2>0a, <1>3, <1>5, <1>6 DEF GenPlanInv
      <3>3. \A l2 \in GN :
              /\ eng'[l2].numbered \in {1, 2}
              /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
              /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
              /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
              /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                    eng'[l2].next = 2 /\ eng'[l2].numbered = 2
        <4> SUFFICES ASSUME NEW l2 \in GN
                     PROVE  /\ eng'[l2].numbered \in {1, 2}
                            /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                            /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                            /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                            /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                                  eng'[l2].next = 2 /\ eng'[l2].numbered = 2
          OBVIOUS
        <4>1. l2 \in Launches
          BY <1>3, Assumptions DEF Sizes, PlanOk
        <4> QED
          BY <2>0a, <1>2, <1>3, <1>7, <4>1 DEF GenPlanInv
      <3>4. (next' = 2 /\ ~d'.active /\ rolledGens' # {}) =>
              /\ \A l2 \in GN : eng'[l2].numbered = 2 /\ (Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback")
              /\ \A w \in Worlds :
                    /\ \A k \in rolledAt'[w]..(Len(stream'[w]) - 1) : \A b \in Buckets : GraphAt(stream'[w], k)[b] = 1
                    /\ Alive(w)' =>
                          /\ eng'[w].gst = "steady" /\ eng'[w].gen = 1 /\ eng'[w].next = 0
                          /\ \A j \in 1..Len(cmds'[w]) : cmds'[w][j].k = "rollback"
                          /\ \A b \in Buckets : GraphAt(stream'[w], Len(stream'[w]))[b] = 1
        <4> SUFFICES ASSUME next' = 2, ~d'.active, rolledGens' # {}
                     PROVE  /\ \A l2 \in GN : eng'[l2].numbered = 2 /\ (Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback")
                            /\ \A w \in Worlds :
                                  /\ \A k \in rolledAt'[w]..(Len(stream'[w]) - 1) : \A b \in Buckets : GraphAt(stream'[w], k)[b] = 1
                                  /\ Alive(w)' =>
                                        /\ eng'[w].gst = "steady" /\ eng'[w].gen = 1 /\ eng'[w].next = 0
                                        /\ \A j \in 1..Len(cmds'[w]) : cmds'[w][j].k = "rollback"
                                        /\ \A b \in Buckets : GraphAt(stream'[w], Len(stream'[w]))[b] = 1
          OBVIOUS
        <4>1. \A l2 \in GN : l2 \in Launches
          BY <1>3, Assumptions DEF Sizes, PlanOk
        <4>2. \A w \in Worlds : w \in Launches /\ w # l
          BY <1>4, <2>0 DEF Worlds
        <4> QED
          BY <2>0a, <1>2, <1>3, <1>7, <2>0, <4>1, <4>2 DEF GenPlanInv, Alive
      <3> QED
        BY <2>0a, <1>3, <1>4, <2>0, <3>1, <3>2, <3>3, <3>4 DEF GenPlanInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF DaemonInv
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11 DEF IndInv

-----------------------------------------------------------------------------
(* Case 6: rollback in switching/trial.                                    *)

THEOREM StepReceiveRollbackLate ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         Alive(l), Head(cmds[l]).k = "rollback", eng[l].gst \in {"switching", "trial"},
         eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0],
         Report(l, [k |-> "rolled_back"]),
         IF IsHead(l)
         THEN Job(l, [k |-> "rollback", g |-> eng[l].next, kept |-> eng[l].gen])
         ELSE UNCHANGED stream,
         UNCHANGED <<graph, released, switching, pages>>
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE e == eng[l]
             rep == [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> [k |-> "rolled_back"]]
  <1>1. reports' = Append(reports, rep)
    BY DEF Report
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
  <1>4. l \in GN /\ (d.active => d.u.phase \in {"switching", "trial"})
        /\ ((next = 2 /\ ~d.active /\ rolledGens # {}) => l \notin Worlds)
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
      <3> SUFFICES ASSUME d.active PROVE d.u.phase \in {"switching", "trial"}
        OBVIOUS
      <3>1. d.u.phase \in {"preparing", "switching", "trial"}
        BY <1>0 DEF TypeInv, DaemonInv, ExitInv, Phases, Ended
      <3>2. d.u.phase # "preparing"
        <4> SUFFICES ASSUME d.u.phase = "preparing" PROVE FALSE
          OBVIOUS
        <4>1. e.gst \in {"steady", "preparing", "prepared"}
          BY <2>0, <1>3, <2>1 DEF GenPlanInv
        <4> QED
          BY <4>1
      <3> QED
        BY <3>1, <3>2
    <2>3. (next = 2 /\ ~d.active /\ rolledGens # {}) => l \notin Worlds
      <3> SUFFICES ASSUME next = 2, ~d.active, rolledGens # {}, l \in Worlds PROVE FALSE
        OBVIOUS
      <3>1. eng[l].gst = "steady"
        BY <2>0, <1>3 DEF GenPlanInv
      <3> QED
        BY <3>1
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>5. IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>6. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
        /\ reports'[Len(reports) + 1] = rep
        /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "rolled_back"
    BY <1>1, <1>5, IsSeqAppend
  <1>7. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = e.life /\ eng'[l].gst = "steady" /\ eng'[l].gen = e.gen
        /\ eng'[l].next = 0 /\ eng'[l].numbered = e.numbered
        /\ eng'[l].whole = e.whole /\ eng'[l].shrink = e.shrink /\ eng'[l].helloed = e.helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1 DEF EngShape
  <1>7b. \A l2 \in Launches :
           /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
           /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
           /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
    <2> SUFFICES ASSUME NEW l2 \in Launches
                 PROVE  /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
                        /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
                        /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
      OBVIOUS
    <2> QED
      BY <1>0, <1>7 DEF TypeInv, GStates
  <1>8. d.active => GenDone(l)'
    <2> SUFFICES ASSUME d.active PROVE GenDone(l)'
      OBVIOUS
    <2>1. e.gen = 1 /\ \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
      BY <1>0, <1>3, <1>4 DEF DaemonInv, GenPlanInv
    <2> QED
      BY <2>1, <1>2, <1>7 DEF GenDone
  <1>9. CASE IsHead(l)
    <2> DEFINE job == [k |-> "rollback", g |-> e.next, kept |-> e.gen]
               s == stream[l]
               L == Len(s)
    <2>1. stream' = [stream EXCEPT ![l] = Append(@, job)]
      BY <1>9 DEF Job
    <2>2. l \in Worlds /\ IsSeq(s) /\ L \in Nat
      BY <1>0, <1>9, IsSeqLen DEF TypeInv, IsHead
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
          /\ GraphAt(stream'[l], L + 1) = [b \in Buckets |-> e.gen]
          /\ ReleasedAt(stream'[l], L + 1) = ReleasedAt(s, L) \cup {e.next}
      <3>1. (\A k \in 0..L : GraphAt(stream'[l], k) = GraphAt(s, k))
            /\ (\A k \in 0..L : ReleasedAt(stream'[l], k) = ReleasedAt(s, k))
        BY <1>0, <2>1, <2>2, GraphAtAppend, ReleasedAtAppend DEF TypeInv
      <3>2. GraphAt(stream'[l], L + 1) = GraphStep(GraphAt(stream'[l], L), job)
        BY <2>2, <2>3, GraphAtSucc
      <3>3. ReleasedAt(stream'[l], L + 1) = ReleasedAt(stream'[l], L) \cup {e.next}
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
        BY <1>0, <1>2, <1>6, <1>7, <1>7b, <2>2, <2>3, <3>1, <3>2 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
    <2>6. StreamInv'
      <3>1. WorldStreamInv(l)'
        <4>0. WorldStreamInv(l)
          BY <1>0, <2>2 DEF StreamInv
        <4>1. e.next = e.numbered /\ e.gen < e.next /\ e.gen \notin ReleasedAt(s, L)
              /\ (\A x \in ReleasedAt(s, L) : x \in Nat /\ x <= e.numbered)
              /\ (\A r \in RanksOf(l), b \in Buckets : <<b, e.gen>> \in installed[r])
          BY <4>0 DEF WorldStreamInv
        <4>1b. e.gen \in Nat /\ e.next \in Nat /\ e.numbered \in Nat
          BY <1>0 DEF TypeInv
        <4>2. e.gen \notin ReleasedAt(stream'[l], L + 1)
              /\ \A x \in ReleasedAt(stream'[l], L + 1) : x \in Nat /\ x <= e.numbered
          BY <4>1, <4>1b, <2>4
        <4>3. \A k \in 0..(L + 1), b \in Buckets : GraphAt(stream'[l], k)[b] \notin ReleasedAt(stream'[l], k)
          <5> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b \in Buckets
                       PROVE  GraphAt(stream'[l], k)[b] \notin ReleasedAt(stream'[l], k)
            OBVIOUS
          <5>1. CASE k \in 0..L
            BY <5>1, <2>4, <4>0 DEF WorldStreamInv
          <5>2. CASE k = L + 1
            BY <5>2, <2>4, <4>2
          <5> QED
            BY <2>2, <5>1, <5>2
        <4> QED
          BY <4>0, <4>1, <4>2, <4>3, <1>7, <2>2, <2>3, <2>4 DEF WorldStreamInv, ReceiveCommon
      <3>2. \A w2 \in Worlds : w2 # l => WorldStreamInv(w2)'
        <4> SUFFICES ASSUME NEW w2 \in Worlds, w2 # l PROVE WorldStreamInv(w2)'
          OBVIOUS
        <4>0. WorldStreamInv(w2)
          BY <1>0 DEF StreamInv
        <4>1. w2 \in Launches
          BY DEF Worlds
        <4> QED
          BY <4>0, <4>1, <1>7, <2>3 DEF WorldStreamInv, ReceiveCommon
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
        BY <1>0, <1>2, <2>2, <2>3 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
      <3>2. PageInv'
        BY PageKept DEF IndInv, ReceiveCommon
      <3>3. ReqInv'
        BY <1>0, <1>7 DEF ReqInv, Expected, ReceiveCommon
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>8. DaemonInv'
      <3>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
        BY <1>0 DEF DaemonInv, TypeInv
      <3>0. UNCHANGED <<d, next, hellos, exits, ran, rolledAt, rolledGens, late, rolled>>
        BY DEF ReceiveCommon, daemonVars
      <3>1. PreApplyInv'
        BY <3>0a, <1>2, <3>0 DEF PreApplyInv
      <3>2. NoGenInv'
        BY <3>0a, <1>3, <3>0 DEF NoGenInv
      <3>3. EpochPlanInv'
        BY <3>0a, <1>3, <3>0 DEF EpochPlanInv
      <3>4. ExitInv'
        BY <3>0a, <1>5, <1>6, <1>7, <3>0 DEF ExitInv, Dead, ExitedLife
      <3>5. GenPlanInv'
        <4>0. \A l2 \in GN : l2 \in Launches
          BY <1>3, Assumptions DEF Sizes, PlanOk
        <4>1. \A l2 \in Launches : (Alive(l2)' <=> Alive(l2)) /\ (l2 # l => (GenDone(l2)' <=> GenDone(l2)))
          <5> SUFFICES ASSUME NEW l2 \in Launches
                       PROVE  (Alive(l2)' <=> Alive(l2)) /\ (l2 # l => (GenDone(l2)' <=> GenDone(l2)))
            OBVIOUS
          <5> QED
            BY <1>2, <1>7 DEF Alive, GenDone
        <4>2. \A l2 \in Launches \ GN :
                /\ cmds'[l2] = << >> /\ eng'[l2].gst = "steady" /\ eng'[l2].gen = 1
                /\ eng'[l2].next = 0 /\ eng'[l2].numbered = 1
                /\ (l2 \in Worlds => \A k \in 0..Len(stream'[l2]) : \A b \in Buckets : GraphAt(stream'[l2], k)[b] = 1)
          BY <3>0a, <1>2, <1>3, <1>4, <1>7, <2>3 DEF GenPlanInv
        <4>3. \A i \in 1..Len(reports') :
                reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2
          BY <3>0a, <1>3, <1>5, <1>6 DEF GenPlanInv
        <4>4. \A l2 \in GN :
                /\ eng'[l2].numbered \in {1, 2}
                /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                      eng'[l2].next = 2 /\ eng'[l2].numbered = 2
          <5> SUFFICES ASSUME NEW l2 \in GN
                       PROVE  /\ eng'[l2].numbered \in {1, 2}
                              /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                              /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                              /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                              /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                                    eng'[l2].next = 2 /\ eng'[l2].numbered = 2
            OBVIOUS
          <5>1. l2 \in Launches
            BY <1>3, Assumptions DEF Sizes, PlanOk
          <5> QED
            BY <3>0a, <1>2, <1>3, <1>7, <5>1 DEF GenPlanInv
        <4>5. d'.active =>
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
                              /\ \A i \in 1..Len(reports') :
                                    reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back" =>
                                       \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)'
                              /\ d.u.back =>
                                    \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'
            BY <3>0
          <5>1. \A l2 \in GN : l2 \in Launches
            BY <1>3, Assumptions DEF Sizes, PlanOk
          <5>2. \A i \in 1..Len(reports') :
                  reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back" =>
                     \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)'
            <6> SUFFICES ASSUME NEW i \in 1..Len(reports'), reports'[i].k = "report",
                                reports'[i].launch \in GN, reports'[i].r.k = "rolled_back",
                                NEW rl \in Launches, rl = reports'[i].launch
                         PROVE  GenDone(rl)'
              OBVIOUS
            <6>1. CASE i = Len(reports) + 1
              BY <6>1, <1>6, <1>8
            <6>2. CASE i \in 1..Len(reports)
              <7>1. reports'[i] = reports[i] /\ reports[i].launch \in Launches
                BY <6>2, <1>6, <5>1
              <7>2. GenDone(reports[i].launch)
                BY <3>0a, <1>3, <1>4, <6>2, <7>1 DEF GenPlanInv
              <7> QED
                BY <7>1, <7>2, <4>1, <1>8
            <6> QED
              BY <1>5, <1>6, <6>1, <6>2
          <5>3. \A l2 \in GN :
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
              BY <6>1, <3>0a, <1>2, <1>3, <1>4, <1>7, <4>1, <5>1 DEF GenPlanInv
            <6>2. CASE l2 # l
              BY <6>2, <3>0a, <1>2, <1>3, <1>4, <1>7, <4>1, <5>1 DEF GenPlanInv
            <6> QED
              BY <6>1, <6>2
          <5>4. d.u.back => \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'
            BY <3>0a, <1>3, <1>4, <1>8, <4>1, <5>1 DEF GenPlanInv
          <5> QED
            BY <1>4, <5>2, <5>3, <5>4
        <4>6. ~(next' = 2 /\ ~d'.active /\ rolledGens' # {})
          BY <1>4, <2>2, <3>0
        <4> QED
          BY <3>0a, <1>3, <3>0, <4>0, <4>2, <4>3, <4>4, <4>5, <4>6 DEF GenPlanInv
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5 DEF DaemonInv
    <2> QED
      BY <2>5, <2>6, <2>7, <2>8 DEF IndInv
  <1>10. CASE ~IsHead(l)
    <2>1. stream' = stream /\ l \notin Worlds
      BY <1>10 DEF IsHead, Worlds
    <2>2. TypeInv'
      BY <1>0, <1>2, <1>6, <1>7, <1>7b, <2>1 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
    <2>3. StreamInv'
      <3>1. \A w \in Worlds : WorldStreamInv(w)'
        <4> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
          OBVIOUS
        <4>0. WorldStreamInv(w)
          BY <1>0 DEF StreamInv
        <4>1. w \in Launches /\ w # l
          BY <2>1 DEF Worlds
        <4> QED
          BY <4>0, <4>1, <1>7, <2>1 DEF WorldStreamInv, ReceiveCommon
      <3> QED
        BY <1>0, <2>1, <3>1 DEF StreamInv, ReceiveCommon
    <2>4. CommitInv' /\ PageInv' /\ ReqInv'
      <3>1. CommitInv'
        BY <1>0, <1>2, <2>1 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
      <3>2. PageInv'
        BY PageKept DEF IndInv, ReceiveCommon
      <3>3. ReqInv'
        BY <1>0, <1>7 DEF ReqInv, Expected, ReceiveCommon
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>5. DaemonInv'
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
        BY <3>0a, <1>5, <1>6, <1>7, <3>0 DEF ExitInv, Dead, ExitedLife
      <3>5. GenPlanInv'
        <4>0. \A l2 \in GN : l2 \in Launches
          BY <1>3, Assumptions DEF Sizes, PlanOk
        <4>1. \A l2 \in Launches : (Alive(l2)' <=> Alive(l2)) /\ (l2 # l => (GenDone(l2)' <=> GenDone(l2)))
          <5> SUFFICES ASSUME NEW l2 \in Launches
                       PROVE  (Alive(l2)' <=> Alive(l2)) /\ (l2 # l => (GenDone(l2)' <=> GenDone(l2)))
            OBVIOUS
          <5> QED
            BY <1>2, <1>7 DEF Alive, GenDone
        <4>2. \A l2 \in Launches \ GN :
                /\ cmds'[l2] = << >> /\ eng'[l2].gst = "steady" /\ eng'[l2].gen = 1
                /\ eng'[l2].next = 0 /\ eng'[l2].numbered = 1
                /\ (l2 \in Worlds => \A k \in 0..Len(stream'[l2]) : \A b \in Buckets : GraphAt(stream'[l2], k)[b] = 1)
          BY <3>0a, <1>2, <1>3, <1>4, <1>7, <3>0 DEF GenPlanInv
        <4>3. \A i \in 1..Len(reports') :
                reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2
          BY <3>0a, <1>3, <1>5, <1>6 DEF GenPlanInv
        <4>4. \A l2 \in GN :
                /\ eng'[l2].numbered \in {1, 2}
                /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                      eng'[l2].next = 2 /\ eng'[l2].numbered = 2
          <5> SUFFICES ASSUME NEW l2 \in GN
                       PROVE  /\ eng'[l2].numbered \in {1, 2}
                              /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
                              /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
                              /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
                              /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                                    eng'[l2].next = 2 /\ eng'[l2].numbered = 2
            OBVIOUS
          <5>1. l2 \in Launches
            BY <1>3, Assumptions DEF Sizes, PlanOk
          <5> QED
            BY <3>0a, <1>2, <1>3, <1>7, <5>1 DEF GenPlanInv
        <4>5. d'.active =>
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
                              /\ \A i \in 1..Len(reports') :
                                    reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back" =>
                                       \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)'
                              /\ d.u.back =>
                                    \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)'
            BY <3>0
          <5>1. \A l2 \in GN : l2 \in Launches
            BY <1>3, Assumptions DEF Sizes, PlanOk
          <5>2. \A i \in 1..Len(reports') :
                  reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back" =>
                     \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)'
            <6> SUFFICES ASSUME NEW i \in 1..Len(reports'), reports'[i].k = "report",
                                reports'[i].launch \in GN, reports'[i].r.k = "rolled_back",
                                NEW rl \in Launches, rl = reports'[i].launch
                         PROVE  GenDone(rl)'
              OBVIOUS
            <6>1. CASE i = Len(reports) + 1
              BY <6>1, <1>6, <1>8
            <6>2. CASE i \in 1..Len(reports)
              <7>1. reports'[i] = reports[i] /\ reports[i].launch \in Launches
                BY <6>2, <1>6, <5>1
              <7>2. GenDone(reports[i].launch)
                BY <3>0a, <1>3, <1>4, <6>2, <7>1 DEF GenPlanInv
              <7> QED
                BY <7>1, <7>2, <4>1, <1>8
            <6> QED
              BY <1>5, <1>6, <6>1, <6>2
          <5> QED
            BY <3>0a, <1>2, <1>3, <1>4, <1>7, <1>8, <4>1, <5>1, <5>2 DEF GenPlanInv
        <4>6. (next' = 2 /\ ~d'.active /\ rolledGens' # {}) =>
                /\ \A l2 \in GN : eng'[l2].numbered = 2 /\ (Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback")
                /\ \A w \in Worlds :
                      /\ \A k \in rolledAt'[w]..(Len(stream'[w]) - 1) : \A b \in Buckets : GraphAt(stream'[w], k)[b] = 1
                      /\ Alive(w)' =>
                            /\ eng'[w].gst = "steady" /\ eng'[w].gen = 1 /\ eng'[w].next = 0
                            /\ \A j \in 1..Len(cmds'[w]) : cmds'[w][j].k = "rollback"
                            /\ \A b \in Buckets : GraphAt(stream'[w], Len(stream'[w]))[b] = 1
          <5> SUFFICES ASSUME next' = 2, ~d'.active, rolledGens' # {}
                       PROVE  /\ \A l2 \in GN : eng'[l2].numbered = 2 /\ (Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback")
                              /\ \A w \in Worlds :
                                    /\ \A k \in rolledAt'[w]..(Len(stream'[w]) - 1) : \A b \in Buckets : GraphAt(stream'[w], k)[b] = 1
                                    /\ Alive(w)' =>
                                          /\ eng'[w].gst = "steady" /\ eng'[w].gen = 1 /\ eng'[w].next = 0
                                          /\ \A j \in 1..Len(cmds'[w]) : cmds'[w][j].k = "rollback"
                                          /\ \A b \in Buckets : GraphAt(stream'[w], Len(stream'[w]))[b] = 1
            OBVIOUS
          <5>1. \A l2 \in GN : l2 \in Launches
            BY <1>3, Assumptions DEF Sizes, PlanOk
          <5>2. \A w \in Worlds : w \in Launches /\ w # l
            BY <2>1 DEF Worlds
          <5> QED
            BY <3>0a, <1>2, <1>3, <1>7, <3>0, <4>1, <5>1, <5>2 DEF GenPlanInv
        <4> QED
          BY <3>0a, <1>3, <3>0, <4>0, <4>2, <4>3, <4>4, <4>5, <4>6 DEF GenPlanInv
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5 DEF DaemonInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5 DEF IndInv
  <1> QED
    BY <1>9, <1>10

-----------------------------------------------------------------------------
(* Case 7: promote.                                                        *)

THEOREM StepReceivePromote ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         Alive(l), Head(cmds[l]).k = "promote", eng[l].life = "parked",
         eng' = [eng EXCEPT ![l].life = "serving"],
         Report(l, [k |-> "serving", g |-> eng[l].gen]),
         UNCHANGED <<stream, graph, released, switching, pages>>
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE e == eng[l]
             rep == [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> [k |-> "serving", g |-> e.gen]]
  <1>1. reports' = Append(reports, rep)
    BY DEF Report
  <1>2. /\ IsSeq(cmds[l]) /\ Len(cmds[l]) \in Nat \ {0}
        /\ Head(cmds[l]) = cmds[l][1]
        /\ DOMAIN cmds' = Launches
        /\ (\A l2 \in Launches : l2 # l => cmds'[l2] = cmds[l2])
        /\ IsSeq(cmds'[l]) /\ Len(cmds'[l]) = Len(cmds[l]) - 1
        /\ (\A j \in 1..Len(cmds'[l]) : cmds'[l][j] = cmds[l][j + 1])
        /\ next # 1
    BY ReceiveCommonProps
  <1>3. IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>4. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
        /\ reports'[Len(reports) + 1] = rep
        /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "serving"
    BY <1>1, <1>3, IsSeqAppend
  <1>5. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = "serving" /\ eng'[l].gst = e.gst /\ eng'[l].gen = e.gen
        /\ eng'[l].next = e.next /\ eng'[l].numbered = e.numbered
        /\ eng'[l].whole = e.whole /\ eng'[l].shrink = e.shrink /\ eng'[l].helloed = e.helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1 DEF EngShape
  <1>6. TypeInv'
    BY <1>0, <1>2, <1>4, <1>5 DEF TypeInv, TypeOK, Lives, ReceiveCommon, daemonVars
  <1>7. StreamInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3>0. WorldStreamInv(w)
        BY <1>0 DEF StreamInv
      <3>1. w \in Launches
        BY DEF Worlds
      <3> QED
        BY <3>0, <3>1, <1>5 DEF WorldStreamInv, ReceiveCommon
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
    <2>0. UNCHANGED <<d, next, hellos, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY DEF ReceiveCommon, daemonVars
    <2>1. \A l2 \in Launches :
            /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
            /\ (ExitedLife(l2)' <=> ExitedLife(l2))
            /\ (GenDone(l2) => GenDone(l2)')
            /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
            /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
            /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
      <3> SUFFICES ASSUME NEW l2 \in Launches
                   PROVE  /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
                          /\ (ExitedLife(l2)' <=> ExitedLife(l2))
                          /\ (GenDone(l2) => GenDone(l2)')
                          /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
                          /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
                          /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
        OBVIOUS
      <3> QED
        BY <1>2, <1>5 DEF Alive, Dead, ExitedLife, GenDone
    <2>2. PreApplyInv'
      BY <2>0a, <1>2, <2>0 DEF PreApplyInv
    <2>3. NoGenInv'
      BY <2>0a, <1>2, <2>0, <2>1 DEF NoGenInv
    <2>4. ExitInv'
      BY <2>0a, <1>3, <1>4, <2>0, <2>1 DEF ExitInv
    <2>5. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>1. l \in GN
        <4>1. \A l2 \in Launches \ GN : cmds[l2] = << >>
          BY <2>0a DEF GenPlanInv
        <4>2. cmds[l] # << >>
          BY DEF ReceiveCommon
        <4> QED
          BY <4>1, <4>2
      <3>2. ~d.active
        <4> SUFFICES ASSUME d.active PROVE FALSE
          OBVIOUS
        <4>1. d.u.phase \in {"preparing", "switching", "trial"}
          BY <1>0, <2>0a DEF TypeInv, ExitInv, Phases, Ended
        <4>2. CASE d.u.phase = "preparing"
          <5>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "prepare"
            BY <2>0a, <3>1, <4>2 DEF GenPlanInv
          <5> QED
            BY <5>1, <1>2
        <4>3. CASE d.u.phase \in {"switching", "trial"}
          <5>1. CASE e.gst = "prepared"
            <6>1. cmds[l][1].k = "switch"
              BY <2>0a, <3>1, <4>3, <5>1 DEF GenPlanInv
            <6> QED
              BY <6>1, <1>2
          <5>2. CASE e.gst # "prepared"
            <6>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
              BY <2>0a, <3>1, <4>3, <5>2 DEF GenPlanInv
            <6> QED
              BY <6>1, <1>2
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>3. ~(next = 2 /\ ~d.active /\ rolledGens # {})
        <4> SUFFICES ASSUME next = 2, ~d.active, rolledGens # {} PROVE FALSE
          OBVIOUS
        <4>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
          BY <2>0a, <3>1 DEF GenPlanInv
        <4> QED
          BY <4>1, <1>2
      <3>4. \A l2 \in GN : l2 \in Launches
        BY Assumptions DEF Sizes, PlanOk
      <3>5. \A l2 \in GN :
              /\ eng'[l2].numbered \in {1, 2}
              /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
              /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
              /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
              /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                    eng'[l2].next = 2 /\ eng'[l2].numbered = 2
        BY <2>0a, <3>4, <1>2, <2>1 DEF GenPlanInv
      <3>6. \A i \in 1..Len(reports') :
              reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2
        BY <2>0a, <1>3, <1>4 DEF GenPlanInv
      <3> QED
        BY <2>0a, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <1>2, <2>0, <2>1 DEF GenPlanInv
    <2>6. EpochPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "epoch" PROVE EpochPlanInv'
        BY DEF EpochPlanInv
      <3>1. (d.active /\ d.u.phase = "preparing") => Info[l].kind # "target"
        <4> SUFFICES ASSUME d.active, d.u.phase = "preparing", Info[l].kind = "target" PROVE FALSE
          OBVIOUS
        <4>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "promote"
          BY <2>0a DEF EpochPlanInv
        <4> QED
          BY <4>1, <1>2
      <3>2. \A l2 \in Launches : (d.active /\ d.u.phase = "preparing" /\ Info[l2].kind = "target") =>
              IdleLife(l2)' /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "promote"
        <4> SUFFICES ASSUME NEW l2 \in Launches, d.active, d.u.phase = "preparing", Info[l2].kind = "target"
                     PROVE  IdleLife(l2)' /\ \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "promote"
          OBVIOUS
        <4>1. l2 # l
          BY <3>1
        <4> QED
          BY <2>0a, <4>1, <1>2, <1>5 DEF EpochPlanInv, IdleLife
      <3> QED
        BY <2>0a, <3>2, <2>0, <2>1 DEF EpochPlanInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF DaemonInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9 DEF IndInv

-----------------------------------------------------------------------------
(* Case 8: drain.                                                          *)

THEOREM StepReceiveDrain ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         Alive(l), Head(cmds[l]).k = "drain", eng[l].life = "serving",
         eng' = [eng EXCEPT ![l].life = "draining", ![l].shrink = Head(cmds[l]).shrink],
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
  <1>3. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = "draining" /\ eng'[l].gst = e.gst /\ eng'[l].gen = e.gen
        /\ eng'[l].next = e.next /\ eng'[l].numbered = e.numbered
        /\ eng'[l].whole = e.whole /\ eng'[l].helloed = e.helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1 DEF EngShape
  <1>4. TypeInv'
    BY <1>0, <1>2, <1>3 DEF TypeInv, TypeOK, Lives, ReceiveCommon, daemonVars
  <1>5. StreamInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3>0. WorldStreamInv(w)
        BY <1>0 DEF StreamInv
      <3>1. w \in Launches
        BY DEF Worlds
      <3> QED
        BY <3>0, <3>1, <1>3 DEF WorldStreamInv, ReceiveCommon
    <2> QED
      BY <1>0, <2>1 DEF StreamInv, ReceiveCommon
  <1>6. CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. CommitInv'
      BY <1>0, <1>2 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
    <2>2. PageInv'
      BY PageKept DEF IndInv, ReceiveCommon
    <2>3. ReqInv'
      BY <1>0, <1>3 DEF ReqInv, Expected, ReceiveCommon
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>7. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, hellos, reports, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY DEF ReceiveCommon, daemonVars
    <2>1. \A l2 \in Launches :
            /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
            /\ (ExitedLife(l2)' <=> ExitedLife(l2)) /\ (IdleLife(l2)' <=> IdleLife(l2))
            /\ (GenDone(l2) => GenDone(l2)')
            /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
            /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
            /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
      <3> SUFFICES ASSUME NEW l2 \in Launches
                   PROVE  /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
                          /\ (ExitedLife(l2)' <=> ExitedLife(l2)) /\ (IdleLife(l2)' <=> IdleLife(l2))
                          /\ (GenDone(l2) => GenDone(l2)')
                          /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
                          /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
                          /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
        OBVIOUS
      <3> QED
        BY <1>2, <1>3 DEF Alive, Dead, ExitedLife, IdleLife, GenDone
    <2>2. PreApplyInv'
      BY <2>0a, <1>2, <2>0 DEF PreApplyInv
    <2>3. NoGenInv'
      BY <2>0a, <1>2, <2>0, <2>1 DEF NoGenInv
    <2>4. EpochPlanInv'
      BY <2>0a, <1>2, <2>0, <2>1 DEF EpochPlanInv
    <2>5. ExitInv'
      BY <2>0a, <2>0, <2>1 DEF ExitInv
    <2>6. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>1. l \in GN
        <4>1. \A l2 \in Launches \ GN : cmds[l2] = << >>
          BY <2>0a DEF GenPlanInv
        <4>2. cmds[l] # << >>
          BY DEF ReceiveCommon
        <4> QED
          BY <4>1, <4>2
      <3>2. ~d.active
        <4> SUFFICES ASSUME d.active PROVE FALSE
          OBVIOUS
        <4>1. d.u.phase \in {"preparing", "switching", "trial"}
          BY <1>0, <2>0a DEF TypeInv, ExitInv, Phases, Ended
        <4>2. CASE d.u.phase = "preparing"
          <5>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "prepare"
            BY <2>0a, <3>1, <4>2 DEF GenPlanInv
          <5> QED
            BY <5>1, <1>2
        <4>3. CASE d.u.phase \in {"switching", "trial"}
          <5>1. CASE e.gst = "prepared"
            <6>1. cmds[l][1].k = "switch"
              BY <2>0a, <3>1, <4>3, <5>1 DEF GenPlanInv
            <6> QED
              BY <6>1, <1>2
          <5>2. CASE e.gst # "prepared"
            <6>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
              BY <2>0a, <3>1, <4>3, <5>2 DEF GenPlanInv
            <6> QED
              BY <6>1, <1>2
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>3. ~(next = 2 /\ ~d.active /\ rolledGens # {})
        <4> SUFFICES ASSUME next = 2, ~d.active, rolledGens # {} PROVE FALSE
          OBVIOUS
        <4>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
          BY <2>0a, <3>1 DEF GenPlanInv
        <4> QED
          BY <4>1, <1>2
      <3>4. \A l2 \in GN : l2 \in Launches
        BY Assumptions DEF Sizes, PlanOk
      <3> QED
        BY <2>0a, <3>1, <3>2, <3>3, <3>4, <1>2, <2>0, <2>1 DEF GenPlanInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF DaemonInv
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7 DEF IndInv

-----------------------------------------------------------------------------
(* Case 9: grow.                                                           *)

THEOREM StepReceiveGrow ==
  ASSUME IndInv, NEW l \in Launches, ReceiveCommon(l),
         Alive(l), Head(cmds[l]).k = "grow",
         LET hs == {Info[x].host : x \in RanksOf(Info[l].head)} \cap DOMAIN pages
         IN pages' = [h \in DOMAIN pages |->
                        IF h \in hs
                        THEN [k \in DOMAIN pages[h] |->
                                IF pages[h][k].owners = {}
                                THEN [pages[h][k] EXCEPT !.owners = {Info[l].epoch}]
                                ELSE pages[h][k]]
                        ELSE pages[h]],
         UNCHANGED <<eng, reports, stream, graph, released, switching>>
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
  <1>3. /\ DOMAIN pages' = DOMAIN Pages0
        /\ \A h \in DOMAIN Pages0 :
              /\ DOMAIN pages'[h] = DOMAIN Pages0[h]
              /\ \A k \in DOMAIN Pages0[h] :
                    /\ PageShape(pages'[h][k])
                    /\ pages[h][k].owners \subseteq pages'[h][k].owners
                    /\ pages'[h][k].holder = pages[h][k].holder
                    /\ pages'[h][k].content = pages[h][k].content
                    /\ pages'[h][k].key = pages[h][k].key
    <2>1. DOMAIN pages = DOMAIN Pages0
          /\ \A h \in DOMAIN Pages0 : DOMAIN pages[h] = DOMAIN Pages0[h]
          /\ \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] : PageShape(pages[h][k])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1 DEF PageShape
  <1>4. TypeInv'
    <2>1. \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] :
            PageShape(pages'[h][k]) /\ pages'[h][k].holder \in Requests \cup {0}
      BY <1>0, <1>3 DEF TypeInv
    <2> QED
      BY <1>0, <1>2, <1>3, <2>1 DEF TypeInv, TypeOK, ReceiveCommon, daemonVars
  <1>5. StreamInv'
    BY StreamKept DEF IndInv, ReceiveCommon
  <1>6. CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. CommitInv'
      BY <1>0, <1>2 DEF CommitInv, CommitDecided, ReceiveCommon, daemonVars
    <2>2. PageInv'
      BY <1>0, <1>3 DEF PageInv, ReceiveCommon
    <2>3. ReqInv'
      BY <1>0, <1>3 DEF ReqInv, Expected, ReceiveCommon
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>7. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, hellos, reports, exits, eng, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY DEF ReceiveCommon, daemonVars
    <2>1. \A l2 \in Launches : GenDone(l2) => GenDone(l2)'
      BY <1>2, <2>0 DEF GenDone, Alive
    <2>2. PreApplyInv'
      BY <2>0a, <1>2, <2>0 DEF PreApplyInv
    <2>3. NoGenInv'
      BY <2>0a, <1>2, <2>0 DEF NoGenInv
    <2>4. EpochPlanInv'
      BY <2>0a, <1>2, <2>0 DEF EpochPlanInv, Dead, IdleLife
    <2>5. ExitInv'
      BY <2>0a, <2>0 DEF ExitInv, Dead, ExitedLife
    <2>6. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>1. l \in GN
        <4>1. \A l2 \in Launches \ GN : cmds[l2] = << >>
          BY <2>0a DEF GenPlanInv
        <4>2. cmds[l] # << >>
          BY DEF ReceiveCommon
        <4> QED
          BY <4>1, <4>2
      <3>2. ~d.active
        <4> SUFFICES ASSUME d.active PROVE FALSE
          OBVIOUS
        <4>1. d.u.phase \in {"preparing", "switching", "trial"}
          BY <1>0, <2>0a DEF TypeInv, ExitInv, Phases, Ended
        <4>2. CASE d.u.phase = "preparing"
          <5>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "prepare"
            BY <2>0a, <3>1, <4>2 DEF GenPlanInv
          <5> QED
            BY <5>1, <1>2
        <4>3. CASE d.u.phase \in {"switching", "trial"}
          <5>1. CASE eng[l].gst = "prepared"
            <6>1. cmds[l][1].k = "switch"
              BY <2>0a, <3>1, <4>3, <5>1 DEF GenPlanInv
            <6> QED
              BY <6>1, <1>2
          <5>2. CASE eng[l].gst # "prepared"
            <6>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
              BY <2>0a, <3>1, <4>3, <5>2 DEF GenPlanInv
            <6> QED
              BY <6>1, <1>2
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>3. ~(next = 2 /\ ~d.active /\ rolledGens # {})
        <4> SUFFICES ASSUME next = 2, ~d.active, rolledGens # {} PROVE FALSE
          OBVIOUS
        <4>1. \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
          BY <2>0a, <3>1 DEF GenPlanInv
        <4> QED
          BY <4>1, <1>2
      <3>4. \A l2 \in GN : l2 \in Launches
        BY Assumptions DEF Sizes, PlanOk
      <3>5. \A l2 \in GN :
              /\ eng'[l2].numbered \in {1, 2}
              /\ eng'[l2].numbered = 1 => eng'[l2].gst = "steady" /\ eng'[l2].gen = 1 /\ eng'[l2].next = 0
              /\ eng'[l2].numbered = 2 => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k # "prepare"
              /\ \A j1, j2 \in 1..Len(cmds'[l2]) : j1 # j2 /\ cmds'[l2][j1].k = "prepare" => cmds'[l2][j2].k # "prepare"
              /\ eng'[l2].gst \in {"preparing", "prepared", "switching", "trial"} =>
                    eng'[l2].next = 2 /\ eng'[l2].numbered = 2
        BY <2>0a, <3>4, <1>2, <2>0 DEF GenPlanInv
      <3> QED
        BY <2>0a, <3>1, <3>2, <3>3, <3>4, <3>5, <1>2, <2>0 DEF GenPlanInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF DaemonInv
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7 DEF IndInv

-----------------------------------------------------------------------------
(* Top-level StepReceive combining Cases 1-9.                              *)

THEOREM StepReceive ==
  ASSUME IndInv, NEW l \in Launches, Receive(l)
  PROVE  IndInv'
  <1> DEFINE m == Head(cmds[l])
             e == eng[l]
  <1>1a. ReceiveCommon(l)
    BY DEF Receive, ReceiveCommon
  <1>1b. (IF ~Alive(l) THEN
                UNCHANGED <<eng, reports, stream, graph, released, switching, pages>>
          ELSE CASE m.k = "prepare" /\ e.life = "serving" /\ e.gst = "steady" ->
                /\ eng' = [eng EXCEPT ![l].gst = "preparing", ![l].next = e.numbered + 1,
                                      ![l].numbered = e.numbered + 1]
                /\ UNCHANGED <<reports, stream, graph, released, switching, pages>>
           [] m.k = "switch" /\ e.gst = "prepared" /\ e.next = m.g ->
                IF IsHead(l)
                THEN /\ eng' = [eng EXCEPT ![l].gst = "switching", ![l].whole = FALSE]
                     /\ Job(l, [k |-> "policy", g |-> m.g])
                     /\ switching' = [switching EXCEPT ![l] = {}]
                     /\ UNCHANGED <<reports, graph, released, pages>>
                ELSE /\ eng' = [eng EXCEPT ![l].gst = "trial"]
                     /\ Report(l, [k |-> "switched", g |-> m.g])
                     /\ UNCHANGED <<stream, graph, released, switching, pages>>
           [] m.k = "commit" /\ e.gst = "trial" ->
                /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].gen = e.next, ![l].next = 0]
                /\ IF IsHead(l)
                   THEN Job(l, [k |-> "release", g |-> e.gen]) ELSE UNCHANGED stream
                /\ UNCHANGED <<reports, graph, released, switching, pages>>
           [] m.k = "rollback" /\ e.gst \in {"preparing", "prepared"} ->
                /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
                /\ Report(l, [k |-> "rolled_back"])
                /\ UNCHANGED <<stream, graph, released, switching, pages>>
           [] m.k = "rollback" /\ e.gst \in {"switching", "trial"} ->
                /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
                /\ Report(l, [k |-> "rolled_back"])
                /\ IF IsHead(l)
                   THEN Job(l, [k |-> "rollback", g |-> e.next, kept |-> e.gen]) ELSE UNCHANGED stream
                /\ UNCHANGED <<graph, released, switching, pages>>
           [] m.k = "promote" /\ e.life = "parked" ->
                /\ eng' = [eng EXCEPT ![l].life = "serving"]
                /\ Report(l, [k |-> "serving", g |-> e.gen])
                /\ UNCHANGED <<stream, graph, released, switching, pages>>
           [] m.k = "drain" /\ e.life = "serving" ->
                /\ eng' = [eng EXCEPT ![l].life = "draining", ![l].shrink = m.shrink]
                /\ UNCHANGED <<reports, stream, graph, released, switching, pages>>
           [] m.k = "grow" ->
                /\ LET hs == {Info[x].host : x \in RanksOf(Info[l].head)} \cap DOMAIN pages
                   IN pages' = [h \in DOMAIN pages |->
                                  IF h \in hs
                                  THEN [k \in DOMAIN pages[h] |->
                                          IF pages[h][k].owners = {}
                                          THEN [pages[h][k] EXCEPT !.owners = {Info[l].epoch}]
                                          ELSE pages[h][k]]
                                  ELSE pages[h]]
                /\ UNCHANGED <<eng, reports, stream, graph, released, switching>>
           [] OTHER -> UNCHANGED <<eng, reports, stream, graph, released, switching, pages>>)
    BY DEF Receive
  <1>2. CASE ~Alive(l)
    <2>1. UNCHANGED <<eng, reports, stream, graph, released, switching, pages>>
      BY <1>1b, <1>2
    <2> QED
      BY <1>1a, <1>2, <2>1, StepReceiveNoop
  <1>3. CASE Alive(l) /\ m.k = "prepare" /\ e.life = "serving" /\ e.gst = "steady"
    BY <1>1a, <1>1b, <1>3, StepReceivePrepare DEF Alive
  <1>4. CASE Alive(l) /\ m.k = "switch" /\ e.gst = "prepared" /\ e.next = m.g
    BY <1>1a, <1>1b, <1>4, StepReceiveSwitch DEF Alive
  <1>5. CASE Alive(l) /\ m.k = "commit" /\ e.gst = "trial"
    BY <1>1a, <1>1b, <1>5, StepReceiveCommit DEF Alive
  <1>6. CASE Alive(l) /\ m.k = "rollback" /\ e.gst \in {"preparing", "prepared"}
    BY <1>1a, <1>1b, <1>6, StepReceiveRollbackEarly DEF Alive
  <1>7. CASE Alive(l) /\ m.k = "rollback" /\ e.gst \in {"switching", "trial"}
    BY <1>1a, <1>1b, <1>7, StepReceiveRollbackLate DEF Alive
  <1>8. CASE Alive(l) /\ m.k = "promote" /\ e.life = "parked"
    BY <1>1a, <1>1b, <1>8, StepReceivePromote DEF Alive
  <1>9. CASE Alive(l) /\ m.k = "drain" /\ e.life = "serving"
    BY <1>1a, <1>1b, <1>9, StepReceiveDrain DEF Alive
  <1>10. CASE Alive(l) /\ m.k = "grow"
    BY <1>1a, <1>1b, <1>10, StepReceiveGrow DEF Alive
  <1>11. CASE Alive(l)
              /\ ~(m.k = "prepare" /\ e.life = "serving" /\ e.gst = "steady")
              /\ ~(m.k = "switch" /\ e.gst = "prepared" /\ e.next = m.g)
              /\ ~(m.k = "commit" /\ e.gst = "trial")
              /\ ~(m.k = "rollback" /\ e.gst \in {"preparing", "prepared"})
              /\ ~(m.k = "rollback" /\ e.gst \in {"switching", "trial"})
              /\ ~(m.k = "promote" /\ e.life = "parked")
              /\ ~(m.k = "drain" /\ e.life = "serving")
              /\ ~(m.k = "grow")
    <2>1. UNCHANGED <<eng, reports, stream, graph, released, switching, pages>>
      BY <1>1b, <1>11
    <2> QED
      BY <1>1a, <1>11, <2>1, StepReceiveNoop
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11
=============================================================================
