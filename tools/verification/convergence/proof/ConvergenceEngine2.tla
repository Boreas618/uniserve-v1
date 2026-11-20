------------------------- MODULE ConvergenceEngine2 -------------------------
(***************************************************************************)
(* Inductive step for engine actions `Fault`, `Lose`, `Greet`, `Park`,     *)
(* `GiveBack`, and `Drained`. (`Receive` is proved in `ConvergenceReceive1`*)
(* and `ConvergenceReceive2`.)                                             *)
(***************************************************************************)
EXTENDS ConvergenceBase

USE Assumptions DEF Design

-----------------------------------------------------------------------------
(* Fault: appends a "fault" report and decrements faults.                  *)

THEOREM StepFault ==
  ASSUME IndInv, NEW l \in Launches, Fault(l)
  PROVE  IndInv'
  <1>0. TypeInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE rep == [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> [k |-> "fault"]]
  <1>1a. Alive(l) /\ faults > 0 /\ faults' = faults - 1
         /\ UNCHANGED <<daemonVars, cmds, hellos, exits, eng, batchVars, blockVars>>
    BY DEF Fault
  <1>1r. reports' = Append(reports, rep)
    BY DEF Fault, Report
  <1>2. IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>3. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
        /\ reports'[Len(reports) + 1] = rep
        /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "fault"
    BY <1>1r, <1>2, IsSeqAppend
  <1>4. TypeInv'
    <2>0. Faults \in Nat
      BY Assumptions DEF Sizes
    <2> QED
      BY <1>0, <1>1a, <1>3, <2>0 DEF TypeInv, TypeOK, daemonVars, batchVars, blockVars
  <1>5. StreamInv' /\ CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. UNCHANGED <<d, cmds, eng, stream, pos, graph, installed, released, switching, ran, misrun,
                      pages, req, misread>>
      BY <1>1a DEF daemonVars, batchVars, blockVars
    <2> QED
      BY <2>1, StreamKept, CommitKept, PageKept, ReqKept DEF IndInv
  <1>6. DaemonInv'
    <2>0. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv
      BY <1>0 DEF DaemonInv
    <2>1. UNCHANGED <<d, next, cmds, hellos, exits, eng, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY <1>1a DEF daemonVars, batchVars, blockVars
    <2>2. PreApplyInv'
      BY <2>0, <1>2, <1>3, <2>1 DEF PreApplyInv
    <2>3. NoGenInv'
      BY <2>0, <2>1 DEF NoGenInv
    <2>4. EpochPlanInv'
      BY <2>0, <2>1 DEF EpochPlanInv, Dead, IdleLife
    <2>5. ExitInv'
      BY <2>0, <1>2, <1>3, <2>1 DEF ExitInv, Dead, ExitedLife
    <2>6. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3>1. \A i \in 1..Len(reports') :
              /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                  /\ reports'[i].r.k = "prepared" =>
                    eng[reports'[i].launch].numbered = 2 /\ (Alive(reports'[i].launch) => eng[reports'[i].launch].gst = "prepared"))
              /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                  /\ reports'[i].r.k = "rolled_back" => GenDone(reports'[i].launch))
        BY <2>0, <1>2, <1>3 DEF GenPlanInv
      <3> QED
        BY <2>0, <2>1, <3>1 DEF GenPlanInv, GenDone, Alive
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF DaemonInv
  <1> QED
    BY <1>4, <1>5, <1>6 DEF IndInv

-----------------------------------------------------------------------------
(* Lose: process exits, its running requests end, exit queued.             *)

THEOREM StepLose ==
  ASSUME IndInv, NEW l \in Launches, Lose(l)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE e0 == [eng EXCEPT ![l].life = "exited"]
             env0 == [eng |-> e0, req |-> req, pages |-> pages]
             qs == {q \in Requests : req[q].st = "running" /\ req[q].engine = l}
             ex == [k |-> "exit", host |-> Info[l].host, launch |-> l]
  <1>1a. Alive(l) /\ faults > 0 /\ faults' = faults - 1
         /\ UNCHANGED <<daemonVars, cmds, hellos, reports, batchVars, route, served, role, misread, late, rolled>>
    BY DEF Lose
  <1>1b. /\ eng' = EndRequests(env0, l).eng
         /\ req' = EndRequests(env0, l).req
         /\ pages' = EndRequests(env0, l).pages
         /\ exits' = Append(exits, ex)
    BY DEF Lose
  <1>2. IsSeq(exits) /\ Len(exits) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>3. /\ IsSeq(exits') /\ Len(exits') = Len(exits) + 1
        /\ (\A i \in 1..Len(exits) : exits'[i] = exits[i])
        /\ exits'[Len(exits) + 1] = ex
        /\ ex.k = "exit" /\ ex.launch = l
    BY <1>1b, <1>2, IsSeqAppend
  <1>4. /\ eng' = e0
        /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = "exited" /\ Dead(l)' /\ ~Alive(l)' /\ IdleLife(l)' /\ ExitedLife(l)'
        /\ eng'[l].gst = eng[l].gst /\ eng'[l].gen = eng[l].gen /\ eng'[l].next = eng[l].next
        /\ eng'[l].numbered = eng[l].numbered /\ eng'[l].whole = eng[l].whole
        /\ eng'[l].shrink = eng[l].shrink /\ eng'[l].helloed = eng[l].helloed
    <2>1. eng' = e0
      BY <1>1b DEF EndRequests
    <2>2. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <2>1, <2>2 DEF EngShape, Dead, Alive, IdleLife, ExitedLife
  <1>5. /\ DOMAIN req' = Requests
        /\ (\A q \in Requests :
              req'[q] = IF q \in qs THEN [req[q] EXCEPT !.st = "done"] ELSE req[q])
        /\ DOMAIN pages' = DOMAIN Pages0
        /\ \A h \in DOMAIN Pages0 :
              /\ DOMAIN pages'[h] = DOMAIN Pages0[h]
              /\ \A k \in DOMAIN Pages0[h] :
                    pages'[h][k] = IF \E q \in qs : req[q].host = h /\ req[q].page = k
                                   THEN [pages[h][k] EXCEPT !.holder = 0]
                                   ELSE pages[h][k]
    BY <1>0, <1>1b DEF TypeInv, EndRequests
  <1>6. TypeInv'
    <2>0. Faults \in Nat
      BY Assumptions DEF Sizes
    <2>1. \A q \in Requests :
            ReqShape(req'[q]) /\ req'[q].st \in {"idle", "running", "migrating", "done"} /\ req'[q].keep \in BOOLEAN
      BY <1>0, <1>5 DEF TypeInv, ReqShape
    <2>2. \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] :
            PageShape(pages'[h][k]) /\ pages'[h][k].holder \in Requests \cup {0}
      BY <1>0, <1>5 DEF TypeInv, PageShape
    <2>3. \A l2 \in Launches :
            /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
            /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
            /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
      <3> SUFFICES ASSUME NEW l2 \in Launches
                   PROVE  /\ EngShape(eng'[l2]) /\ eng'[l2].life \in Lives /\ eng'[l2].gst \in GStates
                          /\ eng'[l2].gen \in Nat \ {0} /\ eng'[l2].next \in Nat /\ eng'[l2].numbered \in Nat \ {0}
                          /\ eng'[l2].whole \in BOOLEAN /\ eng'[l2].helloed \in BOOLEAN
        OBVIOUS
      <3> QED
        BY <1>0, <1>4 DEF TypeInv, Lives
    <2> QED
      BY <1>0, <1>1a, <1>3, <1>4, <1>5, <2>0, <2>1, <2>2, <2>3
         DEF TypeInv, TypeOK, daemonVars, batchVars
  <1>7. StreamInv' /\ CommitInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3> QED
        BY <1>0, <1>1a, <1>4 DEF StreamInv, WorldStreamInv, Worlds, batchVars
    <2>2. StreamInv'
      BY <1>0, <1>1a, <2>1 DEF StreamInv, batchVars
    <2>3. CommitInv'
      BY <1>1a, CommitKept DEF IndInv, daemonVars, batchVars
    <2> QED
      BY <2>2, <2>3
  <1>8. PageInv'
    <2>1. ~misread /\ \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] :
            pages[h][k].key # None => pages[h][k].content = pages[h][k].key
      BY <1>0 DEF PageInv
    <2>2. \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] : PageShape(pages[h][k])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <1>1a, <1>5, <2>1, <2>2 DEF PageInv, PageShape
  <1>9. ReqInv'
    <2> SUFFICES ASSUME NEW q \in Requests, req'[q].st = "running"
                 PROVE  /\ req'[q].engine \in Launches
                        /\ req'[q].host = Info[req'[q].engine].host
                        /\ req'[q].epoch = Info[req'[q].engine].epoch
                        /\ req'[q].host \in DOMAIN Pages0
                        /\ req'[q].page \in DOMAIN Pages0[req'[q].host]
                        /\ eng'[req'[q].engine].life \in {"serving", "draining"}
                        /\ req'[q].epoch \in pages'[req'[q].host][req'[q].page].owners
                        /\ pages'[req'[q].host][req'[q].page].holder = q
                        /\ pages'[req'[q].host][req'[q].page].content = Expected(q)'
      BY DEF ReqInv
    <2>1. q \notin qs /\ req'[q] = req[q] /\ req[q].st = "running" /\ req[q].engine # l
      BY <1>0, <1>5 DEF TypeInv, ReqShape
    <2>2. /\ req[q].engine \in Launches /\ req[q].host = Info[req[q].engine].host
          /\ req[q].epoch = Info[req[q].engine].epoch
          /\ req[q].host \in DOMAIN Pages0 /\ req[q].page \in DOMAIN Pages0[req[q].host]
          /\ eng[req[q].engine].life \in {"serving", "draining"}
          /\ req[q].epoch \in pages[req[q].host][req[q].page].owners
          /\ pages[req[q].host][req[q].page].holder = q
          /\ pages[req[q].host][req[q].page].content = Expected(q)
      BY <2>1, <1>0 DEF ReqInv
    <2>3. ~\E q2 \in qs : req[q2].host = req[q].host /\ req[q2].page = req[q].page
      <3> SUFFICES ASSUME NEW q2 \in qs, req[q2].host = req[q].host, req[q2].page = req[q].page
                   PROVE  FALSE
        OBVIOUS
      <3>1. q2 # q /\ req[q2].st = "running"
        BY <2>1
      <3>2. pages[req[q2].host][req[q2].page].holder = q2
        BY <3>1, <1>0 DEF ReqInv
      <3> QED
        BY <2>2, <3>1, <3>2
    <2>4. pages'[req[q].host][req[q].page] = pages[req[q].host][req[q].page]
      BY <2>2, <2>3, <1>5
    <2> QED
      BY <2>1, <2>2, <2>4, <1>4 DEF Expected
  <1>10. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, cmds, hellos, reports, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY <1>1a DEF daemonVars, batchVars
    <2>1. \A l2 \in Launches :
            /\ (Dead(l2) => Dead(l2)')
            /\ (ExitedLife(l2) => ExitedLife(l2)')
            /\ (IdleLife(l2) => IdleLife(l2)')
            /\ (Alive(l2)' => (Alive(l2) /\ l2 # l))
            /\ (GenDone(l2) => GenDone(l2)')
            /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
            /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
            /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
      <3> SUFFICES ASSUME NEW l2 \in Launches
                   PROVE  /\ (Dead(l2) => Dead(l2)')
                          /\ (ExitedLife(l2) => ExitedLife(l2)')
                          /\ (IdleLife(l2) => IdleLife(l2)')
                          /\ (Alive(l2)' => (Alive(l2) /\ l2 # l))
                          /\ (GenDone(l2) => GenDone(l2)')
                          /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
                          /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
                          /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
        OBVIOUS
      <3> QED
        BY <1>1a, <1>4, <2>0 DEF Dead, ExitedLife, IdleLife, Alive, GenDone
    <2>2. PreApplyInv'
      BY <2>0a, <2>0, <2>1 DEF PreApplyInv
    <2>3. NoGenInv'
      BY <2>0a, <2>0, <2>1 DEF NoGenInv
    <2>4. EpochPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "epoch" PROVE EpochPlanInv'
        BY DEF EpochPlanInv
      <3> QED
        BY <2>0a, <2>0, <2>1 DEF EpochPlanInv
    <2>5. ExitInv'
      <3>1. \A i \in 1..Len(exits') : exits'[i].k = "exit" /\ exits'[i].launch \in Launches
                                       /\ eng'[exits'[i].launch].life \in {"stopped", "exited"}
        BY <2>0a, <1>2, <1>3, <1>4, <2>1 DEF ExitInv, ExitedLife
      <3>2. \A l2 \in rolled' : Dead(l2)'
        BY <2>0a, <2>0, <2>1 DEF ExitInv
      <3> QED
        BY <2>0a, <2>0, <3>1, <3>2 DEF ExitInv, ExitedLife
    <2>6. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>0. (\A l2 \in GN : l2 \in Launches) /\ (\A w \in Worlds : w \in Launches)
        BY Assumptions DEF Sizes, PlanOk, Worlds
      <3>1. (d.active /\ d.u.phase \in {"switching", "trial"} /\ l \in GN) =>
              \A j \in 1..Len(cmds[l]) : cmds[l][j].k \in {"switch", "rollback"}
        <4> SUFFICES ASSUME d.active, d.u.phase \in {"switching", "trial"}, l \in GN,
                            NEW j \in 1..Len(cmds[l])
                     PROVE  cmds[l][j].k \in {"switch", "rollback"}
          OBVIOUS
        <4>1. CASE eng[l].gst = "prepared"
          <5>1. cmds[l] # << >> /\ cmds[l][1].k = "switch" /\ \A j2 \in 2..Len(cmds[l]) : cmds[l][j2].k = "rollback"
            BY <2>0a, <1>1a, <4>1 DEF GenPlanInv
          <5>2. j = 1 \/ j \in 2..Len(cmds[l])
            BY <1>0, IsSeqLen DEF TypeInv
          <5> QED
            BY <5>1, <5>2
        <4>2. CASE eng[l].gst # "prepared"
          BY <2>0a, <1>1a, <4>2 DEF GenPlanInv
        <4> QED
          BY <4>1, <4>2
      <3>2. d.active /\ d.u.phase \in {"switching", "trial"} =>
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
          OBVIOUS
        <4>1. l2 \in Launches
          BY <3>0
        <4>2. CASE l2 = l
          <5>1. ~Alive(l2)' /\ eng'[l2].numbered = 2 /\ cmds'[l2] = cmds[l2]
            BY <2>0a, <2>0, <1>4, <4>2 DEF GenPlanInv
          <5> QED
            BY <3>1, <4>2, <5>1
        <4>3. CASE l2 # l
          <5>1. eng'[l2] = eng[l2] /\ cmds'[l2] = cmds[l2] /\ (Alive(l2)' <=> Alive(l2))
            BY <1>4, <2>0, <4>1, <4>3 DEF Alive
          <5> QED
            BY <2>0a, <5>1 DEF GenPlanInv
        <4> QED
          BY <4>2, <4>3
      <3>3. d.active /\ d.u.phase \in {"switching", "trial"} =>
              /\ (\A i \in 1..Len(reports') :
                    reports'[i].k = "report" /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back" =>
                       \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
              /\ (d.u.back => \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)')
        BY <2>0a, <2>0, <2>1, <3>0 DEF GenPlanInv
      <3>4. (next' = 2 /\ ~d'.active /\ rolledGens' # {}) =>
              /\ \A l2 \in GN : eng'[l2].numbered = 2 /\ (Alive(l2)' => \A j \in 1..Len(cmds'[l2]) : cmds'[l2][j].k = "rollback")
              /\ \A w \in Worlds :
                    /\ \A k \in rolledAt'[w]..(Len(stream'[w]) - 1) : \A b \in Buckets : GraphAt(stream'[w], k)[b] = 1
                    /\ Alive(w)' =>
                          /\ eng'[w].gst = "steady" /\ eng'[w].gen = 1 /\ eng'[w].next = 0
                          /\ \A j \in 1..Len(cmds'[w]) : cmds'[w][j].k = "rollback"
                          /\ \A b \in Buckets : GraphAt(stream'[w], Len(stream'[w]))[b] = 1
        BY <2>0a, <2>0, <2>1, <3>0 DEF GenPlanInv
      <3> QED
        BY <2>0a, <2>0, <2>1, <3>0, <3>2, <3>3, <3>4 DEF GenPlanInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF DaemonInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

-----------------------------------------------------------------------------
(* Greet: starting launch sends hello and sets helloed = TRUE.             *)

THEOREM StepGreet ==
  ASSUME IndInv, NEW l \in Launches, Greet(l)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1>1a. /\ eng[l].life = "starting" /\ ~eng[l].helloed
         /\ eng' = [eng EXCEPT ![l].helloed = TRUE]
         /\ UNCHANGED <<daemonVars, cmds, reports, exits, faults, batchVars, blockVars>>
    BY DEF Greet
  <1>1b. \E b \in Builds : hellos' = Append(hellos, [k |-> "hello", host |-> Info[l].host, launch |-> l, build |-> b])
    BY DEF Greet
  <1>2. /\ IsSeq(hellos) /\ Len(hellos) \in Nat
        /\ IsSeq(hellos') /\ Len(hellos') = Len(hellos) + 1
        /\ (\A i \in 1..Len(hellos) : hellos'[i] = hellos[i])
        /\ hellos'[Len(hellos) + 1].k = "hello" /\ hellos'[Len(hellos) + 1].launch = l
    <2>1. IsSeq(hellos) /\ Len(hellos) \in Nat
      BY <1>0, IsSeqLen DEF TypeInv
    <2>2. PICK b \in Builds : hellos' = Append(hellos, [k |-> "hello", host |-> Info[l].host, launch |-> l, build |-> b])
      BY <1>1b
    <2> QED
      BY <2>1, <2>2, IsSeqAppend
  <1>3. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = eng[l].life /\ eng'[l].gst = eng[l].gst /\ eng'[l].gen = eng[l].gen
        /\ eng'[l].next = eng[l].next /\ eng'[l].numbered = eng[l].numbered
        /\ eng'[l].whole = eng[l].whole /\ eng'[l].shrink = eng[l].shrink /\ eng'[l].helloed = TRUE
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <1>1a, <2>1 DEF EngShape
  <1>4. TypeInv'
    BY <1>0, <1>1a, <1>2, <1>3 DEF TypeInv, TypeOK, daemonVars, batchVars, blockVars
  <1>5. StreamInv' /\ CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3> QED
        BY <1>0, <1>1a, <1>3 DEF StreamInv, WorldStreamInv, Worlds, batchVars
    <2>2. StreamInv'
      BY <1>0, <1>1a, <2>1 DEF StreamInv, batchVars
    <2>3. CommitInv' /\ PageInv'
      <3>1. UNCHANGED <<d, cmds, stream, misread, pages>>
        BY <1>1a DEF daemonVars, batchVars, blockVars
      <3> QED
        BY <3>1, CommitKept, PageKept DEF IndInv
    <2>4. ReqInv'
      BY <1>0, <1>1a, <1>3 DEF ReqInv, Expected, blockVars
    <2> QED
      BY <2>2, <2>3, <2>4
  <1>6. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, cmds, reports, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY <1>1a DEF daemonVars, batchVars, blockVars
    <2>1. \A l2 \in Launches :
            /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
            /\ (ExitedLife(l2)' <=> ExitedLife(l2)) /\ (IdleLife(l2)' <=> IdleLife(l2))
            /\ (GenDone(l2)' <=> GenDone(l2))
            /\ eng'[l2].life = eng[l2].life /\ eng'[l2].gst = eng[l2].gst
            /\ eng'[l2].gen = eng[l2].gen /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
      <3> SUFFICES ASSUME NEW l2 \in Launches
                   PROVE  /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
                          /\ (ExitedLife(l2)' <=> ExitedLife(l2)) /\ (IdleLife(l2)' <=> IdleLife(l2))
                          /\ (GenDone(l2)' <=> GenDone(l2))
                          /\ eng'[l2].life = eng[l2].life /\ eng'[l2].gst = eng[l2].gst
                          /\ eng'[l2].gen = eng[l2].gen /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
        OBVIOUS
      <3> QED
        BY <1>3, <2>0 DEF Alive, Dead, ExitedLife, IdleLife, GenDone
    <2>2. PreApplyInv'
      BY <2>0a, <2>0, <2>1 DEF PreApplyInv
    <2>3. NoGenInv'
      BY <2>0a, <2>0, <2>1 DEF NoGenInv
    <2>4. EpochPlanInv'
      BY <2>0a, <2>0, <2>1 DEF EpochPlanInv
    <2>5. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3>1. (\A l2 \in {Plan[1].nodes[i].launch : i \in DOMAIN Plan[1].nodes} : l2 \in Launches)
            /\ (\A w \in Worlds : w \in Launches)
        BY Assumptions DEF Sizes, PlanOk, Worlds
      <3> QED
        BY <2>0a, <2>0, <2>1, <3>1 DEF GenPlanInv
    <2>6. ExitInv'
      BY <2>0a, <1>2, <2>0, <2>1 DEF ExitInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF DaemonInv
  <1> QED
    BY <1>4, <1>5, <1>6 DEF IndInv

-----------------------------------------------------------------------------
(* Park: starting -> parked, reports parked, may add epoch to page owners. *)

THEOREM StepPark ==
  ASSUME IndInv, NEW l \in Launches, Park(l)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE shared == {Info[x].epoch : x \in Sharing(l)}
             h == Info[l].host
             rep == [k |-> "report", host |-> h, launch |-> l,
                     r |-> [k |-> "parked", g |-> 1,
                            shares |-> IF ~IsHead(l) THEN "none" ELSE IF shared # {} THEN "yes" ELSE "no"]]
  <1>1a. /\ eng[l].life = "starting" /\ eng[l].helloed
         /\ eng' = [eng EXCEPT ![l].life = "parked"]
         /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, batchVars, req, route, served, role, misread, late, rolled>>
    BY DEF Park
  <1>1r. reports' = Append(reports, rep)
    BY DEF Park, Report
  <1>1b. pages' = IF IsHead(l) /\ shared # {} /\ h \in DOMAIN pages
                  THEN [pages EXCEPT ![h] = [k \in DOMAIN @ |->
                          IF @[k].owners \cap shared # {} THEN [@[k] EXCEPT !.owners = @ \cup {Info[l].epoch}]
                          ELSE @[k]]]
                  ELSE pages
    BY DEF Park
  <1>2. IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>3. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
        /\ reports'[Len(reports) + 1].k = "report"
        /\ reports'[Len(reports) + 1].launch = l
        /\ reports'[Len(reports) + 1].r.k = "parked"
    <2>1. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
          /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
          /\ reports'[Len(reports) + 1] = rep
      BY <1>1r, <1>2, IsSeqAppend
    <2>2. rep.k = "report" /\ rep.launch = l /\ rep.r.k = "parked"
      OBVIOUS
    <2> QED
      BY <2>1, <2>2
  <1>4. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = "parked" /\ eng'[l].gst = eng[l].gst /\ eng'[l].gen = eng[l].gen
        /\ eng'[l].next = eng[l].next /\ eng'[l].numbered = eng[l].numbered
        /\ eng'[l].whole = eng[l].whole /\ eng'[l].shrink = eng[l].shrink /\ eng'[l].helloed = eng[l].helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <1>1a, <2>1 DEF EngShape
  <1>5. /\ DOMAIN pages' = DOMAIN Pages0
        /\ \A h2 \in DOMAIN Pages0 :
              /\ DOMAIN pages'[h2] = DOMAIN Pages0[h2]
              /\ \A k \in DOMAIN Pages0[h2] :
                    /\ PageShape(pages'[h2][k])
                    /\ pages[h2][k].owners \subseteq pages'[h2][k].owners
                    /\ pages'[h2][k].holder = pages[h2][k].holder
                    /\ pages'[h2][k].content = pages[h2][k].content
                    /\ pages'[h2][k].key = pages[h2][k].key
    <2>0. DOMAIN pages = DOMAIN Pages0 /\ \A h2 \in DOMAIN Pages0 : DOMAIN pages[h2] = DOMAIN Pages0[h2]
          /\ \A h2 \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h2] : PageShape(pages[h2][k])
      BY <1>0 DEF TypeInv
    <2>1. CASE IsHead(l) /\ shared # {} /\ h \in DOMAIN pages
      <3>1. h \in DOMAIN Pages0 /\ pages' = [pages EXCEPT ![h] = [k \in DOMAIN pages[h] |->
                                               IF pages[h][k].owners \cap shared # {}
                                               THEN [pages[h][k] EXCEPT !.owners = @ \cup {Info[l].epoch}]
                                               ELSE pages[h][k]]]
        BY <1>1b, <2>0, <2>1
      <3> QED
        BY <2>0, <3>1 DEF PageShape
    <2>2. CASE ~(IsHead(l) /\ shared # {} /\ h \in DOMAIN pages)
      BY <1>1b, <2>0, <2>2
    <2> QED
      BY <2>1, <2>2
  <1>6. TypeInv'
    <2>1. \A h2 \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h2] :
            PageShape(pages'[h2][k]) /\ pages'[h2][k].holder \in Requests \cup {0}
      BY <1>0, <1>5 DEF TypeInv
    <2> QED
      BY <1>0, <1>1a, <1>3, <1>4, <1>5, <2>1 DEF TypeInv, TypeOK, Lives, daemonVars, batchVars
  <1>7. StreamInv' /\ CommitInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3> QED
        BY <1>0, <1>1a, <1>4 DEF StreamInv, WorldStreamInv, Worlds, batchVars
    <2>2. StreamInv'
      BY <1>0, <1>1a, <2>1 DEF StreamInv, batchVars
    <2>3. CommitInv'
      BY <1>1a, CommitKept DEF IndInv, daemonVars, batchVars
    <2> QED
      BY <2>2, <2>3
  <1>8. PageInv'
    BY <1>0, <1>1a, <1>5 DEF PageInv
  <1>9. ReqInv'
    BY <1>0, <1>1a, <1>4, <1>5 DEF ReqInv, Expected
  <1>10. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, cmds, hellos, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY <1>1a DEF daemonVars, batchVars
    <2>1. \A l2 \in Launches :
            /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
            /\ (ExitedLife(l2)' <=> ExitedLife(l2)) /\ (IdleLife(l2)' <=> IdleLife(l2))
            /\ (GenDone(l2)' <=> GenDone(l2))
            /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
            /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
            /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
      <3> SUFFICES ASSUME NEW l2 \in Launches
                   PROVE  /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
                          /\ (ExitedLife(l2)' <=> ExitedLife(l2)) /\ (IdleLife(l2)' <=> IdleLife(l2))
                          /\ (GenDone(l2)' <=> GenDone(l2))
                          /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
                          /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
                          /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
        OBVIOUS
      <3> QED
        BY <1>1a, <1>4, <2>0 DEF Alive, Dead, ExitedLife, IdleLife, GenDone
    <2>2. PreApplyInv'
      BY <2>0a, <1>2, <1>3, <2>0, <2>1 DEF PreApplyInv
    <2>3. NoGenInv'
      BY <2>0a, <2>0, <2>1 DEF NoGenInv
    <2>4. EpochPlanInv'
      BY <2>0a, <2>0, <2>1 DEF EpochPlanInv
    <2>5. ExitInv'
      BY <2>0a, <1>2, <1>3, <2>0, <2>1 DEF ExitInv
    <2>6. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3>0. (\A l2 \in {Plan[1].nodes[i].launch : i \in DOMAIN Plan[1].nodes} : l2 \in Launches)
            /\ (\A w \in Worlds : w \in Launches)
        BY Assumptions DEF Sizes, PlanOk, Worlds
      <3>1. \A i \in 1..Len(reports') :
              /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                  /\ reports'[i].r.k = "prepared" =>
                    \A rl \in Launches : rl = reports'[i].launch =>
                      eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared"))
              /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                  /\ reports'[i].r.k = "rolled_back" =>
                    \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
        <4> SUFFICES ASSUME NEW i \in 1..Len(reports')
                     PROVE  /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                            /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
                            /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                                /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                                /\ reports'[i].r.k = "prepared" =>
                                  \A rl \in Launches : rl = reports'[i].launch =>
                                    eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared"))
                            /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                                /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                                /\ reports'[i].r.k = "rolled_back" =>
                                  \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
          OBVIOUS
        <4>1. CASE i \in 1..Len(reports)
          <5>1. reports'[i] = reports[i]
            BY <1>3, <4>1
          <5> QED
            BY <2>0a, <2>1, <3>0, <4>1, <5>1 DEF GenPlanInv
        <4>2. CASE i = Len(reports) + 1
          BY <1>2, <1>3, <4>2
        <4> QED
          BY <1>2, <1>3, <4>1, <4>2
      <3> QED
        BY <2>0a, <2>0, <2>1, <3>0, <3>1 DEF GenPlanInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF DaemonInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

-----------------------------------------------------------------------------
(* GiveBack: draining engine gives up an unheld page of its epoch.         *)

THEOREM StepGiveBack ==
  ASSUME IndInv, NEW l \in Launches, GiveBack(l)
  PROVE  IndInv'
  <1>0. TypeInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE h == Info[l].host
             rep == [k |-> "report", host |-> h, launch |-> l, r |-> [k |-> "shrunk", host |-> h]]
  <1>1a. /\ eng[l].life = "draining" /\ eng[l].shrink
         /\ \E k \in Owned(l) :
               /\ pages[h][k].holder = 0
               /\ pages' = [pages EXCEPT ![h][k] = GiveUp(@, {Info[l].epoch})]
         /\ UNCHANGED <<daemonVars, cmds, hellos, exits, eng, faults, batchVars, req, route, served, role,
                        misread, late, rolled>>
    BY DEF GiveBack
  <1>1r. reports' = Append(reports, rep)
    BY DEF GiveBack, Report
  <1>2. PICK k \in Owned(l) :
          pages[h][k].holder = 0 /\ pages' = [pages EXCEPT ![h][k] = GiveUp(@, {Info[l].epoch})]
    BY <1>1a
  <1>3. h \in DOMAIN Pages0 /\ k \in DOMAIN Pages0[h]
    BY <1>0, <1>2 DEF TypeInv, Owned
  <1>4. IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>5. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
        /\ reports'[Len(reports) + 1] = rep
        /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "shrunk"
    BY <1>1r, <1>4, IsSeqAppend
  <1>6. /\ DOMAIN pages' = DOMAIN Pages0
        /\ \A h2 \in DOMAIN Pages0 :
              /\ DOMAIN pages'[h2] = DOMAIN Pages0[h2]
              /\ \A k2 \in DOMAIN Pages0[h2] : ~(h2 = h /\ k2 = k) => pages'[h2][k2] = pages[h2][k2]
        /\ PageShape(pages'[h][k])
        /\ pages'[h][k].holder = 0
        /\ pages'[h][k].content = pages[h][k].content
        /\ (pages'[h][k].key = None \/ pages'[h][k].key = pages[h][k].key)
    BY <1>0, <1>2, <1>3 DEF TypeInv, PageShape, GiveUp
  <1>7. TypeInv'
    BY <1>0, <1>1a, <1>5, <1>6 DEF TypeInv, TypeOK, daemonVars, batchVars
  <1>8. StreamInv' /\ CommitInv'
    <2>1. UNCHANGED <<d, cmds, eng, stream, pos, graph, installed, released, switching, ran, misrun>>
      BY <1>1a DEF daemonVars, batchVars
    <2> QED
      BY <2>1, StreamKept, CommitKept DEF IndInv
  <1>9. PageInv'
    BY <1>0, <1>1a, <1>6 DEF PageInv
  <1>10. ReqInv'
    <2> SUFFICES ASSUME NEW q \in Requests, req[q].st = "running"
                 PROVE  /\ req[q].engine \in Launches /\ req[q].host = Info[req[q].engine].host
                        /\ req[q].epoch = Info[req[q].engine].epoch
                        /\ req[q].host \in DOMAIN Pages0 /\ req[q].page \in DOMAIN Pages0[req[q].host]
                        /\ eng[req[q].engine].life \in {"serving", "draining"}
                        /\ req[q].epoch \in pages'[req[q].host][req[q].page].owners
                        /\ pages'[req[q].host][req[q].page].holder = q
                        /\ pages'[req[q].host][req[q].page].content = Expected(q)
      BY <1>1a DEF ReqInv, Expected
    <2>1. /\ req[q].engine \in Launches /\ req[q].host = Info[req[q].engine].host
          /\ req[q].epoch = Info[req[q].engine].epoch
          /\ req[q].host \in DOMAIN Pages0 /\ req[q].page \in DOMAIN Pages0[req[q].host]
          /\ eng[req[q].engine].life \in {"serving", "draining"}
          /\ req[q].epoch \in pages[req[q].host][req[q].page].owners
          /\ pages[req[q].host][req[q].page].holder = q
          /\ pages[req[q].host][req[q].page].content = Expected(q)
      BY <1>0 DEF ReqInv
    <2>2. ~(req[q].host = h /\ req[q].page = k)
      BY <2>1, <1>2, Assumptions DEF Sizes
    <2>3. pages'[req[q].host][req[q].page] = pages[req[q].host][req[q].page]
      BY <2>1, <2>2, <1>6
    <2> QED
      BY <2>1, <2>3
  <1>11. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv
      BY <1>0 DEF DaemonInv
    <2>0. UNCHANGED <<d, next, cmds, hellos, exits, eng, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY <1>1a DEF daemonVars, batchVars
    <2>1. PreApplyInv'
      BY <2>0a, <1>4, <1>5, <2>0 DEF PreApplyInv
    <2>2. NoGenInv'
      BY <2>0a, <2>0 DEF NoGenInv
    <2>3. EpochPlanInv'
      BY <2>0a, <2>0 DEF EpochPlanInv, Dead, IdleLife
    <2>4. ExitInv'
      BY <2>0a, <1>4, <1>5, <2>0 DEF ExitInv, Dead, ExitedLife
    <2>5. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3>1. \A i \in 1..Len(reports') :
              /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                  /\ reports'[i].r.k = "prepared" =>
                    eng[reports'[i].launch].numbered = 2 /\ (Alive(reports'[i].launch) => eng[reports'[i].launch].gst = "prepared"))
              /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                  /\ reports'[i].r.k = "rolled_back" => GenDone(reports'[i].launch))
        BY <2>0a, <1>4, <1>5 DEF GenPlanInv
      <3> QED
        BY <2>0a, <2>0, <3>1 DEF GenPlanInv, GenDone, Alive
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF DaemonInv
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10, <1>11 DEF IndInv

-----------------------------------------------------------------------------
(* Drained: draining -> parked when no running request is on l.            *)

THEOREM StepDrained ==
  ASSUME IndInv, NEW l \in Launches, Drained(l)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE rep == [k |-> "report", host |-> Info[l].host, launch |-> l,
                     r |-> [k |-> "drained", epoch |-> Info[l].epoch]]
  <1>1a. /\ eng[l].life = "draining" /\ ~Holds(l)
         /\ eng' = [eng EXCEPT ![l].life = "parked"]
         /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, batchVars, blockVars>>
    BY DEF Drained
  <1>1r. reports' = Append(reports, rep)
    BY DEF Drained, Report
  <1>2. IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>3. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ (\A i \in 1..Len(reports) : reports'[i] = reports[i])
        /\ reports'[Len(reports) + 1] = rep
        /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "drained"
    BY <1>1r, <1>2, IsSeqAppend
  <1>4. /\ DOMAIN eng' = Launches
        /\ (\A l2 \in Launches : l2 # l => eng'[l2] = eng[l2])
        /\ EngShape(eng'[l])
        /\ eng'[l].life = "parked" /\ eng'[l].gst = eng[l].gst /\ eng'[l].gen = eng[l].gen
        /\ eng'[l].next = eng[l].next /\ eng'[l].numbered = eng[l].numbered
        /\ eng'[l].whole = eng[l].whole /\ eng'[l].shrink = eng[l].shrink /\ eng'[l].helloed = eng[l].helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[l])
      BY <1>0 DEF TypeInv
    <2> QED
      BY <1>1a, <2>1 DEF EngShape
  <1>5. TypeInv'
    BY <1>0, <1>1a, <1>3, <1>4 DEF TypeInv, TypeOK, Lives, daemonVars, batchVars, blockVars
  <1>6. StreamInv' /\ CommitInv' /\ PageInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3> QED
        BY <1>0, <1>1a, <1>4 DEF StreamInv, WorldStreamInv, Worlds, batchVars
    <2>2. StreamInv'
      BY <1>0, <1>1a, <2>1 DEF StreamInv, batchVars
    <2>3. CommitInv' /\ PageInv'
      <3>1. UNCHANGED <<d, cmds, stream, misread, pages>>
        BY <1>1a DEF daemonVars, batchVars, blockVars
      <3> QED
        BY <3>1, CommitKept, PageKept DEF IndInv
    <2> QED
      BY <2>2, <2>3
  <1>7. ReqInv'
    BY <1>0, <1>1a, <1>4 DEF ReqInv, Expected, Holds, blockVars
  <1>8. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, cmds, hellos, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
      BY <1>1a DEF daemonVars, batchVars, blockVars
    <2>1. \A l2 \in Launches :
            /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
            /\ (ExitedLife(l2)' <=> ExitedLife(l2)) /\ (IdleLife(l2) => IdleLife(l2)')
            /\ (GenDone(l2)' <=> GenDone(l2))
            /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
            /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
            /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
      <3> SUFFICES ASSUME NEW l2 \in Launches
                   PROVE  /\ (Alive(l2)' <=> Alive(l2)) /\ (Dead(l2)' <=> Dead(l2))
                          /\ (ExitedLife(l2)' <=> ExitedLife(l2)) /\ (IdleLife(l2) => IdleLife(l2)')
                          /\ (GenDone(l2)' <=> GenDone(l2))
                          /\ (eng[l2].life = "absent" => eng'[l2].life = "absent")
                          /\ eng'[l2].gst = eng[l2].gst /\ eng'[l2].gen = eng[l2].gen
                          /\ eng'[l2].next = eng[l2].next /\ eng'[l2].numbered = eng[l2].numbered
        OBVIOUS
      <3> QED
        BY <1>1a, <1>4, <2>0 DEF Alive, Dead, ExitedLife, IdleLife, GenDone
    <2>2. PreApplyInv'
      BY <2>0a, <1>2, <1>3, <2>0, <2>1 DEF PreApplyInv
    <2>3. NoGenInv'
      BY <2>0a, <2>0, <2>1 DEF NoGenInv
    <2>4. EpochPlanInv'
      BY <2>0a, <2>0, <2>1 DEF EpochPlanInv
    <2>5. ExitInv'
      BY <2>0a, <1>2, <1>3, <2>0, <2>1 DEF ExitInv
    <2>6. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3>0. (\A l2 \in {Plan[1].nodes[i].launch : i \in DOMAIN Plan[1].nodes} : l2 \in Launches)
            /\ (\A w \in Worlds : w \in Launches)
        BY Assumptions DEF Sizes, PlanOk, Worlds
      <3>1. \A i \in 1..Len(reports') :
              /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                  /\ reports'[i].r.k = "prepared" =>
                    \A rl \in Launches : rl = reports'[i].launch =>
                      eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared"))
              /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                  /\ reports'[i].r.k = "rolled_back" =>
                    \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
        <4> SUFFICES ASSUME NEW i \in 1..Len(reports')
                     PROVE  /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                            /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report" => reports'[i].r.k # "rolled_back")
                            /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                                /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                                /\ reports'[i].r.k = "prepared" =>
                                  \A rl \in Launches : rl = reports'[i].launch =>
                                    eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared"))
                            /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                                /\ reports'[i].launch \in {Plan[1].nodes[k].launch : k \in DOMAIN Plan[1].nodes}
                                /\ reports'[i].r.k = "rolled_back" =>
                                  \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
          OBVIOUS
        <4>1. CASE i \in 1..Len(reports)
          <5>1. reports'[i] = reports[i]
            BY <1>3, <4>1
          <5> QED
            BY <2>0a, <2>1, <3>0, <4>1, <5>1 DEF GenPlanInv
        <4>2. CASE i = Len(reports) + 1
          BY <1>2, <1>3, <4>2
        <4> QED
          BY <1>2, <1>3, <4>1, <4>2
      <3> QED
        BY <2>0a, <2>0, <2>1, <3>0, <3>1 DEF GenPlanInv
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6 DEF DaemonInv
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8 DEF IndInv
=============================================================================
