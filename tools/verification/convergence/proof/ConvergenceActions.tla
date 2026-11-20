------------------------- MODULE ConvergenceActions -------------------------
(***************************************************************************)
(* Inductive step for requests and replicas (`Arrive`, `Decode`, `Finish`, *)
(* `Migrate`, `Follow`, `RoleSwitch`) and the step-level proofs of E1 to   *)
(* E4 (`RoleOnly`, `SwitchMovesNoBlock`, `KeptEpoch`, `OneAtATime`).       *)
(***************************************************************************)
EXTENDS ConvergenceBase

USE Assumptions DEF Design

-----------------------------------------------------------------------------
(* Request actions.                                                        *)

THEOREM StepArrive ==
  ASSUME IndInv, NEW q \in Requests, NEW r \in Replicas, Arrive(q, r)
  PROVE  IndInv'
  <1>0. TypeInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE e == route[r]
             keep == req[q].st = "migrating" /\ ~d.u.recompute
  <1>1. /\ req[q].st \in {"idle", "migrating"}
        /\ UNCHANGED <<daemonVars, engineVars, batchVars, route, served, role, rolled>>
    BY DEF Arrive
  <1>2. PICK l \in EnginesOf(r, e) :
          LET h == Info[l].host
              was == req[q].epoch
          IN /\ eng[l].life = "serving" /\ h \in DOMAIN pages
             /\ late' = (late \/ l \in RolledTargets)
             /\ IF keep
                THEN \E k \in Free(h, e) :
                       /\ misread' = (misread \/ \E c \in Cached(h, Content(was)) : pages[h][c].content # Content(was))
                       /\ pages' = [pages EXCEPT ![h][k].holder = q, ![h][k].content = Mixed, ![h][k].key = None]
                       /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                     host |-> h, page |-> k, keep |-> TRUE, was |-> was]]
                ELSE \/ \E k \in Cached(h, Content(e)) :
                          /\ e \in pages[h][k].owners
                          /\ misread' = (misread \/ pages[h][k].content # Content(e))
                          /\ pages' = [pages EXCEPT ![h][k].holder = q]
                          /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                        host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
                     \/ \E k \in Free(h, e) :
                          /\ UNCHANGED misread
                          /\ pages' = [pages EXCEPT ![h][k].holder = q, ![h][k].content = Content(e), ![h][k].key = None]
                          /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                        host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
    BY DEF Arrive
  <1> DEFINE h == Info[l].host
             was == req[q].epoch
  <1>3. l \in Launches /\ Info[l].epoch = e /\ h \in DOMAIN Pages0
    BY <1>2 DEF EnginesOf, Worlds
  <1>4. ~late /\ l \notin rolled /\ late' = FALSE /\ late' = late
    <2>1. ~late /\ \A x \in rolled : Dead(x)
      BY DEF DaemonInv, ExitInv
    <2>2. ~Dead(l)
      BY <1>2 DEF Dead
    <2> QED
      BY <1>2, <2>1, <2>2 DEF RolledTargets, TypeOK
  <1>5. ~misread /\ misread' = FALSE
    <2>1. ~misread
      BY DEF PageInv
    <2>2. CASE keep
      <3>1. PICK k \in Free(h, e) :
              misread' = (misread \/ \E c \in Cached(h, Content(was)) : pages[h][c].content # Content(was))
        BY <1>2, <2>2
      <3>2. \A c \in Cached(h, Content(was)) : pages[h][c].content = Content(was)
        <4> SUFFICES ASSUME NEW c \in Cached(h, Content(was)) PROVE pages[h][c].content = Content(was)
          OBVIOUS
        <4>1. c \in DOMAIN Pages0[h] /\ pages[h][c].key = Content(was)
          BY <1>3 DEF Cached
        <4>2. pages[h][c].key # None
          BY <4>1, ContentNotNone
        <4> QED
          BY <4>1, <4>2, <1>3 DEF PageInv
      <3> QED
        BY <2>1, <3>1, <3>2
    <2>3. CASE ~keep
      <3>1. \/ \E k \in Cached(h, Content(e)) :
                 /\ e \in pages[h][k].owners
                 /\ misread' = (misread \/ pages[h][k].content # Content(e))
            \/ \E k \in Free(h, e) : UNCHANGED misread
        BY <1>2, <2>3
      <3>2. CASE \E k \in Cached(h, Content(e)) :
                   e \in pages[h][k].owners /\ misread' = (misread \/ pages[h][k].content # Content(e))
        <4>1. PICK k \in Cached(h, Content(e)) :
                e \in pages[h][k].owners /\ misread' = (misread \/ pages[h][k].content # Content(e))
          BY <3>2
        <4>2. k \in DOMAIN Pages0[h] /\ pages[h][k].key = Content(e) /\ pages[h][k].key # None
          BY <4>1, <1>3, ContentNotNone DEF Cached
        <4>3. pages[h][k].content = Content(e)
          BY <4>2, <1>3 DEF PageInv
        <4> QED
          BY <2>1, <4>1, <4>3
      <3>3. CASE \E k \in Free(h, e) : UNCHANGED misread
        BY <2>1, <3>3 DEF TypeOK
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>2, <2>3
  (* Common properties of the page k allocated to q in all three branches. *)
  <1>6. \E k \in DOMAIN Pages0[h] :
          /\ pages[h][k].holder = 0
          /\ e \in pages[h][k].owners
          /\ DOMAIN pages' = DOMAIN Pages0
          /\ \A h2 \in DOMAIN Pages0 :
                /\ DOMAIN pages'[h2] = DOMAIN Pages0[h2]
                /\ \A k2 \in DOMAIN Pages0[h2] :
                      ~(h2 = h /\ k2 = k) => pages'[h2][k2] = pages[h2][k2]
          /\ PageShape(pages'[h][k])
          /\ pages'[h][k].owners = pages[h][k].owners
          /\ pages'[h][k].holder = q
          /\ pages'[h][k].key # None => pages'[h][k].content = pages'[h][k].key
          /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                        host |-> h, page |-> k, keep |-> keep, was |-> was]]
          /\ pages'[h][k].content = IF keep THEN Mixed ELSE Content(e)
    <2>1. CASE keep
      <3>1. PICK k \in Free(h, e) :
              /\ pages' = [pages EXCEPT ![h][k].holder = q, ![h][k].content = Mixed, ![h][k].key = None]
              /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                            host |-> h, page |-> k, keep |-> TRUE, was |-> was]]
        BY <1>2, <2>1
      <3>2. k \in DOMAIN Pages0[h] /\ e \in pages[h][k].owners /\ pages[h][k].holder = 0
        BY <3>1, <1>3 DEF Free
      <3>3. PageShape(pages'[h][k]) /\ pages'[h][k].owners = pages[h][k].owners
            /\ pages'[h][k].holder = q /\ pages'[h][k].content = Mixed /\ pages'[h][k].key = None
        BY <3>1, <3>2, <1>3 DEF PageShape
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3, <1>3
    <2>2. CASE ~keep
      <3>1. \/ \E k \in Cached(h, Content(e)) :
                 /\ e \in pages[h][k].owners
                 /\ pages' = [pages EXCEPT ![h][k].holder = q]
                 /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                               host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
            \/ \E k \in Free(h, e) :
                 /\ pages' = [pages EXCEPT ![h][k].holder = q, ![h][k].content = Content(e), ![h][k].key = None]
                 /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                               host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
        BY <1>2, <2>2
      <3>2. CASE \E k \in Cached(h, Content(e)) :
                   /\ e \in pages[h][k].owners
                   /\ pages' = [pages EXCEPT ![h][k].holder = q]
                   /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                 host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
        <4>1. PICK k \in Cached(h, Content(e)) :
                /\ e \in pages[h][k].owners
                /\ pages' = [pages EXCEPT ![h][k].holder = q]
                /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                              host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
          BY <3>2
        <4>2. k \in DOMAIN Pages0[h] /\ pages[h][k].key = Content(e) /\ pages[h][k].holder = 0
          BY <4>1, <1>3 DEF Cached
        <4>3. pages[h][k].content = Content(e)
          BY <4>2, <1>3, ContentNotNone DEF PageInv
        <4>4. PageShape(pages'[h][k]) /\ pages'[h][k].owners = pages[h][k].owners
              /\ pages'[h][k].holder = q /\ pages'[h][k].content = Content(e) /\ pages'[h][k].key = Content(e)
          BY <4>1, <4>2, <4>3, <1>3 DEF PageShape
        <4> QED
          BY <2>2, <4>1, <4>2, <4>4, <1>3
      <3>3. CASE \E k \in Free(h, e) :
                   /\ pages' = [pages EXCEPT ![h][k].holder = q, ![h][k].content = Content(e), ![h][k].key = None]
                   /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                 host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
        <4>1. PICK k \in Free(h, e) :
                /\ pages' = [pages EXCEPT ![h][k].holder = q, ![h][k].content = Content(e), ![h][k].key = None]
                /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                              host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
          BY <3>3
        <4>2. k \in DOMAIN Pages0[h] /\ e \in pages[h][k].owners /\ pages[h][k].holder = 0
          BY <4>1, <1>3 DEF Free
        <4>3. PageShape(pages'[h][k]) /\ pages'[h][k].owners = pages[h][k].owners
              /\ pages'[h][k].holder = q /\ pages'[h][k].content = Content(e) /\ pages'[h][k].key = None
          BY <4>1, <4>2, <1>3 DEF PageShape
        <4> QED
          BY <2>2, <4>1, <4>2, <4>3, <1>3
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>1, <2>2
  <1>7. PICK k \in DOMAIN Pages0[h] :
          /\ pages[h][k].holder = 0
          /\ e \in pages[h][k].owners
          /\ DOMAIN pages' = DOMAIN Pages0
          /\ \A h2 \in DOMAIN Pages0 :
                /\ DOMAIN pages'[h2] = DOMAIN Pages0[h2]
                /\ \A k2 \in DOMAIN Pages0[h2] :
                      ~(h2 = h /\ k2 = k) => pages'[h2][k2] = pages[h2][k2]
          /\ PageShape(pages'[h][k])
          /\ pages'[h][k].owners = pages[h][k].owners
          /\ pages'[h][k].holder = q
          /\ pages'[h][k].key # None => pages'[h][k].content = pages'[h][k].key
          /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                        host |-> h, page |-> k, keep |-> keep, was |-> was]]
          /\ pages'[h][k].content = IF keep THEN Mixed ELSE Content(e)
    BY <1>6
  <1>8. TypeInv'
    <2>1. TypeOK'
      BY <1>1, <1>4, <1>5 DEF TypeOK, daemonVars, engineVars, batchVars
    <2>2. DOMAIN req' = Requests /\ \A x \in Requests :
            ReqShape(req'[x]) /\ req'[x].st \in {"idle", "running", "migrating", "done"} /\ req'[x].keep \in BOOLEAN
      BY <1>7 DEF ReqShape
    <2>3. DOMAIN pages' = DOMAIN Pages0 /\ \A h2 \in DOMAIN Pages0 :
            DOMAIN pages'[h2] = DOMAIN Pages0[h2]
            /\ \A k2 \in DOMAIN Pages0[h2] : PageShape(pages'[h2][k2]) /\ pages'[h2][k2].holder \in Requests \cup {0}
      BY <1>7
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3 DEF daemonVars, engineVars, batchVars
  <1>9. StreamInv' /\ CommitInv' /\ DaemonInv'
    <2>1. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, stream, pos, graph, installed, released,
                      switching, ran, misrun, rolledAt, rolledGens, late, rolled>>
      BY <1>1, <1>4 DEF daemonVars, engineVars, batchVars
    <2> QED
      BY <2>1, StreamKept, CommitKept, DaemonKept DEF IndInv
  <1>10. PageInv'
    BY <1>5, <1>7 DEF PageInv
  <1>11. ReqInv'
    <2> SUFFICES ASSUME NEW x \in Requests, req'[x].st = "running"
                 PROVE  /\ req'[x].engine \in Launches
                        /\ req'[x].host = Info[req'[x].engine].host
                        /\ req'[x].epoch = Info[req'[x].engine].epoch
                        /\ req'[x].host \in DOMAIN Pages0
                        /\ req'[x].page \in DOMAIN Pages0[req'[x].host]
                        /\ eng'[req'[x].engine].life \in {"serving", "draining"}
                        /\ req'[x].epoch \in pages'[req'[x].host][req'[x].page].owners
                        /\ pages'[req'[x].host][req'[x].page].holder = x
                        /\ pages'[req'[x].host][req'[x].page].content = Expected(x)'
      BY DEF ReqInv
    <2>1. CASE x = q
      BY <2>1, <1>1, <1>2, <1>3, <1>7 DEF Expected, engineVars
    <2>2. CASE x # q
      <3>1. req'[x] = req[x] /\ req[x].st = "running" /\ eng' = eng
        BY <2>2, <1>7, <1>1 DEF engineVars
      <3>2. /\ req[x].engine \in Launches /\ req[x].host = Info[req[x].engine].host
            /\ req[x].epoch = Info[req[x].engine].epoch
            /\ req[x].host \in DOMAIN Pages0 /\ req[x].page \in DOMAIN Pages0[req[x].host]
            /\ eng[req[x].engine].life \in {"serving", "draining"}
            /\ req[x].epoch \in pages[req[x].host][req[x].page].owners
            /\ pages[req[x].host][req[x].page].holder = x
            /\ pages[req[x].host][req[x].page].content = Expected(x)
        BY <3>1 DEF ReqInv
      <3>3a. x # 0
        BY ONLY Assumptions DEF Sizes
      <3>3. ~(req[x].host = h /\ req[x].page = k)
        BY ONLY <3>2, <1>7, <3>3a
      <3>4. pages'[req[x].host][req[x].page] = pages[req[x].host][req[x].page]
        BY <3>2, <3>3, <1>7
      <3> QED
        BY <3>1, <3>2, <3>4 DEF Expected
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11 DEF IndInv

THEOREM StepDecode ==
  ASSUME IndInv, NEW q \in Requests, Decode(q)
  PROVE  IndInv'
  <1>0. TypeInv /\ PageInv /\ ReqInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE x == req[q]
  <1>1. /\ x.st = "running" /\ eng[x.engine].life \in {"serving", "draining"}
        /\ misread' = (misread \/ pages[x.host][x.page].content # Expected(q)
                               \/ pages[x.host][x.page].holder # q)
        /\ late' = (late \/ x.engine \in RolledTargets)
        /\ UNCHANGED <<daemonVars, engineVars, batchVars, pages, req, route, served, role, rolled>>
    BY DEF Decode
  <1>2. pages[x.host][x.page].content = Expected(q) /\ pages[x.host][x.page].holder = q
    BY <1>0, <1>1 DEF ReqInv
  <1>3. ~misread /\ misread' = misread
    BY <1>0, <1>1, <1>2 DEF PageInv, TypeInv, TypeOK
  <1>4. ~late /\ x.engine \notin rolled /\ late' = late
    <2>1. ~late /\ \A l \in rolled : Dead(l)
      BY <1>0 DEF DaemonInv, ExitInv
    <2>2. ~Dead(x.engine)
      BY <1>1 DEF Dead
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF RolledTargets, TypeInv, TypeOK
  <1>5. UNCHANGED vars
    BY <1>1, <1>3, <1>4 DEF vars, daemonVars, engineVars, batchVars, blockVars
  <1> QED
    BY <1>5, StreamKept, CommitKept, PageKept, ReqKept, DaemonKept
       DEF vars, daemonVars, engineVars, batchVars, blockVars, IndInv, TypeInv, TypeOK

THEOREM StepFinish ==
  ASSUME IndInv, NEW q \in Requests, Finish(q)
  PROVE  IndInv'
  <1>0. TypeInv /\ PageInv /\ ReqInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE x == req[q]
  <1>1. /\ x.st = "running" /\ eng[x.engine].life \in {"serving", "draining"}
        /\ req' = [req EXCEPT ![q].st = "done"]
        /\ pages' = [pages EXCEPT ![x.host][x.page].holder = 0,
                                  ![x.host][x.page].key = IF x.keep THEN None ELSE Content(x.epoch)]
        /\ UNCHANGED <<daemonVars, engineVars, batchVars, route, served, role, misread, late, rolled>>
    BY DEF Finish
  <1>2. /\ x.host \in DOMAIN Pages0 /\ x.page \in DOMAIN Pages0[x.host]
        /\ pages[x.host][x.page].holder = q
        /\ pages[x.host][x.page].content = Expected(q)
    BY <1>1 DEF ReqInv
  <1>3. /\ DOMAIN pages' = DOMAIN Pages0
        /\ \A h \in DOMAIN Pages0 : DOMAIN pages'[h] = DOMAIN Pages0[h]
             /\ \A k \in DOMAIN Pages0[h] :
                   ~(h = x.host /\ k = x.page) => pages'[h][k] = pages[h][k]
        /\ PageShape(pages'[x.host][x.page])
        /\ pages'[x.host][x.page].holder = 0
        /\ pages'[x.host][x.page].content = pages[x.host][x.page].content
        /\ pages'[x.host][x.page].key = IF x.keep THEN None ELSE Content(x.epoch)
    <2>1. DOMAIN pages' = DOMAIN Pages0
          /\ \A h \in DOMAIN Pages0 : DOMAIN pages'[h] = DOMAIN Pages0[h]
               /\ \A k \in DOMAIN Pages0[h] :
                     ~(h = x.host /\ k = x.page) => pages'[h][k] = pages[h][k]
      BY <1>1, <1>2
    <2>2. pages'[x.host][x.page] = [pages[x.host][x.page] EXCEPT !.holder = 0,
                                                                 !.key = IF x.keep THEN None ELSE Content(x.epoch)]
      BY <1>1, <1>2
    <2>3. PageShape(pages[x.host][x.page])
      BY <1>2
    <2> QED
      BY <2>1, <2>2, <2>3 DEF PageShape
  <1>4. TypeInv'
    <2>1. DOMAIN req' = Requests /\ \A y \in Requests :
            ReqShape(req'[y]) /\ req'[y].st \in {"idle", "running", "migrating", "done"} /\ req'[y].keep \in BOOLEAN
      BY <1>1 DEF ReqShape
    <2>2. DOMAIN pages' = DOMAIN Pages0 /\ \A h \in DOMAIN Pages0 :
            DOMAIN pages'[h] = DOMAIN Pages0[h]
            /\ \A k \in DOMAIN Pages0[h] : PageShape(pages'[h][k]) /\ pages'[h][k].holder \in Requests \cup {0}
      BY <1>3
    <2> QED
      BY <1>1, <2>1, <2>2 DEF TypeOK, daemonVars, engineVars, batchVars
  <1>5. StreamInv' /\ CommitInv' /\ DaemonInv'
    <2>1. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, stream, pos, graph, installed, released,
                      switching, ran, misrun, rolledAt, rolledGens, late, rolled>>
      BY <1>1 DEF daemonVars, engineVars, batchVars
    <2> QED
      BY <2>1, StreamKept, CommitKept, DaemonKept DEF IndInv
  <1>6. PageInv'
    <2>1. ~misread'
      BY <1>1 DEF PageInv
    <2>2. ASSUME NEW h \in DOMAIN Pages0, NEW k \in DOMAIN Pages0[h], pages'[h][k].key # None
          PROVE  pages'[h][k].content = pages'[h][k].key
      <3>1. CASE h = x.host /\ k = x.page
        <4>1. ~x.keep /\ pages'[h][k].key = Content(x.epoch)
          <5>0. pages'[h][k].key # None
            BY <2>2
          <5>1. x.keep \in BOOLEAN
            OBVIOUS
          <5>2. CASE x.keep
            <6>1. pages'[h][k].key = None
              BY ONLY <3>1, <1>3, <5>2
            <6> QED
              BY ONLY <5>0, <6>1
          <5>3. CASE ~x.keep
            BY ONLY <3>1, <1>3, <5>3
          <5> QED
            BY ONLY <5>1, <5>2, <5>3
        <4>2. Expected(q) = Content(x.epoch)
          BY ONLY <4>1 DEF Expected
        <4> QED
          BY ONLY <3>1, <4>1, <4>2, <1>2, <1>3
      <3>2. CASE ~(h = x.host /\ k = x.page)
        <4>0. h \in DOMAIN Pages0 /\ k \in DOMAIN Pages0[h] /\ pages'[h][k].key # None
          BY <2>2
        <4>1. pages'[h][k] = pages[h][k]
          BY ONLY <3>2, <1>3, <4>0
        <4> QED
          BY ONLY <1>0, <4>0, <4>1 DEF PageInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2 DEF PageInv
  <1>7. ReqInv'
    <2> SUFFICES ASSUME NEW y \in Requests, req'[y].st = "running"
                 PROVE  /\ req'[y].engine \in Launches
                        /\ req'[y].host = Info[req'[y].engine].host
                        /\ req'[y].epoch = Info[req'[y].engine].epoch
                        /\ req'[y].host \in DOMAIN Pages0
                        /\ req'[y].page \in DOMAIN Pages0[req'[y].host]
                        /\ eng'[req'[y].engine].life \in {"serving", "draining"}
                        /\ req'[y].epoch \in pages'[req'[y].host][req'[y].page].owners
                        /\ pages'[req'[y].host][req'[y].page].holder = y
                        /\ pages'[req'[y].host][req'[y].page].content = Expected(y)'
      BY DEF ReqInv
    <2>1. y # q /\ req'[y] = req[y] /\ req[y].st = "running" /\ eng' = eng
      <3>1. ReqShape(req[q]) /\ req'[q].st = "done"
        BY <1>1 DEF ReqShape
      <3> QED
        BY <1>1, <3>1 DEF engineVars
    <2>2. /\ req[y].engine \in Launches /\ req[y].host = Info[req[y].engine].host
          /\ req[y].epoch = Info[req[y].engine].epoch
          /\ req[y].host \in DOMAIN Pages0 /\ req[y].page \in DOMAIN Pages0[req[y].host]
          /\ eng[req[y].engine].life \in {"serving", "draining"}
          /\ req[y].epoch \in pages[req[y].host][req[y].page].owners
          /\ pages[req[y].host][req[y].page].holder = y
          /\ pages[req[y].host][req[y].page].content = Expected(y)
      BY <2>1 DEF ReqInv
    <2>3. ~(req[y].host = x.host /\ req[y].page = x.page)
      BY <2>1, <2>2, <1>2
    <2>4. pages'[req[y].host][req[y].page] = pages[req[y].host][req[y].page]
      BY <2>2, <2>3, <1>3
    <2> QED
      BY <2>1, <2>2, <2>4 DEF Expected
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7 DEF IndInv

THEOREM StepMigrate ==
  ASSUME IndInv, NEW q \in Requests, Migrate(q)
  PROVE  IndInv'
  <1>0. TypeInv /\ PageInv /\ ReqInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE x == req[q]
  <1>1. /\ x.st = "running" /\ eng[x.engine].life = "draining" /\ ~d.u.complete
        /\ req' = [req EXCEPT ![q].st = "migrating"]
        /\ pages' = [pages EXCEPT ![x.host][x.page].holder = 0,
                                  ![x.host][x.page].key = IF x.keep THEN None ELSE Content(x.epoch)]
        /\ UNCHANGED <<daemonVars, engineVars, batchVars, route, served, role, misread, late, rolled>>
    BY DEF Migrate
  <1>2. /\ x.host \in DOMAIN Pages0 /\ x.page \in DOMAIN Pages0[x.host]
        /\ pages[x.host][x.page].holder = q
        /\ pages[x.host][x.page].content = Expected(q)
    BY <1>1 DEF ReqInv
  <1>3. /\ DOMAIN pages' = DOMAIN Pages0
        /\ \A h \in DOMAIN Pages0 : DOMAIN pages'[h] = DOMAIN Pages0[h]
             /\ \A k \in DOMAIN Pages0[h] :
                   ~(h = x.host /\ k = x.page) => pages'[h][k] = pages[h][k]
        /\ PageShape(pages'[x.host][x.page])
        /\ pages'[x.host][x.page].holder = 0
        /\ pages'[x.host][x.page].content = pages[x.host][x.page].content
        /\ pages'[x.host][x.page].key = IF x.keep THEN None ELSE Content(x.epoch)
    <2>1. DOMAIN pages' = DOMAIN Pages0
          /\ \A h \in DOMAIN Pages0 : DOMAIN pages'[h] = DOMAIN Pages0[h]
               /\ \A k \in DOMAIN Pages0[h] :
                     ~(h = x.host /\ k = x.page) => pages'[h][k] = pages[h][k]
      BY <1>1, <1>2
    <2>2. pages'[x.host][x.page] = [pages[x.host][x.page] EXCEPT !.holder = 0,
                                                                 !.key = IF x.keep THEN None ELSE Content(x.epoch)]
      BY <1>1, <1>2
    <2>3. PageShape(pages[x.host][x.page])
      BY <1>2
    <2> QED
      BY <2>1, <2>2, <2>3 DEF PageShape
  <1>4. TypeInv'
    <2>1. DOMAIN req' = Requests /\ \A y \in Requests :
            ReqShape(req'[y]) /\ req'[y].st \in {"idle", "running", "migrating", "done"} /\ req'[y].keep \in BOOLEAN
      BY <1>1 DEF ReqShape
    <2>2. DOMAIN pages' = DOMAIN Pages0 /\ \A h \in DOMAIN Pages0 :
            DOMAIN pages'[h] = DOMAIN Pages0[h]
            /\ \A k \in DOMAIN Pages0[h] : PageShape(pages'[h][k]) /\ pages'[h][k].holder \in Requests \cup {0}
      BY <1>3
    <2> QED
      BY <1>1, <2>1, <2>2 DEF TypeOK, daemonVars, engineVars, batchVars
  <1>5. StreamInv' /\ CommitInv' /\ DaemonInv'
    <2>1. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, stream, pos, graph, installed, released,
                      switching, ran, misrun, rolledAt, rolledGens, late, rolled>>
      BY <1>1 DEF daemonVars, engineVars, batchVars
    <2> QED
      BY <2>1, StreamKept, CommitKept, DaemonKept DEF IndInv
  <1>6. PageInv'
    <2>1. ~misread'
      BY <1>1 DEF PageInv
    <2>2. ASSUME NEW h \in DOMAIN Pages0, NEW k \in DOMAIN Pages0[h], pages'[h][k].key # None
          PROVE  pages'[h][k].content = pages'[h][k].key
      <3>1. CASE h = x.host /\ k = x.page
        <4>1. ~x.keep /\ pages'[h][k].key = Content(x.epoch)
          <5>0. pages'[h][k].key # None
            BY <2>2
          <5>1. x.keep \in BOOLEAN
            OBVIOUS
          <5>2. CASE x.keep
            <6>1. pages'[h][k].key = None
              BY ONLY <3>1, <1>3, <5>2
            <6> QED
              BY ONLY <5>0, <6>1
          <5>3. CASE ~x.keep
            BY ONLY <3>1, <1>3, <5>3
          <5> QED
            BY ONLY <5>1, <5>2, <5>3
        <4>2. Expected(q) = Content(x.epoch)
          BY ONLY <4>1 DEF Expected
        <4> QED
          BY ONLY <3>1, <4>1, <4>2, <1>2, <1>3
      <3>2. CASE ~(h = x.host /\ k = x.page)
        <4>0. h \in DOMAIN Pages0 /\ k \in DOMAIN Pages0[h] /\ pages'[h][k].key # None
          BY <2>2
        <4>1. pages'[h][k] = pages[h][k]
          BY ONLY <3>2, <1>3, <4>0
        <4> QED
          BY ONLY <1>0, <4>0, <4>1 DEF PageInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2 DEF PageInv
  <1>7. ReqInv'
    <2> SUFFICES ASSUME NEW y \in Requests, req'[y].st = "running"
                 PROVE  /\ req'[y].engine \in Launches
                        /\ req'[y].host = Info[req'[y].engine].host
                        /\ req'[y].epoch = Info[req'[y].engine].epoch
                        /\ req'[y].host \in DOMAIN Pages0
                        /\ req'[y].page \in DOMAIN Pages0[req'[y].host]
                        /\ eng'[req'[y].engine].life \in {"serving", "draining"}
                        /\ req'[y].epoch \in pages'[req'[y].host][req'[y].page].owners
                        /\ pages'[req'[y].host][req'[y].page].holder = y
                        /\ pages'[req'[y].host][req'[y].page].content = Expected(y)'
      BY DEF ReqInv
    <2>1. y # q /\ req'[y] = req[y] /\ req[y].st = "running" /\ eng' = eng
      <3>1. ReqShape(req[q]) /\ req'[q].st = "migrating"
        BY <1>1 DEF ReqShape
      <3> QED
        BY <1>1, <3>1 DEF engineVars
    <2>2. /\ req[y].engine \in Launches /\ req[y].host = Info[req[y].engine].host
          /\ req[y].epoch = Info[req[y].engine].epoch
          /\ req[y].host \in DOMAIN Pages0 /\ req[y].page \in DOMAIN Pages0[req[y].host]
          /\ eng[req[y].engine].life \in {"serving", "draining"}
          /\ req[y].epoch \in pages[req[y].host][req[y].page].owners
          /\ pages[req[y].host][req[y].page].holder = y
          /\ pages[req[y].host][req[y].page].content = Expected(y)
      BY <2>1 DEF ReqInv
    <2>3. ~(req[y].host = x.host /\ req[y].page = x.page)
      BY <2>1, <2>2, <1>2
    <2>4. pages'[req[y].host][req[y].page] = pages[req[y].host][req[y].page]
      BY <2>2, <2>3, <1>3
    <2> QED
      BY <2>1, <2>2, <2>4 DEF Expected
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7 DEF IndInv

-----------------------------------------------------------------------------
(* Replica actions.                                                        *)

THEOREM StepFollow ==
  ASSUME IndInv, NEW r \in Replicas, Follow(r)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1>1. /\ served # 0 /\ route' = [route EXCEPT ![r] = served] /\ req' = req
        /\ UNCHANGED <<daemonVars, engineVars, batchVars, pages, served, role, misread, late, rolled>>
    BY DEF Follow
  <1>2. served \in DOMAIN Seed
    BY <1>0, <1>1 DEF TypeInv
  <1>3. TypeInv'
    BY <1>0, <1>1, <1>2 DEF TypeInv, TypeOK, daemonVars, engineVars, batchVars
  <1>4. StreamInv' /\ CommitInv' /\ PageInv' /\ ReqInv' /\ DaemonInv'
    <2>1. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, stream, pos, graph, installed, released,
                      switching, ran, misrun, rolledAt, rolledGens, pages, req, misread, late, rolled>>
      BY <1>1 DEF daemonVars, engineVars, batchVars
    <2> QED
      BY <2>1, StreamKept, CommitKept, PageKept, ReqKept, DaemonKept DEF IndInv
  <1> QED
    BY <1>3, <1>4 DEF IndInv

THEOREM StepRoleSwitch ==
  ASSUME IndInv, NEW r \in Replicas, NEW x \in Roles, RoleSwitch(r, x)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1>1. /\ role' = [role EXCEPT ![r] = x] /\ pages' = pages
        /\ UNCHANGED <<daemonVars, engineVars, batchVars, req, route, served, misread, late, rolled>>
    BY DEF RoleSwitch
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv, TypeOK, daemonVars, engineVars, batchVars
  <1>3. StreamInv' /\ CommitInv' /\ PageInv' /\ ReqInv' /\ DaemonInv'
    <2>1. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, stream, pos, graph, installed, released,
                      switching, ran, misrun, rolledAt, rolledGens, pages, req, misread, late, rolled>>
      BY <1>1 DEF daemonVars, engineVars, batchVars
    <2> QED
      BY <2>1, StreamKept, CommitKept, PageKept, ReqKept, DaemonKept DEF IndInv
  <1> QED
    BY <1>2, <1>3 DEF IndInv

-----------------------------------------------------------------------------
(* Action properties E1 to E4: step lemmas.                                *)

RoleOnlyAct == role' # role => UNCHANGED <<pages, req, route>>
SwitchMovesNoBlockAct == route' # route => UNCHANGED pages
KeptEpochAct == \A q \in Requests : req[q].st = "running" /\ req'[q].st = "running" => req'[q].epoch = req[q].epoch
OneAtATimeAct == Cardinality({r \in Replicas : route'[r] # route[r]}) <= 1

(* Helper: Deliver only transitions running requests to "done".            *)
LEMMA EndRequestsKeptEpoch ==
  ASSUME NEW env, NEW l,
         env = [cmds |-> env.cmds, eng |-> env.eng, pages |-> env.pages,
                req |-> env.req, served |-> env.served, exits |-> env.exits],
         DOMAIN env.req = Requests,
         \A q \in Requests : ReqShape(env.req[q])
  PROVE  /\ DOMAIN EndRequests(env, l).req = Requests
         /\ (\A q \in Requests : ReqShape(EndRequests(env, l).req[q]))
         /\ \A q \in Requests :
              EndRequests(env, l).req[q].st = "running" =>
                 env.req[q].st = "running" /\ EndRequests(env, l).req[q].epoch = env.req[q].epoch
  <1>1. DOMAIN EndRequests(env, l).req = Requests
    BY DEF EndRequests
  <1>2. ASSUME NEW q \in Requests
        PROVE  /\ ReqShape(EndRequests(env, l).req[q])
               /\ (EndRequests(env, l).req[q].st = "running" =>
                     env.req[q].st = "running" /\ EndRequests(env, l).req[q].epoch = env.req[q].epoch)
    <2>1. CASE env.req[q].st = "running" /\ env.req[q].engine = l
      <3>1. EndRequests(env, l).req[q] = [env.req[q] EXCEPT !.st = "done"]
        BY <2>1 DEF EndRequests
      <3> QED
        BY <3>1 DEF ReqShape
    <2>2. CASE ~(env.req[q].st = "running" /\ env.req[q].engine = l)
      <3>1. EndRequests(env, l).req[q] = env.req[q]
        BY <2>2 DEF EndRequests
      <3> QED
        BY <3>1
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>1, <1>2

LEMMA DeliverKeptEpoch ==
  ASSUME NEW env0, NEW out, IsSeq(out), DOMAIN env0.req = Requests,
         \A q \in Requests : ReqShape(env0.req[q]),
         env0 = [cmds |-> env0.cmds, eng |-> env0.eng, pages |-> env0.pages,
                 req |-> env0.req, served |-> env0.served, exits |-> env0.exits]
  PROVE  /\ DOMAIN Deliver(env0, out).req = Requests
         /\ \A q \in Requests :
              Deliver(env0, out).req[q].st = "running" =>
                 env0.req[q].st = "running" /\ Deliver(env0, out).req[q].epoch = env0.req[q].epoch
  <1>0. IsSeq(out) /\ Len(out) \in Nat
    BY IsSeqLen
  <1>1a. \E f : /\ f = [i \in 0..Len(out) |-> IF i = 0 THEN env0 ELSE DeliverOne(f[i - 1], out[i])]
                 /\ Fold(out, env0, DeliverOne) = f[Len(out)]
    BY ONLY <1>0, FoldDef, IsaM("blast")
  <1>1. PICK f : /\ f = [i \in 0..Len(out) |-> IF i = 0 THEN env0 ELSE DeliverOne(f[i - 1], out[i])]
                 /\ Fold(out, env0, DeliverOne) = f[Len(out)]
    BY <1>1a
  <1> DEFINE P(k) ==
        k <= Len(out) =>
           /\ f[k] = [cmds |-> f[k].cmds, eng |-> f[k].eng, pages |-> f[k].pages,
                      req |-> f[k].req, served |-> f[k].served, exits |-> f[k].exits]
           /\ DOMAIN f[k].req = Requests
           /\ (\A q \in Requests : ReqShape(f[k].req[q]))
           /\ \A q \in Requests :
                f[k].req[q].st = "running" =>
                   env0.req[q].st = "running" /\ f[k].req[q].epoch = env0.req[q].epoch
  <1>3. P(0)
    BY <1>0, <1>1 DEF P
  <1>4. \A k \in Nat : P(k) => P(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, P(k), k + 1 <= Len(out)
                 PROVE  P(k + 1)
      OBVIOUS
    <2>1. k <= Len(out) /\ f[k + 1] = DeliverOne(f[k], out[k + 1])
      BY <1>0, <1>1
    <2>2. /\ f[k] = [cmds |-> f[k].cmds, eng |-> f[k].eng, pages |-> f[k].pages,
                     req |-> f[k].req, served |-> f[k].served, exits |-> f[k].exits]
          /\ DOMAIN f[k].req = Requests
          /\ (\A q \in Requests : ReqShape(f[k].req[q]))
          /\ \A q \in Requests :
               f[k].req[q].st = "running" =>
                  env0.req[q].st = "running" /\ f[k].req[q].epoch = env0.req[q].epoch
      BY <2>1 DEF P
    <2> DEFINE m == out[k + 1]
    <2>3. CASE m.k = "stop"
      <3>1. f[k + 1] = Stopped(f[k], m.launch)
        BY <2>1, <2>3 DEF DeliverOne
      <3>2. CASE f[k].eng[m.launch].life \in {"absent", "stopped", "exited"}
        BY <3>1, <3>2, <2>2 DEF Stopped, P
      <3>3. CASE ~(f[k].eng[m.launch].life \in {"absent", "stopped", "exited"})
        <4> DEFINE e0 == [f[k] EXCEPT !.eng[m.launch].life = "stopped"]
                   e1 == [e0 EXCEPT !.exits = Append(e0.exits, [k |-> "exit", host |-> Info[m.launch].host, launch |-> m.launch])]
        <4>0. f[k + 1] = EndRequests(e1, m.launch)
          BY <3>1, <3>3 DEF Stopped
        <4>1a. e0.req = f[k].req /\ e0 = [cmds |-> e0.cmds, eng |-> e0.eng, pages |-> e0.pages,
                                          req |-> e0.req, served |-> e0.served, exits |-> e0.exits]
          BY <2>2
        <4>1. f[k + 1] = EndRequests(e1, m.launch) /\ e1.req = f[k].req /\ DOMAIN e1.req = Requests
              /\ e1 = [cmds |-> e1.cmds, eng |-> e1.eng, pages |-> e1.pages,
                       req |-> e1.req, served |-> e1.served, exits |-> e1.exits]
          BY <4>0, <4>1a, <2>2
        <4>2. f[k + 1] = [cmds |-> f[k + 1].cmds, eng |-> f[k + 1].eng, pages |-> f[k + 1].pages,
                          req |-> f[k + 1].req, served |-> f[k + 1].served, exits |-> f[k + 1].exits]
          BY <4>1 DEF EndRequests
        <4> QED
          BY <4>1, <4>2, <2>2, EndRequestsKeptEpoch DEF P
      <3> QED
        BY <3>2, <3>3
    <2>4. CASE m.k # "stop"
      <3>1. f[k + 1].req = f[k].req
            /\ f[k + 1] = [cmds |-> f[k + 1].cmds, eng |-> f[k + 1].eng, pages |-> f[k + 1].pages,
                           req |-> f[k + 1].req, served |-> f[k + 1].served, exits |-> f[k + 1].exits]
        BY <2>1, <2>2, <2>4 DEF DeliverOne, ClaimEffect
      <3> QED
        BY <3>1, <2>2 DEF P
    <2> QED
      BY <2>3, <2>4
  <1>5. \A k \in Nat : P(k)
    <2> HIDE DEF P
    <2> QED
      BY ONLY <1>3, <1>4, NatInduction, IsaM("blast")
  <1> QED
    BY <1>0, <1>1, <1>5 DEF Deliver, P

(* Helper: Act always produces a sequence `out`.                           *)
LEMMA SendIsSeq ==
  ASSUME NEW w, w = [d |-> w.d, out |-> w.out, refuse |-> w.refuse], NEW m, IsSeq(w.out)
  PROVE  IsSeq(Send(w, m).out)
  BY IsSeqAppend DEF Send

(* Action properties E1, E2, E4.                                           *)
THEOREM NextRoleOnly == [Next]_vars => [RoleOnlyAct]_vars
  <1> SUFFICES ASSUME [Next]_vars PROVE [RoleOnlyAct]_vars
    OBVIOUS
  <1>1. CASE Apply \/ (\E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind))
             \/ Wake \/ RelaunchPrevious
    BY <1>1 DEF Apply, Decide, Wake, RelaunchPrevious, OutsideDaemon, RoleOnlyAct
  <1>2a. CASE \E l \in Launches : Receive(l)
    BY <1>2a DEF Receive, RoleOnlyAct
  <1>2b. CASE \E l \in Launches : Lose(l)
    BY <1>2b DEF Lose, RoleOnlyAct
  <1>2c. CASE \E l \in Launches : Park(l)
    BY <1>2c DEF Park, RoleOnlyAct
  <1>2d. CASE \E l \in Launches : GiveBack(l)
    BY <1>2d DEF GiveBack, RoleOnlyAct
  <1>2e. CASE \E l \in Launches :
                 PrepareEnds(l) \/ Fault(l) \/ Greet(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    BY <1>2e DEF PrepareEnds, Fault, Greet, Drained, Run, Install, blockVars, RoleOnlyAct
  <1>3. CASE \E w \in Worlds :
                SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    BY <1>3 DEF SwitchWhole, SwitchEnds, GoesBack, SwitchBucket, Batch, blockVars, RoleOnlyAct
  <1>4. CASE \E q \in Requests : Decode(q) \/ Finish(q) \/ Migrate(q) \/ \E r \in Replicas : Arrive(q, r)
    BY <1>4 DEF Decode, Finish, Migrate, Arrive, RoleOnlyAct
  <1>5. CASE \E r \in Replicas : Follow(r)
    BY <1>5 DEF Follow, RoleOnlyAct
  <1>6. CASE \E r \in Replicas : \E x \in Roles : RoleSwitch(r, x)
    BY <1>6 DEF RoleSwitch, RoleOnlyAct
  <1>7. CASE UNCHANGED vars
    BY <1>7 DEF vars, blockVars, RoleOnlyAct
  <1> QED
    BY <1>1, <1>2a, <1>2b, <1>2c, <1>2d, <1>2e, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Next

THEOREM NextSwitchMovesNoBlock == [Next]_vars => [SwitchMovesNoBlockAct]_vars
  <1> SUFFICES ASSUME [Next]_vars PROVE [SwitchMovesNoBlockAct]_vars
    OBVIOUS
  <1>1. CASE Apply \/ (\E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind))
             \/ Wake \/ RelaunchPrevious
    BY <1>1 DEF Apply, Decide, Wake, RelaunchPrevious, OutsideDaemon, SwitchMovesNoBlockAct
  <1>2a. CASE \E l \in Launches : Receive(l)
    BY <1>2a DEF Receive, SwitchMovesNoBlockAct
  <1>2b. CASE \E l \in Launches : Lose(l)
    BY <1>2b DEF Lose, SwitchMovesNoBlockAct
  <1>2c. CASE \E l \in Launches : Park(l)
    BY <1>2c DEF Park, SwitchMovesNoBlockAct
  <1>2d. CASE \E l \in Launches : GiveBack(l)
    BY <1>2d DEF GiveBack, SwitchMovesNoBlockAct
  <1>2e. CASE \E l \in Launches :
                 PrepareEnds(l) \/ Fault(l) \/ Greet(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    BY <1>2e DEF PrepareEnds, Fault, Greet, Drained, Run, Install, blockVars, SwitchMovesNoBlockAct
  <1>3. CASE \E w \in Worlds :
                SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    BY <1>3 DEF SwitchWhole, SwitchEnds, GoesBack, SwitchBucket, Batch, blockVars, SwitchMovesNoBlockAct
  <1>4. CASE \E q \in Requests : Decode(q) \/ Finish(q) \/ Migrate(q) \/ \E r \in Replicas : Arrive(q, r)
    BY <1>4 DEF Decode, Finish, Migrate, Arrive, SwitchMovesNoBlockAct
  <1>5. CASE \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    BY <1>5 DEF Follow, RoleSwitch, SwitchMovesNoBlockAct
  <1>6. CASE UNCHANGED vars
    BY <1>6 DEF vars, blockVars, SwitchMovesNoBlockAct
  <1> QED
    BY <1>1, <1>2a, <1>2b, <1>2c, <1>2d, <1>2e, <1>3, <1>4, <1>5, <1>6 DEF Next

THEOREM NextOneAtATime == TypeInv /\ [Next]_vars => [OneAtATimeAct]_vars
  <1> SUFFICES ASSUME TypeInv, [Next]_vars PROVE [OneAtATimeAct]_vars
    OBVIOUS
  <1>1. CASE \E r \in Replicas : Follow(r)
    <2>1. PICK r \in Replicas : Follow(r)
      BY <1>1
    <2>2. DOMAIN route = Replicas /\ route' = [route EXCEPT ![r] = served]
      BY <2>1 DEF Follow, TypeInv
    <2> DEFINE S == {x \in Replicas : route'[x] # route[x]}
    <2>3. \A a, c \in S : a = c
      BY <2>2 DEF S
    <2> QED
      BY <2>3, AtMostOne DEF OneAtATimeAct, S
  <1>2. CASE ~(\E r \in Replicas : Follow(r))
    <2>1. route' = route
      <3>1. CASE Apply \/ (\E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind))
                 \/ Wake \/ RelaunchPrevious
        BY <3>1 DEF Apply, Decide, Wake, RelaunchPrevious, OutsideDaemon
      <3>2a. CASE \E l \in Launches : Receive(l)
        BY <3>2a DEF Receive
      <3>2b. CASE \E l \in Launches : Lose(l)
        BY <3>2b DEF Lose
      <3>2c. CASE \E l \in Launches : Park(l)
        BY <3>2c DEF Park
      <3>2d. CASE \E l \in Launches : GiveBack(l)
        BY <3>2d DEF GiveBack
      <3>2e. CASE \E l \in Launches :
                     PrepareEnds(l) \/ Fault(l) \/ Greet(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
        BY <3>2e DEF PrepareEnds, Fault, Greet, Drained, Run, Install, blockVars
      <3>3. CASE \E w \in Worlds :
                    SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                    \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
        BY <3>3 DEF SwitchWhole, SwitchEnds, GoesBack, SwitchBucket, Batch, blockVars
      <3>4. CASE \E q \in Requests : Decode(q) \/ Finish(q) \/ Migrate(q) \/ \E r \in Replicas : Arrive(q, r)
        BY <3>4 DEF Decode, Finish, Migrate, Arrive
      <3>5. CASE \E r \in Replicas : \E x \in Roles : RoleSwitch(r, x)
        BY <3>5 DEF RoleSwitch
      <3>6. CASE UNCHANGED vars
        BY <3>6 DEF vars, blockVars
      <3> QED
        BY <1>2, <3>1, <3>2a, <3>2b, <3>2c, <3>2d, <3>2e, <3>3, <3>4, <3>5, <3>6 DEF Next
    <2>2. {x \in Replicas : route'[x] # route[x]} = {}
      BY <2>1
    <2> QED
      BY <2>2, FS_EmptySet DEF OneAtATimeAct
  <1> QED
    BY <1>1, <1>2
=============================================================================
