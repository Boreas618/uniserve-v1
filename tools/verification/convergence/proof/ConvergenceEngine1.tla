------------------------- MODULE ConvergenceEngine1 -------------------------
(***************************************************************************)
(* Inductive step for the generation/stream engine actions: `Install`,     *)
(* `SwitchBucket`, `SwitchWhole`, `SwitchEnds`, `GoesBack`, `Batch`,       *)
(* `Run`, `PrepareEnds`.                                                   *)
(***************************************************************************)
EXTENDS ConvergenceBase

USE Assumptions DEF Design

-----------------------------------------------------------------------------
(* Install: only grows `installed[l]`.                                     *)

THEOREM StepInstall ==
  ASSUME IndInv, NEW l \in Launches, NEW b \in Buckets, Install(l, b)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv
    BY DEF IndInv
  <1>1. /\ installed' = [installed EXCEPT ![l] = @ \cup {<<b, eng[l].next>>}]
        /\ UNCHANGED <<daemonVars, engineVars, stream, pos, graph, released, switching,
                       ran, misrun, rolledAt, rolledGens, blockVars>>
    BY DEF Install
  <1>2. /\ DOMAIN installed' = Launches
        /\ \A r \in Launches : installed[r] \subseteq installed'[r]
    BY <1>0, <1>1 DEF TypeInv
  <1>3. TypeInv'
    BY <1>0, <1>1, <1>2 DEF TypeInv, TypeOK, daemonVars, engineVars, blockVars
  <1>4. StreamInv'
    <2>1. \A w \in Worlds : WorldStreamInv(w)'
      <3> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
        OBVIOUS
      <3>1. WorldStreamInv(w)
        BY <1>0 DEF StreamInv
      <3>2. \A r \in RanksOf(w) : installed[r] \subseteq installed'[r]
        BY <1>2 DEF RanksOf
      <3> QED
        BY <1>1, <3>1, <3>2 DEF WorldStreamInv, engineVars
    <2>2. \A r \in Launches :
            /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
            /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
            /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
      BY <1>0, <1>1, <1>2 DEF StreamInv
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF StreamInv
  <1>5. CommitInv' /\ PageInv' /\ ReqInv' /\ DaemonInv'
    <2>1. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, stream, ran, rolledAt, rolledGens,
                      pages, req, misread, late, rolled>>
      BY <1>1 DEF daemonVars, engineVars, blockVars
    <2> QED
      BY <2>1, CommitKept, PageKept, ReqKept, DaemonKept DEF IndInv
  <1> QED
    BY <1>3, <1>4, <1>5 DEF IndInv

-----------------------------------------------------------------------------
(* SwitchBucket: appends a bucket job to stream[w] and adds b to switching.*)

THEOREM StepSwitchBucket ==
  ASSUME IndInv, NEW w \in Worlds, NEW b \in Buckets, SwitchBucket(w, b)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE g == eng[w].next
             job == [k |-> "bucket", b |-> b, g |-> g]
             s == stream[w]
             L == Len(s)
  <1>1. /\ eng[w].gst = "switching" /\ b \notin switching[w] /\ Alive(w)
        /\ \A r \in RanksOf(w) : <<b, g>> \in installed[r]
        /\ switching' = [switching EXCEPT ![w] = @ \cup {b}]
        /\ stream' = [stream EXCEPT ![w] = Append(@, job)]
        /\ UNCHANGED <<daemonVars, engineVars, pos, installed, released, graph,
                       ran, misrun, rolledAt, rolledGens, blockVars>>
    BY DEF SwitchBucket, Job
  <1>2. w \in Launches /\ IsSeq(s) /\ L \in Nat /\ DOMAIN s = 1..L
    BY <1>0, IsSeqLen DEF TypeInv, Worlds
  <1>3. /\ DOMAIN stream' = Worlds
        /\ IsSeq(stream'[w]) /\ Len(stream'[w]) = L + 1
        /\ \A i \in 1..L : stream'[w][i] = s[i]
        /\ stream'[w][L + 1] = job
        /\ \A w2 \in Worlds : w2 # w => stream'[w2] = stream[w2]
    <2>1. DOMAIN stream = Worlds
      BY <1>0 DEF TypeInv
    <2>2. DOMAIN stream' = Worlds /\ stream'[w] = Append(s, job)
          /\ \A w2 \in Worlds : w2 # w => stream'[w2] = stream[w2]
      BY <1>1, <2>1
    <2> QED
      BY <1>2, <2>2, IsSeqAppend
  <1>4. /\ \A k \in 0..L : GraphAt(stream'[w], k) = GraphAt(s, k)
        /\ \A k \in 0..L : ReleasedAt(stream'[w], k) = ReleasedAt(s, k)
    BY <1>0, <1>1, <1>2, GraphAtAppend, ReleasedAtAppend DEF TypeInv
  <1>5. /\ GraphAt(stream'[w], L + 1) = [GraphAt(s, L) EXCEPT ![b] = g]
        /\ ReleasedAt(stream'[w], L + 1) = ReleasedAt(s, L)
    <2>1. GraphAt(stream'[w], L + 1) = GraphStep(GraphAt(stream'[w], L), stream'[w][L + 1])
      BY <1>2, <1>3, GraphAtSucc
    <2>2. ReleasedAt(stream'[w], L + 1) = ReleasedAt(stream'[w], L)
      BY <1>2, <1>3, ReleasedAtSucc
    <2>3. GraphAt(stream'[w], L) = GraphAt(s, L) /\ ReleasedAt(stream'[w], L) = ReleasedAt(s, L)
      BY <1>2, <1>4
    <2> QED
      BY <1>3, <2>1, <2>2, <2>3 DEF GraphStep
  <1>6. TypeInv'
    <2>1. DOMAIN stream' = Worlds /\ \A w2 \in Worlds : IsSeq(stream'[w2])
      BY <1>0, <1>1, <1>3 DEF TypeInv
    <2>2. \A l \in Launches : pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
      <3> SUFFICES ASSUME NEW l \in Launches PROVE pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
        OBVIOUS
      <3>1. Info[l].head \in Worlds
        BY Assumptions DEF Sizes
      <3>2. pos[l] \in 1..(Len(stream[Info[l].head]) + 1) /\ Len(stream[Info[l].head]) \in Nat
        BY <1>0, <3>1, IsSeqLen DEF TypeInv
      <3> QED
        BY <1>1, <1>2, <1>3, <3>1, <3>2
    <2>3. DOMAIN switching' = Worlds /\ \A w2 \in Worlds : switching'[w2] \subseteq Buckets
      BY <1>0, <1>1 DEF TypeInv
    <2>4. \A w2 \in Worlds : rolledAt'[w2] \in 0..Len(stream'[w2])
      <3> SUFFICES ASSUME NEW w2 \in Worlds PROVE rolledAt'[w2] \in 0..Len(stream'[w2])
        OBVIOUS
      <3>1. rolledAt[w2] \in 0..Len(stream[w2]) /\ Len(stream[w2]) \in Nat
        BY <1>0, IsSeqLen DEF TypeInv
      <3> QED
        BY <1>1, <1>2, <1>3, <3>1
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4 DEF TypeInv, TypeOK, daemonVars, engineVars, blockVars
  <1>7. StreamInv'
    <2>1. WorldStreamInv(w)'
      <3>0. WorldStreamInv(w)
        BY <1>0 DEF StreamInv
      <3>1. \A i \in 1..(L + 1) :
              /\ stream'[w][i].k = "bucket" =>
                    stream'[w][i].b \in Buckets /\ \A r \in RanksOf(w) : <<stream'[w][i].b, stream'[w][i].g>> \in installed'[r]
              /\ stream'[w][i].k = "rollback" =>
                    \A r \in RanksOf(w), b2 \in Buckets : <<b2, stream'[w][i].kept>> \in installed'[r]
              /\ stream'[w][i].k = "batch" => stream'[w][i].b \in Buckets
        BY <3>0, <1>1, <1>2, <1>3 DEF WorldStreamInv
      <3>2. \A b2 \in Buckets : GraphAt(stream'[w], L + 1)[b2] = IF b2 \in switching'[w] THEN g ELSE eng[w].gen
        <4>1. DOMAIN GraphAt(s, L) = Buckets
          BY <1>2, GraphAtDomain
        <4>2. \A b2 \in Buckets : GraphAt(s, L)[b2] = IF b2 \in switching[w] THEN g ELSE eng[w].gen
          BY <3>0, <1>1 DEF WorldStreamInv
        <4>3. switching'[w] = switching[w] \cup {b}
          BY <1>0, <1>1 DEF TypeInv
        <4> QED
          BY <4>1, <4>2, <4>3, <1>5
      <3>3. ~eng[w].whole
        BY <3>0, <1>1 DEF WorldStreamInv
      <3>4. \A b2 \in switching'[w], r \in RanksOf(w) : <<b2, g>> \in installed'[r]
        BY <3>0, <1>0, <1>1 DEF TypeInv, WorldStreamInv
      <3>5. \A k \in 0..(L + 1), b2 \in Buckets : GraphAt(stream'[w], k)[b2] \notin ReleasedAt(stream'[w], k)
        <4> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b2 \in Buckets
                     PROVE  GraphAt(stream'[w], k)[b2] \notin ReleasedAt(stream'[w], k)
          OBVIOUS
        <4>1. CASE k \in 0..L
          BY <4>1, <1>4, <3>0 DEF WorldStreamInv
        <4>2. CASE k = L + 1
          <5>1. eng[w].gen \notin ReleasedAt(s, L) /\ \A x \in ReleasedAt(s, L) : x < g
            BY <3>0, <1>1 DEF WorldStreamInv
          <5>2. g \notin ReleasedAt(s, L)
            BY <5>1, <1>0, <1>2 DEF TypeInv
          <5> QED
            BY <4>2, <3>2, <1>5, <5>1, <5>2
        <4> QED
          BY <1>2, <4>1, <4>2
      <3> QED
        BY <3>0, <3>1, <3>2, <3>3, <3>4, <3>5, <1>1, <1>3, <1>5 DEF WorldStreamInv, engineVars
    <2>2. \A w2 \in Worlds : w2 # w => WorldStreamInv(w2)'
      <3> SUFFICES ASSUME NEW w2 \in Worlds, w2 # w PROVE WorldStreamInv(w2)'
        OBVIOUS
      <3>0. WorldStreamInv(w2) /\ switching'[w2] = switching[w2]
        BY <1>0, <1>1 DEF StreamInv, TypeInv
      <3> QED
        BY <3>0, <1>1, <1>3 DEF WorldStreamInv, engineVars
    <2>3. \A r \in Launches :
            /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
            /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
            /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
      <3> SUFFICES ASSUME NEW r \in Launches
                   PROVE  /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
                          /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
                          /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
        OBVIOUS
      <3>1a. Info[r].head \in Worlds
        BY Assumptions DEF Sizes
      <3>1. pos[r] - 1 \in 0..Len(stream[Info[r].head])
        BY <1>0, <3>1a, IsSeqLen DEF TypeInv
      <3>2. CASE Info[r].head = w
        BY <3>1a, <3>1, <3>2, <1>0, <1>1, <1>4 DEF StreamInv
      <3>3. CASE Info[r].head # w
        BY <3>1a, <3>1, <3>3, <1>0, <1>1, <1>3 DEF StreamInv
      <3> QED
        BY <3>2, <3>3
    <2>4. \A x \in ran' :
            /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
      <3> SUFFICES ASSUME NEW x \in ran
                   PROVE  /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
                          /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
        BY <1>1
      <3>1. x[1] \in Worlds /\ x[2] \in 1..Len(stream[x[1]]) /\ stream[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]
        BY <1>0 DEF StreamInv
      <3>2. CASE x[1] = w
        <4>1. x[2] \in 1..L /\ x[2] - 1 \in 0..L
          BY <3>1, <3>2, <1>2
        <4> QED
          BY <3>1, <3>2, <4>1, <1>2, <1>3, <1>4
      <3>3. CASE x[1] # w
        BY <3>1, <3>3, <1>3
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4 DEF StreamInv
  <1>8. CommitInv'
    BY <1>0, <1>1, <1>2, <1>3 DEF CommitInv, CommitDecided, daemonVars, engineVars
  <1>9. PageInv' /\ ReqInv'
    <2>1. UNCHANGED <<misread, pages, req, eng>>
      BY <1>1 DEF engineVars, blockVars
    <2> QED
      BY <2>1, PageKept, ReqKept DEF IndInv
  <1>10. DaemonInv'
    <2>0. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, ran, rolledAt, rolledGens, late, rolled>>
      BY <1>1 DEF daemonVars, engineVars, blockVars
    <2>1a. PreApplyInv' /\ ExitInv'
      BY <2>0, <1>0 DEF DaemonInv, PreApplyInv, ExitInv, Dead, ExitedLife
    <2>1b. EpochPlanInv'
      <3>0. EpochPlanInv
        BY <1>0 DEF DaemonInv
      <3> QED
        BY <2>0, <3>0 DEF EpochPlanInv, Dead, IdleLife
    <2>2. NoGenInv'
      <3> SUFFICES ASSUME Len(Plan) = 0 \/ Plan[1].form = "epoch" PROVE FALSE
        BY DEF NoGenInv
      <3>1. eng[w].gst = "steady"
        BY <1>0, <1>2 DEF DaemonInv, NoGenInv
      <3> QED
        BY <3>1, <1>1
    <2>3. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>0. GenPlanInv
        BY <1>0 DEF DaemonInv
      <3>1. w \in GN
        BY <3>0, <1>1, <1>2 DEF GenPlanInv
      <3>2. ~(next = 2 /\ ~d.active /\ rolledGens # {})
        BY <3>0, <1>1 DEF GenPlanInv
      <3>3. \A l \in Launches \ GN : l \in Worlds => stream'[l] = stream[l]
        BY <3>1, <1>3
      <3> QED
        BY <3>0, <3>1, <3>2, <3>3, <2>0 DEF GenPlanInv, GenDone, Alive
    <2> QED
      BY <2>1a, <2>1b, <2>2, <2>3 DEF DaemonInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

-----------------------------------------------------------------------------
(* SwitchWhole: sets eng[w].whole = TRUE and appends a "whole" job.        *)

THEOREM StepSwitchWhole ==
  ASSUME IndInv, NEW w \in Worlds, SwitchWhole(w)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE job == [k |-> "whole", g |-> eng[w].next]
             s == stream[w]
             L == Len(s)
  <1>1. /\ eng[w].gst = "switching" /\ switching[w] = Buckets /\ ~eng[w].whole /\ Alive(w)
        /\ eng' = [eng EXCEPT ![w].whole = TRUE]
        /\ stream' = [stream EXCEPT ![w] = Append(@, job)]
        /\ UNCHANGED <<daemonVars, cmds, hellos, reports, exits, faults, pos, graph, installed,
                       released, switching, ran, misrun, rolledAt, rolledGens, blockVars>>
    BY DEF SwitchWhole, Job
  <1>2. w \in Launches /\ IsSeq(s) /\ L \in Nat
    BY <1>0, IsSeqLen DEF TypeInv, Worlds
  <1>3. /\ DOMAIN stream' = Worlds
        /\ IsSeq(stream'[w]) /\ Len(stream'[w]) = L + 1
        /\ \A i \in 1..L : stream'[w][i] = s[i]
        /\ stream'[w][L + 1] = job
        /\ \A w2 \in Worlds : w2 # w => stream'[w2] = stream[w2]
    <2>1. DOMAIN stream = Worlds
      BY <1>0 DEF TypeInv
    <2>2. DOMAIN stream' = Worlds /\ stream'[w] = Append(s, job)
          /\ \A w2 \in Worlds : w2 # w => stream'[w2] = stream[w2]
      BY <1>1, <2>1
    <2> QED
      BY <1>2, <2>2, IsSeqAppend
  <1>4. /\ \A k \in 0..L : GraphAt(stream'[w], k) = GraphAt(s, k)
        /\ \A k \in 0..L : ReleasedAt(stream'[w], k) = ReleasedAt(s, k)
        /\ GraphAt(stream'[w], L + 1) = GraphAt(s, L)
        /\ ReleasedAt(stream'[w], L + 1) = ReleasedAt(s, L)
    <2>1. \A k \in 0..L : GraphAt(stream'[w], k) = GraphAt(s, k)
          /\ ReleasedAt(stream'[w], k) = ReleasedAt(s, k)
      BY <1>0, <1>1, <1>2, GraphAtAppend, ReleasedAtAppend DEF TypeInv
    <2>2. GraphAt(stream'[w], L + 1) = GraphStep(GraphAt(stream'[w], L), job)
      BY <1>2, <1>3, GraphAtSucc
    <2>3. ReleasedAt(stream'[w], L + 1) = ReleasedAt(stream'[w], L)
      BY <1>2, <1>3, ReleasedAtSucc
    <2>4. GraphAt(stream'[w], L) = GraphAt(s, L) /\ ReleasedAt(stream'[w], L) = ReleasedAt(s, L)
      BY <1>2, <2>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF GraphStep
  <1>5. /\ DOMAIN eng' = Launches
        /\ \A l \in Launches : l # w => eng'[l] = eng[l]
        /\ EngShape(eng'[w])
        /\ eng'[w].life = eng[w].life /\ eng'[w].gst = eng[w].gst /\ eng'[w].gen = eng[w].gen
        /\ eng'[w].next = eng[w].next /\ eng'[w].numbered = eng[w].numbered
        /\ eng'[w].whole = TRUE /\ eng'[w].shrink = eng[w].shrink /\ eng'[w].helloed = eng[w].helloed
    BY <1>0, <1>1, <1>2 DEF TypeInv, EngShape
  <1>6. TypeInv'
    <2>1. DOMAIN stream' = Worlds /\ \A w2 \in Worlds : IsSeq(stream'[w2])
      BY <1>0, <1>3 DEF TypeInv
    <2>2. \A l \in Launches : pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
      <3> SUFFICES ASSUME NEW l \in Launches PROVE pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
        OBVIOUS
      <3>1. Info[l].head \in Worlds
        BY Assumptions DEF Sizes
      <3>2. pos[l] \in 1..(Len(stream[Info[l].head]) + 1) /\ Len(stream[Info[l].head]) \in Nat
        BY <1>0, <3>1, IsSeqLen DEF TypeInv
      <3> QED
        BY <1>1, <1>2, <1>3, <3>1, <3>2
    <2>3. \A w2 \in Worlds : rolledAt'[w2] \in 0..Len(stream'[w2])
      <3> SUFFICES ASSUME NEW w2 \in Worlds PROVE rolledAt'[w2] \in 0..Len(stream'[w2])
        OBVIOUS
      <3>1. rolledAt[w2] \in 0..Len(stream[w2]) /\ Len(stream[w2]) \in Nat
        BY <1>0, IsSeqLen DEF TypeInv
      <3> QED
        BY <1>1, <1>2, <1>3, <3>1
    <2> QED
      BY <1>0, <1>1, <1>5, <2>1, <2>2, <2>3 DEF TypeInv, TypeOK, daemonVars, blockVars
  <1>7. StreamInv'
    <2>1. WorldStreamInv(w)'
      BY <1>0, <1>1, <1>2, <1>3, <1>4, <1>5 DEF StreamInv, WorldStreamInv
    <2>2. \A w2 \in Worlds : w2 # w => WorldStreamInv(w2)'
      BY <1>0, <1>1, <1>3, <1>5 DEF StreamInv, WorldStreamInv, Worlds
    <2>3. \A r \in Launches :
            /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
            /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
            /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
      <3> SUFFICES ASSUME NEW r \in Launches
                   PROVE  /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
                          /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
                          /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
        OBVIOUS
      <3>1a. Info[r].head \in Worlds
        BY Assumptions DEF Sizes
      <3>1. pos[r] - 1 \in 0..Len(stream[Info[r].head])
        BY <1>0, <3>1a, IsSeqLen DEF TypeInv
      <3> QED
        BY <3>1a, <3>1, <1>0, <1>1, <1>3, <1>4 DEF StreamInv
    <2>4. \A x \in ran' :
            /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
      <3> SUFFICES ASSUME NEW x \in ran
                   PROVE  /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
                          /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
        BY <1>1
      <3>1. x[1] \in Worlds /\ x[2] \in 1..Len(stream[x[1]]) /\ stream[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]
        BY <1>0 DEF StreamInv
      <3>2. x[1] = w => x[2] \in 1..L /\ x[2] - 1 \in 0..L
        BY <3>1, <1>2
      <3> QED
        BY <3>1, <3>2, <1>2, <1>3, <1>4
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4 DEF StreamInv
  <1>8. CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. CommitInv'
      BY <1>0, <1>1, <1>2, <1>3 DEF CommitInv, CommitDecided, daemonVars
    <2>2. PageInv'
      <3>1. UNCHANGED <<misread, pages>>
        BY <1>1 DEF blockVars
      <3> QED
        BY <3>1, PageKept DEF IndInv
    <2>3. ReqInv'
      BY <1>1, <1>5 DEF IndInv, ReqInv, Expected, blockVars
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>9. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, cmds, hellos, reports, exits, ran, rolledAt, rolledGens, late, rolled>>
          /\ \A l \in Launches : eng'[l].life = eng[l].life /\ eng'[l].gst = eng[l].gst
                                 /\ eng'[l].gen = eng[l].gen /\ eng'[l].next = eng[l].next /\ eng'[l].numbered = eng[l].numbered
      BY <1>1, <1>5 DEF daemonVars, blockVars
    <2>1a. PreApplyInv'
      BY <2>0a, <2>0 DEF PreApplyInv
    <2>1b. ExitInv'
      BY <2>0a, <2>0 DEF ExitInv, Dead, ExitedLife
    <2>1c. EpochPlanInv'
      BY <2>0a, <2>0 DEF EpochPlanInv, Dead, IdleLife
    <2>2. NoGenInv'
      <3> SUFFICES ASSUME Len(Plan) = 0 \/ Plan[1].form = "epoch" PROVE FALSE
        BY DEF NoGenInv
      <3> QED
        BY <2>0a, <1>1, <1>2 DEF NoGenInv
    <2>3. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>0. (\A l \in GN : l \in Launches) /\ (\A w2 \in Worlds : w2 \in Launches)
        BY Assumptions DEF Sizes, PlanOk, Worlds
      <3>1. w \in GN /\ ~(next = 2 /\ ~d.active /\ rolledGens # {})
        BY <2>0a, <1>1, <1>2 DEF GenPlanInv
      <3>2. \A l \in Launches : (Alive(l)' <=> Alive(l)) /\ (GenDone(l)' <=> GenDone(l))
        BY <2>0 DEF Alive, GenDone
      <3>3. \A l \in Launches \ GN : l \in Worlds => stream'[l] = stream[l]
        BY <3>1, <1>3
      <3> QED
        BY <2>0a, <3>0, <3>1, <3>2, <3>3, <2>0 DEF GenPlanInv
    <2> QED
      BY <2>1a, <2>1b, <2>1c, <2>2, <2>3 DEF DaemonInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9 DEF IndInv

-----------------------------------------------------------------------------
(* SwitchEnds: eng[w].gst becomes "trial" and reports "switched".          *)

THEOREM StepSwitchEnds ==
  ASSUME IndInv, NEW w \in Worlds, SwitchEnds(w)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE rep == [k |-> "report", host |-> Info[w].host, launch |-> w,
                     r |-> [k |-> "switched", g |-> eng[w].next]]
  <1>1. /\ eng[w].gst = "switching" /\ eng[w].whole /\ Alive(w)
        /\ eng' = [eng EXCEPT ![w].gst = "trial"]
        /\ reports' = Append(reports, rep)
        /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, stream, pos, graph, installed,
                       released, switching, ran, misrun, rolledAt, rolledGens, blockVars>>
    BY DEF SwitchEnds, Report
  <1>2. w \in Launches /\ IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv, Worlds
  <1>3. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ \A i \in 1..Len(reports) : reports'[i] = reports[i]
        /\ reports'[Len(reports) + 1] = rep
        /\ rep.k = "report" /\ rep.launch = w /\ rep.r.k = "switched"
    BY <1>1, <1>2, IsSeqAppend
  <1>4. /\ DOMAIN eng' = Launches
        /\ \A l \in Launches : l # w => eng'[l] = eng[l]
        /\ EngShape(eng'[w])
        /\ eng'[w].life = eng[w].life /\ eng'[w].gst = "trial" /\ eng'[w].gen = eng[w].gen
        /\ eng'[w].next = eng[w].next /\ eng'[w].numbered = eng[w].numbered
        /\ eng'[w].whole = eng[w].whole /\ eng'[w].shrink = eng[w].shrink /\ eng'[w].helloed = eng[w].helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[w])
      BY <1>0, <1>2 DEF TypeInv
    <2> QED
      BY <1>1, <1>2, <2>1 DEF EngShape
  <1>5. TypeInv'
    BY <1>0, <1>1, <1>3, <1>4 DEF TypeInv, TypeOK, GStates, daemonVars, blockVars
  <1>6. StreamInv'
    <2>1. WorldStreamInv(w)'
      <3>0. WorldStreamInv(w)
        BY <1>0 DEF StreamInv
      <3>1. switching[w] = Buckets
        BY <3>0, <1>1 DEF WorldStreamInv
      <3> QED
        BY <3>0, <3>1, <1>1, <1>4 DEF WorldStreamInv
    <2>2. \A w2 \in Worlds : w2 # w => WorldStreamInv(w2)'
      BY <1>0, <1>1, <1>4 DEF StreamInv, WorldStreamInv, Worlds
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF StreamInv
  <1>7. CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. UNCHANGED <<d, cmds, stream, misread, pages>>
      BY <1>1 DEF daemonVars, blockVars
    <2>2. CommitInv' /\ PageInv'
      BY <2>1, CommitKept, PageKept DEF IndInv
    <2>3. ReqInv'
      BY <1>1, <1>4 DEF IndInv, ReqInv, Expected, blockVars
    <2> QED
      BY <2>2, <2>3
  <1>8. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, cmds, hellos, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
          /\ \A l \in Launches : eng'[l].life = eng[l].life
      BY <1>1, <1>4 DEF daemonVars, blockVars
    <2>1. PreApplyInv'
      BY <2>0a, <1>1, <1>2, <2>0 DEF PreApplyInv
    <2>2. NoGenInv'
      BY <2>0a, <1>1, <1>2 DEF NoGenInv
    <2>3a. EpochPlanInv'
      BY <2>0a, <2>0 DEF EpochPlanInv, Dead, IdleLife
    <2>3b. ExitInv'
      BY <2>0a, <1>2, <1>3, <2>0 DEF ExitInv, Dead, ExitedLife
    <2>4. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>0. (\A l \in GN : l \in Launches) /\ (\A w2 \in Worlds : w2 \in Launches)
        BY Assumptions DEF Sizes, PlanOk, Worlds
      <3>1. w \in GN /\ ~(next = 2 /\ ~d.active /\ rolledGens # {})
        BY <2>0a, <1>1, <1>2 DEF GenPlanInv
      <3>2. d.active => d.u.phase # "preparing"
        BY <2>0a, <1>1, <3>1 DEF GenPlanInv
      <3>3. \A l \in Launches : (Alive(l)' <=> Alive(l)) /\ (GenDone(l)' <=> GenDone(l))
        BY <1>1, <1>4 DEF Alive, GenDone
      <3>4. \A i \in 1..Len(reports') :
              /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
              /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back"
                  => \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
        <4> SUFFICES ASSUME NEW i \in 1..Len(reports')
                     PROVE  /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                            /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                                /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back"
                                => \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
          OBVIOUS
        <4>1. CASE i = Len(reports) + 1
          BY <4>1, <1>3
        <4>2. CASE i \in 1..Len(reports)
          BY <4>2, <1>3, <2>0a, <3>0, <3>3 DEF GenPlanInv
        <4> QED
          BY <1>2, <1>3, <4>1, <4>2
      <3> QED
        BY <2>0a, <3>0, <3>1, <3>2, <3>3, <3>4, <2>0, <1>1, <1>4 DEF GenPlanInv
    <2> QED
      BY <2>1, <2>2, <2>3a, <2>3b, <2>4 DEF DaemonInv
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8 DEF IndInv

-----------------------------------------------------------------------------
(* GoesBack: world reverts to kept gen, appends rollback job and reports.  *)

THEOREM StepGoesBack ==
  ASSUME IndInv, NEW w \in Worlds, GoesBack(w)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE job == [k |-> "rollback", g |-> eng[w].next, kept |-> eng[w].gen]
             rep == [k |-> "report", host |-> Info[w].host, launch |-> w, r |-> [k |-> "rolled_back"]]
             s == stream[w]
             L == Len(s)
  <1>1. /\ eng[w].gst \in {"switching", "trial"} /\ Alive(w) /\ faults > 0
        /\ faults' = faults - 1
        /\ eng' = [eng EXCEPT ![w].gst = "steady", ![w].next = 0]
        /\ stream' = [stream EXCEPT ![w] = Append(@, job)]
        /\ reports' = Append(reports, rep)
        /\ UNCHANGED <<daemonVars, cmds, hellos, exits, pos, graph, installed, released,
                       switching, ran, misrun, rolledAt, rolledGens, blockVars>>
    BY DEF GoesBack, Job, Report
  <1>2. w \in Launches /\ IsSeq(s) /\ L \in Nat /\ IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv, Worlds
  <1>3. /\ DOMAIN stream' = Worlds
        /\ IsSeq(stream'[w]) /\ Len(stream'[w]) = L + 1
        /\ \A i \in 1..L : stream'[w][i] = s[i]
        /\ stream'[w][L + 1] = job
        /\ \A w2 \in Worlds : w2 # w => stream'[w2] = stream[w2]
    <2>1. DOMAIN stream = Worlds
      BY <1>0 DEF TypeInv
    <2>2. DOMAIN stream' = Worlds /\ stream'[w] = Append(s, job)
          /\ \A w2 \in Worlds : w2 # w => stream'[w2] = stream[w2]
      BY <1>1, <2>1
    <2> QED
      BY <1>2, <2>2, IsSeqAppend
  <1>4. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
        /\ \A i \in 1..Len(reports) : reports'[i] = reports[i]
        /\ reports'[Len(reports) + 1] = rep
        /\ rep.k = "report" /\ rep.launch = w /\ rep.r.k = "rolled_back"
    BY <1>1, <1>2, IsSeqAppend
  <1>5. /\ \A k \in 0..L : GraphAt(stream'[w], k) = GraphAt(s, k)
        /\ \A k \in 0..L : ReleasedAt(stream'[w], k) = ReleasedAt(s, k)
        /\ GraphAt(stream'[w], L + 1) = [b \in Buckets |-> eng[w].gen]
        /\ ReleasedAt(stream'[w], L + 1) = ReleasedAt(s, L) \cup {eng[w].next}
    <2>1. \A k \in 0..L : GraphAt(stream'[w], k) = GraphAt(s, k)
          /\ ReleasedAt(stream'[w], k) = ReleasedAt(s, k)
      BY <1>0, <1>1, <1>2, GraphAtAppend, ReleasedAtAppend DEF TypeInv
    <2>2. GraphAt(stream'[w], L + 1) = GraphStep(GraphAt(stream'[w], L), job)
      BY <1>2, <1>3, GraphAtSucc
    <2>3. ReleasedAt(stream'[w], L + 1) = ReleasedAt(stream'[w], L) \cup {eng[w].next}
      BY <1>2, <1>3, ReleasedAtSucc
    <2>4. GraphAt(stream'[w], L) = GraphAt(s, L) /\ ReleasedAt(stream'[w], L) = ReleasedAt(s, L)
      BY <1>2, <2>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF GraphStep
  <1>6. /\ DOMAIN eng' = Launches
        /\ \A l \in Launches : l # w => eng'[l] = eng[l]
        /\ EngShape(eng'[w])
        /\ eng'[w].life = eng[w].life /\ eng'[w].gst = "steady" /\ eng'[w].gen = eng[w].gen
        /\ eng'[w].next = 0 /\ eng'[w].numbered = eng[w].numbered
        /\ eng'[w].whole = eng[w].whole /\ eng'[w].shrink = eng[w].shrink /\ eng'[w].helloed = eng[w].helloed
    <2>1. DOMAIN eng = Launches /\ EngShape(eng[w])
      BY <1>0, <1>2 DEF TypeInv
    <2> QED
      BY <1>1, <1>2, <2>1 DEF EngShape
  <1>7. TypeInv'
    <2>0. \A l \in Launches :
            /\ EngShape(eng'[l]) /\ eng'[l].life \in Lives /\ eng'[l].gst \in GStates
            /\ eng'[l].gen \in Nat \ {0} /\ eng'[l].next \in Nat /\ eng'[l].numbered \in Nat \ {0}
            /\ eng'[l].whole \in BOOLEAN /\ eng'[l].helloed \in BOOLEAN
      <3> SUFFICES ASSUME NEW l \in Launches
                   PROVE  /\ EngShape(eng'[l]) /\ eng'[l].life \in Lives /\ eng'[l].gst \in GStates
                          /\ eng'[l].gen \in Nat \ {0} /\ eng'[l].next \in Nat /\ eng'[l].numbered \in Nat \ {0}
                          /\ eng'[l].whole \in BOOLEAN /\ eng'[l].helloed \in BOOLEAN
        OBVIOUS
      <3> QED
        BY <1>0, <1>6 DEF TypeInv, GStates
    <2>1. TypeOK'
      <3>1. Faults \in Nat
        BY Assumptions DEF Sizes
      <3> QED
        BY <1>0, <1>1, <3>1 DEF TypeInv, TypeOK, daemonVars, blockVars
    <2>2. \A l \in Launches : pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
      <3> SUFFICES ASSUME NEW l \in Launches PROVE pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
        OBVIOUS
      <3>1. Info[l].head \in Worlds
        BY Assumptions DEF Sizes
      <3>2. pos[l] \in 1..(Len(stream[Info[l].head]) + 1) /\ Len(stream[Info[l].head]) \in Nat
        BY <1>0, <3>1, IsSeqLen DEF TypeInv
      <3> QED
        BY <1>1, <1>2, <1>3, <3>1, <3>2
    <2>3. \A w2 \in Worlds : rolledAt'[w2] \in 0..Len(stream'[w2])
      <3> SUFFICES ASSUME NEW w2 \in Worlds PROVE rolledAt'[w2] \in 0..Len(stream'[w2])
        OBVIOUS
      <3>1. rolledAt[w2] \in 0..Len(stream[w2]) /\ Len(stream[w2]) \in Nat
        BY <1>0, IsSeqLen DEF TypeInv
      <3> QED
        BY <1>1, <1>2, <1>3, <3>1
    <2> QED
      BY <1>0, <1>1, <1>3, <1>4, <1>6, <2>0, <2>1, <2>2, <2>3 DEF TypeInv, daemonVars, blockVars
  <1>8. StreamInv'
    <2>1. WorldStreamInv(w)'
      <3>0. WorldStreamInv(w)
        BY <1>0 DEF StreamInv
      <3>1. eng[w].next = eng[w].numbered /\ eng[w].gen < eng[w].next
            /\ eng[w].gen \notin ReleasedAt(s, L)
            /\ \A x \in ReleasedAt(s, L) : x \in Nat /\ x <= eng[w].numbered
            /\ \A r \in RanksOf(w), b \in Buckets : <<b, eng[w].gen>> \in installed[r]
        BY <3>0, <1>1 DEF WorldStreamInv
      <3>1b. eng[w].gen \in Nat /\ eng[w].next \in Nat /\ eng[w].numbered \in Nat
        BY <1>0, <1>2 DEF TypeInv
      <3>2. eng[w].gen \notin ReleasedAt(stream'[w], L + 1)
            /\ \A x \in ReleasedAt(stream'[w], L + 1) : x \in Nat /\ x <= eng[w].numbered
        BY <3>1, <3>1b, <1>5
      <3>3. \A k \in 0..(L + 1), b \in Buckets : GraphAt(stream'[w], k)[b] \notin ReleasedAt(stream'[w], k)
        <4> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b \in Buckets
                     PROVE  GraphAt(stream'[w], k)[b] \notin ReleasedAt(stream'[w], k)
          OBVIOUS
        <4>1. CASE k \in 0..L
          BY <4>1, <1>5, <3>0 DEF WorldStreamInv
        <4>2. CASE k = L + 1
          BY <4>2, <1>5, <3>2
        <4> QED
          BY <1>2, <4>1, <4>2
      <3> QED
        BY <3>0, <3>1, <3>2, <3>3, <1>1, <1>2, <1>3, <1>5, <1>6 DEF WorldStreamInv
    <2>2. \A w2 \in Worlds : w2 # w => WorldStreamInv(w2)'
      <3> SUFFICES ASSUME NEW w2 \in Worlds, w2 # w PROVE WorldStreamInv(w2)'
        OBVIOUS
      <3>0. WorldStreamInv(w2) /\ w2 \in Launches
        BY <1>0 DEF StreamInv, Worlds
      <3> QED
        BY <3>0, <1>1, <1>3, <1>6 DEF WorldStreamInv
    <2>3. \A r \in Launches :
            /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
            /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
            /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
      <3> SUFFICES ASSUME NEW r \in Launches
                   PROVE  /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
                          /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
                          /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
        OBVIOUS
      <3>1a. Info[r].head \in Worlds
        BY Assumptions DEF Sizes
      <3>1. pos[r] - 1 \in 0..Len(stream[Info[r].head])
        BY <1>0, <3>1a, IsSeqLen DEF TypeInv
      <3> QED
        BY <3>1a, <3>1, <1>0, <1>1, <1>3, <1>5 DEF StreamInv
    <2>4. \A x \in ran' :
            /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
      <3> SUFFICES ASSUME NEW x \in ran
                   PROVE  /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
                          /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
        BY <1>1
      <3>1. x[1] \in Worlds /\ x[2] \in 1..Len(stream[x[1]]) /\ stream[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]
        BY <1>0 DEF StreamInv
      <3>2. x[1] = w => x[2] \in 1..L /\ x[2] - 1 \in 0..L
        BY <3>1, <1>2
      <3> QED
        BY <3>1, <3>2, <1>2, <1>3, <1>5
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4 DEF StreamInv
  <1>9. CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. CommitInv'
      BY <1>0, <1>1, <1>2, <1>3 DEF CommitInv, CommitDecided, daemonVars
    <2>2. PageInv'
      <3>1. UNCHANGED <<misread, pages>>
        BY <1>1 DEF blockVars
      <3> QED
        BY <3>1, PageKept DEF IndInv
    <2>3. ReqInv'
      BY <1>1, <1>6 DEF IndInv, ReqInv, Expected, blockVars
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>10. DaemonInv'
    <2>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
      BY <1>0 DEF DaemonInv, TypeInv
    <2>0. UNCHANGED <<d, next, cmds, hellos, exits, ran, rolledAt, rolledGens, late, rolled>>
          /\ \A l \in Launches : eng'[l].life = eng[l].life
      BY <1>1, <1>6 DEF daemonVars, blockVars
    <2>1a. PreApplyInv'
      BY <2>0a, <1>1, <1>2, <2>0 DEF PreApplyInv
    <2>1b. NoGenInv'
      BY <2>0a, <1>1, <1>2 DEF NoGenInv
    <2>2a. EpochPlanInv'
      BY <2>0a, <2>0 DEF EpochPlanInv, Dead, IdleLife
    <2>2b. ExitInv'
      BY <2>0a, <1>2, <1>4, <2>0 DEF ExitInv, Dead, ExitedLife
    <2>3. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>0. (\A l \in GN : l \in Launches) /\ (\A w2 \in Worlds : w2 \in Launches)
        BY Assumptions DEF Sizes, PlanOk, Worlds
      <3>1. w \in GN /\ ~(next = 2 /\ ~d.active /\ rolledGens # {})
        BY <2>0a, <1>1, <1>2 DEF GenPlanInv
      <3>2. d.active => d.u.phase # "preparing"
        BY <2>0a, <1>1, <3>1 DEF GenPlanInv
      <3>3. d.active => GenDone(w)'
        <4> SUFFICES ASSUME d.active PROVE GenDone(w)'
          OBVIOUS
        <4>1. d.u.phase \in {"switching", "trial"}
          BY <1>0, <2>0a, <3>2 DEF TypeInv, GenPlanInv, Phases, Ended
        <4>2. eng[w].gen = 1 /\ \A j \in 1..Len(cmds[w]) : cmds[w][j].k = "rollback"
          BY <2>0a, <1>1, <3>1, <4>1 DEF GenPlanInv
        <4> QED
          BY <4>2, <1>1, <1>6 DEF GenDone
      <3>4. \A l \in Launches : (Alive(l)' <=> Alive(l)) /\ (l # w => (GenDone(l)' <=> GenDone(l)))
        BY <1>1, <1>6 DEF Alive, GenDone
      <3>5. \A l \in Launches \ GN : l \in Worlds => stream'[l] = stream[l]
        BY <3>1, <1>3
      <3>6. \A i \in 1..Len(reports') :
              /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
              /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                  /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back"
                  => \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
        <4> SUFFICES ASSUME NEW i \in 1..Len(reports')
                     PROVE  /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                            /\ (d.active /\ d.u.phase \in {"switching", "trial"} /\ reports'[i].k = "report"
                                /\ reports'[i].launch \in GN /\ reports'[i].r.k = "rolled_back"
                                => \A rl \in Launches : rl = reports'[i].launch => GenDone(rl)')
          OBVIOUS
        <4>1. CASE i = Len(reports) + 1
          BY <4>1, <1>4, <3>3
        <4>2. CASE i \in 1..Len(reports)
          BY <4>2, <1>4, <2>0a, <3>0, <3>3, <3>4 DEF GenPlanInv
        <4> QED
          BY <1>2, <1>4, <4>1, <4>2
      <3> QED
        BY <2>0a, <3>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <2>0, <1>1, <1>6 DEF GenPlanInv
    <2> QED
      BY <2>1a, <2>1b, <2>2a, <2>2b, <2>3 DEF DaemonInv
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10 DEF IndInv

-----------------------------------------------------------------------------
(* Batch: appends a batch job to stream[w].                                *)

THEOREM StepBatch ==
  ASSUME IndInv, NEW w \in Worlds, NEW b \in Buckets, Batch(w, b)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE job == [k |-> "batch", b |-> b]
             s == stream[w]
             L == Len(s)
  <1>1. /\ eng[w].life = "serving"
        /\ stream' = [stream EXCEPT ![w] = Append(@, job)]
        /\ UNCHANGED <<daemonVars, engineVars, pos, graph, installed, released, switching,
                       ran, misrun, rolledAt, rolledGens, blockVars>>
    BY DEF Batch, Job
  <1>2. w \in Launches /\ IsSeq(s) /\ L \in Nat /\ Alive(w)
    BY <1>0, <1>1, IsSeqLen DEF TypeInv, Worlds, Alive
  <1>3. /\ DOMAIN stream' = Worlds
        /\ IsSeq(stream'[w]) /\ Len(stream'[w]) = L + 1
        /\ \A i \in 1..L : stream'[w][i] = s[i]
        /\ stream'[w][L + 1] = job
        /\ \A w2 \in Worlds : w2 # w => stream'[w2] = stream[w2]
    <2>1. DOMAIN stream = Worlds
      BY <1>0 DEF TypeInv
    <2>2. DOMAIN stream' = Worlds /\ stream'[w] = Append(s, job)
          /\ \A w2 \in Worlds : w2 # w => stream'[w2] = stream[w2]
      BY <1>1, <2>1
    <2> QED
      BY <1>2, <2>2, IsSeqAppend
  <1>4. /\ \A k \in 0..L : GraphAt(stream'[w], k) = GraphAt(s, k)
        /\ \A k \in 0..L : ReleasedAt(stream'[w], k) = ReleasedAt(s, k)
        /\ GraphAt(stream'[w], L + 1) = GraphAt(s, L)
        /\ ReleasedAt(stream'[w], L + 1) = ReleasedAt(s, L)
    <2>1. \A k \in 0..L : GraphAt(stream'[w], k) = GraphAt(s, k)
          /\ ReleasedAt(stream'[w], k) = ReleasedAt(s, k)
      BY <1>0, <1>1, <1>2, GraphAtAppend, ReleasedAtAppend DEF TypeInv
    <2>2. GraphAt(stream'[w], L + 1) = GraphStep(GraphAt(stream'[w], L), job)
      BY <1>2, <1>3, GraphAtSucc
    <2>3. ReleasedAt(stream'[w], L + 1) = ReleasedAt(stream'[w], L)
      BY <1>2, <1>3, ReleasedAtSucc
    <2>4. GraphAt(stream'[w], L) = GraphAt(s, L) /\ ReleasedAt(stream'[w], L) = ReleasedAt(s, L)
      BY <1>2, <2>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF GraphStep
  <1>5. TypeInv'
    <2>1. DOMAIN stream' = Worlds /\ \A w2 \in Worlds : IsSeq(stream'[w2])
      BY <1>0, <1>1, <1>3 DEF TypeInv
    <2>2. \A l \in Launches : pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
      BY <1>0, <1>1, <1>2, <1>3, Assumptions DEF TypeInv, Sizes
    <2>3. \A w2 \in Worlds : rolledAt'[w2] \in 0..Len(stream'[w2])
      BY <1>0, <1>1, <1>2, <1>3 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3 DEF TypeInv, TypeOK, daemonVars, engineVars, blockVars
  <1>6. StreamInv'
    <2>1. WorldStreamInv(w)'
      <3>0. WorldStreamInv(w)
        BY <1>0 DEF StreamInv
      <3>1. \A k \in 0..(L + 1), b2 \in Buckets : GraphAt(stream'[w], k)[b2] \notin ReleasedAt(stream'[w], k)
        BY <3>0, <1>2, <1>4 DEF WorldStreamInv
      <3> QED
        BY <3>0, <3>1, <1>1, <1>2, <1>3, <1>4 DEF WorldStreamInv, engineVars
    <2>2. \A w2 \in Worlds : w2 # w => WorldStreamInv(w2)'
      BY <1>0, <1>1, <1>3 DEF StreamInv, WorldStreamInv, engineVars
    <2>3. \A r \in Launches :
            /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
            /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
            /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
      <3> SUFFICES ASSUME NEW r \in Launches
                   PROVE  /\ graph'[r] = GraphAt(stream'[Info[r].head], pos'[r] - 1)
                          /\ released'[r] = ReleasedAt(stream'[Info[r].head], pos'[r] - 1)
                          /\ \A b2 \in Buckets : <<b2, graph'[r][b2]>> \in installed'[r]
        OBVIOUS
      <3>1. Info[r].head \in Worlds /\ pos[r] - 1 \in 0..Len(stream[Info[r].head])
        BY <1>0, IsSeqLen, Assumptions DEF TypeInv, Sizes, Worlds
      <3> QED
        BY <3>1, <1>0, <1>1, <1>3, <1>4 DEF StreamInv
    <2>4. \A x \in ran' :
            /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
      <3> SUFFICES ASSUME NEW x \in ran
                   PROVE  /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
                          /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
        BY <1>1
      <3>1. x[1] \in Worlds /\ x[2] \in 1..Len(stream[x[1]]) /\ stream[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]
        BY <1>0 DEF StreamInv
      <3>2. x[1] = w => x[2] \in 1..L /\ x[2] - 1 \in 0..L
        BY <3>1, <1>2
      <3> QED
        BY <3>1, <3>2, <1>2, <1>3, <1>4
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4 DEF StreamInv
  <1>7. CommitInv' /\ PageInv' /\ ReqInv'
    BY <1>0, <1>1, <1>2, <1>3 DEF IndInv, CommitInv, CommitDecided, PageInv, ReqInv, Expected,
                                 daemonVars, engineVars, blockVars
  <1>8. DaemonInv'
    <2>0. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, ran, rolledAt, rolledGens, late, rolled>>
      BY <1>1 DEF daemonVars, engineVars, blockVars
    <2>1a. PreApplyInv' /\ ExitInv'
      BY <2>0, <1>0 DEF DaemonInv, PreApplyInv, ExitInv, Dead, ExitedLife
    <2>1b. EpochPlanInv'
      <3>0. EpochPlanInv
        BY <1>0 DEF DaemonInv
      <3> QED
        BY <2>0, <3>0 DEF EpochPlanInv, Dead, IdleLife
    <2>2. NoGenInv'
      BY <2>0, <1>0, <1>2, <1>3, <1>4 DEF DaemonInv, NoGenInv
    <2>3. GenPlanInv'
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation" PROVE GenPlanInv'
        BY DEF GenPlanInv
      <3> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
      <3>0. GenPlanInv
        BY <1>0 DEF DaemonInv
      <3>1. \A l \in Launches \ GN :
              l \in Worlds => \A k \in 0..Len(stream'[l]) : \A b2 \in Buckets : GraphAt(stream'[l], k)[b2] = 1
        <4> SUFFICES ASSUME NEW l \in Launches \ GN, l \in Worlds,
                            NEW k \in 0..Len(stream'[l]), NEW b2 \in Buckets
                     PROVE  GraphAt(stream'[l], k)[b2] = 1
          OBVIOUS
        <4>1. CASE l = w
          <5>1. \A k2 \in 0..L : \A b3 \in Buckets : GraphAt(s, k2)[b3] = 1
            BY <3>0, <4>1 DEF GenPlanInv
          <5>2. CASE k \in 0..L
            BY <5>1, <5>2, <4>1, <1>4
          <5>3. CASE k = L + 1
            BY <5>1, <5>3, <4>1, <1>2, <1>4
          <5> QED
            BY <4>1, <1>2, <1>3, <5>2, <5>3
        <4>2. CASE l # w
          BY <3>0, <4>2, <1>3 DEF GenPlanInv
        <4> QED
          BY <4>1, <4>2
      <3>2. (next = 2 /\ ~d.active /\ rolledGens # {}) =>
              \A w2 \in Worlds :
                 /\ \A k \in rolledAt[w2]..(Len(stream'[w2]) - 1) : \A b2 \in Buckets : GraphAt(stream'[w2], k)[b2] = 1
                 /\ Alive(w2) =>
                      /\ eng[w2].gst = "steady" /\ eng[w2].gen = 1 /\ eng[w2].next = 0
                      /\ \A j \in 1..Len(cmds[w2]) : cmds[w2][j].k = "rollback"
                      /\ \A b2 \in Buckets : GraphAt(stream'[w2], Len(stream'[w2]))[b2] = 1
        <4> SUFFICES ASSUME next = 2 /\ ~d.active /\ rolledGens # {}, NEW w2 \in Worlds
                     PROVE  /\ \A k \in rolledAt[w2]..(Len(stream'[w2]) - 1) : \A b2 \in Buckets : GraphAt(stream'[w2], k)[b2] = 1
                            /\ Alive(w2) =>
                                 /\ eng[w2].gst = "steady" /\ eng[w2].gen = 1 /\ eng[w2].next = 0
                                 /\ \A j \in 1..Len(cmds[w2]) : cmds[w2][j].k = "rollback"
                                 /\ \A b2 \in Buckets : GraphAt(stream'[w2], Len(stream'[w2]))[b2] = 1
          OBVIOUS
        <4>1. CASE w2 = w
          <5>1. (\A k \in rolledAt[w]..(L - 1) : \A b2 \in Buckets : GraphAt(s, k)[b2] = 1)
                /\ (\A b2 \in Buckets : GraphAt(s, L)[b2] = 1)
            BY <3>0, <1>2 DEF GenPlanInv
          <5>2. rolledAt[w] \in 0..L /\ Len(stream'[w]) - 1 = L
            BY <1>0, <1>2, <1>3 DEF TypeInv
          <5>3. \A k \in rolledAt[w]..L : \A b2 \in Buckets : GraphAt(stream'[w], k)[b2] = 1
            <6> SUFFICES ASSUME NEW k \in rolledAt[w]..L, NEW b2 \in Buckets
                         PROVE  GraphAt(stream'[w], k)[b2] = 1
              OBVIOUS
            <6>1. k \in 0..L /\ GraphAt(stream'[w], k) = GraphAt(s, k)
              BY <1>2, <5>2, <1>4
            <6>2. CASE k = L
              BY <5>1, <6>1, <6>2
            <6>3. CASE k # L
              <7>1. k \in rolledAt[w]..(L - 1)
                BY <1>2, <5>2, <6>3
              <7> QED
                BY <5>1, <6>1, <7>1
            <6> QED
              BY <6>2, <6>3
          <5> QED
            BY <3>0, <4>1, <5>1, <5>2, <5>3, <1>3, <1>4 DEF GenPlanInv
        <4>2. CASE w2 # w
          BY <3>0, <4>2, <1>3 DEF GenPlanInv
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>0, <3>1, <3>2, <2>0 DEF GenPlanInv, GenDone, Alive
    <2> QED
      BY <2>1a, <2>1b, <2>2, <2>3 DEF DaemonInv
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8 DEF IndInv

-----------------------------------------------------------------------------
(* Run: rank r executes the next item of its world's stream.               *)

THEOREM StepRun ==
  ASSUME IndInv, NEW r \in Launches, Run(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ DaemonInv
    BY DEF IndInv
  <1> DEFINE w == Info[r].head
             i == pos[r]
             j == stream[w][i]
             s == stream[w]
             L == Len(s)
  <1>1. /\ Alive(r) /\ i <= L
        /\ pos' = [pos EXCEPT ![r] = i + 1]
        /\ CASE j.k = "batch" ->
                  LET g == graph[r][j.b]
                  IN /\ ran' = ran \cup {<<w, i, r, g>>}
                     /\ misrun' = (misrun \/ <<j.b, g>> \notin installed[r] \/ g \in released[r])
                     /\ UNCHANGED <<graph, released>>
             [] j.k = "bucket" ->
                  /\ graph' = [graph EXCEPT ![r][j.b] = j.g]
                  /\ UNCHANGED <<ran, misrun, released>>
             [] j.k = "rollback" ->
                  /\ graph' = [graph EXCEPT ![r] = [b \in Buckets |-> j.kept]]
                  /\ released' = [released EXCEPT ![r] = @ \cup {j.g}]
                  /\ UNCHANGED <<ran, misrun>>
             [] j.k = "release" ->
                  /\ released' = [released EXCEPT ![r] = @ \cup {j.g}]
                  /\ UNCHANGED <<ran, misrun, graph>>
             [] OTHER -> UNCHANGED <<ran, misrun, graph, released>>
        /\ UNCHANGED <<daemonVars, engineVars, stream, installed, switching, rolledAt, rolledGens, blockVars>>
    BY DEF Run
  <1>2. w \in Worlds /\ r \in RanksOf(w) /\ IsSeq(s) /\ L \in Nat
        /\ i \in 1..L /\ i - 1 \in 0..L /\ (i - 1) + 1 = i
    <2>1. w \in Worlds /\ r \in RanksOf(w)
      BY Assumptions DEF Sizes, RanksOf
    <2>2. IsSeq(s) /\ L \in Nat /\ i \in 1..L /\ i - 1 \in 0..L /\ (i - 1) + 1 = i
      BY <1>0, <1>1, <2>1, IsSeqLen DEF TypeInv
    <2> QED
      BY <2>1, <2>2
  <1>3. /\ graph[r] = GraphAt(s, i - 1)
        /\ released[r] = ReleasedAt(s, i - 1)
        /\ \A b \in Buckets : <<b, graph[r][b]>> \in installed[r]
        /\ ~misrun
    BY <1>0 DEF StreamInv
  <1>4. /\ GraphAt(s, i) = GraphStep(graph[r], j)
        /\ ReleasedAt(s, i) = IF j.k \in {"rollback", "release"} THEN released[r] \cup {j.g} ELSE released[r]
    <2>1. i - 1 \in Nat
      BY <1>2
    <2>2. GraphAt(s, (i - 1) + 1) = GraphStep(GraphAt(s, i - 1), s[(i - 1) + 1])
      BY <2>1, GraphAtSucc
    <2>3. ReleasedAt(s, (i - 1) + 1) =
            IF s[(i - 1) + 1].k \in {"rollback", "release"}
            THEN ReleasedAt(s, i - 1) \cup {s[(i - 1) + 1].g}
            ELSE ReleasedAt(s, i - 1)
      BY <2>1, ReleasedAtSucc
    <2> QED
      BY <1>2, <1>3, <2>2, <2>3
  <1>5. /\ DOMAIN graph' = Launches /\ \A r2 \in Launches : DOMAIN graph'[r2] = Buckets
        /\ DOMAIN released' = Launches
        /\ \A r2 \in Launches : r2 # r => graph'[r2] = graph[r2] /\ released'[r2] = released[r2]
        /\ graph'[r] = GraphAt(s, i)
        /\ released'[r] = ReleasedAt(s, i)
        /\ \A b \in Buckets : <<b, graph'[r][b]>> \in installed[r]
        /\ ~misrun'
    <2>1. CASE j.k = "batch"
      <3>1. j.b \in Buckets
        BY <1>0, <1>2, <2>1 DEF StreamInv, WorldStreamInv
      <3>2. <<j.b, graph[r][j.b]>> \in installed[r]
        BY <1>3, <3>1
      <3>3. graph[r][j.b] \notin released[r]
        BY <1>0, <1>2, <1>3, <3>1 DEF StreamInv, WorldStreamInv
      <3>4. ~misrun' /\ graph' = graph /\ released' = released
        BY <1>1, <1>3, <2>1, <3>2, <3>3
      <3>5. GraphStep(graph[r], j) = graph[r]
        BY <2>1 DEF GraphStep
      <3> QED
        BY <1>0, <1>3, <1>4, <2>1, <3>4, <3>5 DEF TypeInv
    <2>2. CASE j.k = "bucket"
      <3>1. j.b \in Buckets /\ <<j.b, j.g>> \in installed[r]
        BY <1>0, <1>2, <2>2 DEF StreamInv, WorldStreamInv
      <3>2. graph' = [graph EXCEPT ![r][j.b] = j.g] /\ released' = released /\ misrun' = misrun
        BY <1>1, <2>2
      <3>3. GraphStep(graph[r], j) = [graph[r] EXCEPT ![j.b] = j.g]
        BY <2>2 DEF GraphStep
      <3> QED
        BY <1>0, <1>3, <1>4, <2>2, <3>1, <3>2, <3>3 DEF TypeInv
    <2>3. CASE j.k = "rollback"
      <3>1. \A b \in Buckets : <<b, j.kept>> \in installed[r]
        BY <1>0, <1>2, <2>3 DEF StreamInv, WorldStreamInv
      <3>2. graph' = [graph EXCEPT ![r] = [b \in Buckets |-> j.kept]]
            /\ released' = [released EXCEPT ![r] = @ \cup {j.g}] /\ misrun' = misrun
        BY <1>1, <2>3
      <3>3. GraphStep(graph[r], j) = [b \in Buckets |-> j.kept]
        BY <2>3 DEF GraphStep
      <3> QED
        BY <1>0, <1>3, <1>4, <2>3, <3>1, <3>2, <3>3 DEF TypeInv
    <2>4. CASE j.k = "release"
      <3>1. released' = [released EXCEPT ![r] = @ \cup {j.g}] /\ graph' = graph /\ misrun' = misrun
        BY <1>1, <2>4
      <3>2. GraphStep(graph[r], j) = graph[r]
        BY <2>4 DEF GraphStep
      <3> QED
        BY <1>0, <1>3, <1>4, <2>4, <3>1, <3>2 DEF TypeInv
    <2>5. CASE j.k \notin {"batch", "bucket", "rollback", "release"}
      <3>1. graph' = graph /\ released' = released /\ misrun' = misrun
        BY <1>1, <2>5
      <3>2. GraphStep(graph[r], j) = graph[r]
        BY <2>5 DEF GraphStep
      <3> QED
        BY <1>0, <1>3, <1>4, <2>5, <3>1, <3>2 DEF TypeInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>6. TypeInv'
    <2>1. DOMAIN pos' = Launches /\ \A l \in Launches : pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
      BY <1>0, <1>1, <1>2 DEF TypeInv
    <2> QED
      BY <1>0, <1>1, <1>5, <2>1 DEF TypeInv, TypeOK, daemonVars, engineVars, blockVars
  <1>7. StreamInv'
    <2>1. \A w2 \in Worlds : WorldStreamInv(w2)'
      BY <1>0, <1>1 DEF StreamInv, WorldStreamInv, engineVars
    <2>2. \A r2 \in Launches :
            /\ graph'[r2] = GraphAt(stream'[Info[r2].head], pos'[r2] - 1)
            /\ released'[r2] = ReleasedAt(stream'[Info[r2].head], pos'[r2] - 1)
            /\ \A b \in Buckets : <<b, graph'[r2][b]>> \in installed'[r2]
      <3> SUFFICES ASSUME NEW r2 \in Launches
                   PROVE  /\ graph'[r2] = GraphAt(stream'[Info[r2].head], pos'[r2] - 1)
                          /\ released'[r2] = ReleasedAt(stream'[Info[r2].head], pos'[r2] - 1)
                          /\ \A b \in Buckets : <<b, graph'[r2][b]>> \in installed'[r2]
        OBVIOUS
      <3>1. CASE r2 = r
        <4>1. pos'[r] - 1 = i
          BY <1>0, <1>1, <1>2 DEF TypeInv
        <4> QED
          BY <3>1, <4>1, <1>1, <1>5
      <3>2. CASE r2 # r
        BY <3>2, <1>0, <1>1, <1>5 DEF StreamInv, TypeInv
      <3> QED
        BY <3>1, <3>2
    <2>3. \A x \in ran' :
            /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]]) /\ stream'[x[1]][x[2]].k = "batch"
            /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
      <3>1. CASE j.k = "batch"
        BY <3>1, <1>0, <1>1, <1>2, <1>3 DEF StreamInv
      <3>2. CASE j.k # "batch"
        <4>1. ran' = ran
          BY <3>2, <1>1
        <4> QED
          BY <4>1, <1>0, <1>1 DEF StreamInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>5, <2>1, <2>2, <2>3 DEF StreamInv
  <1>8. CommitInv' /\ PageInv' /\ ReqInv'
    <2>1. UNCHANGED <<d, cmds, stream, misread, pages, req, eng>>
      BY <1>1 DEF daemonVars, engineVars, blockVars
    <2> QED
      BY <2>1, CommitKept, PageKept, ReqKept DEF IndInv
  <1>9. DaemonInv'
    <2>0. UNCHANGED <<d, next, cmds, hellos, reports, exits, eng, stream, rolledAt, rolledGens, late, rolled>>
      BY <1>1 DEF daemonVars, engineVars, blockVars
    <2>1a. PreApplyInv' /\ NoGenInv' /\ ExitInv'
      BY <2>0, <1>0 DEF DaemonInv, PreApplyInv, NoGenInv, ExitInv, Dead, ExitedLife
    <2>1b. EpochPlanInv'
      <3>0. EpochPlanInv
        BY <1>0 DEF DaemonInv
      <3> QED
        BY <2>0, <3>0 DEF EpochPlanInv, Dead, IdleLife
    <2>2. GenPlanInv'
      <3>0. GenPlanInv
        BY <1>0 DEF DaemonInv
      <3> SUFFICES ASSUME Len(Plan) = 1 /\ Plan[1].form = "generation",
                          NEW x \in ran', rolledAt[x[1]] # 0, x[2] > rolledAt[x[1]]
                   PROVE  x[4] \notin rolledGens
        BY <3>0, <2>0 DEF GenPlanInv, GenDone, Alive
      <3>1. CASE x \in ran
        BY <3>1, <3>0 DEF GenPlanInv
      <3>2. CASE x \notin ran
        <4>1. j.k = "batch" /\ x = <<w, i, r, graph[r][j.b]>>
          BY <3>2, <1>1
        <4>2. CASE rolledGens = {}
          BY <4>2
        <4>3. CASE rolledGens # {}
          <5>1. next = 2 /\ ~d.active /\ 1 \notin rolledGens
            BY <1>0, <4>3 DEF TypeInv, TypeOK, DaemonInv, PreApplyInv, GenPlanInv
          <5>2. \A k \in rolledAt[w]..(L - 1) : \A b \in Buckets : GraphAt(s, k)[b] = 1
            BY <1>0, <1>2, <5>1, <4>3 DEF DaemonInv, GenPlanInv
          <5>3. i - 1 \in rolledAt[w]..(L - 1) /\ j.b \in Buckets
            <6>1. j.b \in Buckets
              BY <4>1, <1>0, <1>2 DEF StreamInv, WorldStreamInv
            <6>2. rolledAt[w] \in 0..L
              BY <1>0, <1>2 DEF TypeInv
            <6> QED
              BY <4>1, <1>2, <6>1, <6>2
          <5>4. graph[r][j.b] = 1
            BY <5>2, <5>3, <1>3
          <5> QED
            BY <4>1, <5>1, <5>4
        <4> QED
          BY <4>2, <4>3
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1a, <2>1b, <2>2 DEF DaemonInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9 DEF IndInv

-----------------------------------------------------------------------------
(* PrepareEnds: preparing -> prepared (ok) or steady (failed, faults - 1). *)

THEOREM StepPrepareEnds ==
  ASSUME IndInv, NEW l \in Launches, PrepareEnds(l)
  PROVE  IndInv'
  <1>0. TypeInv /\ StreamInv /\ CommitInv /\ DaemonInv
    BY DEF IndInv
  <1>1. /\ eng[l].gst = "preparing" /\ Alive(l)
        /\ \/ /\ eng' = [eng EXCEPT ![l].gst = "prepared"]
              /\ reports' = Append(reports, [k |-> "report", host |-> Info[l].host, launch |-> l,
                                             r |-> [k |-> "prepared", g |-> eng[l].next]])
              /\ UNCHANGED faults
           \/ /\ faults > 0 /\ faults' = faults - 1
              /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
              /\ reports' = Append(reports, [k |-> "report", host |-> Info[l].host, launch |-> l,
                                             r |-> [k |-> "prepare_failed"]])
        /\ UNCHANGED <<daemonVars, cmds, hellos, exits, batchVars, blockVars>>
    BY DEF PrepareEnds, Report
  <1>2. IsSeq(reports) /\ Len(reports) \in Nat
    BY <1>0, IsSeqLen DEF TypeInv
  <1>3. ~(Len(Plan) = 0 \/ Plan[1].form = "epoch") /\ next # 1
    BY <1>0, <1>1 DEF DaemonInv, PreApplyInv, NoGenInv
  <1>4. Len(Plan) = 1 /\ Plan[1].form = "generation"
    BY <1>3, Assumptions DEF Sizes, PlanOk
  <1> DEFINE p == Plan[1]  GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
  <1>5. l \in GN /\ eng[l].next = 2 /\ eng[l].numbered = 2
        /\ (d.active => d.u.phase = "preparing")
        /\ (l \in Worlds => ~(next = 2 /\ ~d.active /\ rolledGens # {}))
    <2>1. l \in GN
      BY <1>0, <1>1, <1>4 DEF DaemonInv, GenPlanInv
    <2>2. eng[l].next = 2 /\ eng[l].numbered = 2
      BY <1>0, <1>1, <1>4, <2>1 DEF DaemonInv, GenPlanInv
    <2>3. d.active => d.u.phase = "preparing"
      BY <1>0, <1>1, <1>4, <2>1 DEF TypeInv, DaemonInv, GenPlanInv, Phases, Ended
    <2>4. l \in Worlds => ~(next = 2 /\ ~d.active /\ rolledGens # {})
      BY <1>0, <1>1, <1>4 DEF DaemonInv, GenPlanInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>6. CASE /\ eng' = [eng EXCEPT ![l].gst = "prepared"]
             /\ reports' = Append(reports, [k |-> "report", host |-> Info[l].host, launch |-> l,
                                            r |-> [k |-> "prepared", g |-> eng[l].next]])
             /\ UNCHANGED faults
    <2> DEFINE rep == [k |-> "report", host |-> Info[l].host, launch |-> l,
                       r |-> [k |-> "prepared", g |-> eng[l].next]]
    <2>1. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
          /\ \A i \in 1..Len(reports) : reports'[i] = reports[i]
          /\ reports'[Len(reports) + 1] = rep
          /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "prepared" /\ rep.r.g = 2
      BY <1>2, <1>5, <1>6, IsSeqAppend
    <2>2. /\ DOMAIN eng' = Launches
          /\ \A l2 \in Launches : l2 # l => eng'[l2] = eng[l2]
          /\ EngShape(eng'[l])
          /\ eng'[l].life = eng[l].life /\ eng'[l].gst = "prepared" /\ eng'[l].gen = eng[l].gen
          /\ eng'[l].next = eng[l].next /\ eng'[l].numbered = eng[l].numbered
          /\ eng'[l].whole = eng[l].whole /\ eng'[l].shrink = eng[l].shrink /\ eng'[l].helloed = eng[l].helloed
      <3>1. DOMAIN eng = Launches /\ EngShape(eng[l])
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>6, <3>1 DEF EngShape
    <2>3. TypeInv'
      BY <1>0, <1>1, <1>6, <2>1, <2>2 DEF TypeInv, TypeOK, GStates, daemonVars, batchVars, blockVars
    <2>4. StreamInv'
      <3>1. \A w \in Worlds : WorldStreamInv(w)'
        BY <1>0, <1>1, <2>2 DEF StreamInv, WorldStreamInv, Worlds, batchVars
      <3> QED
        BY <1>0, <1>1, <3>1 DEF StreamInv, batchVars
    <2>5. CommitInv' /\ PageInv' /\ ReqInv'
      <3>1. UNCHANGED <<d, cmds, stream, misread, pages>>
        BY <1>1 DEF daemonVars, batchVars, blockVars
      <3>2. CommitInv' /\ PageInv'
        BY <3>1, CommitKept, PageKept DEF IndInv
      <3>3. ReqInv'
        BY <1>1, <2>2 DEF IndInv, ReqInv, Expected, blockVars
      <3> QED
        BY <3>2, <3>3
    <2>6. DaemonInv'
      <3>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
        BY <1>0 DEF DaemonInv, TypeInv
      <3>0. UNCHANGED <<d, next, cmds, hellos, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
            /\ \A l2 \in Launches : eng'[l2].life = eng[l2].life
        BY <1>1, <2>2 DEF daemonVars, batchVars, blockVars
      <3>1a. PreApplyInv'
        BY <3>0a, <1>3, <3>0 DEF PreApplyInv
      <3>1b. NoGenInv'
        BY <3>0a, <1>3 DEF NoGenInv
      <3>1c. ExitInv'
        BY <3>0a, <1>2, <2>1, <3>0 DEF ExitInv, Dead, ExitedLife
      <3>1d. EpochPlanInv'
        BY <1>4 DEF EpochPlanInv
      <3>2. GenPlanInv'
        <4>0. (\A l2 \in GN : l2 \in Launches) /\ (\A w \in Worlds : w \in Launches)
          BY <1>4, Assumptions DEF Sizes, PlanOk, Worlds
        <4>2. \A l2 \in Launches : (Alive(l2)' <=> Alive(l2)) /\ (l2 # l => (GenDone(l2)' <=> GenDone(l2)))
          BY <2>2, <3>0 DEF Alive, GenDone
        <4>1. \A i \in 1..Len(reports') :
                /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                    => reports'[i].r.k # "rolled_back")
                /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                    /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared"
                    => \A rl \in Launches : rl = reports'[i].launch =>
                         eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared"))
          <5> SUFFICES ASSUME NEW i \in 1..Len(reports')
                       PROVE  /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                                  => reports'[i].r.k # "rolled_back")
                              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                                  /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared"
                                  => \A rl \in Launches : rl = reports'[i].launch =>
                                       eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared"))
            OBVIOUS
          <5>1. CASE i = Len(reports) + 1
            BY <5>1, <1>5, <2>1, <2>2
          <5>2. CASE i \in 1..Len(reports)
            <6>1. reports'[i] = reports[i]
              BY <2>1, <5>2
            <6> QED
              BY <5>2, <6>1, <3>0a, <4>0, <4>2, <1>4, <2>2 DEF GenPlanInv
          <5> QED
            BY <1>2, <2>1, <5>1, <5>2
        <4> QED
          BY <3>0a, <4>0, <4>1, <4>2, <3>0, <1>1, <1>4, <1>5, <2>2 DEF GenPlanInv
      <3> QED
        BY <3>1a, <3>1b, <3>1c, <3>1d, <3>2 DEF DaemonInv
    <2> QED
      BY <2>3, <2>4, <2>5, <2>6 DEF IndInv
  <1>7. CASE /\ faults > 0 /\ faults' = faults - 1
             /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
             /\ reports' = Append(reports, [k |-> "report", host |-> Info[l].host, launch |-> l,
                                            r |-> [k |-> "prepare_failed"]])
    <2> DEFINE rep == [k |-> "report", host |-> Info[l].host, launch |-> l,
                       r |-> [k |-> "prepare_failed"]]
    <2>1. /\ IsSeq(reports') /\ Len(reports') = Len(reports) + 1
          /\ \A i \in 1..Len(reports) : reports'[i] = reports[i]
          /\ reports'[Len(reports) + 1] = rep
          /\ rep.k = "report" /\ rep.launch = l /\ rep.r.k = "prepare_failed"
      BY <1>2, <1>7, IsSeqAppend
    <2>2. /\ DOMAIN eng' = Launches
          /\ \A l2 \in Launches : l2 # l => eng'[l2] = eng[l2]
          /\ EngShape(eng'[l])
          /\ eng'[l].life = eng[l].life /\ eng'[l].gst = "steady" /\ eng'[l].gen = eng[l].gen
          /\ eng'[l].next = 0 /\ eng'[l].numbered = eng[l].numbered
          /\ eng'[l].whole = eng[l].whole /\ eng'[l].shrink = eng[l].shrink /\ eng'[l].helloed = eng[l].helloed
      <3>1. DOMAIN eng = Launches /\ EngShape(eng[l])
        BY <1>0 DEF TypeInv
      <3> QED
        BY <1>7, <3>1 DEF EngShape
    <2>3. TypeInv'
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
          BY <1>0, <2>2 DEF TypeInv, GStates
      <3>1. TypeOK'
        <4>1. Faults \in Nat
          BY Assumptions DEF Sizes
        <4> QED
          BY <1>0, <1>1, <1>7, <4>1 DEF TypeInv, TypeOK, daemonVars, batchVars, blockVars
      <3> QED
        BY <1>0, <1>1, <2>1, <2>2, <3>0, <3>1 DEF TypeInv, daemonVars, batchVars, blockVars
    <2>4. StreamInv'
      <3>1. \A w \in Worlds : WorldStreamInv(w)'
        BY <1>0, <1>1, <2>2 DEF StreamInv, WorldStreamInv, Worlds, batchVars
      <3> QED
        BY <1>0, <1>1, <3>1 DEF StreamInv, batchVars
    <2>5. CommitInv' /\ PageInv' /\ ReqInv'
      <3>1. UNCHANGED <<d, cmds, stream, misread, pages>>
        BY <1>1 DEF daemonVars, batchVars, blockVars
      <3>2. CommitInv' /\ PageInv'
        BY <3>1, CommitKept, PageKept DEF IndInv
      <3>3. ReqInv'
        BY <1>1, <2>2 DEF IndInv, ReqInv, Expected, blockVars
      <3> QED
        BY <3>2, <3>3
    <2>6. DaemonInv'
      <3>0a. PreApplyInv /\ NoGenInv /\ GenPlanInv /\ EpochPlanInv /\ ExitInv /\ rolled \subseteq Launches
        BY <1>0 DEF DaemonInv, TypeInv
      <3>0. UNCHANGED <<d, next, cmds, hellos, exits, stream, ran, rolledAt, rolledGens, late, rolled>>
            /\ \A l2 \in Launches : eng'[l2].life = eng[l2].life
        BY <1>1, <2>2 DEF daemonVars, batchVars, blockVars
      <3>1a. PreApplyInv'
        BY <3>0a, <1>3, <3>0 DEF PreApplyInv
      <3>1b. NoGenInv'
        BY <3>0a, <1>3 DEF NoGenInv
      <3>1c. ExitInv'
        BY <3>0a, <1>2, <2>1, <3>0 DEF ExitInv, Dead, ExitedLife
      <3>1d. EpochPlanInv'
        BY <1>4 DEF EpochPlanInv
      <3>2. GenPlanInv'
        <4>0. (\A l2 \in GN : l2 \in Launches) /\ (\A w \in Worlds : w \in Launches)
          BY <1>4, Assumptions DEF Sizes, PlanOk, Worlds
        <4>1. \A l2 \in Launches : (Alive(l2)' <=> Alive(l2))
          BY <2>2 DEF Alive
        <4>2. d.active =>
                /\ \A i \in 1..Len(reports) :
                      reports[i].k = "report" /\ reports[i].launch = l => reports[i].r.k # "prepared"
                /\ \A i \in d.u.acked : i \in DOMAIN p.nodes => p.nodes[i].launch # l
          <5> SUFFICES ASSUME d.active
                       PROVE  /\ \A i \in 1..Len(reports) :
                                    reports[i].k = "report" /\ reports[i].launch = l => reports[i].r.k # "prepared"
                              /\ \A i \in d.u.acked : i \in DOMAIN p.nodes => p.nodes[i].launch # l
            OBVIOUS
          <5>1. d.u.phase = "preparing"
            BY <1>5
          <5>2. \A i \in 1..Len(reports) :
                  reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "prepared" =>
                     (Alive(reports[i].launch) => eng[reports[i].launch].gst = "prepared")
            BY <3>0a, <1>4, <5>1 DEF GenPlanInv
          <5>3. \A i \in d.u.acked : i \in DOMAIN p.nodes =>
                  (Alive(p.nodes[i].launch) => eng[p.nodes[i].launch].gst = "prepared")
            BY <3>0a, <1>4, <5>1 DEF GenPlanInv
          <5> QED
            BY <1>1, <1>5, <5>2, <5>3
        <4>3. \A i \in 1..Len(reports') :
                /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                    => reports'[i].r.k # "rolled_back")
                /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                    /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared"
                    => \A rl \in Launches : rl = reports'[i].launch =>
                         eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared"))
          <5> SUFFICES ASSUME NEW i \in 1..Len(reports')
                       PROVE  /\ (reports'[i].k = "report" /\ reports'[i].r.k = "prepared" => reports'[i].r.g = 2)
                              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                                  => reports'[i].r.k # "rolled_back")
                              /\ (d.active /\ d.u.phase = "preparing" /\ reports'[i].k = "report"
                                  /\ reports'[i].launch \in GN /\ reports'[i].r.k = "prepared"
                                  => \A rl \in Launches : rl = reports'[i].launch =>
                                       eng'[rl].numbered = 2 /\ (Alive(rl)' => eng'[rl].gst = "prepared"))
            OBVIOUS
          <5>1. CASE i = Len(reports) + 1
            BY <5>1, <2>1
          <5>2. CASE i \in 1..Len(reports)
            <6>1. reports'[i] = reports[i]
              BY <2>1, <5>2
            <6> QED
              BY <5>2, <6>1, <3>0a, <4>0, <4>1, <4>2, <1>4, <2>2 DEF GenPlanInv
          <5> QED
            BY <1>2, <2>1, <5>1, <5>2
        <4> QED
          BY <3>0a, <4>0, <4>1, <4>2, <4>3, <3>0, <1>1, <1>4, <1>5, <2>2 DEF GenPlanInv
      <3> QED
        BY <3>1a, <3>1b, <3>1c, <3>1d, <3>2 DEF DaemonInv
    <2> QED
      BY <2>3, <2>4, <2>5, <2>6 DEF IndInv
  <1> QED
    BY <1>1, <1>6, <1>7
=============================================================================
