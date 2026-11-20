------------------------ MODULE ConvergenceInductive ------------------------
(***************************************************************************)
(* The inductive invariant of `Convergence` under no hazard (`Design`) and *)
(* well-formed configuration constants (`Sizes`): `IndInv` holds initially,*)
(* is preserved by every step of `Next`, and implies `Safety` (C2 and C3:  *)
(* `OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`,                    *)
(* `ReleasedAfterCommit`, `Faithful`, `Holding`). E1 to E4 (`RoleOnly`,    *)
(* `SwitchMovesNoBlock`, `KeptEpoch`, `OneAtATime`) are proved directly of *)
(* `[Next]_vars` (and `TypeInv` for `KeptEpoch`).                          *)
(***************************************************************************)
EXTENDS ConvergenceSafety

Design == Hazards = {}

IsSeq(s) == \E S : s \in Seq(S)

(* Well-formedness assumptions on the model constants, satisfied by every  *)
(* configuration of `configs/MC_*.tla`.                                    *)
PlanOk(p) ==
    /\ p.k = "apply"
    /\ p.form \in {"generation", "epoch"}
    /\ p.n \in Nat
    /\ IsSeq(p.nodes)
    /\ \A i \in DOMAIN p.nodes :
          /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN p.nodes[i]
          /\ p.nodes[i].launch \in Launches
          /\ Info[p.nodes[i].launch].kind = "node"
          /\ p.nodes[i].host = Info[p.nodes[i].launch].host
          /\ p.nodes[i].head = Info[p.nodes[i].launch].head
          /\ p.nodes[i].epoch = Info[p.nodes[i].launch].epoch
          /\ p.nodes[i].scopes # {}
          /\ p.nodes[i].gen = 0
    /\ \A i, j \in DOMAIN p.nodes : i # j => p.nodes[i].launch # p.nodes[j].launch
    /\ p.form = "epoch" =>
          /\ p.te \in DOMAIN Seed
          /\ IsSeq(p.bystanders)
          /\ \A i \in DOMAIN p.bystanders :
                /\ p.bystanders[i].launch \in Launches
                /\ Info[p.bystanders[i].launch].kind = "bystander"
                /\ p.bystanders[i].host = Info[p.bystanders[i].launch].host
                /\ p.bystanders[i].head = Info[p.bystanders[i].launch].head
                /\ p.bystanders[i].epoch = Info[p.bystanders[i].launch].epoch
                /\ p.bystanders[i].scopes # {}
          /\ IsSeq(p.launches)
          /\ \A j \in DOMAIN p.launches :
                /\ p.launches[j].launch \in Launches
                /\ Info[p.launches[j].launch].kind = "target"
                /\ p.launches[j].host = Info[p.launches[j].launch].host
                /\ p.launches[j].head = Info[p.launches[j].launch].head
                /\ p.launches[j].epoch = p.te
                /\ Info[p.launches[j].launch].epoch = p.te
                /\ p.launches[j].scopes # {}
          /\ \A i, j \in DOMAIN p.launches : i # j => p.launches[i].launch # p.launches[j].launch
          /\ \A l \in Launches : Info[l].kind \in {"node", "bystander", "relaunch"} => Info[l].epoch # p.te
          /\ \A l \in Launches : Info[l].kind = "target" => \E j \in DOMAIN p.launches : p.launches[j].launch = l
          /\ \A l \in Launches :
                Info[l].kind \in {"node", "bystander"}
                /\ Info[l].epoch \in {p.nodes[i].epoch : i \in DOMAIN p.nodes}
                => (\E i \in DOMAIN p.nodes : p.nodes[i].launch = l)
                   \/ (\E i \in DOMAIN p.bystanders : p.bystanders[i].launch = l)

Sizes ==
    /\ Faults \in Nat /\ MaxBatches \in Nat /\ MaxEvents \in Nat /\ Roles # {}
    /\ 0 \notin Requests /\ 0 \notin Launches /\ 0 \notin Replicas /\ 0 \notin DOMAIN Seed
    /\ \A l \in Launches :
          /\ Info[l].head \in Worlds
          /\ Info[l].kind \in {"node", "bystander", "target", "relaunch"}
          /\ Info[l].replica \in Replicas
          /\ Info[l].epoch \in DOMAIN Seed
          /\ Info[l].host \in Nat
          /\ Info[l].epoch \in Nat
    /\ \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] :
          /\ Pages0[h][k] = [owners |-> Pages0[h][k].owners, holder |-> Pages0[h][k].holder,
                             content |-> Pages0[h][k].content, key |-> Pages0[h][k].key]
          /\ Pages0[h][k].holder = 0
          /\ Pages0[h][k].key # None => Pages0[h][k].content = Pages0[h][k].key
    /\ \A r \in Replicas : Route0[r] \in DOMAIN Seed
    /\ DOMAIN Relaunch \subseteq Launches
    /\ \A l \in DOMAIN Relaunch :
          /\ Info[l].kind = "node"
          /\ Relaunch[l] \in Launches
          /\ Info[Relaunch[l]].kind = "relaunch"
          /\ Info[Relaunch[l]].host = Info[l].host
          /\ Info[Relaunch[l]].epoch = Info[l].epoch
          /\ \A l2 \in DOMAIN Relaunch : l # l2 => Relaunch[l] # Relaunch[l2]
    /\ IsSeq(Plan) /\ Len(Plan) \in {0, 1}
    /\ Len(Plan) = 1 => PlanOk(Plan[1])

-----------------------------------------------------------------------------
(* Record shapes so TLAPS knows all fields through EXCEPT updates.         *)
DaemonShape(x) ==
    x = [active |-> x.active, u |-> x.u, ended |-> x.ended, unavailable |-> x.unavailable,
         retire |-> x.retire, recs |-> x.recs, trial |-> x.trial, cur |-> x.cur, revs |-> x.revs]

UpdateShape(u) ==
    u = [n |-> u.n, form |-> u.form, digest |-> u.digest, se |-> u.se, phase |-> u.phase,
         back |-> u.back, failed |-> u.failed, commitAsked |-> u.commitAsked,
         rollbackAsked |-> u.rollbackAsked, trialBegan |-> u.trialBegan,
         switchBegan |-> u.switchBegan, nodes |-> u.nodes, acked |-> u.acked, tmods |-> u.tmods,
         te |-> u.te, launches |-> u.launches, targets |-> u.targets, build |-> u.build,
         parked |-> u.parked, tserving |-> u.tserving, draining |-> u.draining,
         drained |-> u.drained, tdraining |-> u.tdraining, tleft |-> u.tleft,
         prevStopped |-> u.prevStopped, prevExited |-> u.prevExited, weightsKept |-> u.weightsKept,
         relaunchDue |-> u.relaunchDue, claimed |-> u.claimed, keeps |-> u.keeps,
         recompute |-> u.recompute, complete |-> u.complete, tlayouts |-> u.tlayouts,
         retire |-> u.retire, bystanders |-> u.bystanders]

EngShape(e) ==
    e = [life |-> e.life, gst |-> e.gst, gen |-> e.gen, next |-> e.next, numbered |-> e.numbered,
         whole |-> e.whole, shrink |-> e.shrink, helloed |-> e.helloed]

PageShape(pg) ==
    pg = [owners |-> pg.owners, holder |-> pg.holder, content |-> pg.content, key |-> pg.key]

ReqShape(rq) ==
    rq = [st |-> rq.st, replica |-> rq.replica, epoch |-> rq.epoch, engine |-> rq.engine,
          host |-> rq.host, page |-> rq.page, keep |-> rq.keep, was |-> rq.was]

-----------------------------------------------------------------------------
(* Deterministic stream semantics: the graph table and released set after  *)
(* taking the first `k` items of stream `s`.                               *)
GraphStep(gm, j) ==
    CASE j.k = "bucket"   -> [gm EXCEPT ![j.b] = j.g]
      [] j.k = "rollback" -> [b \in Buckets |-> j.kept]
      [] OTHER            -> gm

GraphAt(s, k) ==
    FoldRange(k, [b \in Buckets |-> 1], LAMBDA gm, idx : GraphStep(gm, s[idx]))

ReleasedAt(s, k) ==
    {s[j].g : j \in {idx \in 1..k : s[idx].k \in {"rollback", "release"}}}

-----------------------------------------------------------------------------
(* Type invariant.                                                         *)
Lives == {"absent", "starting", "parked", "serving", "draining", "stopped", "exited"}
GStates == {"steady", "preparing", "prepared", "switching", "trial"}
Phases == {"preparing", "switching", "trial", "committed", "rolled_back", "abandoned"}

TypeInv ==
    /\ TypeOK
    /\ DaemonShape(d)
    /\ d.active \in BOOLEAN /\ d.trial \in BOOLEAN
    /\ UpdateShape(d.u)
    /\ IsSeq(d.ended)
    /\ d.u.phase \in Phases /\ d.u.back \in BOOLEAN /\ d.u.form \in {"generation", "epoch"}
    /\ DOMAIN cmds = Launches /\ \A l \in Launches : IsSeq(cmds[l])
    /\ IsSeq(hellos) /\ IsSeq(reports) /\ IsSeq(exits)
    /\ DOMAIN eng = Launches /\ \A l \in Launches :
          /\ EngShape(eng[l])
          /\ eng[l].life \in Lives
          /\ eng[l].gst \in GStates
          /\ eng[l].gen \in Nat \ {0}
          /\ eng[l].next \in Nat
          /\ eng[l].numbered \in Nat \ {0}
          /\ eng[l].whole \in BOOLEAN /\ eng[l].helloed \in BOOLEAN
    /\ DOMAIN stream = Worlds /\ \A w \in Worlds : IsSeq(stream[w])
    /\ DOMAIN pos = Launches /\ \A l \in Launches : pos[l] \in 1..(Len(stream[Info[l].head]) + 1)
    /\ DOMAIN graph = Launches /\ \A l \in Launches : DOMAIN graph[l] = Buckets
    /\ DOMAIN installed = Launches
    /\ DOMAIN released = Launches
    /\ DOMAIN switching = Worlds /\ \A w \in Worlds : switching[w] \subseteq Buckets
    /\ DOMAIN rolledAt = Worlds /\ \A w \in Worlds : rolledAt[w] \in 0..Len(stream[w])
    /\ DOMAIN pages = DOMAIN Pages0
    /\ \A h \in DOMAIN Pages0 :
          /\ DOMAIN pages[h] = DOMAIN Pages0[h]
          /\ \A k \in DOMAIN Pages0[h] :
                /\ PageShape(pages[h][k])
                /\ pages[h][k].holder \in Requests \cup {0}
    /\ DOMAIN req = Requests
    /\ \A q \in Requests :
          /\ ReqShape(req[q])
          /\ req[q].st \in {"idle", "running", "migrating", "done"}
          /\ req[q].keep \in BOOLEAN
    /\ DOMAIN route = Replicas /\ \A r \in Replicas : route[r] \in DOMAIN Seed
    /\ served \in DOMAIN Seed \cup {0}
    /\ DOMAIN role = Replicas /\ \A r \in Replicas : role[r] \in Roles
    /\ rolled \subseteq Launches

-----------------------------------------------------------------------------
(* Stream and graph invariant: implies OneGeneration, HeldGraphs, and the  *)
(* per-stream rollback part of NoNewAfterRollback.                         *)
WorldStreamInv(w) ==
    LET s == stream[w]
        L == Len(s)
    IN /\ \A i \in 1..L :
             /\ s[i].k = "bucket" =>
                   s[i].b \in Buckets /\ \A r \in RanksOf(w) : <<s[i].b, s[i].g>> \in installed[r]
             /\ s[i].k = "rollback" =>
                   \A r \in RanksOf(w), b \in Buckets : <<b, s[i].kept>> \in installed[r]
             /\ s[i].k = "batch" => s[i].b \in Buckets
       /\ eng[w].gen <= eng[w].numbered
       /\ \A r \in RanksOf(w), b \in Buckets : <<b, eng[w].gen>> \in installed[r]
       /\ eng[w].gst = "steady" =>
             eng[w].next = 0 /\ \A b \in Buckets : GraphAt(s, L)[b] = eng[w].gen
       /\ eng[w].gst \in {"preparing", "prepared"} =>
             /\ eng[w].next = eng[w].numbered /\ eng[w].gen < eng[w].next
             /\ \A b \in Buckets : GraphAt(s, L)[b] = eng[w].gen
       /\ eng[w].gst = "switching" =>
             /\ eng[w].next = eng[w].numbered /\ eng[w].gen < eng[w].next
             /\ \A b \in Buckets : GraphAt(s, L)[b] = IF b \in switching[w] THEN eng[w].next ELSE eng[w].gen
             /\ \A b \in switching[w], r \in RanksOf(w) : <<b, eng[w].next>> \in installed[r]
             /\ eng[w].whole => switching[w] = Buckets
       /\ eng[w].gst = "trial" =>
             /\ eng[w].next = eng[w].numbered /\ eng[w].gen < eng[w].next
             /\ \A b \in Buckets : GraphAt(s, L)[b] = eng[w].next
             /\ \A b \in Buckets, r \in RanksOf(w) : <<b, eng[w].next>> \in installed[r]
       /\ eng[w].gen \notin ReleasedAt(s, L)
       /\ eng[w].gst # "steady" => \A x \in ReleasedAt(s, L) : x < eng[w].next
       /\ \A x \in ReleasedAt(s, L) : x \in Nat /\ x <= eng[w].numbered
       /\ \A k \in 0..L, b \in Buckets : GraphAt(s, k)[b] \notin ReleasedAt(s, k)

StreamInv ==
    /\ \A w \in Worlds : WorldStreamInv(w)
    /\ \A r \in Launches :
          /\ graph[r] = GraphAt(stream[Info[r].head], pos[r] - 1)
          /\ released[r] = ReleasedAt(stream[Info[r].head], pos[r] - 1)
          /\ \A b \in Buckets : <<b, graph[r][b]>> \in installed[r]
    /\ ~misrun
    /\ \A x \in ran :
          /\ x[1] \in Worlds
          /\ x[2] \in 1..Len(stream[x[1]])
          /\ stream[x[1]][x[2]].k = "batch"
          /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]

-----------------------------------------------------------------------------
(* Commit ordering invariant: implies ReleasedAfterCommit.                 *)
CommitInv ==
    /\ \A l \in Launches : \A i \in 1..Len(cmds[l]) : cmds[l][i].k = "commit" => CommitDecided
    /\ \A w \in Worlds : \A i \in 1..Len(stream[w]) : stream[w][i].k = "release" => CommitDecided

-----------------------------------------------------------------------------
(* Page and request invariant: implies Faithful and Holding.               *)
PageInv ==
    /\ ~misread
    /\ \A h \in DOMAIN Pages0 : \A k \in DOMAIN Pages0[h] :
          pages[h][k].key # None => pages[h][k].content = pages[h][k].key

ReqInv ==
    \A q \in Requests :
        req[q].st = "running" =>
            /\ req[q].engine \in Launches
            /\ req[q].host = Info[req[q].engine].host
            /\ req[q].epoch = Info[req[q].engine].epoch
            /\ req[q].host \in DOMAIN Pages0
            /\ req[q].page \in DOMAIN Pages0[req[q].host]
            /\ eng[req[q].engine].life \in {"serving", "draining"}
            /\ req[q].epoch \in pages[req[q].host][req[q].page].owners
            /\ pages[req[q].host][req[q].page].holder = q
            /\ pages[req[q].host][req[q].page].content = Expected(q)

-----------------------------------------------------------------------------
(* Daemon, generation-rollback and epoch-lifecycle invariants.             *)
Dead(l) == eng[l].life \in {"absent", "stopped", "exited"}
ExitedLife(l) == eng[l].life \in {"stopped", "exited"}
IdleLife(l) == eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"}

(* An engine that has already rolled back its generation update.           *)
GenDone(l) ==
    \/ ~Alive(l)
    \/ /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0
       /\ \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"

(* Before any update starts, no update has run and no prepared/rollback    *)
(* report has been emitted; engines may already fault or exit.             *)
PreApplyInv ==
    next = 1 =>
        /\ ~d.active /\ d.ended = << >> /\ d.retire = {}
        /\ rolled = {} /\ rolledGens = {}
        /\ \A i \in 1..Len(reports) :
              reports[i].k = "report" => reports[i].r.k \notin {"prepared", "rolled_back"}
        /\ \A l \in Launches :
              /\ cmds[l] = << >>
              /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
              /\ Info[l].kind \in {"target", "relaunch"} => eng[l].life = "absent"

(* Invariant when the plan has no generation update (Len(Plan) = 0 or      *)
(* epoch form): no generation command is ever sent, rolledGens is empty.   *)
NoGenInv ==
    (Len(Plan) = 0 \/ Plan[1].form = "epoch") =>
        /\ rolledGens = {}
        /\ \A l \in Launches :
              /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
              /\ \A j \in 1..Len(cmds[l]) : cmds[l][j].k \notin {"prepare", "switch", "commit", "rollback"}
        /\ \A w \in Worlds : \A k \in 0..Len(stream[w]) : \A b \in Buckets : GraphAt(stream[w], k)[b] = 1

(* Invariant when Plan[1] is a generation update.                          *)
GenPlanInv ==
    (Len(Plan) = 1 /\ Plan[1].form = "generation") =>
        LET p == Plan[1]
            GN == {p.nodes[i].launch : i \in DOMAIN p.nodes}
        IN /\ rolled = {}
           /\ 1 \notin rolledGens
           /\ \A l \in Launches \ GN :
                 /\ cmds[l] = << >>
                 /\ eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
                 /\ (l \in Worlds => \A k \in 0..Len(stream[l]) : \A b \in Buckets : GraphAt(stream[l], k)[b] = 1)
           /\ \A i \in 1..Len(reports) :
                 reports[i].k = "report" /\ reports[i].r.k = "prepared" => reports[i].r.g = 2
           /\ \A l \in GN :
                 /\ eng[l].numbered \in {1, 2}
                 /\ eng[l].numbered = 1 => eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0
                 /\ eng[l].numbered = 2 => \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "prepare"
                 /\ \A j1, j2 \in 1..Len(cmds[l]) : j1 # j2 /\ cmds[l][j1].k = "prepare" => cmds[l][j2].k # "prepare"
                 /\ eng[l].gst \in {"preparing", "prepared", "switching", "trial"} =>
                       eng[l].next = 2 /\ eng[l].numbered = 2
           /\ d.active =>
                 /\ next = 2 /\ d.ended = << >> /\ ~Ended(d.u.phase) /\ rolledGens = {}
                 /\ d.u.form = "generation" /\ d.u.relaunchDue = {}
                 /\ IsSeq(d.u.nodes) /\ Len(d.u.nodes) = Len(p.nodes)
                 /\ \A i \in DOMAIN p.nodes :
                       /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d.u.nodes[i]
                       /\ d.u.nodes[i].launch = p.nodes[i].launch
                       /\ d.u.nodes[i].host = p.nodes[i].host
                       /\ d.u.nodes[i].epoch = p.nodes[i].epoch
                 /\ \A l \in GN : eng[l].gen = 1
                 /\ d.u.phase = "preparing" =>
                       /\ \A i \in d.u.acked : i \in DOMAIN p.nodes => d.u.nodes[i].gen = 2
                       /\ \A l \in GN :
                             /\ Len(cmds[l]) <= 1
                             /\ \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "prepare"
                             /\ eng[l].numbered = 2 => cmds[l] = << >>
                             /\ eng[l].gst \in {"steady", "preparing", "prepared"}
                       /\ \A i \in 1..Len(reports) :
                             reports[i].k = "report" => reports[i].r.k # "rolled_back"
                       /\ \A i \in 1..Len(reports) :
                             reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "prepared" =>
                                eng[reports[i].launch].numbered = 2
                                /\ (Alive(reports[i].launch) => eng[reports[i].launch].gst = "prepared")
                       /\ \A i \in d.u.acked : i \in DOMAIN p.nodes =>
                             eng[p.nodes[i].launch].numbered = 2
                             /\ (Alive(p.nodes[i].launch) => eng[p.nodes[i].launch].gst = "prepared")
                 /\ d.u.phase \in {"switching", "trial"} =>
                       /\ \A i \in DOMAIN p.nodes : d.u.nodes[i].gen = 2
                       /\ \A l \in GN :
                             /\ eng[l].numbered = 2
                             /\ (Alive(l) /\ eng[l].gst = "prepared") =>
                                   /\ cmds[l] # << >> /\ cmds[l][1].k = "switch" /\ cmds[l][1].g = 2
                                   /\ \A j \in 2..Len(cmds[l]) : cmds[l][j].k = "rollback"
                             /\ (Alive(l) /\ eng[l].gst # "prepared") =>
                                   /\ eng[l].gst \in {"switching", "trial", "steady"}
                                   /\ \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback"
                             /\ ~Alive(l) => \A j \in 1..Len(cmds[l]) : cmds[l][j].k \in {"switch", "rollback"}
                       /\ \A i \in 1..Len(reports) :
                             reports[i].k = "report" /\ reports[i].launch \in GN /\ reports[i].r.k = "rolled_back" =>
                                GenDone(reports[i].launch)
                       /\ d.u.back =>
                             \A i \in d.u.acked : i \in DOMAIN p.nodes => GenDone(p.nodes[i].launch)
           /\ (next = 2 /\ ~d.active /\ rolledGens # {}) =>
                 /\ \A l \in GN : eng[l].numbered = 2 /\ (Alive(l) => \A j \in 1..Len(cmds[l]) : cmds[l][j].k = "rollback")
                 /\ \A w \in Worlds :
                       /\ \A k \in rolledAt[w]..(Len(stream[w]) - 1) : \A b \in Buckets : GraphAt(stream[w], k)[b] = 1
                       /\ Alive(w) =>
                             /\ eng[w].gst = "steady" /\ eng[w].gen = 1 /\ eng[w].next = 0
                             /\ \A j \in 1..Len(cmds[w]) : cmds[w][j].k = "rollback"
                             /\ \A b \in Buckets : GraphAt(stream[w], Len(stream[w]))[b] = 1
           /\ \A x \in ran :
                 rolledAt[x[1]] # 0 /\ x[2] > rolledAt[x[1]] => x[4] \notin rolledGens

(* Invariant when Plan[1] is an epoch update.                              *)
EpochPlanInv ==
    (Len(Plan) = 1 /\ Plan[1].form = "epoch") =>
        LET p == Plan[1]
        IN /\ \A l \in rolled : Info[l].kind = "target" /\ Dead(l)
           /\ \A l \in Launches : Info[l].kind = "relaunch" /\ eng[l].life # "absent" =>
                 \E i \in DOMAIN p.nodes : p.nodes[i].launch \in DOMAIN Relaunch /\ Relaunch[p.nodes[i].launch] = l
           /\ d.active =>
                 /\ next = 2 /\ d.ended = << >> /\ ~Ended(d.u.phase) /\ rolled = {}
                 /\ d.u.back => d.u.phase = "switching"
                 /\ d.u.form = "epoch" /\ d.u.te = p.te /\ d.u.retire = {}
                 /\ d.u.bystanders = p.bystanders /\ d.u.launches = p.launches
                 /\ d.u.relaunchDue \subseteq DOMAIN p.nodes
                 /\ IsSeq(d.u.nodes) /\ Len(d.u.nodes) = Len(p.nodes)
                 /\ \A i \in DOMAIN p.nodes :
                       /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN d.u.nodes[i]
                       /\ d.u.nodes[i].host = p.nodes[i].host
                       /\ d.u.nodes[i].epoch = p.nodes[i].epoch
                       /\ d.u.nodes[i].scopes = p.nodes[i].scopes
                       /\ d.u.nodes[i].launch = p.nodes[i].launch
                          \/ (p.nodes[i].launch \in DOMAIN Relaunch
                              /\ d.u.nodes[i].launch = Relaunch[p.nodes[i].launch])
                 /\ ~d.u.back =>
                       /\ \A i \in DOMAIN p.nodes : d.u.nodes[i].launch = p.nodes[i].launch
                       /\ \A l \in Launches : Info[l].kind = "relaunch" => eng[l].life = "absent"
                 /\ IsSeq(d.u.targets)
                 /\ Len(d.u.targets) = Len(p.launches)
                 /\ \A j \in DOMAIN p.launches :
                       /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN d.u.targets[j]
                       /\ d.u.targets[j].launch = p.launches[j].launch
                       /\ d.u.targets[j].host = p.launches[j].host
                       /\ d.u.targets[j].epoch = p.te
                       /\ d.u.targets[j].scopes = p.launches[j].scopes
                 /\ d.u.phase = "preparing" =>
                       /\ \A l \in Launches : Info[l].kind = "target" =>
                             IdleLife(l) /\ \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "promote"

(* Exits and late requests.                                                *)
ExitInv ==
    /\ ~late
    /\ \A l \in rolled : Dead(l)
    /\ \A i \in 1..Len(hellos) : hellos[i].k = "hello" /\ hellos[i].launch \in Launches
    /\ \A i \in 1..Len(reports) : reports[i].k = "report" /\ reports[i].launch \in Launches /\ reports[i].r.k # "room_wanted"
    /\ \A i \in 1..Len(exits) : exits[i].k = "exit" /\ exits[i].launch \in Launches /\ ExitedLife(exits[i].launch)
    /\ (Len(Plan) = 0) => (~d.active /\ d.ended = << >> /\ rolled = {} /\ rolledGens = {})
    /\ d.active => Len(d.ended) = 0 /\ ~Ended(d.u.phase)

DaemonInv ==
    /\ PreApplyInv
    /\ NoGenInv
    /\ GenPlanInv
    /\ EpochPlanInv
    /\ ExitInv

IndInv ==
    /\ TypeInv
    /\ StreamInv
    /\ CommitInv
    /\ PageInv
    /\ ReqInv
    /\ DaemonInv
=============================================================================
