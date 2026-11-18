----------------------------- MODULE Convergence -----------------------------
(***************************************************************************)
(* Configuration convergence over several nodes: the leader daemon's      *)
(* updater (`Updater.tla`, one function of its state and one input)        *)
(* composed with what it commands and what feeds it.                       *)
(*                                                                         *)
(* - Engines: the processes of each world (a scheduler node's main process *)
(*   and its peers on other hosts), which take the daemon's commands in    *)
(*   order, report, fault and exit at any time. A generation is prepared   *)
(*   beside the serving one; each rank captures its buckets in the         *)
(*   background; the scheduler node switches a bucket once every rank of   *)
(*   its world installed it, by a job every rank takes between the same    *)
(*   two batches of the world's stream; a rollback and a commit are jobs   *)
(*   of the same stream (crates/engine/src/process/generation.rs).         *)
(* - Nodes: each node's daemon spawns and stops processes (a stop returns  *)
(*   once the process is reaped) and claims an epoch's storage on its      *)
(*   host's Storage Server, which retires epochs and ends retentions.      *)
(* - Blocks: a host's device pages, owned by the storage of the epochs     *)
(*   that claim them, written by requests, cached under the key of their   *)
(*   content (the seed of the epoch that computed it and the prefix).      *)
(*   Requests are routed to the epoch their replica serves and keep it     *)
(*   (E3); a drain ends a request or migrates it to the target, which with *)
(*   `in_flight = keep` reads its committed page as it is.                 *)
(* - Replicas: each follows the epoch the daemon routes to, one at a time  *)
(*   (E4), and takes a role, which only selects what it takes (E1).        *)
(* - The operator: applies the plan's updates one after another, commits,  *)
(*   rolls back, and crosses the trial's thresholds.                       *)
(*                                                                         *)
(* Each hazard switches one guard off by name (`Hazards`); the            *)
(* configuration that shows which property it breaks is in `log.md`.      *)
(***************************************************************************)
EXTENDS Updater

CONSTANTS
    Plan,           \* the updates the operator applies, in order: inputs of kind "apply"
    Info,           \* each launch: [host, head, epoch, replica, layout, kind]
    Relaunch,       \* each previous-epoch launch its owner can start again: the new launch
    Recs0,          \* the epoch records when the model starts
    Route0,         \* the epoch each replica serves when the model starts
    Pages0,         \* each host's pages: [owners, holder, content, key]
    Refusals,       \* the requests the nodes may refuse
    Builds,         \* the builds a target may greet with
    Buckets,        \* the graph buckets of a world
    Requests,       \* the requests of the model
    Seed,           \* each epoch's seed: what its weights, precision and format compute
    MaxBatches,     \* the batches each world forms
    MaxEvents,      \* the most events the daemon takes in one wake
    Faults,         \* the faults, losses and failed captures the engines may have together
    Roles           \* the roles a replica may take

Launches == DOMAIN Info
Replicas == DOMAIN Route0
Worlds == {l \in Launches : Info[l].head = l}
RanksOf(w) == {l \in Launches : Info[l].head = w}
EnginesOf(r, e) == {l \in Worlds : Info[l].replica = r /\ Info[l].epoch = e}

VARIABLES
    d,          \* the daemon's state (`Updater.tla`)
    next,       \* the plan's next update
    cmds,       \* each launch's commands, in the order sent
    hellos,     \* events not yet taken by the daemon: hellos, reports and exits, each in order
    reports,
    exits,
    eng,        \* each launch: [life, gst, gen, next, numbered, whole, shrink, helloed]
    faults,     \* faults, losses and failed captures still possible
    stream,     \* each world's jobs and batches, in the order every rank takes them
    pos,        \* each rank's next item of its world's stream
    graph,      \* each rank's graph generation per bucket
    installed,  \* each rank's captured graphs: <<bucket, generation>>
    released,   \* each rank's released generations
    switching,  \* each world's buckets switched by the switch under way
    ran,        \* every batch run: <<world, index, rank, generation>>
    misrun,     \* a rank ran a batch on a graph it did not hold
    rolledAt,   \* each world's stream length when the daemon's rollback ended, 0 before
    rolledGens, \* the generations the daemon rolled back
    pages,      \* each host's pages
    req,        \* each request
    route,      \* the epoch each replica routes its new requests to
    served,     \* the epoch the daemon last routed requests to
    role,       \* each replica's role
    misread,    \* a request read content other than its key names
    late,       \* a request computed on a rolled-back target after the rollback ended
    rolled      \* the targets of the epoch updates whose rollback ended

daemonVars == <<d, next>>
engineVars == <<cmds, hellos, reports, exits, eng, faults>>
batchVars == <<stream, pos, graph, installed, released, switching, ran, misrun, rolledAt, rolledGens>>
blockVars == <<pages, req, route, served, role, misread, late, rolled>>
vars == <<daemonVars, engineVars, batchVars, blockVars>>

None == <<"none", "none">>
P == "p"
Content(e) == <<Seed[e], P>>
Mixed == <<"mixed", P>>
Alive(l) == eng[l].life \in {"starting", "parked", "serving", "draining"}

(***************************************************************************)
(* Initial state: every world serves generation 1 of its epoch; targets   *)
(* and relaunches are not started.                                        *)
(***************************************************************************)
Init ==
    /\ d = InitDaemon(Recs0)
    /\ next = 1
    /\ cmds = [l \in Launches |-> << >>]
    /\ hellos = << >> /\ reports = << >> /\ exits = << >>
    /\ eng = [l \in Launches |->
                [life |-> IF Info[l].kind \in {"node", "bystander"} THEN "serving" ELSE "absent",
                 gst |-> "steady", gen |-> 1, next |-> 0, numbered |-> 1, whole |-> FALSE,
                 shrink |-> FALSE, helloed |-> FALSE]]
    /\ faults = Faults
    /\ stream = [w \in Worlds |-> << >>]
    /\ pos = [l \in Launches |-> 1]
    /\ graph = [l \in Launches |-> [b \in Buckets |-> 1]]
    /\ installed = [l \in Launches |-> {<<b, 1>> : b \in Buckets}]
    /\ released = [l \in Launches |-> {}]
    /\ switching = [w \in Worlds |-> {}]
    /\ ran = {}
    /\ misrun = FALSE
    /\ rolledAt = [w \in Worlds |-> 0]
    /\ rolledGens = {}
    /\ pages = Pages0
    /\ req = [q \in Requests |-> [st |-> "idle", replica |-> 0, epoch |-> 0, engine |-> 0,
                                   host |-> 0, page |-> 0, keep |-> FALSE, was |-> 0]]
    /\ route = Route0
    /\ served = 0
    /\ role = [r \in Replicas |-> CHOOSE x \in Roles : TRUE]
    /\ misread = FALSE
    /\ late = FALSE
    /\ rolled = {}

(***************************************************************************)
(* What the daemon's outputs do to its environment, in the order sent.    *)
(***************************************************************************)
\* The requests a stopped or lost process held end; their pages stay their epoch's.
EndRequests(env, l) ==
    LET qs == {q \in Requests : env.req[q].st = "running" /\ env.req[q].engine = l}
        pg == env.pages
    IN [env EXCEPT
          !.req = [q \in Requests |-> IF q \in qs THEN [env.req[q] EXCEPT !.st = "done"] ELSE env.req[q]],
          !.pages = [h \in DOMAIN pg |-> [k \in DOMAIN pg[h] |->
                       IF \E q \in qs : env.req[q].host = h /\ env.req[q].page = k
                       THEN [pg[h][k] EXCEPT !.holder = 0] ELSE pg[h][k]]]]

\* A page some epochs' storage gives up: free once no epoch's storage holds it.
GiveUp(page, epochs) ==
    LET owners == page.owners \ epochs
    IN IF owners = {} THEN [page EXCEPT !.owners = {}, !.holder = 0, !.key = None]
       ELSE [page EXCEPT !.owners = owners]

\* A claim of `epoch` on `host`: the retired epochs' storage there ends, and so does the
\* epoch's own when the claim keeps none of its scopes there.
ClaimEffect(env, m) ==
    LET pg == env.pages
        ends == m.retire \cup (IF m.scopes = {} THEN {m.epoch} ELSE {})
    IN IF m.host \notin DOMAIN pg THEN env
       ELSE [env EXCEPT !.pages[m.host] = [k \in DOMAIN pg[m.host] |-> GiveUp(pg[m.host][k], ends)]]

\* A stop returns once the node reaped the process; the node reports its exit.
Stopped(env, l) ==
    IF env.eng[l].life \in {"absent", "stopped", "exited"} THEN env
    ELSE EndRequests([env EXCEPT !.eng[l].life = "stopped",
                                 !.exits = Append(@, [k |-> "exit", host |-> Info[l].host, launch |-> l])], l)

RECURSIVE Deliver(_, _)
Deliver(env, out) ==
    IF out = << >> THEN env
    ELSE LET m == Head(out)
             e1 == CASE m.k \in {"prepare", "switch", "commit", "rollback", "promote", "drain", "grow", "room"} ->
                          [env EXCEPT !.cmds[m.to] = Append(@, m)]
                     [] m.k = "spawn" ->
                          IF m.refused THEN env ELSE [env EXCEPT !.eng[m.launch].life = "starting"]
                     [] m.k = "claim" -> IF m.refused THEN env ELSE ClaimEffect(env, m)
                     [] m.k = "stop" -> Stopped(env, m.launch)
                     [] m.k = "serve" -> [env EXCEPT !.served = m.epoch]
                     [] OTHER -> env
         IN Deliver(e1, Tail(out))

\* The daemon acts on `input` with the exits `xs` still queued after it took its own and the
\* engines as `engines` states them; the nodes refuse any of `Refusals` meanwhile.
DaemonActsOn(input, xs, engines) ==
    \E refuse \in SUBSET Refusals :
        LET a == Act(d, input, refuse)
            env0 == [cmds |-> cmds, eng |-> engines, pages |-> pages, req |-> req, served |-> served,
                     exits |-> xs]
            env == Deliver(env0, a.out)
            \* The update's rollback ended with this input.
            ended == d.active /\ ~a.d.active /\ a.d.ended # << >>
                      /\ a.d.ended[Len(a.d.ended)] = <<d.u.n, "rolled_back">>
        IN /\ Allowed(d, input)
           /\ d' = a.d
           /\ cmds' = env.cmds /\ eng' = env.eng /\ pages' = env.pages /\ req' = env.req
           /\ served' = env.served /\ exits' = env.exits
           /\ rolledAt' = IF ended THEN [w \in Worlds |-> Len(stream[w])] ELSE rolledAt
           /\ rolledGens' = IF ended /\ d.u.form = "generation"
                            THEN rolledGens \cup {d.u.nodes[i].gen : i \in DOMAIN d.u.nodes}
                            ELSE rolledGens
           /\ rolled' = IF ended /\ d.u.form = "epoch"
                        THEN rolled \cup {d.u.targets[j].launch : j \in DOMAIN d.u.targets}
                        ELSE rolled

DaemonActs(input, xs) == DaemonActsOn(input, xs, eng)

OutsideDaemon == UNCHANGED <<faults, stream, pos, graph, installed, released, switching, ran, misrun,
                             route, role, misread, late>>

(***************************************************************************)
(* The operator and the daemon's wakes.                                   *)
(***************************************************************************)
Apply ==
    /\ next <= Len(Plan) /\ ~d.active
    /\ DaemonActs(Plan[next], exits)
    /\ next' = next + 1
    /\ UNCHANGED <<hellos, reports>> /\ OutsideDaemon

Decide(kind) ==
    /\ d.active
    /\ kind = "threshold" => d.trial
    /\ kind = "begin_trial" => d.u.phase = "trial" /\ ~d.trial
    /\ DaemonActs([k |-> kind], exits)
    /\ UNCHANGED <<next, hellos, reports>> /\ OutsideDaemon

\* The daemon wakes and takes events: hellos first, then reports, then exits, each in order.
Wake ==
    \E a \in 0..Len(hellos), b \in 0..Len(reports), c \in 0..Len(exits) :
        /\ a + b + c \in 1..MaxEvents
        /\ DaemonActs([k |-> "advance",
                       events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)],
                      SubSeq(exits, c + 1, Len(exits)))
        /\ hellos' = SubSeq(hellos, a + 1, Len(hellos))
        /\ reports' = SubSeq(reports, b + 1, Len(reports))
        /\ UNCHANGED next /\ OutsideDaemon

\* The owner of a previous-epoch engine the rollback needs starts it again on what it kept.
RelaunchPrevious ==
    \E l \in DOMAIN Relaunch :
        /\ d.active /\ d.u.phase = "switching" /\ d.u.back
        /\ \E i \in d.u.relaunchDue : d.u.nodes[i].launch = l
        /\ eng[Relaunch[l]].life = "absent"
        /\ DaemonActsOn([k |-> "relaunched", previous |-> l, launch |-> Relaunch[l]], exits,
                        [eng EXCEPT ![Relaunch[l]].life = "serving"])
        /\ UNCHANGED <<next, hellos, reports>> /\ OutsideDaemon

(***************************************************************************)
(* Engines: the daemon's commands, taken in order.                        *)
(***************************************************************************)
Report(l, r) == reports' = Append(reports, [k |-> "report", host |-> Info[l].host, launch |-> l, r |-> r])
IsHead(l) == l \in Worlds
Job(w, j) == stream' = [stream EXCEPT ![w] = Append(@, j)]

\* Every rank of `w` takes `f` at once, outside the stream: the hazards' shortcut.
AllRanks(w, f(_)) == [l \in Launches |-> IF Info[l].head = w THEN f(l) ELSE graph[l]]

Receive(l) ==
    /\ cmds[l] # << >>
    /\ LET m == Head(cmds[l])
           e == eng[l]
       IN /\ cmds' = [cmds EXCEPT ![l] = Tail(@)]
          /\ CASE ~Alive(l) ->
                    UNCHANGED <<eng, reports, stream, graph, released, switching, pages>>
               [] m.k = "prepare" /\ e.life = "serving" /\ e.gst = "steady" ->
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
                    /\ IF IsHead(l) /\ "ReleaseAtSwitch" \notin Hazards
                       THEN Job(l, [k |-> "release", g |-> e.gen]) ELSE UNCHANGED stream
                    /\ UNCHANGED <<reports, graph, released, switching, pages>>
               [] m.k = "rollback" /\ e.gst \in {"preparing", "prepared"} ->
                    \* What the preparation built is given back; nothing served it.
                    /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
                    /\ Report(l, [k |-> "rolled_back"])
                    /\ UNCHANGED <<stream, graph, released, switching, pages>>
               [] m.k = "rollback" /\ e.gst \in {"switching", "trial"} ->
                    /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
                    /\ Report(l, [k |-> "rolled_back"])
                    /\ IF IsHead(l) /\ "RollbackPerRank" \notin Hazards
                       THEN Job(l, [k |-> "rollback", g |-> e.next, kept |-> e.gen]) ELSE UNCHANGED stream
                    /\ graph' = IF IsHead(l) /\ "RollbackPerRank" \in Hazards
                                THEN AllRanks(l, LAMBDA r : [b \in Buckets |-> e.gen]) ELSE graph
                    /\ UNCHANGED <<released, switching, pages>>
               [] m.k = "promote" /\ e.life = "parked" ->
                    /\ eng' = [eng EXCEPT ![l].life = "serving"]
                    /\ Report(l, [k |-> "serving", g |-> e.gen])
                    /\ UNCHANGED <<stream, graph, released, switching, pages>>
               [] m.k = "drain" /\ e.life = "serving" ->
                    /\ eng' = [eng EXCEPT ![l].life = "draining", ![l].shrink = m.shrink]
                    /\ UNCHANGED <<reports, stream, graph, released, switching, pages>>
               [] m.k = "grow" ->
                    \* The world's scheduler node grows its regions on every host its ranks are on
                    \* into the memory no epoch's storage holds.
                    /\ LET hs == {Info[x].host : x \in RanksOf(Info[l].head)} \cap DOMAIN pages
                       IN pages' = [h \in DOMAIN pages |->
                                      IF h \in hs
                                      THEN [k \in DOMAIN pages[h] |->
                                              IF pages[h][k].owners = {}
                                              THEN [pages[h][k] EXCEPT !.owners = {Info[l].epoch}]
                                              ELSE pages[h][k]]
                                      ELSE pages[h]]
                    /\ UNCHANGED <<eng, reports, stream, graph, released, switching>>
               [] OTHER -> UNCHANGED <<eng, reports, stream, graph, released, switching, pages>>
    /\ UNCHANGED <<daemonVars, hellos, exits, faults, pos, installed, ran, misrun, rolledAt, rolledGens,
                   req, route, served, role, misread, late, rolled>>

EngineFrame == UNCHANGED <<daemonVars, cmds, hellos, exits, pos, installed, ran, misrun, rolledAt,
                           rolledGens, req, route, served, role, misread, late, rolled>>

\* A preparation ends: every rank of the process began the generation beside the serving one.
PrepareEnds(l) ==
    /\ eng[l].gst = "preparing" /\ Alive(l)
    /\ \/ /\ eng' = [eng EXCEPT ![l].gst = "prepared"]
          /\ Report(l, [k |-> "prepared", g |-> eng[l].next])
          /\ UNCHANGED faults
       \/ /\ faults > 0 /\ faults' = faults - 1
          /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
          /\ Report(l, [k |-> "prepare_failed"])
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, batchVars, blockVars>>

\* A rank's capture thread captures one bucket of the prepared generation.
Install(l, b) ==
    /\ Alive(l) /\ eng[l].next > 0 /\ eng[l].gst \in {"prepared", "switching", "trial"}
    /\ <<b, eng[l].next>> \notin installed[l]
    /\ installed' = [installed EXCEPT ![l] = @ \cup {<<b, eng[l].next>>}]
    /\ UNCHANGED <<daemonVars, engineVars, stream, pos, graph, released, switching, ran, misrun,
                   rolledAt, rolledGens, blockVars>>

\* The scheduler node switches bucket `b` once every rank of its world installed it.
SwitchBucket(w, b) ==
    LET g == eng[w].next
    IN /\ eng[w].gst = "switching" /\ b \notin switching[w] /\ Alive(w)
       /\ IF "UninstalledSwitch" \in Hazards THEN <<b, g>> \in installed[w]
          ELSE \A r \in RanksOf(w) : <<b, g>> \in installed[r]
       /\ switching' = [switching EXCEPT ![w] = @ \cup {b}]
       /\ IF "PerRankSwitch" \in Hazards
          THEN /\ graph' = AllRanks(w, LAMBDA r : [graph[r] EXCEPT ![b] = g])
               /\ UNCHANGED stream
          ELSE /\ Job(w, [k |-> "bucket", b |-> b, g |-> g])
               /\ UNCHANGED graph
       /\ UNCHANGED <<daemonVars, engineVars, pos, installed, released, ran, misrun, rolledAt,
                      rolledGens, blockVars>>

\* Every bucket switched: the workers switch to the generation whole at one boundary.
SwitchWhole(w) ==
    /\ eng[w].gst = "switching" /\ switching[w] = Buckets /\ ~eng[w].whole /\ Alive(w)
    /\ eng' = [eng EXCEPT ![w].whole = TRUE]
    /\ Job(w, [k |-> "whole", g |-> eng[w].next])
    /\ UNCHANGED <<daemonVars, cmds, hellos, reports, exits, faults, pos, graph, installed, released,
                   switching, ran, misrun, rolledAt, rolledGens, blockVars>>

\* Every rank took the whole switch: the trial begins and `Switched` is reported.
WholeIndex(w) == CHOOSE i \in DOMAIN stream[w] :
                    stream[w][i].k = "whole" /\ \A j \in DOMAIN stream[w] : j > i => stream[w][j].k # "whole"
SwitchEnds(w) ==
    /\ eng[w].gst = "switching" /\ eng[w].whole /\ Alive(w)
    /\ \A r \in RanksOf(w) : Alive(r) => pos[r] > WholeIndex(w)
    /\ eng' = [eng EXCEPT ![w].gst = "trial"]
    /\ Report(w, [k |-> "switched", g |-> eng[w].next])
    /\ IF "ReleaseAtSwitch" \in Hazards THEN Job(w, [k |-> "release", g |-> eng[w].gen]) ELSE UNCHANGED stream
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, pos, graph, installed, released, switching,
                   ran, misrun, rolledAt, rolledGens, blockVars>>

\* A capture fails while the switch runs, or the generation faults on trial: the scheduler
\* node goes back to the kept generation by itself, by a job of its stream.
GoesBack(w) ==
    /\ eng[w].gst \in {"switching", "trial"} /\ Alive(w) /\ faults > 0
    /\ faults' = faults - 1
    /\ eng' = [eng EXCEPT ![w].gst = "steady", ![w].next = 0]
    /\ Job(w, [k |-> "rollback", g |-> eng[w].next, kept |-> eng[w].gen])
    /\ Report(w, [k |-> "rolled_back"])
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, pos, graph, installed, released, switching,
                   ran, misrun, rolledAt, rolledGens, blockVars>>

Fault(l) ==
    /\ Alive(l) /\ faults > 0
    /\ faults' = faults - 1
    /\ Report(l, [k |-> "fault"])
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, eng, batchVars, blockVars>>

\* A process is lost; its node reports the exit.
Lose(l) ==
    /\ Alive(l) /\ faults > 0
    /\ faults' = faults - 1
    /\ LET env == EndRequests([eng |-> [eng EXCEPT ![l].life = "exited"], req |-> req, pages |-> pages], l)
       IN /\ eng' = env.eng /\ req' = env.req /\ pages' = env.pages
    /\ exits' = Append(exits, [k |-> "exit", host |-> Info[l].host, launch |-> l])
    /\ UNCHANGED <<daemonVars, cmds, hellos, reports, batchVars, route, served, role, misread, late, rolled>>

(***************************************************************************)
(* A target's start: it greets with its build and parks. A scheduler node *)
(* states whether the regions its start opened map segments another       *)
(* epoch created: those of a serving engine of its layout on its host.    *)
(***************************************************************************)
Greet(l) ==
    /\ eng[l].life = "starting" /\ ~eng[l].helloed
    /\ \E b \in Builds : hellos' = Append(hellos, [k |-> "hello", host |-> Info[l].host, launch |-> l, build |-> b])
    /\ eng' = [eng EXCEPT ![l].helloed = TRUE]
    /\ UNCHANGED <<daemonVars, cmds, reports, exits, faults, batchVars, blockVars>>

Sharing(l) ==
    {x \in Launches : Info[x].kind \in {"node", "bystander"} /\ Info[x].host = Info[l].host
                      /\ Info[x].layout = Info[l].layout /\ Info[x].epoch # Info[l].epoch}
Park(l) ==
    /\ eng[l].life = "starting" /\ eng[l].helloed
    /\ eng' = [eng EXCEPT ![l].life = "parked"]
    /\ LET shared == {Info[x].epoch : x \in Sharing(l)}
           h == Info[l].host
       IN /\ Report(l, [k |-> "parked", g |-> 1,
                        shares |-> IF ~IsHead(l) THEN "none" ELSE IF shared # {} THEN "yes" ELSE "no"])
          /\ pages' = IF IsHead(l) /\ shared # {} /\ h \in DOMAIN pages
                      THEN [pages EXCEPT ![h] = [k \in DOMAIN @ |->
                              IF @[k].owners \cap shared # {} THEN [@[k] EXCEPT !.owners = @ \cup {Info[l].epoch}]
                              ELSE @[k]]]
                      ELSE pages
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, batchVars, req, route, served, role, misread, late, rolled>>

(***************************************************************************)
(* A drain: requests end or migrate; with `shrink` the engine gives back  *)
(* the memory its ended requests freed, one release at a time.            *)
(***************************************************************************)
Holds(l) == \E q \in Requests : req[q].st = "running" /\ req[q].engine = l
Owned(l) == LET h == Info[l].host
            IN IF h \in DOMAIN pages THEN {k \in DOMAIN pages[h] : Info[l].epoch \in pages[h][k].owners} ELSE {}

GiveBack(l) ==
    LET h == Info[l].host
    IN /\ eng[l].life = "draining" /\ eng[l].shrink
       /\ \E k \in Owned(l) :
             /\ pages[h][k].holder = 0 \/ "ShrinkHeld" \in Hazards
             /\ pages' = [pages EXCEPT ![h][k] = GiveUp(@, {Info[l].epoch})]
       /\ Report(l, [k |-> "shrunk", host |-> h])
       /\ UNCHANGED <<daemonVars, cmds, hellos, exits, eng, faults, batchVars, req, route, served, role,
                      misread, late, rolled>>

Drained(l) ==
    /\ eng[l].life = "draining" /\ ~Holds(l)
    /\ eng[l].shrink => \A k \in Owned(l) : pages[Info[l].host][k].holder # 0
    /\ eng' = [eng EXCEPT ![l].life = "parked"]
    /\ Report(l, [k |-> "drained", epoch |-> Info[l].epoch])
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, batchVars, blockVars>>

(***************************************************************************)
(* Worlds and ranks: the scheduler node forms batches; every rank takes   *)
(* its world's stream in order.                                           *)
(***************************************************************************)
Batches(w) == Cardinality({i \in DOMAIN stream[w] : stream[w][i].k = "batch"})
Batch(w, b) ==
    /\ eng[w].life = "serving" /\ Batches(w) < MaxBatches
    /\ Job(w, [k |-> "batch", b |-> b])
    /\ UNCHANGED <<daemonVars, engineVars, pos, graph, installed, released, switching, ran, misrun,
                   rolledAt, rolledGens, blockVars>>

Run(r) ==
    LET w == Info[r].head
        i == pos[r]
        j == stream[w][i]
    IN /\ Alive(r) /\ i <= Len(stream[w])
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

(***************************************************************************)
(* Requests and blocks.                                                   *)
(***************************************************************************)
\* The targets of an update whose rollback ended: nothing of theirs computes from then on.
RolledTargets == rolled

\* The pages of `e`'s storage on `h` no request holds: a cached one is evicted when taken.
Free(h, e) == {k \in DOMAIN pages[h] : e \in pages[h][k].owners /\ pages[h][k].holder = 0}
Cached(h, key) == {k \in DOMAIN pages[h] : pages[h][k].key = key /\ pages[h][k].holder = 0}

\* A request arrives at the replica's routed epoch: its prompt reuses a page cached under its
\* key or is computed into a page of the epoch's storage. A request a drain migrated arrives
\* again as a new request; with `in_flight = keep` it reads its committed page as it is and
\* writes what follows into a page of its own.
Arrive(q, r) ==
    LET e == route[r]
        keep == req[q].st = "migrating" /\ ~d.u.recompute
    IN /\ req[q].st \in {"idle", "migrating"}
       /\ \E l \in EnginesOf(r, e) :
             LET h == Info[l].host
                 was == req[q].epoch
             IN /\ eng[l].life = "serving" /\ h \in DOMAIN pages
                /\ late' = (late \/ l \in RolledTargets)
                /\ IF keep
                   THEN \E k \in Free(h, e) :
                          \* The committed page is read where its key still names one.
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
    /\ UNCHANGED <<daemonVars, engineVars, batchVars, route, served, role, rolled>>

Expected(q) == IF req[q].keep THEN Mixed ELSE Content(req[q].epoch)

\* A decode step reads the request's page.
Decode(q) ==
    LET x == req[q]
    IN /\ x.st = "running" /\ eng[x.engine].life \in {"serving", "draining"}
       /\ misread' = (misread \/ pages[x.host][x.page].content # Expected(q)
                             \/ pages[x.host][x.page].holder # q)
       /\ late' = (late \/ x.engine \in RolledTargets)
       /\ UNCHANGED <<daemonVars, engineVars, batchVars, pages, req, route, served, role, rolled>>

\* A request ends: its page is cached under the key of what it holds, except what a request
\* that kept another epoch's state wrote, which reaches no shared tier.
Finish(q) ==
    LET x == req[q]
    IN /\ x.st = "running" /\ eng[x.engine].life \in {"serving", "draining"}
       /\ req' = [req EXCEPT ![q].st = "done"]
       /\ pages' = [pages EXCEPT ![x.host][x.page].holder = 0,
                                 ![x.host][x.page].key = IF x.keep /\ "KeepPublishes" \notin Hazards
                                                         THEN None ELSE Content(x.epoch)]
       /\ UNCHANGED <<daemonVars, engineVars, batchVars, route, served, role, misread, late, rolled>>

\* The drain's deadline ends a request as migratable, its page committed under its key; the
\* daemon resubmits it to the epoch that serves.
Migrate(q) ==
    LET x == req[q]
    IN /\ x.st = "running" /\ eng[x.engine].life = "draining" /\ ~d.u.complete
       /\ req' = [req EXCEPT ![q].st = "migrating"]
       /\ pages' = [pages EXCEPT ![x.host][x.page].holder = 0,
                                 ![x.host][x.page].key = IF x.keep THEN None ELSE Content(x.epoch)]
       /\ UNCHANGED <<daemonVars, engineVars, batchVars, route, served, role, misread, late, rolled>>

(***************************************************************************)
(* Replicas: each follows the routed epoch on its own; a role switch      *)
(* changes what a replica takes from its next step on.                    *)
(***************************************************************************)
Follow(r) ==
    /\ served # 0 /\ route[r] # served /\ EnginesOf(r, served) # {}
    /\ route' = [route EXCEPT ![r] = served]
    /\ req' = IF "Rebind" \in Hazards
              THEN [q \in Requests |-> IF req[q].st = "running" /\ req[q].replica = r
                                       THEN [req[q] EXCEPT !.epoch = served] ELSE req[q]]
              ELSE req
    /\ UNCHANGED <<daemonVars, engineVars, batchVars, pages, served, role, misread, late, rolled>>

RoleSwitch(r, x) ==
    /\ x # role[r]
    /\ role' = [role EXCEPT ![r] = x]
    /\ pages' = IF "RoleFlush" \in Hazards
                THEN [h \in DOMAIN pages |-> [k \in DOMAIN pages[h] |->
                        IF \E q \in Requests : req[q].st = "running" /\ req[q].replica = r /\ req[q].host = h
                                               /\ req[q].page = k
                        THEN [pages[h][k] EXCEPT !.holder = 0] ELSE pages[h][k]]]
                ELSE pages
    /\ UNCHANGED <<daemonVars, engineVars, batchVars, req, route, served, misread, late, rolled>>

(***************************************************************************)
(* The specification.                                                     *)
(***************************************************************************)
Next ==
    \/ Apply
    \/ \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    \/ Wake
    \/ RelaunchPrevious
    \/ \E l \in Launches :
          Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
          \/ GiveBack(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    \/ \E w \in Worlds : SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w) \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    \/ \E q \in Requests : Decode(q) \/ Finish(q) \/ Migrate(q) \/ \E r \in Replicas : Arrive(q, r)
    \/ \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)

Spec == Init /\ [][Next]_vars
=============================================================================
