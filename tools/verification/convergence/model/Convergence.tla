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
(*   of the same stream (backends/engine/src/process/updates/mod.rs).       *)
(* - Effects: every effect the updater asks for queues at the node that    *)
(*   carries it out (copies, spawns, stops, claims, publications,          *)
(*   retentions of weights, and the relaunches and restarts that start an  *)
(*   engine there, by host, in the order asked) or at the leader          *)
(*   (programs, and the revocation of a target whose stop ended           *)
(*   without proof, once no replica routes to its epoch: its requests end  *)
(*   and it serves nothing more); each performs the one at the head of its *)
(*   queue, and its end queues to the daemon, which takes it as an input   *)
(*   of its own. A node spawns (or refuses, or loses the                   *)
(*   reply), stops (reaping the process, which proves its end, or not in   *)
(*   time) and claims an epoch's storage per host on its Storage Server    *)
(*   (which retires epochs and ends retentions), or refuses as `Refusals`  *)
(*   allows; a retention of weights releases the rest of the epoch's       *)
(*   storage on its host. A command may fail to reach its engine           *)
(*   (`Undeliverable`), which the daemon learns as an end of its own.      *)
(*   A stop whose node the leader lost under a lease (`Leases`) ends once  *)
(*   the lease expired: the member daemon ended the launch's processes     *)
(*   when it went a third of the lease unrenewed, and the leader takes the *)
(*   launch as ended only once the whole lease passed since it last heard  *)
(*   the member, so the end it states is proven by time; before the expiry *)
(*   nothing of the node counts as ended. The lease's timing (bounded      *)
(*   clock-rate drift, the processes ending within two thirds of the lease *)
(*   after the member's trigger) orders the member's fence before the      *)
(*   leader's expiry, also across a leader's exec, which renews nothing    *)
(*   until its next image serves: the leader states the exec to its        *)
(*   members first with the exec's deadline, a member then fences a third  *)
(*   of the lease and the deadline past its last renewed heartbeat, and    *)
(*   the leader expires it no earlier than the whole lease and the         *)
(*   deadline past the statement. Untimed, the timing is the guard that    *)
(*   the lease's end is taken with the processes ended (`Fenced`). Hazard  *)
(*   `ExpireEarly`: the leader takes the launch as ended while it runs.    *)
(* - Blocks: a host's device pages, owned by the storage of the epochs     *)
(*   that claim them, written by requests, cached under the key of their   *)
(*   content (the seed of the epoch that computed it and the prefix).      *)
(*   Requests are routed to the epoch their replica serves and keep it     *)
(*   (E3); a drain ends a request or migrates it to the target, which with *)
(*   `in_flight = keep` reads its committed page as it is. A drain that    *)
(*   lends (`lend`: the update keeps the requests' state) holds each       *)
(*   running request's page for its continuation to import, which         *)
(*   returns it; the lend's lease may end                                  *)
(*   first, and the continuation then reads what was committed. Hazard     *)
(*   `LendReleased`: the lent page is not held.                            *)
(* - Weights: a host's retained weight records are pages keyed as weights, *)
(*   whose owners are their retainers, each an epoch and the scope that    *)
(*   retains it (the Storage Server's (scope, epoch) retainers). A record  *)
(*   goes once none is left; a claim ends the retainers of the epochs it   *)
(*   retires and those of its epoch whose scope it does not name, and a    *)
(*   retention of an epoch's weights leaves its records. A target's        *)
(*   weight plan (`Sources`, `backends/engine/src/memory/derive`) reads    *)
(*   records: it copies from some, retaining those of its own host before  *)
(*   its copies (a get) and ending that retention once they ended, and it  *)
(*   maps others in place (borrows), retaining each by the get of its load *)
(*   for its life. Hazards `BorrowUnretained`: a borrow is mapped without  *)
(*   a get; `KeepCopied`: the plan keeps retaining what it only copied.    *)
(* - Replicas: each follows the epoch the daemon routes to, one at a time  *)
(*   (E4), and takes a role, which only selects what it takes (E1).        *)
(* - The operator and the leader: apply the plan's updates one after       *)
(*   another, commit, roll back and cross the trial's thresholds; stop an  *)
(*   engine that serves no more and retain closed epochs' weights; with   *)
(*   nothing in flight, state the serving layout on which the epochs no   *)
(*   update retired are retired.                                           *)
(*                                                                         *)
(* Each hazard switches one guard off by name (`Hazards`); `model.toml`   *)
(* maps each hazard to the configuration and property it violates.         *)
(***************************************************************************)
EXTENDS Updater

CONSTANTS
    Plan,           \* the updates the operator applies, in order: inputs of kind "apply"
    Info,           \* each launch: [host, head, epoch, replica, layout, kind]
    Relaunch,       \* each previous-epoch launch its owner can start again: the new launch
    Recs0,          \* the epoch records when the model starts
    Route0,         \* the epoch each replica serves when the model starts
    Pages0,         \* each host's pages: [owners, holder, content, key]
    Refusals,       \* the effects a node or the leader may refuse or fail
    Losses,         \* the effects whose end may be unknown: [k |-> "spawn" or "stop", launch]
    Leases,         \* the stops whose node the leader may lose under a lease: [k |-> "stop", launch]
    Undeliverable,  \* the launches a command may not reach, each such loss a fault
    Restarts,       \* each replica a recovery may start again: the launch its engine starts at
    Retention,      \* the retention of closed epochs' weights the leader may ask for
    Steers,         \* the step options the operator or a controller may set during an update
    MaxReplies,     \* the most ends of effects queued to the daemon at once
    Builds,         \* the builds a target may greet with
    Buckets,        \* the graph buckets of a world
    Requests,       \* the requests of the model
    Sources,        \* the targets' weight plans: [launch, host, page, borrow], each record a launch
                    \* reads, mapped in place (borrowed) or copied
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
\* What carries out effects: each node by its host, and the leader.
Leader == 0
Executors == {Info[l].host : l \in Launches} \cup {Leader}

VARIABLES
    d,          \* the daemon's state (`Updater.tla`)
    next,       \* the plan's next update
    decided,    \* the numbers of the updates whose commit was decided, kept for good
    cmds,       \* each launch's commands, in the order sent
    hellos,     \* events not yet taken by the daemon: hellos, reports and exits, each in order
    reports,
    exits,
    eng,        \* each launch: [life, gst, gen, next, numbered, whole, shrink, lend, helloed, update];
                \* `numbered` the highest generation number it prepared or executes
    faults,     \* faults, losses and failed captures still possible
    asks,       \* each executor's effects to carry out, in the order asked
    replies,    \* the ends of effects not yet taken by the daemon, in the order they ended
    retained,   \* the ends of retentions of closed epochs' weights: whether the hosts kept them
    issued,     \* what the leader asked of the updater outside the plan
    stream,     \* each world's jobs and batches, in the order every rank takes them
    pos,        \* each rank's next item of its world's stream
    graph,      \* each rank's graph generation per bucket
    installed,  \* each rank's captured graphs: <<bucket, generation>>
    released,   \* each rank's released generations
    switching,  \* each world's buckets switched by the switch under way
    ran,        \* every batch run: <<world, index, rank, generation>>
    misrun,     \* a rank ran a batch on a graph it did not hold
    rolledAt,   \* each world's stream length when the daemon's rollback ended, 0 before
    rolledGens, \* each world's generations the daemon rolled back
    pages,      \* each host's pages
    req,        \* each request
    route,      \* the epoch each replica routes its new requests to
    served,     \* the epoch the daemon last routed requests to
    role,       \* each replica's role
    misread,    \* a request read content other than its key names
    late,       \* a request computed on a rolled-back target after the rollback ended
    rolled      \* the targets of the epoch updates whose rollback ended

daemonVars == <<d, next, decided>>
engineVars == <<cmds, hellos, reports, exits, eng, faults>>
effectVars == <<asks, replies, retained, issued>>
batchVars == <<stream, pos, graph, installed, released, switching, ran, misrun, rolledAt, rolledGens>>
blockVars == <<pages, req, route, served, role, misread, late, rolled>>
vars == <<daemonVars, engineVars, effectVars, batchVars, blockVars>>

None == <<"none", "none">>
P == "p"
Content(e) == <<Seed[e], P>>
Mixed == <<"mixed", P>>
Living == {"starting", "parked", "serving", "draining"}
\* The key of a retained weight record: no request's content is ever keyed so. A record's owners
\* are retainers [epoch, scope]: the pages of an epoch's contexts (`Free`, `Owned`, the segments a
\* target maps) are the others.
WeightKey == <<"weights", "w">>
IsWeights(page) == page.key = WeightKey
Alive(l) == eng[l].life \in Living

(***************************************************************************)
(* Initial state: every world serves generation 1 of its epoch, a standby *)
(* is parked; targets, relaunches and restarts are not started.           *)
(***************************************************************************)
Init ==
    /\ d = InitDaemon(Recs0)
    /\ next = 1
    /\ decided = {}
    /\ cmds = [l \in Launches |-> << >>]
    /\ hellos = << >> /\ reports = << >> /\ exits = << >>
    /\ eng = [l \in Launches |->
                [life |-> CASE Info[l].kind \in {"node", "bystander"} -> "serving"
                            [] Info[l].kind = "standby" -> "parked"
                            [] OTHER -> "absent",
                 gst |-> "steady", gen |-> 1, next |-> 0, numbered |-> 1, whole |-> FALSE,
                 shrink |-> FALSE, lend |-> FALSE, helloed |-> FALSE, update |-> 0]]
    /\ faults = Faults
    /\ asks = [x \in Executors |-> << >>]
    /\ replies = << >>
    /\ retained = {}
    /\ issued = {}
    /\ stream = [w \in Worlds |-> << >>]
    /\ pos = [l \in Launches |-> 1]
    /\ graph = [l \in Launches |-> [b \in Buckets |-> 1]]
    /\ installed = [l \in Launches |-> {<<b, 1>> : b \in Buckets}]
    /\ released = [l \in Launches |-> {}]
    /\ switching = [w \in Worlds |-> {}]
    /\ ran = {}
    /\ misrun = FALSE
    /\ rolledAt = [w \in Worlds |-> 0]
    /\ rolledGens = [w \in Worlds |-> {}]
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
(* What the daemon's outputs do, in the order sent: a command queues at   *)
(* its engine, an effect at its executor, the routed epoch changes, and a *)
(* retention's end is the leader's.                                       *)
(***************************************************************************)
CommandKinds == {"prepare", "switch", "commit", "rollback", "promote", "drain", "grow"}
EffectKinds == {"copy", "spawn", "stop", "claim", "publish", "keep", "relaunch", "program", "restart",
                "revoke", "hold_sanitizer"}

\* The leader's service routes every request that names a host to that host's node, which acts on
\* them one at a time in the order they arrive (`supervision/service.rs`: the updater's requests
\* first in each round, then the engine control's): so an engine a relaunch or a recovery starts
\* is spawned on its host only after every effect asked of that host before it. A relaunch starts
\* the world again in the place of the engine it names, on that engine's host. A relaunch is
\* asked only after the rollback that follows the trial's retention of the same epoch's weights,
\* whose release on the host therefore precedes the relaunched engine's storage.
Executor(m) ==
    CASE m.k \in {"copy", "claim", "publish", "keep"} -> m.host
      [] m.k \in {"spawn", "stop"} -> Info[m.launch].host
      [] m.k = "relaunch" -> Info[m.launch].host
      [] m.k = "restart" -> Info[Restarts[m.replica]].host
      [] OTHER -> Leader

DeliverOne(env, m) ==
    CASE m.k \in CommandKinds -> [env EXCEPT !.cmds[m.to] = Append(@, m)]
      [] m.k \in EffectKinds -> [env EXCEPT !.asks[Executor(m)] = Append(@, m)]
      \* Every replica that serves the routed epoch takes new requests there; with a part share
      \* the previous epoch's engines serve on beside it until they drain.
      [] m.k = "route" -> [env EXCEPT !.served = m.epoch]
      [] m.k = "retained" -> [env EXCEPT !.retained = @ \cup {m.kept}]
      [] OTHER -> env

Deliver(env, out) == Fold(out, env, DeliverOne)

\* The daemon acts on `input` with the exits `xs` still queued after it took its own.
DaemonActsOn(input, xs) ==
    LET a == Act(d, input)
        env == Deliver([cmds |-> cmds, asks |-> asks, served |-> served, retained |-> retained], a.out)
        \* The update's rollback ended with this input.
        ended == d.active /\ ~a.d.active /\ a.d.ended # << >>
                  /\ a.d.ended[Len(a.d.ended)] = <<d.u.n, "rolled_back">>
        \* The update is committed after this input, or this input ended it committed: the update
        \* active before it, or the one an apply started; what was decided is kept here, apart
        \* from the daemon's ends.
        last == a.d.ended[Len(a.d.ended)]
        commits == (IF a.d.active /\ a.d.u.phase = "committed" THEN {a.d.u.n} ELSE {})
                   \cup (IF (d.active \/ input.k = "apply") /\ ~a.d.active /\ a.d.ended # << >>
                            /\ last[2] = "committed"
                         THEN {last[1]} ELSE {})
    IN /\ Allowed(d, input)
       /\ d' = a.d
       /\ decided' = decided \cup commits
       /\ cmds' = env.cmds /\ asks' = env.asks /\ served' = env.served /\ retained' = env.retained
       /\ exits' = xs
       /\ rolledAt' = IF ended THEN [w \in Worlds |-> Len(stream[w])] ELSE rolledAt
       \* A world's batches run the generations its scheduler node prepared, each numbered as the
       \* daemon numbered its update's: a world's rolled-back generations are those its scheduler
       \* node prepared for the update.
       /\ rolledGens' = IF ended /\ d.u.form = "generation" /\ ~d.u.program.on
                        THEN [w \in Worlds |-> rolledGens[w] \cup
                                {d.u.nodes[i].gen : i \in {j \in DOMAIN d.u.nodes : d.u.nodes[j].launch = w}}]
                        ELSE rolledGens
       \* A target that keeps serving a replica the rollback could not return is not rolled back.
       \* The update kept it before the input that ends the rollback: a rollback that keeps a
       \* target ends only through its claims, which keep the target's scopes on every host and
       \* end once the Storage Server answered them, in a later input.
       /\ rolled' = IF ended /\ d.u.form = "epoch"
                    THEN rolled \cup ({d.u.targets[j].launch : j \in DOMAIN d.u.targets} \ d.u.tstaying)
                    ELSE rolled

DaemonActs(input, xs) == DaemonActsOn(input, xs)

OutsideDaemon == UNCHANGED <<eng, faults, stream, pos, graph, installed, released, switching, ran, misrun,
                             pages, req, route, role, misread, late>>

(***************************************************************************)
(* The operator, the leader and the daemon's wakes.                       *)
(***************************************************************************)
Apply ==
    /\ next <= Len(Plan) /\ ~d.active
    /\ DaemonActs(Plan[next], exits)
    /\ next' = next + 1
    /\ UNCHANGED <<hellos, reports, replies, issued>> /\ OutsideDaemon

Decide(kind) ==
    /\ d.active
    /\ kind = "threshold" => d.trial
    /\ kind = "begin_trial" => d.u.phase = "trial" /\ ~d.trial
    /\ DaemonActs([k |-> kind], exits)
    /\ UNCHANGED <<next, hellos, reports, replies, issued>> /\ OutsideDaemon

\* The step options of the update in flight change, each set at most once.
Steer(s) ==
    /\ d.active /\ s \notin issued
    /\ DaemonActs(s, exits)
    /\ issued' = issued \cup {s}
    /\ UNCHANGED <<next, hellos, reports, replies>> /\ OutsideDaemon

\* The daemon wakes and takes events: hellos first, then reports, then exits, each in order.
Wake ==
    \E a \in 0..Len(hellos), b \in 0..Len(reports), c \in 0..Len(exits) :
        /\ a + b + c \in 1..MaxEvents
        /\ DaemonActs([k |-> "advance",
                       events |-> SubSeq(hellos, 1, a) \o SubSeq(reports, 1, b) \o SubSeq(exits, 1, c)],
                      SubSeq(exits, c + 1, Len(exits)))
        /\ hellos' = SubSeq(hellos, a + 1, Len(hellos))
        /\ reports' = SubSeq(reports, b + 1, Len(reports))
        /\ UNCHANGED <<next, replies, issued>> /\ OutsideDaemon

\* The daemon takes the end of an effect, in the order the ends arrived.
TakeEnd ==
    /\ replies # << >>
    /\ DaemonActs(Head(replies), exits)
    /\ replies' = Tail(replies)
    /\ UNCHANGED <<next, hellos, reports, issued>> /\ OutsideDaemon

\* The leader retains the weights of the epochs no replica serves before it recovers closed
\* replicas (`Input::Retain`): the engines its process table states stopped or failed are
\* reaped already, which may be fewer than have ended.
RetainWeights ==
    /\ Retention.engines # << >> /\ [k |-> "retain", launch |-> 0] \notin issued /\ ~d.active
    /\ \E reaped \in SUBSET {l \in ToSet(Retention.engines) : eng[l].life \in {"stopped", "exited"}} :
          DaemonActs([k |-> "retain", engines |-> Retention.engines, reaped |-> reaped,
                      epochs |-> Retention.epochs, hosts |-> Retention.hosts], exits)
    /\ issued' = issued \cup {[k |-> "retain", launch |-> 0]}
    /\ UNCHANGED <<next, hellos, reports, replies>> /\ OutsideDaemon

\* The engines that serve, each executing the epoch its replica serves, as an update's start states
\* them (`serving_nodes_of`): every live engine of the epoch its replica routes to, with the scopes
\* the plan states for its launch (as a serving engine, a bystander or a target), or for the launch
\* it was started again in the place of.
PlanScopesIn(engines, l) == UNION {engines[j].scopes : j \in {x \in DOMAIN engines : engines[x].launch = l}}
PlanScopes(l) ==
    UNION {PlanScopesIn(Plan[i].nodes, l) \cup PlanScopesIn(Plan[i].bystanders, l) \cup PlanScopesIn(Plan[i].launches, l)
           : i \in DOMAIN Plan}
NodeScopes(l) ==
    IF \E p \in DOMAIN Relaunch : Relaunch[p] = l
    THEN PlanScopes(CHOOSE p \in DOMAIN Relaunch : Relaunch[p] = l)
    ELSE PlanScopes(l)
ServingNodes ==
    LET serving == {l \in Launches : Alive(l) /\ eng[l].life = "serving" /\ route[Info[l].replica] = Info[l].epoch}
    IN [i \in 1..Cardinality(serving) |->
          LET l == Sorted(serving)[i]
          IN [launch |-> l, host |-> Info[l].host, head |-> Info[l].head, layout |-> Info[l].layout,
              epoch |-> Info[l].epoch, scopes |-> NodeScopes(l), gen |-> 0, shares |-> "none"]]

\* The leader retires the epochs awaiting retirement once nothing is in flight (`Input::Retire`):
\* it states the engines that serve and every host to claim on, theirs and those the epochs to
\* retire ran on (`Updater::retire`). It acts only once a serving engine exists (`nodes # << >>`,
\* matching `spawn_retirer` retrying until `updater.retire` takes a non-empty layout), and as
\* `spawn_retirer` acts once per `Output::Retirable` notice rather than looping on a refused claim,
\* each set `d.retire` is issued at most once outside an update's own claims.
RetireKept ==
    /\ ~d.active /\ d.asked = {} /\ d.cont.k = "none" /\ ~d.retention.on /\ ~d.retirement.on
    /\ d.retire # {}
    /\ [k |-> "retire", epochs |-> d.retire] \notin issued
    /\ LET nodes == ServingNodes
           hosts == {nodes[i].host : i \in DOMAIN nodes} \cup {Info[l].host : l \in {x \in Launches : Info[x].epoch \in d.retire}}
       IN /\ nodes # << >>
          /\ DaemonActs([k |-> "retire", nodes |-> nodes, hosts |-> Sorted(hosts)], exits)
    /\ issued' = issued \cup {[k |-> "retire", epochs |-> d.retire]}
    /\ UNCHANGED <<next, hellos, reports, replies>> /\ OutsideDaemon

(***************************************************************************)
(* Effects carried out: each executor performs the effect at the head of  *)
(* its queue, and its end queues to the daemon.                           *)
(***************************************************************************)
\* The requests a stopped or lost process held end, those it lent among them; their pages stay
\* their epoch's.
EndRequests(env, l) ==
    LET qs == {q \in Requests : env.req[q].st \in {"running", "lent"} /\ env.req[q].engine = l}
        pg == env.pages
    IN [env EXCEPT
          !.req = [q \in Requests |-> IF q \in qs THEN [env.req[q] EXCEPT !.st = "done"] ELSE env.req[q]],
          !.pages = [h \in DOMAIN pg |-> [k \in DOMAIN pg[h] |->
                       IF \E q \in qs : env.req[q].host = h /\ env.req[q].page = k
                       THEN [pg[h][k] EXCEPT !.holder = 0] ELSE pg[h][k]]]]

\* A page whose owners become `owners`: free once none is left.
Owning(page, owners) ==
    IF owners = {} THEN [page EXCEPT !.owners = {}, !.holder = 0, !.key = None]
    ELSE [page EXCEPT !.owners = owners]

\* A page some epochs' storage gives up: free once no epoch's storage holds it. A weight record
\* loses every retainer of those epochs.
GiveUp(page, epochs) ==
    Owning(page, IF IsWeights(page) THEN {o \in page.owners : o[1] \notin epochs} ELSE page.owners \ epochs)

\* `epochs`' storage on `host` ends.
GiveUpOn(env, host, epochs) ==
    IF host \notin DOMAIN env.pages THEN env
    ELSE [env EXCEPT !.pages[host] = [k \in DOMAIN env.pages[host] |-> GiveUp(env.pages[host][k], epochs)]]

\* A claim of `epoch` on `host`: the retired epochs' storage there ends, and so does the
\* epoch's own when the claim keeps none of its scopes there. A weight record's retainers of the
\* retired epochs end, and so do the epoch's retainers of a scope the claim does not name
\* (`core/src/device_storage`: a claim drops the retainers of its retired epochs and those of its
\* epoch's scopes it does not name).
ClaimOf(page, m) ==
    IF IsWeights(page)
    THEN Owning(page, {o \in page.owners : o[1] \notin m.retire /\ (o[1] = m.epoch => o[2] \in m.scopes)})
    ELSE GiveUp(page, m.retire \cup (IF m.scopes = {} THEN {m.epoch} ELSE {}))

ClaimEffect(env, m) ==
    IF m.host \notin DOMAIN env.pages THEN env
    ELSE [env EXCEPT !.pages[m.host] = [k \in DOMAIN env.pages[m.host] |-> ClaimOf(env.pages[m.host][k], m)]]

\* A retention of an epoch's weights on a host releases the rest of its storage there: its weight
\* records stay retained by it.
KeepEffect(env, m) ==
    IF m.host \notin DOMAIN env.pages THEN env
    ELSE [env EXCEPT !.pages[m.host] = [k \in DOMAIN env.pages[m.host] |->
                        IF IsWeights(env.pages[m.host][k]) THEN env.pages[m.host][k]
                        ELSE GiveUp(env.pages[m.host][k], {m.epoch})]]

\* A stop proves its end once the node reaped the process, whose exit the node reports.
Stopped(env, l) ==
    EndRequests([env EXCEPT !.eng[l].life = "stopped",
                            !.exits = Append(@, [k |-> "exit", host |-> Info[l].host, launch |-> l])], l)

\* A lease's end proves the end of a launch on a node the leader lost: the member daemon ended its
\* processes before the leader's expiry (it fences itself a third of the lease after its last
\* renewal, and the exec's deadline later through a leader's exec it was stated, which the
\* leader's expiry waits as long for; a member that died took them with it through their
\* lifeline), and no node reports the exit. Hazard `ExpireEarly`: the leader takes the launch as ended while its processes run on.
Fenced(env, l) ==
    IF "ExpireEarly" \in Hazards THEN env
    ELSE EndRequests([env EXCEPT !.eng[l].life = "fenced"], l)

\* An engine started directly at a recovery's epoch, its storage claimed on its host from the
\* memory no epoch's storage holds.
Restarted(env, l) ==
    LET h == Info[l].host
        e == Info[l].epoch
        env1 == [env EXCEPT !.eng[l].life = "serving"]
    IN IF h \notin DOMAIN env.pages THEN env1
       ELSE [env1 EXCEPT !.pages[h] = [k \in DOMAIN env.pages[h] |->
                            IF env.pages[h][k].owners = {} THEN [env.pages[h][k] EXCEPT !.owners = {e}]
                            ELSE env.pages[h][k]]]

\* A revocation of `l`: the leases of its storage are revoked and no replica routes to its epoch, so
\* the requests it holds end and it serves nothing more; a process already ended stays so.
Revoke(env, l) == EndRequests([env EXCEPT !.eng[l].life = IF @ \in Living THEN "revoked" ELSE @], l)

\* Every outcome names a launch, the one an engine started at or 0, and the targets that still
\* serve the replica of an engine that did not start again (`beside`), or none.
Outcome(k) == [k |-> k, launch |-> 0, beside |-> {}]
Started(l) == [k |-> "started", launch |-> l, beside |-> {}]
\* The previous engine `l` a rollback asked to start again did not start: the leader names the
\* target engines of its replica (`Relaunch::failed_beside`), which the daemon keeps serving it only
\* while they are live targets of the update (`ServeOn`).
ReplicaTargets(l) == {t \in Launches : Info[t].kind = "target" /\ Info[t].replica = Info[l].replica}
Unstarted(l) == [k |-> "failed", launch |-> 0, beside |-> ReplicaTargets(l)]
End(o, env) == [o |-> o, env |-> env]
\* The end `o` with nothing changed, when `allowed`.
IfEnd(allowed, o, env) == IF allowed THEN {End(Outcome(o), env)} ELSE {}

\* Every way the effect `m` may end, each with what it leaves of the engines and pages.
EndsOf(m, env) ==
    LET alive == m.k \in {"spawn", "stop", "program"} /\ env.eng[m.launch].life \in Living
    IN CASE m.k = "copy" ->
              IfEnd(TRUE, "done", env) \cup IfEnd([k |-> "copy", host |-> m.host] \in Refusals, "failed", env)
         [] m.k = "spawn" ->
              LET started == [env EXCEPT !.eng[m.launch].life = "starting"]
                  lost == [k |-> "spawn", launch |-> m.launch] \in Losses
              IN {End(Outcome("done"), started)}
                 \cup IfEnd([k |-> "spawn", launch |-> m.launch] \in Refusals, "failed", env)
                 \cup IfEnd(lost, "unknown", env)
                 \cup (IF lost THEN {End(Outcome("unknown"), started)} ELSE {})
         \* A stop of a process its node reaped already, whose exit the daemon took, ends proven: the
         \* leader's process table states the reaping (`Processes::stopped`); the node, which runs it
         \* no more, names it among none it stopped.
         [] m.k = "stop" ->
              IF ~alive
              THEN IF env.eng[m.launch].life \in {"stopped", "exited"}
                      /\ ~\E i \in DOMAIN env.exits : env.exits[i].launch = m.launch
                   THEN {End(Outcome("done"), env)}
                   ELSE IfEnd(TRUE, "unknown", env)
              ELSE {End(Outcome("done"), Stopped(env, m.launch))}
                   \cup IfEnd([k |-> "stop", launch |-> m.launch] \in Losses, "unknown", env)
                   \cup (IF [k |-> "stop", launch |-> m.launch] \in Leases
                         THEN {End(Outcome("done"), Fenced(env, m.launch))} ELSE {})
         [] m.k = "claim" ->
              {End(Outcome("done"), ClaimEffect(env, m))}
              \cup IfEnd([k |-> "claim", host |-> m.host, epoch |-> m.epoch] \in Refusals, "failed", env)
         [] m.k = "publish" ->
              IfEnd(TRUE, "done", env) \cup IfEnd([k |-> "publish", host |-> m.host] \in Refusals, "failed", env)
         [] m.k = "keep" ->
              {End(Outcome("kept"), KeepEffect(env, m))}
              \cup IfEnd([k |-> "keep", host |-> m.host] \in Refusals, "failed", env)
         \* The leader numbers every engine it starts from the deployment's one counter
         \* (`EngineControl::launch_number`), so a relaunch starts its engine at a launch no
         \* engine was started at: one still `absent`, which no engine returns to.
         [] m.k = "relaunch" ->
              IF m.launch \in DOMAIN Relaunch /\ env.eng[Relaunch[m.launch]].life = "absent"
              THEN {End(Started(Relaunch[m.launch]), [env EXCEPT !.eng[Relaunch[m.launch]].life = "serving"])}
                   \cup (IF [k |-> "relaunch", launch |-> m.launch] \in Refusals
                         THEN {End(Unstarted(m.launch), env)} ELSE {})
              ELSE {End(Unstarted(m.launch), env)}
         [] m.k = "program" ->
              IF ~alive THEN IfEnd(TRUE, "failed", env)
              ELSE IfEnd(TRUE, "done", env)
                   \cup IfEnd([k |-> "program", launch |-> m.launch] \in Refusals, "failed", env)
                   \cup IfEnd([k |-> "decline", launch |-> m.launch] \in Refusals, "declined", env)
         [] m.k = "restart" ->
              {End(Started(Restarts[m.replica]), Restarted(env, Restarts[m.replica]))}
              \cup IfEnd([k |-> "restart", replica |-> m.replica] \in Refusals, "failed", env)
         [] m.k = "revoke" ->
              IF \A r \in DOMAIN env.route : env.route[r] # m.epoch
              THEN {End(Outcome("done"), Revoke(env, m.launch))} ELSE {}
         [] m.k = "hold_sanitizer" ->
              IfEnd(TRUE, "done", env)
              \cup IfEnd(m.held /\ [k |-> "hold_sanitizer", launch |-> m.launch] \in Refusals, "failed", env)

\* The effect an end names, as the output it consumed named it.
EffectOf(m) ==
    CASE m.k = "copy" -> [k |-> "copy", host |-> m.host]
      [] m.k = "spawn" -> [k |-> "spawn", launch |-> m.launch]
      [] m.k = "stop" -> [k |-> "stop", launch |-> m.launch]
      [] m.k = "claim" -> [k |-> "claim", host |-> m.host, epoch |-> m.epoch]
      [] m.k = "publish" -> [k |-> "publish", host |-> m.host, epoch |-> m.epoch]
      [] m.k = "keep" -> [k |-> "keep", host |-> m.host, epoch |-> m.epoch]
      [] m.k = "relaunch" -> [k |-> "relaunch", launch |-> m.launch]
      [] m.k = "program" -> [k |-> "program", launch |-> m.launch, restore |-> m.restore]
      [] m.k = "restart" -> [k |-> "restart", replica |-> m.replica]
      [] m.k = "revoke" -> [k |-> "revoke", launch |-> m.launch]
      [] m.k = "hold_sanitizer" -> [k |-> "hold_sanitizer", launch |-> m.launch, held |-> m.held]

Perform(x) ==
    /\ asks[x] # << >> /\ Len(replies) < MaxReplies
    /\ LET m == Head(asks[x])
       IN \E e \in EndsOf(m, [eng |-> eng, pages |-> pages, req |-> req, exits |-> exits, route |-> route]) :
            /\ asks' = [asks EXCEPT ![x] = Tail(@)]
            /\ replies' = Append(replies, [k |-> "done", ticket |-> m.ticket, effect |-> EffectOf(m), outcome |-> e.o])
            /\ eng' = e.env.eng /\ pages' = e.env.pages /\ req' = e.env.req /\ exits' = e.env.exits
    /\ UNCHANGED <<daemonVars, cmds, hellos, reports, faults, retained, issued, batchVars,
                   route, served, role, misread, late, rolled>>

\* The update a command names when it is a generation command (prepare, switch, commit, rollback):
\* its end names that update; 0 for a command of no update's generation (promote, drain, grow).
GenCmdKinds == {"prepare", "switch", "commit", "rollback"}
CmdUpdate(m) == IF m.k \in GenCmdKinds THEN m.n ELSE 0

\* A command at the head of an engine's queue does not reach it: the daemon learns it as an end
\* of its own, which names the update of a generation command (`Effect::Command::update`).
Undeliver(l) ==
    /\ l \in Undeliverable /\ cmds[l] # << >> /\ faults > 0 /\ Len(replies) < MaxReplies
    /\ faults' = faults - 1
    /\ cmds' = [cmds EXCEPT ![l] = Tail(@)]
    /\ replies' = Append(replies, [k |-> "done", ticket |-> 0,
                                   effect |-> [k |-> "command", host |-> Info[l].host, launch |-> l,
                                               n |-> CmdUpdate(Head(cmds[l]))],
                                   outcome |-> Outcome("failed")])
    /\ UNCHANGED <<daemonVars, hellos, reports, exits, eng, asks, retained, issued, batchVars, blockVars>>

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
          /\ IF ~Alive(l) THEN
                UNCHANGED <<eng, reports, stream, graph, released, switching, pages>>
             \* A prepare of a newer update than the one the engine last prepared for finds that
             \* update ended (the daemon numbers its updates in increasing order and runs one at a
             \* time): a generation it left preparing or prepared, whose rollback did not reach
             \* the engine, is discarded as a rollback discards it, and the newer one prepares.
             \* The engine prepares the generation the daemon numbered (`m.g`), and refuses a
             \* number not above every one it numbered (`numbered`), which may name a generation
             \* it ran or rolled back: the refusal ends the preparation (`prepare_failed`).
             ELSE CASE m.k = "prepare" /\ e.life = "serving"
                       /\ (e.gst = "steady" \/ (e.gst \in {"preparing", "prepared"} /\ m.n > e.update)) ->
                    IF m.g \in Nat /\ m.g > e.numbered
                    \* The engine keeps the number of the update it prepares for, which every
                    \* report of the generation's preparation, switch and rollback echoes.
                    THEN /\ eng' = [eng EXCEPT ![l].gst = "preparing", ![l].next = m.g,
                                               ![l].numbered = m.g, ![l].update = m.n]
                         /\ UNCHANGED <<reports, stream, graph, released, switching, pages>>
                    ELSE /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
                         /\ Report(l, [k |-> "prepare_failed", n |-> m.n])
                         /\ UNCHANGED <<stream, graph, released, switching, pages>>
               [] m.k = "switch" /\ e.gst = "prepared" /\ e.next = m.g ->
                    IF IsHead(l)
                    THEN /\ eng' = [eng EXCEPT ![l].gst = "switching", ![l].whole = FALSE]
                         /\ Job(l, [k |-> "policy", g |-> m.g])
                         /\ switching' = [switching EXCEPT ![l] = {}]
                         /\ UNCHANGED <<reports, graph, released, pages>>
                    ELSE /\ eng' = [eng EXCEPT ![l].gst = "trial"]
                         /\ Report(l, [k |-> "switched", g |-> m.g, n |-> m.n])
                         /\ UNCHANGED <<stream, graph, released, switching, pages>>
               \* A prepare of a newer update that finds a generation on trial finds its update
               \* committed (an update ends rolled back only once each node rolled back, exited,
               \* or failed, and a node on trial its rollback did not reach is stopped first): the
               \* trial is committed once every remaining cold bucket has switched (`switching[l]
               \* = Buckets`), releasing the kept generation, and the newer update prepares.
               [] m.k = "prepare" /\ e.life = "serving" /\ e.gst = "trial" /\ m.n > e.update ->
                    /\ (IsHead(l) => switching[l] = Buckets)
                    /\ IF m.g \in Nat /\ m.g > e.numbered
                       THEN /\ eng' = [eng EXCEPT ![l].gst = "preparing", ![l].gen = e.next,
                                                  ![l].next = m.g, ![l].numbered = m.g, ![l].update = m.n]
                            /\ UNCHANGED reports
                       ELSE /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].gen = e.next, ![l].next = 0]
                            /\ Report(l, [k |-> "prepare_failed", n |-> m.n])
                    /\ IF IsHead(l) /\ "ReleaseAtSwitch" \notin Hazards
                       THEN Job(l, [k |-> "release", g |-> e.gen]) ELSE UNCHANGED stream
                    /\ UNCHANGED <<graph, released, switching, pages>>
               \* Commit waits for every remaining cold bucket to switch before releasing `e.gen`.
               [] m.k = "commit" /\ e.gst = "trial" ->
                    /\ (IsHead(l) => switching[l] = Buckets)
                    /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].gen = e.next, ![l].next = 0]
                    /\ IF IsHead(l) /\ "ReleaseAtSwitch" \notin Hazards
                       THEN Job(l, [k |-> "release", g |-> e.gen]) ELSE UNCHANGED stream
                    /\ UNCHANGED <<reports, graph, released, switching, pages>>
               [] m.k = "rollback" /\ e.gst \in {"preparing", "prepared"} ->
                    \* What the preparation built is given back; nothing served it.
                    /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
                    /\ Report(l, [k |-> "rolled_back", n |-> m.n])
                    /\ UNCHANGED <<stream, graph, released, switching, pages>>
               [] m.k = "rollback" /\ e.gst \in {"switching", "trial"} ->
                    /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
                    /\ Report(l, [k |-> "rolled_back", n |-> m.n])
                    /\ IF IsHead(l) /\ "RollbackPerRank" \notin Hazards
                       THEN Job(l, [k |-> "rollback", g |-> e.next, kept |-> e.gen]) ELSE UNCHANGED stream
                    /\ graph' = IF IsHead(l) /\ "RollbackPerRank" \in Hazards
                                THEN AllRanks(l, LAMBDA r : [b \in Buckets |-> e.gen]) ELSE graph
                    /\ UNCHANGED <<released, switching, pages>>
               [] m.k = "promote" /\ e.life \in {"parked", "draining", "serving"} ->
                    /\ eng' = [eng EXCEPT ![l].life = "serving"]
                    /\ Report(l, [k |-> "serving", g |-> e.gen])
                    /\ UNCHANGED <<stream, graph, released, switching, pages>>
               [] m.k = "drain" /\ e.life = "serving" ->
                    /\ eng' = [eng EXCEPT ![l].life = "draining", ![l].shrink = m.shrink, ![l].lend = m.lend]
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
    /\ UNCHANGED <<daemonVars, hellos, exits, faults, effectVars, pos, installed, ran, misrun, rolledAt,
                   rolledGens, req, route, served, role, misread, late, rolled>>

\* A preparation ends: every rank of the process began the generation beside the serving one.
PrepareEnds(l) ==
    /\ eng[l].gst = "preparing" /\ Alive(l)
    /\ \/ /\ eng' = [eng EXCEPT ![l].gst = "prepared"]
          /\ Report(l, [k |-> "prepared", g |-> eng[l].next, n |-> eng[l].update])
          /\ UNCHANGED faults
       \/ /\ faults > 0 /\ faults' = faults - 1
          /\ eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
          /\ Report(l, [k |-> "prepare_failed", n |-> eng[l].update])
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, effectVars, batchVars, blockVars>>

\* A rank's capture thread captures one bucket of the prepared generation.
Install(l, b) ==
    /\ Alive(l) /\ eng[l].next > 0 /\ eng[l].gst \in {"prepared", "switching", "trial"}
    /\ <<b, eng[l].next>> \notin installed[l]
    /\ installed' = [installed EXCEPT ![l] = @ \cup {<<b, eng[l].next>>}]
    /\ UNCHANGED <<daemonVars, engineVars, effectVars, stream, pos, graph, released, switching, ran,
                   misrun, rolledAt, rolledGens, blockVars>>

\* The scheduler node switches bucket `b` once every rank of its world installed it:
\* leading hot buckets switch ahead of `SwitchWhole`, and remaining cold buckets continue
\* installing (background or on-demand) and switching during `trial` before `commit`.
SwitchBucket(w, b) ==
    LET g == eng[w].next
    IN /\ eng[w].gst \in {"switching", "trial"} /\ b \notin switching[w] /\ Alive(w)
       /\ IF "UninstalledSwitch" \in Hazards THEN <<b, g>> \in installed[w]
          ELSE \A r \in RanksOf(w) : <<b, g>> \in installed[r]
       /\ switching' = [switching EXCEPT ![w] = @ \cup {b}]
       /\ IF "PerRankSwitch" \in Hazards
          THEN /\ graph' = AllRanks(w, LAMBDA r : [graph[r] EXCEPT ![b] = g])
               /\ UNCHANGED stream
          ELSE /\ Job(w, [k |-> "bucket", b |-> b, g |-> g])
               /\ UNCHANGED graph
       /\ UNCHANGED <<daemonVars, engineVars, effectVars, pos, installed, released, ran, misrun,
                      rolledAt, rolledGens, blockVars>>

\* Hot bucket subset switched: the workers switch to the generation whole at one boundary while
\* unswitched cold buckets remain held on the kept generation during `trial`.
SwitchWhole(w) ==
    /\ eng[w].gst = "switching" /\ (Buckets # {} => switching[w] # {}) /\ ~eng[w].whole /\ Alive(w)
    /\ eng' = [eng EXCEPT ![w].whole = TRUE]
    /\ Job(w, [k |-> "whole", g |-> eng[w].next])
    /\ UNCHANGED <<daemonVars, cmds, hellos, reports, exits, faults, effectVars, pos, graph, installed,
                   released, switching, ran, misrun, rolledAt, rolledGens, blockVars>>

\* Every rank took the whole switch: the trial begins and `Switched` is reported.
WholeIndex(w) == CHOOSE i \in DOMAIN stream[w] :
                    stream[w][i].k = "whole" /\ \A j \in DOMAIN stream[w] : j > i => stream[w][j].k # "whole"
SwitchEnds(w) ==
    /\ eng[w].gst = "switching" /\ eng[w].whole /\ Alive(w)
    /\ \A r \in RanksOf(w) : Alive(r) => pos[r] > WholeIndex(w)
    /\ eng' = [eng EXCEPT ![w].gst = "trial"]
    /\ Report(w, [k |-> "switched", g |-> eng[w].next, n |-> eng[w].update])
    /\ IF "ReleaseAtSwitch" \in Hazards THEN Job(w, [k |-> "release", g |-> eng[w].gen]) ELSE UNCHANGED stream
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, effectVars, pos, graph, installed, released,
                   switching, ran, misrun, rolledAt, rolledGens, blockVars>>

\* A capture fails while the switch runs, or the generation faults on trial: the scheduler
\* node goes back to the kept generation by itself, by a job of its stream.
GoesBack(w) ==
    /\ eng[w].gst \in {"switching", "trial"} /\ Alive(w) /\ faults > 0
    /\ faults' = faults - 1
    /\ eng' = [eng EXCEPT ![w].gst = "steady", ![w].next = 0]
    /\ Job(w, [k |-> "rollback", g |-> eng[w].next, kept |-> eng[w].gen])
    /\ Report(w, [k |-> "rolled_back", n |-> eng[w].update])
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, effectVars, pos, graph, installed, released, switching,
                   ran, misrun, rolledAt, rolledGens, blockVars>>

\* An engine reports a fault: a wrong value it computed (`incorrect`), a drain failure while
\* draining (`drain_failed`), or any other fault (`fault`).
Fault(l) ==
    /\ Alive(l) /\ faults > 0
    /\ faults' = faults - 1
    /\ \/ \E k \in {"fault", "incorrect"} : Report(l, [k |-> k])
       \/ eng[l].life = "draining" /\ Report(l, [k |-> "drain_failed", epoch |-> Info[l].epoch])
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, eng, effectVars, batchVars, blockVars>>

\* A process is lost; its node reports the exit.
Lose(l) ==
    /\ Alive(l) /\ faults > 0
    /\ faults' = faults - 1
    /\ LET env == EndRequests([eng |-> [eng EXCEPT ![l].life = "exited"], req |-> req, pages |-> pages], l)
       IN /\ eng' = env.eng /\ req' = env.req /\ pages' = env.pages
    /\ exits' = Append(exits, [k |-> "exit", host |-> Info[l].host, launch |-> l])
    /\ UNCHANGED <<daemonVars, cmds, hellos, reports, effectVars, batchVars, route, served, role, misread,
                   late, rolled>>

(***************************************************************************)
(* A target's start: it greets with its build, loads and parks. A         *)
(* scheduler node states whether the regions its start opened map         *)
(* segments another epoch created: those of a serving engine of its       *)
(* layout on its host.                                                    *)
(*                                                                         *)
(* Its load runs its weight plan (`memory::derive::derive`): the plan      *)
(* gets every record of its own host it copies from, so its scope retains *)
(* them while the copies read them; the copies of a record another host   *)
(* holds read it by that host's exposure, which no retainer of the target *)
(* keeps. Once every copy ended, the plan ends its retention of the       *)
(* records it only copied from, and the load maps each borrowed record by *)
(* a get, which retains it for the target's life. A plan whose record is  *)
(* gone fails its start (a copy) or reads the weight from the checkpoint  *)
(* (a borrow); neither is a step here, and `SourcesFound` checks that no  *)
(* configuration reaches it.                                              *)
(***************************************************************************)
\* The weight records launch `l`'s plan reads.
PlanOf(l) == {s \in Sources : s.launch = l}
\* Those it copies from on its own host, which its plan retains while its copies read them.
LocalCopies(l) == {s \in PlanOf(l) : ~s.borrow /\ s.host = Info[l].host}
Reads(l, h, k) == \E s \in PlanOf(l) : s.host = h /\ s.page = k
Borrows(l, h, k) == \E s \in PlanOf(l) : s.host = h /\ s.page = k /\ s.borrow
CopiesHere(l, h, k) == \E s \in LocalCopies(l) : s.host = h /\ s.page = k

\* The retainer launch `l`'s scope makes of a record: its epoch and the scope its launch states.
LaunchScopes(i, l) ==
    UNION {Plan[i].launches[j].scopes : j \in {x \in DOMAIN Plan[i].launches : Plan[i].launches[x].launch = l}}
Scope(l) == CHOOSE s \in UNION {LaunchScopes(i, l) : i \in DOMAIN Plan} : TRUE
Retainer(l) == <<Info[l].epoch, Scope(l)>>

\* The pages once `l`'s plan got every record of its host it copies from.
Got(pg, l) ==
    [h \in DOMAIN pg |-> [k \in DOMAIN pg[h] |->
        IF CopiesHere(l, h, k) THEN [pg[h][k] EXCEPT !.owners = @ \cup {Retainer(l)}] ELSE pg[h][k]]]

\* The pages once `l`'s load ended: the plan ended its retention of what it only copied from, and
\* the load got every record it borrows. Hazard `BorrowUnretained`: a borrow is mapped without a
\* get; `KeepCopied`: the retention of what the plan only copied from goes on.
Loaded(pg, l) ==
    [h \in DOMAIN pg |-> [k \in DOMAIN pg[h] |->
        IF ~IsWeights(pg[h][k]) THEN pg[h][k]
        ELSE IF Borrows(l, h, k)
             THEN IF "BorrowUnretained" \in Hazards THEN pg[h][k]
                  ELSE [pg[h][k] EXCEPT !.owners = @ \cup {Retainer(l)}]
        ELSE IF CopiesHere(l, h, k) /\ "KeepCopied" \notin Hazards
             THEN Owning(pg[h][k], pg[h][k].owners \ {Retainer(l)})
        ELSE pg[h][k]]]

\* Whether every record `l`'s plan reads is still a record.
SourcesHeld(l) == \A s \in PlanOf(l) : IsWeights(pages[s.host][s.page])

Greet(l) ==
    /\ eng[l].life = "starting" /\ ~eng[l].helloed /\ SourcesHeld(l)
    /\ \E b \in Builds : hellos' = Append(hellos, [k |-> "hello", host |-> Info[l].host, launch |-> l, build |-> b])
    /\ eng' = [eng EXCEPT ![l].helloed = TRUE]
    /\ pages' = Got(pages, l)
    /\ UNCHANGED <<daemonVars, cmds, reports, exits, faults, effectVars, batchVars, req, route, served, role,
                   misread, late, rolled>>

Sharing(l) ==
    {x \in Launches : Info[x].kind \in {"node", "bystander"} /\ Info[x].host = Info[l].host
                      /\ Info[x].layout = Info[l].layout /\ Info[x].epoch # Info[l].epoch}
Park(l) ==
    /\ eng[l].life = "starting" /\ eng[l].helloed /\ SourcesHeld(l)
    /\ eng' = [eng EXCEPT ![l].life = "parked"]
    /\ LET shared == {Info[x].epoch : x \in Sharing(l)}
           h == Info[l].host
           \* The segments of a serving engine of its layout on its host the target maps.
           mapped == IF IsHead(l) /\ shared # {} /\ h \in DOMAIN pages
                     THEN [pages EXCEPT ![h] = [k \in DOMAIN @ |->
                             IF ~IsWeights(@[k]) /\ @[k].owners \cap shared # {}
                             THEN [@[k] EXCEPT !.owners = @ \cup {Info[l].epoch}]
                             ELSE @[k]]]
                     ELSE pages
       IN /\ Report(l, [k |-> "parked", g |-> 1,
                        shares |-> IF ~IsHead(l) THEN "none" ELSE IF shared # {} THEN "yes" ELSE "no"])
          /\ pages' = Loaded(mapped, l)
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, effectVars, batchVars, req, route, served, role,
                   misread, late, rolled>>

(***************************************************************************)
(* A drain: requests end or migrate; with `shrink` the engine gives back  *)
(* the memory its ended requests freed, one release at a time.            *)
(***************************************************************************)
\* A request the engine lent is still its own until its continuation imported it or the lend's
\* lease ended, so a drain ends only once its lends did (`Serving::drained`).
Holds(l) == \E q \in Requests : req[q].st \in {"running", "lent"} /\ req[q].engine = l
\* The pages of `l`'s epoch on its host that hold requests' contexts, which a drain may give back.
Owned(l) == LET h == Info[l].host
            IN IF h \in DOMAIN pages
               THEN {k \in DOMAIN pages[h] : ~IsWeights(pages[h][k]) /\ Info[l].epoch \in pages[h][k].owners}
               ELSE {}

GiveBack(l) ==
    LET h == Info[l].host
    IN /\ eng[l].life = "draining" /\ eng[l].shrink
       /\ \E k \in Owned(l) :
             /\ pages[h][k].holder = 0 \/ "ShrinkHeld" \in Hazards
             /\ pages' = [pages EXCEPT ![h][k] = GiveUp(@, {Info[l].epoch})]
       /\ Report(l, [k |-> "shrunk", host |-> h])
       /\ UNCHANGED <<daemonVars, cmds, hellos, exits, eng, faults, effectVars, batchVars, req, route, served,
                      role, misread, late, rolled>>

Drained(l) ==
    /\ eng[l].life = "draining" /\ ~Holds(l)
    /\ eng[l].shrink => \A k \in Owned(l) : pages[Info[l].host][k].holder # 0
    /\ eng' = [eng EXCEPT ![l].life = "parked"]
    /\ Report(l, [k |-> "drained", epoch |-> Info[l].epoch])
    /\ UNCHANGED <<daemonVars, cmds, hellos, exits, faults, effectVars, batchVars, blockVars>>

\* The daemon's account of a rollback's target (`EngineClient::handed_back`), kept from when the
\* deployment routes its new requests to another epoch again (`EpochFollow::watch_handed_back`): no
\* request the target was given still runs there, and no continuation still reads a lend of it,
\* so every request ended or continues without it. The daemon then reports for the
\* target what its drain would (`handed_back`), and the rollback stops it whether or not its own
\* drain ever ends. A continuation whose lend ended unread (`LendEnds`) needs nothing of the
\* target, and waits for room the target's stop may give. Hazard `NoHandBack`: the daemon keeps
\* no such account, and a rollback waits for the target's own drain.
HandBack(l) ==
    LET at == NodeOf(d.u, Info[l].host, l)
    IN /\ "NoHandBack" \notin Hazards
       /\ IsHead(l) /\ Info[l].kind = "target"
       /\ d.active /\ d.u.form = "epoch" /\ d.u.phase = "switching" /\ d.u.back
       /\ at.i # 0 /\ at.target /\ at.i \notin d.u.tleft /\ served # Info[l].epoch
       /\ \A i \in 1..Len(reports) : reports[i].launch = l => reports[i].r.k # "handed_back"
       /\ \A q \in Requests : ~(req[q].engine = l /\ req[q].st \in {"running", "lent"})
       /\ Report(l, [k |-> "handed_back"])
       /\ UNCHANGED <<daemonVars, cmds, hellos, exits, eng, faults, effectVars, batchVars, blockVars>>

(***************************************************************************)
(* Worlds and ranks: the scheduler node forms batches; every rank takes   *)
(* its world's stream in order.                                           *)
(***************************************************************************)
Batches(w) == Cardinality({i \in DOMAIN stream[w] : stream[w][i].k = "batch"})
Batch(w, b) ==
    /\ eng[w].life = "serving" /\ Batches(w) < MaxBatches
    /\ Job(w, [k |-> "batch", b |-> b])
    /\ UNCHANGED <<daemonVars, engineVars, effectVars, pos, graph, installed, released, switching, ran,
                   misrun, rolledAt, rolledGens, blockVars>>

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
       /\ UNCHANGED <<daemonVars, engineVars, effectVars, stream, installed, switching, rolledAt, rolledGens,
                      blockVars>>

(***************************************************************************)
(* Requests and blocks.                                                   *)
(***************************************************************************)
\* The targets of an update whose rollback ended: nothing of theirs computes from then on.
RolledTargets == rolled

\* The pages of `e`'s storage on `h` no request holds: a cached one is evicted when taken.
Free(h, e) == {k \in DOMAIN pages[h] : ~IsWeights(pages[h][k]) /\ e \in pages[h][k].owners /\ pages[h][k].holder = 0}
Cached(h, key) == {k \in DOMAIN pages[h] : pages[h][k].key = key /\ pages[h][k].holder = 0}

\* While an epoch update's targets take a part share (`Part`), the epoch of each engine the
\* update moves of replica `r` serves the rest of the replica's new requests beside the routed
\* target, which is a replica of its own beside it (`Replicas::excluded`), until the share is whole.
Beside(r) ==
    IF d.active /\ Part(d.u)
    THEN {Info[d.u.nodes[i].launch].epoch :
            i \in {j \in DOMAIN d.u.nodes : Info[d.u.nodes[j].launch].replica = r}}
    ELSE {}

\* What a request under way wrote into its page: what its epoch computes, or, for a request
\* that kept another epoch's state, that state followed by what it computed.
Written(x) == IF x.keep THEN Mixed ELSE Content(x.epoch)

\* A request arrives at the replica's routed epoch, or with a part share at the epoch beside it:
\* its prompt reuses a page cached under its key or is computed into a page of the epoch's
\* storage. A request a drain migrated arrives again as a new request; with `in_flight = keep` it
\* reads its committed page as it is, or, lent, imports the page its lender holds for it, and
\* writes what follows into a page of its own. The import, and a continuation that recomputes
\* instead, returns the lent page to its lender's storage.
ArriveAt(q, r, e) ==
    LET x == req[q]
        lent == x.st = "lent"
        keep == x.st \in {"migrating", "lent"} /\ ~d.u.recompute /\ ~(d.u.back /\ d.u.untrusted)
        \* The pages once a lent page is returned; its key stays what the lender published.
        back == IF lent THEN [pages EXCEPT ![x.host][x.page].holder = 0] ELSE pages
    IN /\ x.st \in {"idle", "migrating", "lent"}
       /\ \E l \in EnginesOf(r, e) :
             LET h == Info[l].host
                 was == x.epoch
             IN /\ eng[l].life = "serving" /\ h \in DOMAIN pages
                /\ late' = (late \/ l \in RolledTargets)
                /\ IF keep
                   THEN \E k \in Free(h, e) :
                          \* A lent page is read where the lender holds it, still the request's; a
                          \* committed one where its key still names one.
                          /\ misread' = (misread \/ IF lent
                                                    THEN pages[x.host][x.page].holder # q
                                                         \/ pages[x.host][x.page].content # Written(x)
                                                    ELSE \E c \in Cached(h, Content(was)) :
                                                           pages[h][c].content # Content(was))
                          /\ pages' = [back EXCEPT ![h][k].holder = q, ![h][k].content = Mixed, ![h][k].key = None]
                          /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                        host |-> h, page |-> k, keep |-> TRUE, was |-> was]]
                   ELSE \/ \E k \in Cached(h, Content(e)) :
                             /\ e \in pages[h][k].owners
                             /\ misread' = (misread \/ pages[h][k].content # Content(e))
                             /\ pages' = [back EXCEPT ![h][k].holder = q]
                             /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                           host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
                        \/ \E k \in Free(h, e) :
                             /\ UNCHANGED misread
                             /\ pages' = [back EXCEPT ![h][k].holder = q, ![h][k].content = Content(e), ![h][k].key = None]
                             /\ req' = [req EXCEPT ![q] = [st |-> "running", replica |-> r, epoch |-> e, engine |-> l,
                                                           host |-> h, page |-> k, keep |-> FALSE, was |-> was]]
    /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, route, served, role, rolled>>

Arrive(q, r) == \E e \in {route[r]} \cup Beside(r) : ArriveAt(q, r, e)

Expected(q) == IF req[q].keep THEN Mixed ELSE Content(req[q].epoch)

\* A decode step reads the request's page.
Decode(q) ==
    LET x == req[q]
    IN /\ x.st = "running" /\ eng[x.engine].life \in {"serving", "draining"}
       /\ misread' = (misread \/ pages[x.host][x.page].content # Expected(q)
                             \/ pages[x.host][x.page].holder # q)
       /\ late' = (late \/ x.engine \in RolledTargets)
       /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, pages, req, route, served, role, rolled>>

\* A request ends: its page is cached under the key of what it holds, except what a request
\* that kept another epoch's state wrote, which reaches no shared tier.
Finish(q) ==
    LET x == req[q]
    IN /\ x.st = "running" /\ eng[x.engine].life \in {"serving", "draining"}
       /\ req' = [req EXCEPT ![q].st = "done"]
       /\ pages' = [pages EXCEPT ![x.host][x.page].holder = 0,
                                 ![x.host][x.page].key = IF x.keep /\ "KeepPublishes" \notin Hazards
                                                         THEN None ELSE Content(x.epoch)]
       /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, route, served, role, misread, late, rolled>>

\* The drain ends a request as migratable at the engine's step boundary, its page committed under
\* its key, or, by a drain that lends, lent: its page stays held for its continuation to import.
\* The daemon resubmits it to the epoch that serves. Hazard `LendReleased`: the lent page is not
\* held.
Migrate(q) ==
    LET x == req[q]
    IN /\ x.st = "running" /\ eng[x.engine].life = "draining" /\ ~d.u.complete
       /\ IF eng[x.engine].lend
          THEN /\ req' = [req EXCEPT ![q].st = "lent"]
               /\ pages' = IF "LendReleased" \in Hazards THEN [pages EXCEPT ![x.host][x.page].holder = 0]
                           ELSE pages
          ELSE /\ req' = [req EXCEPT ![q].st = "migrating"]
               /\ pages' = [pages EXCEPT ![x.host][x.page].holder = 0,
                                         ![x.host][x.page].key = IF x.keep THEN None ELSE Content(x.epoch)]
       /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, route, served, role, misread, late, rolled>>

\* A lend's lease ends before its continuation imported it: the lender returns the page, the
\* request ends evicted with nothing more committed, and its continuation reads what was.
LendEnds(q) ==
    LET x == req[q]
    IN /\ x.st = "lent"
       /\ req' = [req EXCEPT ![q].st = "migrating"]
       /\ pages' = [pages EXCEPT ![x.host][x.page].holder = 0]
       /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, route, served, role, misread, late, rolled>>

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
    /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, pages, served, role, misread, late, rolled>>

RoleSwitch(r, x) ==
    /\ x # role[r]
    /\ role' = [role EXCEPT ![r] = x]
    /\ pages' = IF "RoleFlush" \in Hazards
                THEN [h \in DOMAIN pages |-> [k \in DOMAIN pages[h] |->
                        IF \E q \in Requests : req[q].st = "running" /\ req[q].replica = r /\ req[q].host = h
                                               /\ req[q].page = k
                        THEN [pages[h][k] EXCEPT !.holder = 0] ELSE pages[h][k]]]
                ELSE pages
    /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, req, route, served, misread, late, rolled>>

(***************************************************************************)
(* The specification.                                                     *)
(***************************************************************************)
Next ==
    \/ Apply
    \/ \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    \/ \E s \in Steers : Steer(s)
    \/ Wake
    \/ TakeEnd
    \/ RetainWeights
    \/ RetireKept
    \/ \E x \in Executors : Perform(x)
    \/ \E l \in Launches :
          Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l) \/ Undeliver(l)
          \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    \/ \E w \in Worlds : SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w) \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    \/ \E q \in Requests : Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q) \/ \E r \in Replicas : Arrive(q, r)
    \/ \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)

Spec == Init /\ [][Next]_vars
=============================================================================
