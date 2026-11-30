------------------------------ MODULE Handover ------------------------------
(***************************************************************************)
(* A planned leader handover composed with what the leader commands and   *)
(* what feeds it (`Convergence.tla`): the deployment moves to another     *)
(* host by updates, and the old leader's host keeps nothing of it.        *)
(*                                                                         *)
(* The leader is the daemon on the node `Old`; the applied package names  *)
(* the node `New` first, and an earlier update moved every engine of the  *)
(* epochs the replicas route to off `Old`. Once nothing of an update is   *)
(* in flight (no update active, no effect awaited, no retention) the      *)
(* leader stops acting (`Freeze`): it takes no input, asks nothing,       *)
(* routes no new request, and its listeners take no new request. It hands *)
(* `New` its state: the updater with the epochs' records and the          *)
(* revisions (`d`), the request records and their continuation points,    *)
(* the routed epoch and the leases it granted. `New` takes it (`Take`):   *)
(* it binds the client, admin and command listeners on its host, accepts  *)
(* the members, and leads from the state as it was handed; each request   *)
(* under way continues on its epoch from its record (its engine's stream  *)
(* taken over at the position it consumed), migrates from its record as a *)
(* drain migrates it (its page committed under its key, arriving again at *)
(* the epoch `New` routes to), or ends with an error. The old leader      *)
(* learns the take (`Handed`), stops every process it still runs on its   *)
(* host, each proven ended once it reaped it (`OldStop`), and only then   *)
(* releases its host's storage and ends (`OldEnd`).                       *)
(*                                                                         *)
(* A response streamed on a connection to the old leader's client         *)
(* listener cannot cross hosts, so it is one of those the take ends with  *)
(* an error (its client asks again at the new address); a request a       *)
(* client polls by its record (a job) keeps its epoch or migrates.        *)
(*                                                                         *)
(* The leases the old leader granted pass with its state, untimed here as *)
(* in `Convergence.tla` (`Fenced`): the new leader takes a member's       *)
(* launches as ended only once a whole lease passed since it took the     *)
(* state, its own clock's instant, unless it heard the member since. A    *)
(* member's lease rests on a heartbeat the old leader renewed before it   *)
(* stopped acting, so the member fences itself no later than a third of  *)
(* the lease after the take: the old leader's instants, of another host's *)
(* clock, are never compared with the new leader's.                       *)
(*                                                                         *)
(* A crash of either side during the handover is `Leadership.tla`'s: this *)
(* module has no crash, as `Convergence.tla` has none.                    *)
(*                                                                         *)
(* Hazards: `KeepApplying`, the old leader goes on acting after it sent   *)
(* its state; `ReclaimRunning`, the old node releases its storage while a *)
(* process it ran may still run.                                           *)
(***************************************************************************)
EXTENDS Convergence

CONSTANTS
    Old,        \* the host of the node that leads at the start
    New         \* the host of the node the applied package names first

VARIABLES
    daemons,    \* each of the two nodes' daemon: "leader", "member", "handing", "handed", "ended"
    handoff,    \* "none", "sent" (the leader's state on its way to `New`) or "taken"
    took,       \* how the take went on with each request: "none" (not under way), "keep", "migrate", "end"
    reaped      \* the launches the old node stopped as it ended, each proven ended

handoverVars == <<daemons, handoff, took, reaped>>
hvars == <<vars, handoverVars>>

HInit ==
    /\ Init
    /\ daemons = [x \in {Old, New} |-> IF x = Old THEN "leader" ELSE "member"]
    /\ handoff = "none"
    /\ took = [q \in Requests |-> "none"]
    /\ reaped = {}

\* A daemon acts as the leader: it takes the updater's inputs and routes new requests.
Acting == \E x \in {Old, New} : daemons[x] = "leader"

\* A process the old node ran that is not proven ended: absent never started, and stopped, exited
\* and fenced are ends its node or its lease proved; a revoked engine may still run.
OldRuns(l) == Info[l].host = Old /\ eng[l].life \notin {"absent", "stopped", "exited", "fenced"}

\* Nothing of an update is in flight: no update, no effect awaited, no retention, no continuation.
Quiescent == ~d.active /\ d.asked = {} /\ ~d.retention.on /\ d.cont.k = "none"

\* The package the handover serves places nothing on `Old`: no launch of an epoch a replica
\* routes to, or of the epoch the leader routes new requests to, runs there.
Moved ==
    \A l \in Launches :
        Info[l].host = Old =>
            /\ Info[l].epoch # served
            /\ \A r \in Replicas : ~(Info[l].replica = r /\ Info[l].epoch = route[r])

(***************************************************************************)
(* The leader's steps and its environment's, as `Convergence.tla` states  *)
(* them; the leader's only while a daemon acts as the leader, and nothing *)
(* of the old node once it ended.                                          *)
(***************************************************************************)
LeaderStep ==
    \/ Apply
    \/ \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    \/ \E s \in Steers : Steer(s)
    \/ Wake
    \/ TakeEnd
    \/ RetainWeights
    \/ Perform(Leader)
    \/ \E q \in Requests : \E r \in Replicas : Arrive(q, r)

EnvironmentStep ==
    \/ \E x \in Executors \ {Leader} : (x = Old => daemons[Old] # "ended") /\ Perform(x)
    \/ \E l \in Launches :
          Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l) \/ Undeliver(l)
          \/ GiveBack(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    \/ \E w \in Worlds : SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w) \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    \/ \E q \in Requests : Decode(q) \/ Finish(q) \/ Migrate(q)
    \/ \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)

(***************************************************************************)
(* The handover.                                                           *)
(***************************************************************************)
\* The leader stops acting and sends its state, once nothing of an update is in flight and the
\* package's engines run off its host. Hazard `KeepApplying`: it goes on acting.
Freeze ==
    /\ daemons[Old] = "leader" /\ daemons[New] = "member" /\ handoff = "none"
    /\ Quiescent /\ Moved
    /\ handoff' = "sent"
    /\ daemons' = IF "KeepApplying" \in Hazards THEN daemons ELSE [daemons EXCEPT ![Old] = "handing"]
    /\ UNCHANGED <<vars, took, reaped>>

\* What the take does with a request under way: it keeps it, migrates it from its record, its
\* page committed under its key as a drain's migration commits it, or ends it with an error.
Continued(q, how) ==
    CASE how = "migrate" -> [req[q] EXCEPT !.st = "migrating"]
      [] how = "end" -> [req[q] EXCEPT !.st = "done"]
      [] OTHER -> req[q]

Released(page, q, how) ==
    CASE how = "migrate" -> [page EXCEPT !.holder = 0, !.key = IF req[q].keep THEN None ELSE Content(req[q].epoch)]
      [] how = "end" -> [page EXCEPT !.holder = 0]
      [] OTHER -> page

\* `New` takes the state and leads from it: the updater, the routes and the request records are
\* those the old leader handed, as they were when it stopped acting.
Take ==
    /\ handoff = "sent" /\ daemons[New] = "member"
    /\ LET running == {q \in Requests : req[q].st = "running"}
       IN \E how \in [running -> {"keep", "migrate", "end"}] :
             /\ took' = [q \in Requests |-> IF q \in running THEN how[q] ELSE "none"]
             /\ req' = [q \in Requests |-> IF q \in running THEN Continued(q, how[q]) ELSE req[q]]
             /\ pages' = [h \in DOMAIN pages |-> [k \in DOMAIN pages[h] |->
                            IF \E q \in running : req[q].host = h /\ req[q].page = k
                            THEN LET q == CHOOSE x \in running : req[x].host = h /\ req[x].page = k
                                 IN Released(pages[h][k], q, how[q])
                            ELSE pages[h][k]]]
    /\ daemons' = [daemons EXCEPT ![New] = "leader"]
    /\ handoff' = "taken"
    /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, route, served, role, misread, late,
                   rolled, reaped>>

\* The old leader learns `New` took its state.
Handed ==
    /\ daemons[Old] = "handing" /\ handoff = "taken"
    /\ daemons' = [daemons EXCEPT ![Old] = "handed"]
    /\ UNCHANGED <<vars, handoff, took, reaped>>

\* The old node stops a process it still runs on its host and reaps it, which proves its end; the
\* requests it held end with an error.
OldStop(l) ==
    /\ daemons[Old] = "handed" /\ OldRuns(l)
    /\ LET env == EndRequests([eng |-> [eng EXCEPT ![l].life = "stopped"], req |-> req, pages |-> pages], l)
       IN /\ eng' = env.eng /\ req' = env.req /\ pages' = env.pages
    /\ reaped' = reaped \cup {l}
    /\ UNCHANGED <<daemonVars, cmds, hellos, reports, exits, faults, effectVars, batchVars, route, served,
                   role, misread, late, rolled, daemons, handoff, took>>

\* Once every process it ran is proven ended, the old node releases its host's storage, every
\* epoch's, and ends: its Storage Server, its daemon and its state directory. Hazard
\* `ReclaimRunning`: it releases the storage while a process may still run.
OldEnd ==
    /\ daemons[Old] = "handed"
    /\ (\A l \in Launches : ~OldRuns(l)) \/ "ReclaimRunning" \in Hazards
    /\ pages' = GiveUpOn([pages |-> pages], Old,
                         UNION {pages[Old][k].owners : k \in DOMAIN pages[Old]}).pages
    /\ daemons' = [daemons EXCEPT ![Old] = "ended"]
    /\ UNCHANGED <<daemonVars, engineVars, effectVars, batchVars, req, route, served, role, misread, late,
                   rolled, handoff, took, reaped>>

HNext ==
    \/ Acting /\ LeaderStep /\ UNCHANGED handoverVars
    \/ EnvironmentStep /\ UNCHANGED handoverVars
    \/ Freeze \/ Take \/ Handed \/ OldEnd \/ \E l \in Launches : OldStop(l)

HSpec == HInit /\ [][HNext]_hvars
=============================================================================
