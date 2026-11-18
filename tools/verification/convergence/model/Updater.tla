------------------------------- MODULE Updater -------------------------------
(***************************************************************************)
(* The leader daemon's side of convergence as a function of its state and *)
(* one input: the phase machine of one update in its two forms             *)
(* (crates/daemon/src/updates/update.rs, `Update`), the updater that runs  *)
(* one update at a time (updates/mod.rs, `Updater`), the epoch records it  *)
(* writes (crates/daemon/src/epoch.rs, `Epochs`) and the deployment's      *)
(* revisions in its state directory (crates/daemon/src/policy/revision.rs, *)
(* `Revisions`, as crates/daemon/src/http/node.rs drives them).            *)
(*                                                                         *)
(* `Step(d, input, refuse)` is the daemon state after `input`, and         *)
(* `Sent(d, input, refuse)` what it sent doing so: commands to engines,    *)
(* requests to nodes (each with whether the node refused it, `refuse`      *)
(* being the set of refused requests), the epoch requests are routed to,   *)
(* and the targets' asks for room handed to the leader. `Allowed(d,       *)
(* input)` is the guard of an input the daemon itself decides (a revision *)
(* that converges, a start of a stored revision); every other input is    *)
(* the environment's and always allowed. `Convergence.tla` composes this   *)
(* function with engines, nodes, batches and blocks; the implementation's *)
(* transitions are checked equal to it (scripts/steps.py).                 *)
(*                                                                         *)
(* An update's state `u` holds the serving engines (`nodes`), and for the  *)
(* epoch form its targets as they were spawned (`targets`), each a record *)
(* [launch, host, head, layout, epoch, scopes, gen, shares]; indices into  *)
(* these sequences name engines in the sets (`acked`, `parked`, ...).      *)
(* Hosts are numbered in their names' order, which is the order the        *)
(* daemon visits them in.                                                  *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANT Hazards

Ended(phase) == phase \in {"committed", "rolled_back", "abandoned"}

RECURSIVE Sorted(_)
\* The elements of a finite set of numbers in ascending order.
Sorted(S) == IF S = {} THEN << >>
             ELSE LET m == CHOOSE x \in S : \A y \in S : x <= y
                  IN <<m>> \o Sorted(S \ {m})

Range(s) == {s[i] : i \in DOMAIN s}

\* The first index of `s` whose element satisfies `P`, 0 when none does.
FirstIndex(s, P(_)) == IF \E i \in DOMAIN s : P(s[i])
                       THEN CHOOSE i \in DOMAIN s : P(s[i]) /\ \A j \in 1..(i - 1) : ~P(s[j])
                       ELSE 0

(***************************************************************************)
(* The world one input acts on: the daemon state `d`, what was sent so    *)
(* far `out`, and the requests the nodes refuse `refuse`.                  *)
(***************************************************************************)
Send(w, m) == [w EXCEPT !.out = Append(@, m)]
U(w) == w.d.u
SetU(w, f, v) == [w EXCEPT !.d.u[f] = v]

Cmd(w, node, kind) == Send(w, [k |-> kind, to |-> node.launch])
SwitchCmd(w, node, g) == Send(w, [k |-> "switch", to |-> node.launch, g |-> g])
PromoteCmd(w, node, recompute, grow) ==
    Send(w, [k |-> "promote", to |-> node.launch, recompute |-> recompute, grow |-> grow])
DrainCmd(w, node, epoch, shrink) ==
    Send(w, [k |-> "drain", to |-> node.launch, epoch |-> epoch, shrink |-> shrink,
             complete |-> U(w).complete])
Stop(w, launch) == Send(w, [k |-> "stop", launch |-> launch])
Serve(w, epoch) == Send(w, [k |-> "serve", epoch |-> epoch])

\* A claim of `epoch`'s storage on `host` for `scopes`, retiring `retire`'s epochs and ending
\* the epoch's retention of `release`'s scopes; the node's answer is in `refuse`.
ClaimReq(w, host, epoch, scopes, retire, release) ==
    LET refused == [k |-> "claim", host |-> host, epoch |-> epoch] \in w.refuse
    IN Send(w, [k |-> "claim", host |-> host, epoch |-> epoch, scopes |-> scopes,
                retire |-> retire, release |-> release, refused |-> refused])
ClaimRefused(w, host, epoch) == [k |-> "claim", host |-> host, epoch |-> epoch] \in w.refuse

(***************************************************************************)
(* Epoch records: [status, mods, prev, gen]. `mods` names the kernel and  *)
(* policy modules the epoch executes, `prev` the ones a generation's trial *)
(* keeps ("none" when none), `gen` the generation its engines numbered (0  *)
(* when none reported it).                                                 *)
(***************************************************************************)
Record(w, e, r) == [w EXCEPT !.d.recs = [x \in DOMAIN @ \cup {e} |-> IF x = e THEN r ELSE @[x]]]
SetRec(w, e, f, v) == Record(w, e, [w.d.recs[e] EXCEPT ![f] = v])

Switched(w, e) ==
    LET r == w.d.recs[e]
    IN Record(w, e, [r EXCEPT !.prev = r.mods, !.mods = U(w).tmods,
                              !.status = IF r.status = "serving" THEN "trial" ELSE r.status])
CommittedRec(w, e) == Record(w, e, [w.d.recs[e] EXCEPT !.prev = "none", !.status = "serving"])
RolledBackRec(w, e) ==
    LET r == w.d.recs[e]
    IN Record(w, e, [r EXCEPT !.mods = IF r.prev # "none" THEN r.prev ELSE r.mods,
                              !.prev = "none", !.status = "serving"])

RECURSIVE OnRecords(_, _, _)
\* `op` ("switched", "committed" or "rolled_back") applied to the record of each epoch of `es`
\* in turn.
OnRecords(w, es, op) ==
    IF es = << >> THEN w
    ELSE LET e == Head(es)
             w1 == CASE op = "switched" -> Switched(w, e)
                     [] op = "committed" -> CommittedRec(w, e)
                     [] op = "rolled_back" -> RolledBackRec(w, e)
         IN OnRecords(w1, Tail(es), op)

\* The epochs the update's serving engines execute, each once, ascending.
PreviousEpochs(u) == {u.nodes[i].epoch : i \in DOMAIN u.nodes}
\* `previous_records`: those the daemon records, else the serving epoch's.
PreviousRecords(w) ==
    LET recorded == PreviousEpochs(U(w)) \cap DOMAIN w.d.recs
    IN IF recorded = {} THEN <<U(w).se>> ELSE Sorted(recorded)

(***************************************************************************)
(* Layouts: whether a serving engine and a target name the same device    *)
(* regions (`shares_regions`), so a drain gives memory back (`shrink`)     *)
(* and a target grows into it.                                             *)
(***************************************************************************)
StatedSharing(t, targets) ==
    IF t.shares # "none" THEN t.shares
    ELSE LET h == FirstIndex(targets, LAMBDA x : x.launch = t.head)
         IN IF h = 0 THEN "none" ELSE targets[h].shares
SharesRegions(s, t, targets) == s.layout = t.layout /\ StatedSharing(t, targets) # "no"
DrainsAcross(u, s) ==
    IF u.targets = << >> THEN s.layout \notin u.tlayouts
    ELSE ~\E j \in DOMAIN u.targets : SharesRegions(s, u.targets[j], u.targets)
GrowsAcross(u, t) == ~\E i \in DOMAIN u.nodes : SharesRegions(u.nodes[i], t, u.targets)

\* `grow_on`: `Grow` to the scheduler node of each world of `engines` with an engine on one of
\* `hosts`, once per world, in the order the engines are listed.
RECURSIVE Heads(_, _, _)
Heads(engines, hosts, acc) ==
    IF engines = << >> THEN acc
    ELSE LET e == Head(engines)
         IN Heads(Tail(engines), hosts,
                  IF e.host \in hosts /\ e.head \notin Range(acc) THEN Append(acc, e.head) ELSE acc)
RECURSIVE GrowHeads(_, _, _)
GrowHeads(w, heads, engines) ==
    IF heads = << >> THEN w
    ELSE LET k == FirstIndex(engines, LAMBDA x : x.launch = Head(heads))
         IN GrowHeads(IF k = 0 THEN w ELSE Cmd(w, engines[k], "grow"), Tail(heads), engines)
GrowOn(w, hosts, engines) == GrowHeads(w, Heads(engines, hosts, << >>), engines)

Filter(s, P(_)) == SelectSeq(s, P)

(***************************************************************************)
(* Claims (`claim_everywhere`, `claim_releasing`): one per host either    *)
(* epoch runs on, in host order, stopping at the first refusal. The       *)
(* result is [w, err].                                                     *)
(***************************************************************************)
Hosts(u) == {u.nodes[i].host : i \in DOMAIN u.nodes} \cup {u.targets[j].host : j \in DOMAIN u.targets}
ScopesOn(engines, host) == UNION {engines[i].scopes : i \in {j \in DOMAIN engines : engines[j].host = host}}

RECURSIVE ClaimHosts(_, _, _, _, _, _)
ClaimHosts(w, hosts, epoch, keeping, retire, releasing) ==
    IF hosts = << >> THEN [w |-> w, err |-> FALSE]
    ELSE LET h == Head(hosts)
             scopes == ScopesOn(keeping, h)
             released == ScopesOn(releasing, h) \ scopes
             w1 == ClaimReq(w, h, epoch, scopes, retire, released)
         IN IF ClaimRefused(w, h, epoch) THEN [w |-> w1, err |-> TRUE]
            ELSE ClaimHosts(w1, Tail(hosts), epoch, keeping, retire, releasing)
ClaimEverywhere(w, epoch, keeping, retire) ==
    ClaimHosts(w, Sorted(Hosts(U(w))), epoch, keeping, retire, << >>)
ClaimReleasing(w, epoch, keeping, retire, releasing) ==
    ClaimHosts(w, Sorted(Hosts(U(w))), epoch, keeping, retire, releasing)

BystandersOf(u, e) == Filter(u.bystanders, LAMBDA b : b.epoch = e)
NodesOf(u, e) == Filter(u.nodes, LAMBDA n : n.epoch = e)

\* `retire_everywhere`: each previous epoch, ascending, claimed keeping every scope it
\* executes, retiring `retire`; the first refusal is the result's.
RECURSIVE RetireEach(_, _, _, _)
RetireEach(w, previous, retire, err) ==
    IF previous = << >> THEN [w |-> w, err |-> err]
    ELSE LET e == Head(previous)
             c == ClaimEverywhere(w, e, NodesOf(U(w), e) \o BystandersOf(U(w), e), retire)
         IN RetireEach(c.w, Tail(previous), retire, err \/ c.err)
RetireEverywhere(w, retire) == RetireEach(w, Sorted(PreviousEpochs(U(w))), retire, FALSE)

RECURSIVE PublishHosts(_, _, _)
PublishHosts(w, hosts, epoch) ==
    IF hosts = << >> THEN w
    ELSE PublishHosts(Send(w, [k |-> "publish", host |-> Head(hosts), epoch |-> epoch,
                               refused |-> [k |-> "publish", host |-> Head(hosts), epoch |-> epoch] \in w.refuse]),
                      Tail(hosts), epoch)

RECURSIVE StopAll(_, _)
StopAll(w, engines) == IF engines = << >> THEN w ELSE StopAll(Stop(w, Head(engines).launch), Tail(engines))

\* Each previous epoch some bystander still executes: its moved engines' scopes released.
RECURSIVE ReleaseShared(_, _, _)
ReleaseShared(w, shared, err) ==
    IF shared = << >> THEN [w |-> w, err |-> err]
    ELSE LET e == Head(shared)
             c == ClaimReleasing(w, e, BystandersOf(U(w), e), {}, NodesOf(U(w), e))
         IN ReleaseShared(c.w, Tail(shared), err \/ c.err)

(***************************************************************************)
(* `enter`: the phase the update enters; the acknowledgements it waits    *)
(* for start empty.                                                        *)
(***************************************************************************)
Enter(w, phase) == [w EXCEPT !.d.u.phase = phase, !.d.u.acked = {}]

(***************************************************************************)
(* `abandon`: the new is dropped before anything served it.               *)
(***************************************************************************)
Abandon(w) ==
    LET w0 == SetU(w, "failed", TRUE)
    IN IF U(w).form = "generation"
       THEN LET RECURSIVE Back(_, _)
                Back(x, ns) == IF ns = << >> THEN x ELSE Back(Cmd(x, Head(ns), "rollback"), Tail(ns))
            IN Enter(Back(w0, U(w).nodes), "abandoned")
       ELSE LET u == U(w)
                w1 == StopAll(SetRec(w0, u.te, "status", "released"), u.targets)
                w2 == Enter(w1, "abandoned")
                hosts == {u.targets[j].host : j \in DOMAIN u.targets}
                r == IF u.claimed THEN RetireEverywhere(w2, {u.te}) ELSE [w |-> w2, err |-> TRUE]
            IN IF u.claimed /\ ~r.err THEN GrowOn(r.w, hosts, u.nodes)
               ELSE SetU(r.w, "retire", U(r.w).retire \cup {u.te})

(***************************************************************************)
(* `previous_serves`: a previous-epoch engine serves again on the way      *)
(* back; its epoch is routed to again from its first such engine.          *)
(***************************************************************************)
PreviousServes(w, i) ==
    LET u == U(w)
        e == u.nodes[i].epoch
        first == ~\E j \in u.acked : u.nodes[j].epoch = e
        w1 == IF first /\ u.form = "epoch" THEN Serve(w, e) ELSE w
    IN SetU(w1, "acked", u.acked \cup {i})

PromotePrevious(w, i) ==
    PromoteCmd(w, U(w).nodes[i], U(w).recompute, DrainsAcross(U(w), U(w).nodes[i]))

(***************************************************************************)
(* `progress` and what it fires.                                           *)
(***************************************************************************)
Prepared(u) ==
    IF u.form = "generation" THEN u.acked = DOMAIN u.nodes
    ELSE u.targets # << >> /\ u.parked = DOMAIN u.targets

RECURSIVE SwitchEach(_, _)
SwitchEach(w, ns) == IF ns = << >> THEN w ELSE SwitchEach(SwitchCmd(w, Head(ns), Head(ns).gen), Tail(ns))
RECURSIVE PromoteTargets(_, _)
PromoteTargets(w, ts) ==
    IF ts = << >> THEN w
    ELSE PromoteTargets(PromoteCmd(w, Head(ts), U(w).recompute, GrowsAcross(U(w), Head(ts))), Tail(ts))

Switch(w) ==
    LET w1 == SetU(Enter(w, "switching"), "switchBegan", TRUE)
    IN IF U(w).form = "generation" THEN SwitchEach(w1, U(w).nodes)
       ELSE PromoteTargets(w1, U(w).targets)

(***************************************************************************)
(* `committed`: the decision is recorded, then the kept side released.    *)
(***************************************************************************)
CommitEach(w, ns) ==
    LET RECURSIVE C(_, _)
        C(x, s) == IF s = << >> THEN x ELSE C(Cmd(x, Head(s), "commit"), Tail(s))
    IN C(w, ns)

Committed(w) ==
    LET u == U(w)
        w1 == IF u.form = "generation" THEN OnRecords(w, PreviousRecords(w), "committed")
              ELSE SetRec(w, u.te, "status", "serving")
        w2 == Enter(w1, "committed")
    IN IF u.form = "generation" THEN CommitEach(w2, u.nodes)
       ELSE LET w3 == PublishHosts(w2, Sorted(Hosts(u)), u.te)
                w4 == StopAll(w3, u.nodes)
                retired == {e \in PreviousEpochs(u) : BystandersOf(u, e) = << >>}
                shared == PreviousEpochs(u) \ retired
                c == ClaimEverywhere(w4, u.te, u.targets, retired)
                s == ReleaseShared(c.w, Sorted(shared), c.err)
            IN GrowOn(s.w, {u.nodes[i].host : i \in DOMAIN u.nodes}, u.targets)

(***************************************************************************)
(* `roll_back`: the switch run back, `failed` the index of the engine that *)
(* is the failure (0 for none).                                            *)
(***************************************************************************)
RECURSIVE Progress(_)

RollBack(w, failed) ==
    IF U(w).phase = "switching" /\ U(w).back THEN w
    ELSE
    LET w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
        u == U(w1)
    IN IF u.form = "generation"
       THEN LET RECURSIVE G(_, _)
                G(x, i) == IF i > Len(u.nodes) THEN x
                           ELSE G(IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                                  ELSE Cmd(x, u.nodes[i], "rollback"), i + 1)
            IN Progress(G(w1, 1))
       ELSE LET w2 == SetRec(w1, u.te, "status", "released")
                w3 == IF failed # 0 /\ failed \notin u.tleft
                      THEN Stop(SetU(w2, "tleft", u.tleft \cup {failed}), u.targets[failed].launch)
                      ELSE w2
                \* The previous epoch first: one never drained serves on, one drained is
                \* promoted again, one stopped or gone is started again by its owner.
                RECURSIVE P(_, _, _)
                P(x, i, still) ==
                    IF i > Len(u.nodes) THEN [w |-> x, still |-> still]
                    ELSE IF U(x).prevStopped \/ i \in U(x).prevExited
                         THEN P(SetU(x, "relaunchDue", U(x).relaunchDue \cup {i}), i + 1, still)
                         ELSE IF ~U(x).draining THEN P(x, i + 1, Append(still, i))
                         ELSE IF i \in U(x).drained THEN P(PromotePrevious(x, i), i + 1, still)
                         ELSE P(x, i + 1, still)
                p == P(w3, 1, << >>)
                RECURSIVE S(_, _)
                S(x, is) == IF is = << >> THEN x ELSE S(PreviousServes(x, Head(is)), Tail(is))
                w4 == S(p.w, p.still)
                \* Hazard: the target's storage retired as soon as the rollback is decided.
                w5 == IF "RetireEarly" \in Hazards
                      THEN LET r == RetireEverywhere(w4, {u.te}) IN r.w
                      ELSE w4
            IN Progress(w5)

(***************************************************************************)
(* `progress_switch`, `progress_rollback`, `progress`.                     *)
(***************************************************************************)
RECURSIVE DrainNodes(_, _)
DrainNodes(w, i) ==
    IF i > Len(U(w).nodes) THEN w
    ELSE DrainNodes(IF i \in U(w).drained THEN w
                    ELSE DrainCmd(w, U(w).nodes[i], U(w).nodes[i].epoch, DrainsAcross(U(w), U(w).nodes[i])),
                    i + 1)
RECURSIVE DrainTargets(_, _)
DrainTargets(w, j) ==
    IF j > Len(U(w).targets) THEN w
    ELSE DrainTargets(IF j \in U(w).tleft THEN w
                      ELSE DrainCmd(w, U(w).targets[j], U(w).te, GrowsAcross(U(w), U(w).targets[j])),
                      j + 1)

ProgressSwitch(w) ==
    LET u == U(w)
        w1 == IF u.form = "epoch" /\ ~u.draining /\ u.tserving = DOMAIN u.targets
              THEN DrainNodes(SetU(w, "draining", TRUE), 1) ELSE w
        u1 == U(w1)
        done == IF u.form = "epoch" THEN u1.draining /\ u1.drained = DOMAIN u1.nodes
                ELSE u1.acked = DOMAIN u1.nodes
    IN IF ~done THEN w1
       ELSE LET w2 == IF u.form = "generation" THEN OnRecords(w1, PreviousRecords(w1), "switched")
                      ELSE SetRec(w1, u.te, "status", "trial")
                w3 == Enter(SetU(w2, "trialBegan", TRUE), "trial")
            IN IF U(w3).rollbackAsked THEN RollBack(SetU(w3, "rollbackAsked", FALSE), 0)
               ELSE LET w4 == IF u.form = "epoch" /\ u.keeps # "parked"
                              THEN StopAll(SetU(w3, "prevStopped", TRUE), U(w3).nodes)
                              ELSE w3
                    IN IF U(w4).commitAsked THEN Committed(SetU(w4, "commitAsked", FALSE)) ELSE w4

ProgressRollback(w) ==
    LET u == U(w)
        allServe == u.acked = DOMAIN u.nodes
        early == "EarlyRolledBack" \in Hazards
    \* Hazard `EarlyRolledBack`: the rollback ends once it is decided, whatever the engines
    \* acknowledged and whichever targets still run.
    IN IF ~allServe /\ ~early THEN w
       ELSE IF u.form = "generation"
            THEN Enter(IF u.trialBegan THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w,
                       "rolled_back")
            ELSE LET w1 == IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE), 1) ELSE w
                 IN IF U(w1).tleft # DOMAIN u.targets THEN (IF early THEN Enter(w1, "rolled_back") ELSE w1)
                    ELSE LET w2 == StopAll(w1, u.targets)
                             retire == U(w2).retire \cup {u.te}
                             r == RetireEverywhere(SetU(w2, "retire", {}), retire)
                             hosts == {u.targets[j].host : j \in DOMAIN u.targets}
                         IN Enter(GrowOn(r.w, hosts, u.nodes), "rolled_back")

Progress(w) ==
    LET u == U(w)
    IN IF u.phase = "preparing" /\ Prepared(u) THEN Switch(w)
       ELSE IF u.phase = "switching" /\ ~u.back THEN ProgressSwitch(w)
       ELSE IF u.phase = "switching" /\ u.back THEN ProgressRollback(w)
       ELSE w

(***************************************************************************)
(* Reports, hellos and exits of engines.                                  *)
(***************************************************************************)
\* `node_of`: [i, target] of the engine of `launch` on `host`, i = 0 when none.
NodeOf(u, host, launch) ==
    LET t == IF u.form = "epoch" THEN FirstIndex(u.targets, LAMBDA x : x.host = host /\ x.launch = launch) ELSE 0
        n == FirstIndex(u.nodes, LAMBDA x : x.host = host /\ x.launch = launch)
    IN IF t # 0 THEN [i |-> t, target |-> TRUE] ELSE [i |-> n, target |-> FALSE]

IsFailure(r) == r.k \in {"fault"}

\* `refuse_room`: an ask for room no update makes room for is refused.
RefuseRoom(w, launch, r) ==
    IF r.k = "room_wanted" THEN Send(w, [k |-> "room", to |-> launch, id |-> r.id, refused |-> TRUE]) ELSE w

GenerationReport(w, i, r) ==
    LET u == U(w)
    IN IF u.phase = "preparing" THEN
          IF r.k = "prepared"
          THEN SetU(SetU(w, "nodes", [u.nodes EXCEPT ![i].gen = r.g]), "acked", u.acked \cup {i})
          ELSE IF r.k = "prepare_failed" THEN Abandon(w)
          ELSE IF IsFailure(r) THEN Abandon(w) ELSE w
       ELSE IF u.phase = "switching" /\ ~u.back /\ r.k = "switched" THEN SetU(w, "acked", u.acked \cup {i})
       ELSE IF (u.phase = "switching" /\ ~u.back /\ r.k = "rolled_back") \/ (u.phase = "trial" /\ r.k = "rolled_back")
            THEN RollBack(w, i)
       ELSE IF u.phase = "switching" /\ u.back /\ r.k = "rolled_back" THEN SetU(w, "acked", u.acked \cup {i})
       ELSE IF ((u.phase = "switching" /\ ~u.back) \/ u.phase = "trial") /\ IsFailure(r) THEN RollBack(w, 0)
       ELSE w

TargetReport(w, j, r) ==
    LET u == U(w)
        t == u.targets[j]
    IN IF u.phase = "preparing" /\ r.k = "parked"
       THEN LET w1 == SetU(w, "targets", [u.targets EXCEPT ![j].gen = r.g, ![j].shares = r.shares])
                w2 == SetRec(w1, u.te, "gen", r.g)
            IN SetU(w2, "parked", u.parked \cup {j})
       ELSE IF r.k = "room_wanted" /\ u.phase # "preparing" THEN RefuseRoom(w, t.launch, r)
       ELSE IF u.phase = "preparing" /\ r.k = "room_wanted"
            THEN Send(w, [k |-> "room_wanted", launch |-> t.launch, id |-> r.id])
       ELSE IF u.phase = "preparing" THEN (IF IsFailure(r) THEN Abandon(w) ELSE w)
       ELSE IF u.phase = "switching" /\ ~u.back /\ r.k = "serving"
            THEN IF w.d.recs[u.te].gen # 0 /\ w.d.recs[u.te].gen # r.g THEN RollBack(w, j)
                 ELSE SetU(IF u.tserving = {} THEN Serve(w, u.te) ELSE w, "tserving", u.tserving \cup {j})
       ELSE IF u.phase = "switching" /\ u.back /\ r.k = "drained" THEN SetU(w, "tleft", u.tleft \cup {j})
       ELSE IF u.phase = "switching" /\ u.back /\ r.k = "shrunk"
            THEN GrowOn(w, {r.host}, Filter(u.nodes, LAMBDA n : DrainsAcross(u, n)))
       ELSE IF u.phase = "switching" /\ u.back
            THEN IF IsFailure(r) /\ j \notin u.tleft THEN Stop(SetU(w, "tleft", u.tleft \cup {j}), t.launch) ELSE w
       ELSE IF ((u.phase = "switching" /\ ~u.back) \/ u.phase = "trial") /\ IsFailure(r) THEN RollBack(w, j)
       ELSE w

PreviousReport(w, i, r) ==
    LET u == U(w)
    IN IF u.phase = "switching" /\ r.k = "drained" /\ r.epoch = u.nodes[i].epoch
       THEN LET w1 == SetU(w, "drained", u.drained \cup {i})
            IN IF u.back /\ i \notin u.relaunchDue THEN PromotePrevious(w1, i) ELSE w1
       ELSE IF u.phase = "switching" /\ u.back /\ r.k = "serving" THEN PreviousServes(w, i)
       ELSE IF u.phase \in {"switching", "trial"} /\ ~u.back /\ r.k = "shrunk"
            THEN GrowOn(w, {r.host}, Filter(u.targets, LAMBDA t : GrowsAcross(u, t)))
       ELSE w

AsksRoom(r) == r.k = "room_wanted"

ReportArrived(w, host, launch, r) ==
    LET u == U(w)
        at == NodeOf(u, host, launch)
    IN IF at.i = 0 THEN RefuseRoom(w, launch, r)
       ELSE IF ~at.target /\ AsksRoom(r) THEN RefuseRoom(w, launch, r)
       ELSE IF u.form = "generation" THEN GenerationReport(w, at.i, r)
       ELSE IF at.target THEN TargetReport(w, at.i, r)
       ELSE PreviousReport(w, at.i, r)

Hello(w, host, launch, build) ==
    LET u == U(w)
        at == NodeOf(u, host, launch)
    IN IF u.phase # "preparing" \/ at.i = 0 \/ ~at.target \/ u.form # "epoch" THEN w
       ELSE IF u.build = "" THEN SetU(w, "build", build)
       ELSE IF u.build = build THEN w
       ELSE Abandon(w)

\* `keep_weights`: a host asked once to keep the previous epoch's weights.
KeepWeights(w, i) ==
    LET u == U(w)
        n == u.nodes[i]
        shared == \E b \in Range(BystandersOf(u, n.epoch)) : b.host = n.host
    IN IF u.phase # "trial" \/ ~u.prevStopped THEN w
       ELSE LET asked == \E k \in u.weightsKept : u.nodes[k].host = n.host
                w1 == SetU(SetU(w, "prevExited", u.prevExited \cup {i}), "weightsKept", u.weightsKept \cup {i})
            IN IF asked \/ shared THEN w1
               ELSE Send(w1, [k |-> "keep", host |-> n.host, epoch |-> n.epoch, toHost |-> u.keeps = "host",
                              refused |-> [k |-> "keep", host |-> n.host, epoch |-> n.epoch] \in w.refuse])

Exit(w, host, launch) ==
    LET u == U(w)
        at == NodeOf(u, host, launch)
        i == at.i
    IN IF i = 0 THEN w
       ELSE IF u.form = "generation"
            THEN IF u.phase = "preparing" THEN Abandon(w)
                 ELSE IF u.phase \in {"switching", "trial"} THEN RollBack(w, i) ELSE w
       ELSE IF at.target
            THEN LET w1 == SetU(w, "tleft", u.tleft \cup {i})
                 IN IF u.phase = "preparing" THEN Abandon(w1)
                    ELSE IF (u.phase = "switching" /\ ~u.back) \/ u.phase = "trial" THEN RollBack(w1, i)
                    ELSE w1
       ELSE LET w1 == SetU(w, "prevExited", u.prevExited \cup {i})
            IN IF u.phase = "preparing" THEN Abandon(w1)
               ELSE IF u.phase = "switching" /\ ~u.back THEN SetU(w1, "drained", u.drained \cup {i})
               ELSE IF u.phase = "switching" /\ u.back
                    THEN LET w2 == SetU(w1, "drained", u.drained \ {i})
                         IN IF i \notin u.acked THEN SetU(w2, "relaunchDue", u.relaunchDue \cup {i}) ELSE w2
               ELSE IF u.phase = "trial" /\ u.prevStopped THEN KeepWeights(w1, i)
               ELSE w1

RECURSIVE Events(_, _)
\* `Update::advance`: each event while the update has not ended, then `progress`.
Events(w, es) ==
    IF es = << >> THEN w
    ELSE IF Ended(U(w).phase) THEN w
    ELSE LET e == Head(es)
             w1 == CASE e.k = "hello" -> Hello(w, e.host, e.launch, e.build)
                     [] e.k = "report" -> ReportArrived(w, e.host, e.launch, e.r)
                     [] e.k = "exit" -> Exit(w, e.host, e.launch)
         IN Events(w1, Tail(es))

Advance(w, es) ==
    IF Ended(U(Events(w, es)).phase) THEN Events(w, es) ELSE Progress(Events(w, es))

(***************************************************************************)
(* Starting an update (`Update::start`).                                  *)
(***************************************************************************)
RECURSIVE PrepareEach(_, _)
PrepareEach(w, ns) == IF ns = << >> THEN w ELSE PrepareEach(Cmd(w, Head(ns), "prepare"), Tail(ns))

RECURSIVE SpawnTargets(_, _)
\* Each target spawned in turn; a refused spawn abandons the update.
SpawnTargets(w, ls) ==
    IF ls = << >> THEN [w |-> w, err |-> FALSE]
    ELSE LET l == Head(ls)
             refused == [k |-> "spawn", launch |-> l.launch] \in w.refuse
             w1 == Send(w, [k |-> "spawn", launch |-> l.launch, refused |-> refused])
         IN IF refused THEN [w |-> w1, err |-> TRUE]
            ELSE SpawnTargets(SetU(w1, "targets",
                                   Append(U(w1).targets,
                                          [launch |-> l.launch, host |-> l.host, head |-> l.head,
                                           layout |-> l.layout, epoch |-> l.epoch, scopes |-> l.scopes,
                                           gen |-> 0, shares |-> "none"])),
                              Tail(ls))

PrepareEpoch(w) ==
    LET u == U(w)
        w0 == Record(w, u.te, [status |-> "preparing", mods |-> u.tmods, prev |-> "none", gen |-> 0])
        s == SpawnTargets(w0, u.launches)
    IN IF s.err THEN Abandon(s.w)
       ELSE LET retire == u.retire
                c == ClaimEverywhere(s.w, u.te, U(s.w).targets, retire)
            IN IF c.err THEN Abandon(c.w)
               ELSE LET w1 == SetU(SetU(c.w, "claimed", TRUE), "retire", {})
                    IN IF retire = {} THEN w1
                       ELSE GrowOn(w1, Hosts(U(w1)), u.nodes \o u.bystanders)

Start(w) == IF U(w).form = "generation" THEN PrepareEach(w, U(w).nodes) ELSE PrepareEpoch(w)

(***************************************************************************)
(* The operator's and the trial's decisions.                              *)
(***************************************************************************)
CommitUpdate(w) ==
    LET u == U(w)
    IN IF u.phase = "preparing" \/ (u.phase = "switching" /\ ~u.back) THEN SetU(w, "commitAsked", TRUE)
       ELSE IF u.phase = "trial" THEN Committed(w)
       ELSE w

RollbackUpdate(w) ==
    LET u == U(w)
    IN IF u.phase = "preparing" THEN Abandon(w)
       ELSE IF u.phase = "switching" /\ ~u.back THEN SetU(w, "rollbackAsked", TRUE)
       ELSE IF u.phase = "trial" THEN RollBack(w, 0)
       ELSE w

Relaunched(w, previous, launch) ==
    LET u == U(w)
        i == FirstIndex(u.nodes, LAMBDA n : n.launch = previous)
    IN IF ~(u.phase = "switching" /\ u.back) \/ i = 0 THEN w
       ELSE LET nodes == [k \in DOMAIN u.nodes |->
                            [u.nodes[k] EXCEPT !.launch = IF k = i THEN launch ELSE @,
                                               !.head = IF @ = previous THEN launch ELSE @]]
                w1 == SetU(SetU(w, "nodes", nodes), "relaunchDue", u.relaunchDue \ {i})
            IN Progress(PreviousServes(w1, i))

RoomMade(w, host, launch, id, ok) ==
    LET u == U(w)
        at == NodeOf(u, host, launch)
    IN IF u.phase # "preparing" \/ at.i = 0 \/ ~at.target THEN w
       ELSE LET w1 == Send(w, [k |-> "room", to |-> launch, id |-> id, refused |-> ~ok])
            IN IF ok THEN w1 ELSE Abandon(w1)

\* The update record when none is in flight: the updater keeps nothing of an update that ended
\* but how it ended.
NoUpdate ==
    [n |-> 0, form |-> "generation", digest |-> "", se |-> 0, phase |-> "committed", back |-> FALSE,
     failed |-> FALSE, commitAsked |-> FALSE, rollbackAsked |-> FALSE, trialBegan |-> FALSE,
     switchBegan |-> FALSE, nodes |-> << >>, acked |-> {}, tmods |-> "", te |-> 0, launches |-> << >>,
     targets |-> << >>, build |-> "", parked |-> {}, tserving |-> {}, draining |-> FALSE,
     drained |-> {}, tdraining |-> FALSE, tleft |-> {}, prevStopped |-> FALSE, prevExited |-> {},
     weightsKept |-> {}, relaunchDue |-> {}, claimed |-> FALSE, keeps |-> "parked",
     recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {}, retire |-> {}, bystanders |-> << >>]

(***************************************************************************)
(* The updater (`Updater`): one update at a time, `settle` once an input  *)
(* acted.                                                                  *)
(***************************************************************************)
EndedKept == 16

Settle(w) ==
    IF ~w.d.active \/ ~Ended(U(w).phase) THEN w
    ELSE LET u == U(w)
             marks == IF u.phase = "rolled_back" /\ u.failed THEN w.d.unavailable \cup {u.digest}
                      ELSE w.d.unavailable
             ended == IF Len(w.d.ended) = EndedKept THEN Tail(w.d.ended) ELSE w.d.ended
         IN [w EXCEPT !.d.active = FALSE, !.d.unavailable = marks, !.d.retire = @ \cup u.retire,
                      !.d.ended = Append(ended, <<u.n, u.phase>>), !.d.trial = FALSE,
                      !.d.u = NoUpdate]

\* The update `input` describes, as the apply constructed it, at its first phase.
NewUpdate(input, d) ==
    [n |-> input.n, form |-> input.form, digest |-> input.digest, se |-> input.se,
     phase |-> "preparing", back |-> FALSE, failed |-> FALSE, commitAsked |-> FALSE,
     rollbackAsked |-> FALSE, trialBegan |-> FALSE, switchBegan |-> FALSE,
     nodes |-> input.nodes, acked |-> {}, tmods |-> input.tmods,
     te |-> input.te, launches |-> input.launches, targets |-> << >>, build |-> "",
     parked |-> {}, tserving |-> {}, draining |-> FALSE, drained |-> {}, tdraining |-> FALSE,
     tleft |-> {}, prevStopped |-> FALSE, prevExited |-> {}, weightsKept |-> {},
     relaunchDue |-> {}, claimed |-> FALSE, keeps |-> input.keeps, recompute |-> input.recompute,
     complete |-> input.complete, tlayouts |-> input.tlayouts,
     \* An epoch update retires with its first claim the epochs earlier updates dropped.
     retire |-> IF input.form = "epoch" THEN d.retire ELSE {},
     bystanders |-> input.bystanders]

ApplyUpdate(w, input) ==
    IF w.d.active THEN w
    ELSE LET d1 == [w.d EXCEPT !.active = TRUE, !.u = NewUpdate(input, w.d), !.trial = FALSE,
                               !.retire = IF input.form = "epoch" THEN {} ELSE @]
         IN Settle(Start([w EXCEPT !.d = d1]))

AdvanceUpdater(w, es) ==
    IF w.d.active THEN Settle(Advance(w, es))
    ELSE LET RECURSIVE R(_, _)
             R(x, s) == IF s = << >> THEN x
                        ELSE R(IF Head(s).k = "report" THEN RefuseRoom(x, Head(s).launch, Head(s).r) ELSE x, Tail(s))
         IN R(w, es)

OnUpdate(w, Op(_)) == IF w.d.active THEN Settle(Op(w)) ELSE w

(***************************************************************************)
(* Revisions: `revs[n]` = [result, locked], `cur` the revision `current`  *)
(* names (0 for none). A revision converges once its update committed, or *)
(* with no update when its change took effect in place, and only once its *)
(* lock is written.                                                        *)
(***************************************************************************)
UpdateEnded(d, n, phase) == \E k \in DOMAIN d.ended : d.ended[k] = <<n, phase>>
UpdateFailed(d, n) == UpdateEnded(d, n, "rolled_back") \/ UpdateEnded(d, n, "abandoned")
InFlight(d, n) == d.active /\ d.u.n = n

ConvergeAllowed(d, n) ==
    /\ n \in DOMAIN d.revs
    /\ d.revs[n].result = "converging"
    /\ d.revs[n].locked \/ "UnlockedConverge" \in Hazards
    /\ ~InFlight(d, n)
    /\ ~UpdateFailed(d, n)

Allowed(d, input) ==
    CASE input.k = "begin" -> /\ input.rev \notin DOMAIN d.revs
                              /\ \A m \in DOMAIN d.revs : m < input.rev
      [] input.k = "lock" -> input.rev \in DOMAIN d.revs /\ d.revs[input.rev].result = "converging"
      [] input.k = "converged" -> ConvergeAllowed(d, input.rev)
      [] input.k = "ended" -> input.rev \in DOMAIN d.revs /\ d.revs[input.rev].result = "converging"
      [] input.k = "start" -> /\ input.rev = d.cur
                              /\ input.rev \in DOMAIN d.revs
                              /\ input.locked = d.revs[input.rev].locked
      [] OTHER -> TRUE

\* `prune`: the revisions older than the newest `Kept`, but for `current` and every revision
\* that converges, are removed once a revision converged.
Kept == 64
Prune(d) ==
    LET ns == Sorted(DOMAIN d.revs)
        old == {ns[i] : i \in 1..(Len(ns) - Kept)}
        gone == {n \in old : n # d.cur /\ d.revs[n].result # "converging"}
    IN [d EXCEPT !.revs = [n \in DOMAIN @ \ gone |-> @[n]]]

SetRev(d, n, r) == [d EXCEPT !.revs = [x \in DOMAIN @ \cup {n} |-> IF x = n THEN r ELSE @[x]]]

RevisionStep(d, input) ==
    CASE input.k = "begin" ->
            LET d1 == SetRev(d, input.rev, [result |-> "converging", locked |-> FALSE])
            IN IF "EarlyCurrent" \in Hazards THEN [d1 EXCEPT !.cur = input.rev] ELSE d1
      [] input.k = "lock" -> SetRev(d, input.rev, [d.revs[input.rev] EXCEPT !.locked = TRUE])
      [] input.k = "converged" ->
            Prune([SetRev(d, input.rev, [d.revs[input.rev] EXCEPT !.result = "converged"]) EXCEPT !.cur = input.rev])
      [] input.k = "ended" -> SetRev(d, input.rev, [d.revs[input.rev] EXCEPT !.result = input.outcome])
      [] input.k = "abandon" ->
            LET old == d.revs
            IN [d EXCEPT !.revs = [n \in DOMAIN old |->
                                     IF old[n].result = "converging" THEN [old[n] EXCEPT !.result = "abandoned"]
                                     ELSE old[n]]]
      [] input.k = "start" -> d

RevisionInputs == {"begin", "lock", "converged", "ended", "abandon", "start"}

(***************************************************************************)
(* One input.                                                             *)
(***************************************************************************)
Act(d, input, refuse) ==
    LET w == [d |-> d, out |-> << >>, refuse |-> refuse]
    IN CASE input.k = "apply" -> ApplyUpdate(w, input)
         [] input.k = "advance" -> AdvanceUpdater(w, input.events)
         [] input.k = "commit" -> OnUpdate(w, CommitUpdate)
         [] input.k = "rollback" -> OnUpdate(w, RollbackUpdate)
         [] input.k = "threshold" ->
               IF w.d.active /\ U(w).phase = "trial" /\ w.d.trial THEN Settle(RollBack(w, 0)) ELSE w
         [] input.k = "begin_trial" ->
               IF w.d.active /\ U(w).phase = "trial" /\ U(w).switchBegan THEN [w EXCEPT !.d.trial = TRUE] ELSE w
         [] input.k = "relaunched" ->
               IF w.d.active THEN Settle(Relaunched(w, input.previous, input.launch)) ELSE w
         [] input.k = "room_made" ->
               IF w.d.active /\ U(w).n = input.n
               THEN Settle(RoomMade(w, input.host, input.launch, input.id, input.ok)) ELSE w
         [] input.k = "promote" -> PromoteCmd(w, [launch |-> input.launch], FALSE, FALSE)
         [] input.k \in RevisionInputs -> [w EXCEPT !.d = RevisionStep(d, input)]

Step(d, input, refuse) == Act(d, input, refuse).d
Sent(d, input, refuse) == Act(d, input, refuse).out

(***************************************************************************)
(* The state before any input: no update, no record but the serving       *)
(* epoch's, no revision.                                                   *)
(***************************************************************************)
InitDaemon(recs) ==
    [active |-> FALSE, u |-> NoUpdate, ended |-> << >>, unavailable |-> {}, retire |-> {},
     recs |-> recs, trial |-> FALSE, cur |-> 0, revs |-> [n \in {} |-> 0]]
=============================================================================
